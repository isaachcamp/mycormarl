"""Run the frozen-policy diagnostic and paired outgoing-trade PPO comparison."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax
import jax.numpy as jnp
import numpy as np
import optax

from mycormarl.algos.ppo import (
    ActorCritic, PPOConfig, calculate_gae, initialize_runner_state, transition_to_ppo_fields,
)
from mycormarl.checkpoint_evaluation import (
    EvaluationNumericalError, evaluate_policy_summary, policy_actions,
)
from mycormarl.environments.base_mycor import BaseMycorMarl
from mycormarl.fungus.traits import FungusTraits
from mycormarl.params import EnvConfig, SpeciesParams
from mycormarl.policy_artifacts import save_policy_artifact
from mycormarl.plant.traits import PlantTraits
from mycormarl.random_streams import derive_random_streams
from mycormarl.training import run_training


def collect_episodes(env, actor, parameters, episode_ids):
    """Record both feature sets from one sampled rollout per episode."""
    def episode(key):
        key, reset_key = jax.random.split(key)
        observations, state = env.reset(reset_key)

        def step(carry, _):
            key, observations, state, active = carry
            key, step_key = jax.random.split(key)
            local = {agent: obs[:5] for agent, obs in observations.items()}
            actions, key = policy_actions(actor, parameters, local, "sampled-policy", key)
            following, state, rewards, dones, info = env.step(step_key, state, actions)
            fields = {
                agent: transition_to_ppo_fields(transition, finite_horizon_returns=True)
                for agent, transition in info["transitions"].items()
            }
            qualified = (~active) | (
                info["plant"]["allocation_converged"].all()
                & info["fungus"]["allocation_converged"].all()
                & ~info["plant"]["biomass_guard_contact"].any()
            )
            row = (observations, rewards, fields, active, qualified)
            return (key, following, state, active & ~dones["__all__"]), row

        return jax.lax.scan(
            step, (key, observations, state, jnp.asarray(True)), None,
            length=env.max_episode_steps,
        )[1]

    scan = jax.jit(episode)
    episodes = []
    for seed in episode_ids:
        print(f"Recording frozen-policy episode {seed}", flush=True)
        episodes.append(jax.block_until_ready(scan(jax.random.PRNGKey(seed))))
    return jax.tree.map(lambda *values: jnp.stack(values, axis=1), *episodes)


def fit_value(actor, features, targets, held_out, key, steps):
    """Fit the PPO value head with supervised return loss and a fixed budget."""
    params = actor.init(key, features[0])
    optimizer = optax.adam(1e-3)

    batch_size = min(len(features), 1024)

    def loss(params, indices):
        _, values = actor.apply(params, features[indices])
        return jnp.mean((values - targets[indices]) ** 2)

    def update(step, carry):
        params, state = carry
        indices = jax.random.randint(
            jax.random.fold_in(key, step), (batch_size,), 0, len(features),
        )
        updates, state = optimizer.update(jax.grad(loss)(params, indices), state)
        return optax.apply_updates(params, updates), state

    params, _ = jax.jit(lambda params: jax.lax.fori_loop(
        0, steps, update, (params, optimizer.init(params)),
    ))(params)
    return actor.apply(params, held_out)[1]


def diagnose(env, actor, parameters, fit_ids, test_ids, fit_steps):
    obs, rewards, fields, active, qualified = collect_episodes(
        env, actor, parameters, fit_ids + test_ids,
    )
    if not bool(qualified.all()):
        raise ValueError("frozen-policy episode failed numerical qualification")
    report = {"fit_episode_ids": fit_ids, "test_episode_ids": test_ids, "agents": {}}
    audit_error = {}
    for index, agent in enumerate(env.agents):
        valid = fields[agent].critic_valid & active
        reward = np.where(valid, rewards[agent], 0.).astype(np.float64)
        returns = np.cumsum(reward[::-1], axis=0)[::-1]
        # Audit the production target calculation at lambda=1 with the frozen
        # critic's nonzero predictions. Complete episodes supply the oracle.
        _, values = actor.apply(parameters[agent], obs[agent][..., :5])
        _, next_values = actor.apply(
            parameters[agent], fields[agent].bootstrap_observation[..., :5],
        )
        _, targets = calculate_gae(
            rewards=rewards[agent], values=values, bootstrap_values=next_values,
            critic_valid=valid, bootstrap_valid=fields[agent].bootstrap_valid & active,
            gae_trace_continues=fields[agent].gae_trace_continues & active,
            gamma=1., gae_lambda=1.,
        )
        np.testing.assert_allclose(targets[valid], returns[valid], rtol=1e-4, atol=2e-6)
        audit_error[agent] = float(np.max(np.abs(targets[valid] - returns[valid])))
        fit_mask = valid.at[:, len(fit_ids):].set(False)
        test_mask = valid.at[:, :len(fit_ids)].set(False)
        fit_targets, test_targets = returns[fit_mask], returns[test_mask]
        # Use training-only scaling for both arms, then report raw fitness units.
        mean, scale = fit_targets.mean(), max(fit_targets.std(), 1e-8)
        row = dict(sample_count=len(test_targets), target_variance=float(test_targets.var()))
        for arm, width in (("baseline", 5), ("outgoing_trade", 6)):
            features = obs[agent][..., :width]
            if width == 5:
                # Match the initial function and parameter shapes across arms.
                features = jnp.pad(features, ((0, 0), (0, 0), (0, 1)))
            prediction = fit_value(
                actor, features[fit_mask], jnp.asarray((fit_targets - mean) / scale),
                features[test_mask], jax.random.PRNGKey(index), fit_steps,
            )
            errors = np.asarray(prediction) * scale + mean - test_targets
            row[arm] = dict(rmse=float(np.sqrt(np.mean(errors ** 2))),
                            mae=float(np.mean(np.abs(errors))))
        report["agents"][agent] = row
    return report, audit_error


def parameters(runner):
    return {agent: state.params for agent, state in runner[0].items()}


def evaluate(env, actor, result, episode_ids):
    if "failure" in result:
        return dict(status="training_rejected", failure=result["failure"])
    try:
        rows = [evaluate_policy_summary(
            env, parameters(result["runner_state"]), actor=actor, seed=seed, episodes=1,
        ) for seed in episode_ids]
    except EvaluationNumericalError as error:
        return dict(status="evaluation_rejected", failure=error.failure)
    return dict(
        status="passed_numerical_checks",
        fitness={agent: float(np.mean([row["fitness"][agent] for row in rows]))
                 for agent in env.agents},
        survival_fraction={
            agent: float(np.mean([row["survival_fraction"][agent] for row in rows]))
            for agent in env.agents
        },
        episodes=rows,
    )


def run(protocol, output):
    seeds = protocol["seeds"]
    baseline_config = EnvConfig(**protocol.get("environment", {})).replace(observe_outgoing_trade=False)
    config = PPOConfig(**(protocol["ppo"] | dict(FINITE_HORIZON_RETURNS=True)))
    rollout = config.NUM_ENVS * config.NUM_STEPS
    early = protocol["early_transitions"]
    counts = [protocol[key] for key in ("fit_episodes", "test_episodes", "fit_steps")]
    evaluation_episodes = protocol.get("evaluation_episodes", 1)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("provide at least two distinct nonnegative paired seeds")
    if (min(*counts, evaluation_episodes) < 1 or not 0 < early < config.TOTAL_TIMESTEPS
            or early % rollout or config.TOTAL_TIMESTEPS % rollout
            or config.DISCOUNT_HALF_LIFE_DAYS is not None or baseline_config.consumer_mode != "mixed"):
        raise ValueError("require a mixed, undiscounted study with positive counts and whole PPO updates")
    species = SpeciesParams(plant=PlantTraits(), fungus=FungusTraits())
    baseline = BaseMycorMarl(baseline_config, species)
    outgoing = BaseMycorMarl(baseline_config.replace(observe_outgoing_trade=True), species)
    actor = ActorCritic(activation=config.ACTIVATION, trade_only=config.TRADE_ONLY)
    fit_ids = list(range(10000, 10000 + counts[0]))
    test_ids = list(range(10000 + counts[0], 10000 + sum(counts[:2])))
    evaluation_ids = list(range(test_ids[-1] + 1, test_ids[-1] + 1 + evaluation_episodes))
    output.mkdir(parents=True, exist_ok=False)
    declared = dict(protocol, environment=asdict(baseline_config), ppo=asdict(config),
                    frozen_training_seed=seeds[0], fit_episode_ids=fit_ids,
                    test_episode_ids=test_ids, evaluation_episode_ids=evaluation_ids)
    write_json(output / "protocol.json", declared)

    def train(env, arm, seed, **kwargs):
        try:
            return run_training(env, config, seed=seed, run_dir=output / arm / str(seed),
                                chunk_updates=early // rollout, **kwargs)
        except (ValueError, RuntimeError) as error:
            if not any(reason in str(error) for reason in (
                "allocation integration failed", "plant numerical biomass guard contacted",
                "non-finite training output",
            )):
                raise
            return dict(failure=str(error))

    seed = seeds[0]
    print("Initializing the baseline policy pair", flush=True)
    initial = initialize_runner_state(
        baseline, config, derive_random_streams(seed), jax.random.PRNGKey(seed),
    )
    initial_parameters = parameters(initial)
    del initial
    diagnostics, audits = {}, {}
    diagnostics["initial"], audits["initial"] = diagnose(
        outgoing, actor, initial_parameters, fit_ids, test_ids, counts[2],
    )
    print("Training the early baseline checkpoint", flush=True)
    early_result = train(baseline, "baseline", seed, max_chunks=1)
    if "failure" in early_result:
        write_json(output / "report.json", dict(
            protocol=declared, status="early_checkpoint_rejected",
            failure=early_result["failure"], frozen_policy=diagnostics,
        ))
        raise SystemExit("Early baseline checkpoint failed numerical qualification")
    early_parameters = parameters(early_result["runner_state"])
    del early_result
    save_policy_artifact(
        output / "early-policy.msgpack", early_parameters,
        consumer_mode=baseline_config.consumer_mode, random_streams=derive_random_streams(seed),
    )
    print("Diagnosing the early frozen policy pair", flush=True)
    diagnostics["early"], audits["early"] = diagnose(
        outgoing, actor, early_parameters, fit_ids, test_ids, counts[2],
    )
    paired = []
    for seed in seeds:
        print(f"Running paired PPO for seed {seed}", flush=True)
        control = evaluate(baseline, actor, train(
            baseline, "baseline", seed, resume=seed == seeds[0],
        ), evaluation_ids)
        treatment = evaluate(outgoing, actor, train(
            outgoing, "outgoing_trade", seed,
        ), evaluation_ids)
        row = dict(seed=seed, baseline=control, outgoing_trade=treatment)
        if control["status"] == treatment["status"] == "passed_numerical_checks":
            row["fitness_change"] = {
                agent: treatment["fitness"][agent] - control["fitness"][agent]
                for agent in baseline.agents
            }
        paired.append(row)
    write_json(output / "report.json", dict(
        protocol=declared, frozen_policy=diagnostics, paired_ppo=paired,
        ppo_target_audit=dict(lambda_one_matches_episode_returns=True, max_absolute_error=audits),
    ))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path, help="JSON study configuration")
    parser.add_argument("output", type=Path, help="New directory for the manifest, runs and report")
    args = parser.parse_args()
    run(json.loads(args.protocol.read_text()), args.output)


if __name__ == "__main__":
    main()
