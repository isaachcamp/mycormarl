"""Evaluate saved independent-PPO policies through production interfaces."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Literal, Mapping

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from mycormarl.soil.phosphate_units import MICROMOL_P_TO_MG_P

from mycormarl.algos.ppo import ActorCritic, latent_to_rate_action
from mycormarl.trade_only import fixed_allocation_rate_action
from mycormarl.environments.base_mycor import FUNGUS, PLANT, BaseMycorMarl
from mycormarl.policy_artifacts import (
    ACTOR_INTERFACE_VERSION,
    ENVIRONMENT_STATE_SCHEMA_VERSION,
)


EvaluationProtocol = Literal["latent-location", "sampled-policy"]

class EvaluationNumericalError(ValueError):
    """Rejected evaluation with JSON-compatible first-failure evidence."""

    def __init__(self, failure):
        self.failure = failure
        message = {
            'biomass_guard_contact': 'plant numerical biomass guard contacted',
            'allocation_integration': 'allocation integration failed: exhausted budget or non-finite result',
            'phosphorus_balance': 'endpoint phosphorus balance failed',
            'nonfinite_output': 'evaluation produced non-finite output',
            'negative_stock': 'evaluation produced a negative stock',
        }[failure['reason']]
        super().__init__(f"{message} at step {failure['step']} ({failure['time_days']:.6g} days)")

TRAINING_CHECKPOINT_FORMAT = "mycormarl-ppo-checkpoint"
TRAINING_CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class EvaluationEpisode:
    """One complete evaluation trajectory and independently derived endpoints."""

    initial_state: dict[str, Any]
    trace: tuple[dict[str, Any], ...]
    summary: dict[str, Any]


@dataclass(frozen=True)
class LatentLocationEvaluation:
    """Primary deterministic evaluation using each actor's latent location."""

    protocol: Literal["latent-location"]
    episodes: tuple[EvaluationEpisode, ...]


@dataclass(frozen=True)
class SampledPolicyEvaluation:
    """Stochastic diagnostic, deliberately distinct from primary outcomes."""

    protocol: Literal["sampled-policy"]
    episodes: tuple[EvaluationEpisode, ...]


CheckpointEvaluation = LatentLocationEvaluation | SampledPolicyEvaluation
_LEGACY_ACTOR_CONFIGURATION = {"activation": "tanh"}


def _actor_from_checkpoint_metadata(metadata: Mapping[str, Any]) -> ActorCritic:
    """Reconstruct the actor architecture that produced checkpoint parameters.

    Phase-1 checkpoints written before actor settings were persisted used the
    production PPO default, ``tanh``. Keeping that compatibility path explicit
    avoids silently evaluating them with the module's unrelated ReLU default.
    """
    configuration = metadata.get("actor_configuration")
    if configuration is None:
        configuration = _LEGACY_ACTOR_CONFIGURATION
    if not isinstance(configuration, Mapping):
        raise ValueError("training checkpoint actor configuration is invalid")
    activation = configuration.get("activation")
    if activation not in {"relu", "tanh"}:
        raise ValueError("training checkpoint actor activation is unsupported")
    trade_only = configuration.get("trade_only", False)
    if not isinstance(trade_only, bool):
        raise ValueError("training checkpoint trade-only actor setting is invalid")
    return ActorCritic(activation=activation, trade_only=trade_only)


def _plain(value: Any) -> Any:
    """Turn JAX values into JSON-compatible immutable Python values."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_plain(item) for item in value)
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _scalar(value: Any) -> float:
    return float(jnp.asarray(value).reshape(-1)[0])


def _limitation(info: Mapping[str, Any]) -> str:
    c_limited = _scalar(info["c_deficit"]) > 0.0
    p_limited = _scalar(info["p_deficit"]) > 0.0
    if c_limited and p_limited:
        return "carbon-and-phosphorus"
    if c_limited:
        return "carbon"
    if p_limited:
        return "phosphorus"
    return "none"


def _state_snapshot_arrays(state: Any) -> dict[str, Any]:
    """Keep every state quantity needed to recompute reported endpoints."""
    scalar = lambda value: jnp.asarray(value).reshape(())
    # A single float32 reduction over millions of cells can create an apparent
    # inventory mismatch between grids. Bound device reductions to small blocks,
    # then combine their partials accurately on the host. Physics stays float32.
    soil = jnp.ravel(state.soil_labile_p)
    block_size = 1024
    padding = (-soil.size) % block_size
    inventory_partials = jnp.sum(jnp.pad(soil, (0, padding)).reshape((-1, block_size)), axis=1)
    return {
        "raw_biomass": {
            PLANT: scalar(state.plant_biomass),
            FUNGUS: scalar(state.fungus_biomass),
        },
        "living_biomass": {
            PLANT: jnp.where(scalar(state.plant_dead), 0.0, scalar(state.plant_biomass)),
            FUNGUS: jnp.where(scalar(state.fungus_dead), 0.0, scalar(state.fungus_biomass)),
        },
        "pools": {
            PLANT: {"carbon": scalar(state.plant_c_pool), "phosphorus": scalar(state.plant_p_pool)},
            FUNGUS: {"carbon": scalar(state.fungus_c_pool), "phosphorus": scalar(state.fungus_p_pool)},
        },
        "_soil_inventory_partials_micromol": inventory_partials,
        "loss_counters": {
            "plant_p_mortality_mg": scalar(state.cumulative_plant_p_mortality_loss_mg),
            "fungus_p_mortality_mg": scalar(state.cumulative_fungus_p_mortality_loss_mg),
            "plant_p_maintenance_mg": scalar(state.cumulative_plant_p_maintenance_loss_mg),
            "fungus_p_maintenance_mg": scalar(state.cumulative_fungus_p_maintenance_loss_mg),
            "plant_p_reproduction_export_mg": scalar(state.cumulative_plant_p_reproduction_export_mg),
            "fungus_p_reproduction_export_mg": scalar(state.cumulative_fungus_p_reproduction_export_mg),
        },
    }

def _finish_snapshot(snapshot):
    snapshot = dict(snapshot)
    partials = snapshot.pop('_soil_inventory_partials_micromol')
    snapshot['soil_inventory_micromol'] = (
        math.fsum(partials) if all(math.isfinite(value) for value in partials) else float('nan'))
    return snapshot


def _state_snapshot(state: Any) -> dict[str, Any]:
    return _finish_snapshot(_plain(_state_snapshot_arrays(state)))


def _compact_endpoint(state):
    return dict(snapshot=_state_snapshot_arrays(state), step=state.step,
                dead={PLANT: state.plant_dead.squeeze(), FUNGUS: state.fungus_dead.squeeze()},
                minimum_soil_amount_micromol=jnp.min(state.soil_labile_p))


def _phosphorus_components(snapshot, species):
    components = dict(soil=snapshot['soil_inventory_micromol']*MICROMOL_P_TO_MG_P,
                      **snapshot['loss_counters'])
    for agent in (PLANT,FUNGUS):
        components[f'{agent}_free'] = snapshot['pools'][agent]['phosphorus']
        components[f'{agent}_structural'] = snapshot['raw_biomass'][agent]*getattr(species,agent).gamma_p
    return components


def _relative_growth_rate(initial: float, final: float, days: float) -> float | None:
    if initial <= 0.0 or final <= 0.0 or days <= 0.0:
        return None
    return math.log(final / initial) / days


def _episode_summary(initial: dict[str, Any], trace: list[dict[str, Any]]) -> dict[str, Any]:
    final = trace[-1]["state"]
    duration_days = trace[-1]['time_days']
    cumulative_fitness = {
        agent: sum(row["reproductive_fitness"][agent] for row in trace)
        for agent in (PLANT, FUNGUS)
    }
    cumulative_gross_growth = {
        agent: sum(row["gross_growth"][agent] for row in trace)
        for agent in (PLANT, FUNGUS)
    }
    return {
        "duration_days": duration_days,
        "steps": len(trace),
        "cumulative_reproductive_fitness": cumulative_fitness,
        "final_raw_biomass": final["raw_biomass"],
        "final_living_biomass": final["living_biomass"],
        "cumulative_gross_growth": cumulative_gross_growth,
        "episode_rgr_per_day": {
            agent: _relative_growth_rate(
                initial["living_biomass"][agent], final["living_biomass"][agent], duration_days
            )
            for agent in (PLANT, FUNGUS)
        },
        "administratively_truncated": trace[-1]["truncated"],
        "biologically_terminated": {
            agent: any(row["biological_termination"][agent] for row in trace)
            for agent in (PLANT, FUNGUS)
        },
    }


def save_evaluation_artifact(
    path: str | Path,
    evaluation: CheckpointEvaluation,
    *,
    checkpoint: str | Path,
) -> None:
    """Persist the typed result with all trajectory facts used by its summary."""
    artifact = {
        "format": "mycormarl-checkpoint-evaluation",
        "format_version": 1,
        "source_checkpoint": str(checkpoint),
        "protocol": evaluation.protocol,
        "episodes": [
            {
                "initial_state": episode.initial_state,
                "trace": list(episode.trace),
                "summary": episode.summary,
            }
            for episode in evaluation.episodes
        ],
    }
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def save_evaluation_summary_artifact(
    path: str | Path,
    summary: dict[str, Any],
    *,
    checkpoint: str | Path,
) -> None:
    """Persist compact stopping metrics for a non-terminal checkpoint."""
    artifact = {
        "format": "mycormarl-checkpoint-evaluation-summary",
        "format_version": 1,
        "source_checkpoint": str(checkpoint),
        "protocol": "latent-location",
        "summary": summary,
    }
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _actions(
    actor: ActorCritic,
    parameters: Mapping[str, Any],
    observations: Mapping[str, Any],
    protocol: EvaluationProtocol,
    key: jax.Array,
) -> tuple[dict[str, Any], jax.Array]:
    actions = {}
    for agent in (PLANT, FUNGUS):
        policy, _ = actor.apply(parameters[agent], observations[agent], actor_only=True)
        if protocol == "latent-location":
            trade_latent = policy.trade_loc
            biological_rate_latent = policy.biological_rate_loc
        else:
            key, trade_key, biological_rate_key = jax.random.split(key, 3)
            trade_latent = policy.trade_loc + jnp.exp(policy.trade_log_std) * jax.random.normal(trade_key, policy.trade_loc.shape)
            biological_rate_latent = (
                policy.biological_rate_loc if actor.trade_only else
                policy.biological_rate_loc + jnp.exp(policy.biological_rate_log_std)
                * jax.random.normal(biological_rate_key, policy.biological_rate_loc.shape)
            )
        actions[agent] = (
            fixed_allocation_rate_action(jax.nn.softplus(trade_latent))
            if actor.trade_only else latent_to_rate_action(
                trade_latent, biological_rate_latent
            )
        )
    return actions, key


def _scan_episode(
    environment: BaseMycorMarl,
    actor: ActorCritic,
    parameters: Mapping[str, Any],
    *,
    protocol: EvaluationProtocol,
    key: jax.Array,
) -> tuple[dict[str, Any], tuple[Any, ...], jax.Array]:
    """Run one evaluation horizon in one compiled scan."""
    key, reset_key = jax.random.split(key)
    observations, state = environment.reset(reset_key)
    initial_state = _state_snapshot(state)

    def step(carry: tuple[Any, Any, Any], _: None):
        key, observations, state = carry
        actions, key = _actions(actor, parameters, observations, protocol, key)
        key, step_key = jax.random.split(key)
        observations, state, rewards, dones, infos = environment.step_env(
            step_key, state, actions
        )
        return (key, observations, state), (actions, rewards, infos, state, dones)

    final_carry, trajectory = jax.lax.scan(
        step, (key, observations, state), None, length=environment.max_episode_steps
    )
    return initial_state, trajectory, final_carry[0]


_SUMMARY_RUNNERS: dict[tuple[BaseMycorMarl, EvaluationProtocol, str, bool], Any] = {}


def _compiled_summary_runner(
    environment: BaseMycorMarl,
    protocol: EvaluationProtocol,
    actor: ActorCritic,
) -> Any:
    """Cache the compiled summary rollout for repeated checkpoints."""
    cache_key = (environment, protocol, actor.activation, actor.trade_only)
    runner = _SUMMARY_RUNNERS.get(cache_key)
    if runner is not None:
        return runner
    def run(parameters: Mapping[str, Any], key: jax.Array):
        key, reset_key = jax.random.split(key)
        observations, state = environment.reset(reset_key)

        initial_endpoint = _compact_endpoint(state)

        def qualification_state(state, life_start, life_end):
            return dict(
                step=state.step, plant_biomass_g=state.plant_biomass,
                fungus_biomass_g=state.fungus_biomass,
                plant_c_pool=state.plant_c_pool, plant_p_pool=state.plant_p_pool,
                fungus_c_pool=state.fungus_c_pool, fungus_p_pool=state.fungus_p_pool,
                life_start=life_start, life_end=life_end,
            )

        def advance(carry):
            key, observations, state = carry
            actions, key = _actions(actor, parameters, observations, protocol, key)
            key, step_key = jax.random.split(key)
            observations, state, rewards, dones, infos = environment.step_env(step_key, state, actions)
            allocation_ok = jnp.all(jnp.stack([
                infos[agent]['allocation_converged'] for agent in (PLANT,FUNGUS)]))
            guard_contact = jnp.any(infos[PLANT]['biomass_guard_contact'])
            life_start = {a: infos['transitions'][a].operational_at_start for a in (PLANT,FUNGUS)}
            life_end = {a: infos['transitions'][a].operational_at_end for a in (PLANT,FUNGUS)}
            return (key, observations, state), (
                actions, rewards, dones['__all__'], allocation_ok, guard_contact,
                qualification_state(state, life_start, life_end),
            )

        def frozen(carry):
            key, observations, state = carry
            # Preserve the prior RNG consumption even though terminal padding
            # no longer executes actor networks or biological transitions.
            if protocol == 'sampled-policy':
                for _ in (PLANT,FUNGUS):
                    key, _, _ = jax.random.split(key, 3)
            key, _ = jax.random.split(key)
            actions = {a: jnp.zeros(3, dtype=state.plant_biomass.dtype) for a in (PLANT,FUNGUS)}
            rewards = {a: jnp.zeros((), dtype=state.plant_biomass.dtype) for a in (PLANT,FUNGUS)}
            inactive = {a: jnp.asarray(False) for a in (PLANT,FUNGUS)}
            return (key, observations, state), (
                actions, rewards, jnp.asarray(True), jnp.asarray(True), jnp.asarray(False),
                qualification_state(state, inactive, inactive),
            )

        def step(carry, _):
            return jax.lax.cond(carry[2].terminal, frozen, advance, carry)

        final_carry, trajectory = jax.lax.scan(
            step, (key, observations, state), None, length=environment.max_episode_steps
        )
        return final_carry[0], trajectory, initial_endpoint, _compact_endpoint(final_carry[2])

    runner = jax.jit(run)
    _SUMMARY_RUNNERS[cache_key] = runner
    return runner


def evaluate_policy_parameters(
    environment: BaseMycorMarl,
    parameters: Mapping[str, Any],
    *,
    episodes: int,
    protocol: EvaluationProtocol = "latent-location",
    seed: int = 0,
    actor: ActorCritic | None = None,
) -> CheckpointEvaluation:
    """Evaluate production actor parameters in the production environment."""
    if protocol not in ("latent-location", "sampled-policy"):
        raise ValueError("protocol must be 'latent-location' or 'sampled-policy'")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes <= 0:
        raise ValueError("episodes must be a positive integer")
    if set(parameters) != {PLANT, FUNGUS}:
        raise ValueError("parameters must contain exactly plant and fungus actors")

    actor = ActorCritic() if actor is None else actor
    key = jax.random.PRNGKey(seed)
    result_episodes = []
    for _ in range(episodes):
        initial_state, trajectory, key = _scan_episode(
            environment, actor, parameters, protocol=protocol, key=key
        )
        actions_history, rewards_history, infos_history, states_history, dones_history = trajectory
        done_values = _plain(dones_history["__all__"])
        episode_length = next(
            (index + 1 for index, done in enumerate(done_values) if bool(done)),
            environment.max_episode_steps,
        )
        previous_state = initial_state
        trace = []
        for index in range(episode_length):
            actions = jax.tree_util.tree_map(lambda value: value[index], actions_history)
            rewards = jax.tree_util.tree_map(lambda value: value[index], rewards_history)
            infos = jax.tree_util.tree_map(lambda value: value[index], infos_history)
            if not all(bool(jnp.all(infos[agent]['allocation_converged'])) for agent in (PLANT,FUNGUS)):
                raise ValueError('allocation integration failed: exhausted budget or non-finite result')
            if bool(jnp.any(infos[PLANT]['biomass_guard_contact'])):
                raise ValueError('plant numerical biomass guard contacted')
            state = jax.tree_util.tree_map(lambda value: value[index], states_history)
            transitions = infos["transitions"]
            state_snapshot = _state_snapshot(state)
            time_days = _scalar(state.step) * environment.config.dt
            interval_days = time_days - (trace[-1]['time_days'] if trace else 0.)
            trace.append({
                "time_days": time_days,
                "actions": _plain(actions),
                "realised_actions": {
                    agent: _plain(transitions[agent].realised_action)
                    for agent in (PLANT, FUNGUS)
                },
                "allocation_executed": {
                    agent: bool(transitions[agent].allocation_executed)
                    for agent in (PLANT, FUNGUS)
                },
                "trade_executed": {
                    agent: bool(transitions[agent].trade_executed)
                    for agent in (PLANT, FUNGUS)
                },
                "reproductive_fitness": _plain(rewards),
                # Growth-cost-equivalent exports. Divide by the organism's
                # reproductive cost scale to recover realised output.
                "reproductive_resources": {
                    agent: {
                        "carbon": _scalar(infos[agent]["reproduction_c"])
                        / getattr(environment.species, agent).gamma_c,
                        "phosphorus": _scalar(infos[agent]["reproduction_p"])
                        / getattr(environment.species, agent).gamma_p,
                    }
                    for agent in (PLANT, FUNGUS)
                },
                "reproductive_fitness_from_components": {
                    agent: _scalar(
                        infos[agent]["reproductive_fitness_from_components"]
                    )
                    for agent in (PLANT, FUNGUS)
                },
                "gross_growth": {agent: _scalar(infos[agent]["growth"]) for agent in (PLANT, FUNGUS)},
                "interval_rgr_per_day": {
                    agent: _relative_growth_rate(
                        previous_state["living_biomass"][agent],
                        state_snapshot["living_biomass"][agent],
                        interval_days,
                    )
                    for agent in (PLANT, FUNGUS)
                },
                "limitation": {agent: _limitation(infos[agent]) for agent in (PLANT, FUNGUS)},
                "uptake_mg": {
                    agent: _scalar(infos[agent]["direct_p_uptake_mg"])
                    for agent in (PLANT, FUNGUS)
                },
                "maintenance_p_required_mg": {
                    agent: _scalar(infos[agent]["maintenance_p_required_mg"])
                    for agent in (PLANT, FUNGUS)
                },
                "transfers": {agent: {"proposed_out": _scalar(infos[agent]["proposed_trade_out"]), "out": _scalar(infos[agent]["trade_out"]), "in": _scalar(infos[agent]["trade_in"])} for agent in (PLANT, FUNGUS)},
                "operational_at_start": {agent: bool(transitions[agent].operational_at_start) for agent in (PLANT, FUNGUS)},
                "operational_at_end": {agent: bool(transitions[agent].operational_at_end) for agent in (PLANT, FUNGUS)},
                "biological_termination": {agent: bool(transitions[agent].operational_at_start and not transitions[agent].operational_at_end) for agent in (PLANT, FUNGUS)},
                "truncated": bool(transitions[PLANT].truncated),
                "state": state_snapshot,
            })
            previous_state = state_snapshot
        result_episodes.append(EvaluationEpisode(
            initial_state,
            tuple(trace),
            _episode_summary(initial_state, trace),
        ))

    if protocol == "latent-location":
        return LatentLocationEvaluation("latent-location", tuple(result_episodes))
    return SampledPolicyEvaluation("sampled-policy", tuple(result_episodes))


def evaluate_policy_summary(
    environment: BaseMycorMarl,
    parameters: Mapping[str, Any],
    *,
    episodes: int,
    protocol: EvaluationProtocol = "latent-location",
    seed: int = 0,
    actor: ActorCritic | None = None,
    maximum_relative_p_balance_error: float = 1e-5,
) -> dict[str, Any]:
    """Evaluate endpoints, survival and P accounts without a soil-state trace."""
    if not math.isfinite(maximum_relative_p_balance_error) or maximum_relative_p_balance_error <= 0:
        raise ValueError('maximum_relative_p_balance_error must be finite and positive')
    if protocol not in ("latent-location", "sampled-policy"):
        raise ValueError("protocol must be 'latent-location' or 'sampled-policy'")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes <= 0:
        raise ValueError("episodes must be a positive integer")
    if set(parameters) != {PLANT, FUNGUS}:
        raise ValueError("parameters must contain exactly plant and fungus actors")

    actor = ActorCritic() if actor is None else actor
    key = jax.random.PRNGKey(seed)
    episode_metrics = []
    for _ in range(episodes):
        runner = _compiled_summary_runner(environment, protocol, actor)
        key, trajectory, initial_endpoint, final_endpoint = runner(parameters, key)
        initial_endpoint, final_endpoint = _plain(initial_endpoint), _plain(final_endpoint)
        for endpoint in (initial_endpoint, final_endpoint):
            endpoint['snapshot'] = _finish_snapshot(endpoint['snapshot'])
        actions, rewards, done_flags, allocation_ok, guard_contact, qualification_states = trajectory
        done_flags = jnp.asarray(done_flags, dtype=bool)
        has_termination = jnp.any(done_flags)
        termination_index = jnp.argmax(done_flags)
        episode_length = jnp.where(
            has_termination, termination_index + 1, done_flags.shape[0]
        )
        active = jnp.arange(done_flags.shape[0]) < episode_length
        failures = active & (~allocation_ok | guard_contact)
        if bool(jnp.any(failures)):
            index = int(jnp.argmax(failures))
            step = int(_scalar(qualification_states['step'][index]))
            state_detail = {}
            for name, values in qualification_states.items():
                if name in ('step','life_start','life_end'):
                    continue
                value = _scalar(values[index])
                # Preserve invalid values explicitly without invalid JSON numbers.
                state_detail[name] = value if math.isfinite(value) else str(value)
            allocation_converged = bool(allocation_ok[index])
            raise EvaluationNumericalError(dict(
                reason='allocation_integration' if not allocation_converged else 'biomass_guard_contact',
                episode=len(episode_metrics)+1, seed=seed, protocol=protocol,
                step=step, time_days=step*environment.config.dt, state=state_detail,
                allocation_converged=allocation_converged,
                biomass_guard_contact=bool(guard_contact[index]),
            ))
        initial, final = initial_endpoint['snapshot'], final_endpoint['snapshot']
        initial_components = _phosphorus_components(initial, environment.species)
        final_components = _phosphorus_components(final, environment.species)
        initial_total, final_total = sum(initial_components.values()), sum(final_components.values())
        absolute_error = abs(final_total-initial_total)
        relative_error = absolute_error/max(abs(initial_total), 1e-30)
        final_step = int(final_endpoint['step'])
        failure_context = dict(episode=len(episode_metrics)+1, seed=seed, protocol=protocol,
                               step=final_step, time_days=final_step*environment.config.dt,
                               measurement='endpoint_only')
        endpoints = dict(initial=initial_endpoint, final=final_endpoint)
        if not all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(endpoints)):
            raise EvaluationNumericalError(dict(reason='nonfinite_output', **failure_context))
        stocks = {f'{stage}_minimum_soil_amount_micromol': endpoint['minimum_soil_amount_micromol']
                  for stage,endpoint in (('initial',initial_endpoint),('final',final_endpoint))}
        for stage,snapshot in (('initial',initial),('final',final)):
            for agent in (PLANT,FUNGUS):
                stocks[f'{stage}_{agent}_biomass_g'] = snapshot['raw_biomass'][agent]
                stocks[f'{stage}_{agent}_carbon_g'] = snapshot['pools'][agent]['carbon']
                stocks[f'{stage}_{agent}_phosphorus_mg'] = snapshot['pools'][agent]['phosphorus']
        negative = {name:value for name,value in stocks.items() if value < 0.}
        if negative:
            raise EvaluationNumericalError(dict(reason='negative_stock', negative_stocks=negative, **failure_context))
        if relative_error > maximum_relative_p_balance_error:
            raise EvaluationNumericalError(dict(reason='phosphorus_balance',
                relative_error=relative_error, absolute_error_mg=absolute_error,
                maximum_relative_error=maximum_relative_p_balance_error,
                initial_components_mg=initial_components, final_components_mg=final_components, **failure_context))
        state_steps = jnp.asarray(qualification_states['step'])
        interval_days = jnp.diff(jnp.concatenate((jnp.asarray([initial_endpoint['step']]),state_steps))) * environment.config.dt
        survival = {}
        for agent in (PLANT,FUNGUS):
            start = qualification_states['life_start'][agent]
            end = qualification_states['life_end'][agent]
            terminated = active & start & ~end
            has_death = bool(jnp.any(terminated))
            present = not initial_endpoint['dead'][agent]
            survival[agent] = dict(
                present_at_reset=present,
                alive_at_end=present and not final_endpoint['dead'][agent],
                biologically_terminated=has_death,
                termination_time_days=(float(state_steps[jnp.argmax(terminated)])*environment.config.dt if has_death else None),
                observed_lifetime_days=float(jnp.sum(jnp.where(active & start,interval_days,0.))),
            )
        fitness = {a: float(jnp.sum(jnp.where(active,rewards[a],0.))) for a in (PLANT,FUNGUS)}
        mean_actions = {a: (jnp.sum(jnp.where(active[:,None],actions[a],0.),axis=0)/jnp.maximum(episode_length,1)).tolist()
                        for a in (PLANT,FUNGUS)}
        if not all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves((fitness,mean_actions))):
            raise EvaluationNumericalError(dict(reason='nonfinite_output', **failure_context))
        episode_metrics.append(dict(
            fitness=fitness, actions=mean_actions,
            final_raw_biomass=final['raw_biomass'], final_living_biomass=final['living_biomass'],
            initial_state=initial, final_state=final,
            minimum_soil_amount_micromol=dict(initial=initial_endpoint['minimum_soil_amount_micromol'],
                                             final=final_endpoint['minimum_soil_amount_micromol']),
            steps=int(episode_length), numerical_steps=final_step-int(initial_endpoint['step']),
            duration_days=(final_step-int(initial_endpoint['step']))*environment.config.dt,
            survival=survival,
            phosphorus_account=dict(initial_components_mg=initial_components, final_components_mg=final_components,
                initial_total_mg=initial_total, final_total_mg=final_total,
                absolute_error_mg=absolute_error, relative_error=relative_error),
        ))
    return {
        "episodes": episode_metrics,
        "survival_fraction": {
            a: (sum(e['survival'][a]['alive_at_end'] for e in episode_metrics) /
                sum(e['survival'][a]['present_at_reset'] for e in episode_metrics)
                if any(e['survival'][a]['present_at_reset'] for e in episode_metrics) else None)
            for a in (PLANT,FUNGUS)
        },
        "qualification": dict(allocation_converged=True, biomass_guard_contact=False,
            reported_values_finite=True, endpoint_stocks_nonnegative=True,
            endpoint_phosphorus_balance_passes=True,
            maximum_relative_p_balance_error=maximum_relative_p_balance_error,
            worst_relative_p_balance_error=max(e['phosphorus_account']['relative_error'] for e in episode_metrics)),
        "fitness": {
            agent: float(jnp.mean(jnp.asarray([
                item["fitness"][agent] for item in episode_metrics
            ])))
            for agent in (PLANT, FUNGUS)
        },
        "actions": {
            agent: jnp.mean(jnp.asarray([
                item["actions"][agent] for item in episode_metrics
            ]), axis=0).tolist()
            for agent in (PLANT, FUNGUS)
        },
        "final_raw_biomass": {
            agent: float(jnp.mean(jnp.asarray([
                item["final_raw_biomass"][agent] for item in episode_metrics
            ])))
            for agent in (PLANT, FUNGUS)
        },
        "final_living_biomass": {
            agent: float(jnp.mean(jnp.asarray([
                item["final_living_biomass"][agent] for item in episode_metrics
            ])))
            for agent in (PLANT, FUNGUS)
        },
    }


def _validate_checkpoint_observations(metadata, environment):
    saved_environment = metadata.get("configuration", {}).get("environment", {})
    if saved_environment.get("observe_outgoing_trade", False) != environment.config.observe_outgoing_trade:
        raise ValueError("checkpoint and evaluation environment observation contracts differ")


def evaluate_checkpoint(
    path: str | Path,
    environment: BaseMycorMarl,
    *,
    episodes: int,
    protocol: EvaluationProtocol = "latent-location",
    seed: int = 0,
) -> CheckpointEvaluation:
    """Evaluate a versioned training checkpoint through its saved actor states."""
    payload = serialization.msgpack_restore(Path(path).read_bytes())
    metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
    if (
        not isinstance(payload, dict)
        or payload.get("format") != TRAINING_CHECKPOINT_FORMAT
        or payload.get("format_version") != TRAINING_CHECKPOINT_VERSION
        or metadata.get("actor_interface_version") != ACTOR_INTERFACE_VERSION
        or metadata.get("environment_state_schema_version") != ENVIRONMENT_STATE_SCHEMA_VERSION
    ):
        raise ValueError("incompatible training checkpoint")
    _validate_checkpoint_observations(metadata, environment)
    try:
        parameters = {
            PLANT: payload["runner_state"]["0"][PLANT]["params"],
            FUNGUS: payload["runner_state"]["0"][FUNGUS]["params"],
        }
    except (KeyError, TypeError) as error:
        raise ValueError("training checkpoint does not contain actor parameters") from error
    return evaluate_policy_parameters(
        environment,
        parameters,
        episodes=episodes,
        protocol=protocol,
        seed=seed,
        actor=_actor_from_checkpoint_metadata(metadata),
    )


def evaluate_checkpoint_summary(
    path: str | Path,
    environment: BaseMycorMarl,
    *,
    episodes: int,
    protocol: EvaluationProtocol = "latent-location",
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate checkpoint stopping metrics without building a full artifact."""
    payload = serialization.msgpack_restore(Path(path).read_bytes())
    metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
    if (
        not isinstance(payload, dict)
        or payload.get("format") != TRAINING_CHECKPOINT_FORMAT
        or payload.get("format_version") != TRAINING_CHECKPOINT_VERSION
        or metadata.get("actor_interface_version") != ACTOR_INTERFACE_VERSION
        or metadata.get("environment_state_schema_version") != ENVIRONMENT_STATE_SCHEMA_VERSION
    ):
        raise ValueError("incompatible training checkpoint")
    _validate_checkpoint_observations(metadata, environment)
    try:
        parameters = {
            PLANT: payload["runner_state"]["0"][PLANT]["params"],
            FUNGUS: payload["runner_state"]["0"][FUNGUS]["params"],
        }
    except (KeyError, TypeError) as error:
        raise ValueError("training checkpoint does not contain actor parameters") from error
    return evaluate_policy_summary(
        environment,
        parameters,
        episodes=episodes,
        protocol=protocol,
        seed=seed,
        actor=_actor_from_checkpoint_metadata(metadata),
    )


def actor_from_checkpoint_metadata(metadata):
    """Construct the actor described by current or supported historical metadata."""
    return _actor_from_checkpoint_metadata(metadata)


def policy_actions(actor, parameters, observations, protocol, key):
    """Execute the declared deterministic or sampled policy action protocol."""
    if protocol not in {"latent-location", "sampled-policy"}:
        raise ValueError("unsupported policy evaluation protocol")
    return _actions(actor, parameters, observations, protocol, key)
