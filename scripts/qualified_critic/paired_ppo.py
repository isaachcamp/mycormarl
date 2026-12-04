"""Run the qualified-grid PPO pilot only after the frozen-critic comparison."""
from dataclasses import asdict, replace
from datetime import datetime, timezone
from statistics import mean
import json
from time import perf_counter
from flax import serialization
import jax
import numpy as np
from mycormarl.algos.ppo import ActorCritic, PPOConfig, initial_episode_state, initialize_runner_state, make_train
from mycormarl.checkpoint_evaluation import EvaluationNumericalError, evaluate_policy_summary
from mycormarl.environments.base_mycor import BaseMycorMarl
from mycormarl.params import EnvConfig, SpeciesParams
from mycormarl.fungus.traits import FungusTraits
from mycormarl.plant.traits import PlantTraits
from mycormarl.random_streams import derive_random_streams
from mycormarl.training import _atomic_write



def paired_ppo(root, fit, progress):
    if set(fit["results"]) != {"initial", "early"}:
        return "frozen_episodes_rejected"
    protocol=fit["protocol"]
    if len(fit["episodes"]) + len(fit["rejected"]) != 2 * len(protocol["reference_seeds"]):
        raise ValueError("Incomplete frozen-policy episode record")
    gate={mode:data for mode,data in fit["gate_results"].items() if data["passes"]}
    path=root/"paired-ppo.json"
    def save(data):
        _atomic_write(path,(json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
    if not gate:
        save(dict(status="no_candidate_passed",gate_results=fit["gate_results"]))
        print("No critic met the frozen-policy gate", flush=True)
        return "no_candidate_passed"
    candidate=min(gate,key=lambda mode: np.mean(gate[mode]["rmse_changes"]))
    baseline = fit["baseline"]
    env=BaseMycorMarl(EnvConfig(**protocol["environment"]),
                     SpeciesParams(plant=PlantTraits(),fungus=FungusTraits()))
    settings = protocol["settings"]
    updates = settings["ppo_updates"]
    chunk_updates = settings["ppo_chunk_updates"]
    config_values = settings["ppo"]
    rollout = config_values["NUM_ENVS"] * config_values["NUM_STEPS"]
    cfg = PPOConfig(
        **config_values, TOTAL_TIMESTEPS=rollout * updates,
        RUN_TIMESTEPS=rollout * chunk_updates, FINITE_HORIZON_RETURNS=True,
    )
    base_report = dict(
        status="running", baseline=baseline, candidate=candidate, protocol=protocol, ppo=asdict(cfg),
        initialization="zero_value_readouts", seeds=settings["ppo_seeds"],
        evaluation_seed=settings["ppo_evaluation_seed"], gate_results=fit["gate_results"], cases={},
    )
    if path.exists():
        report=json.loads(path.read_text())
        if any(report[k] != v for k, v in base_report.items() if k not in {"status", "cases"}):
            raise ValueError("Paired PPO configuration changed")
    else:
        report=base_report

    def zero_readouts(runner):
        learners,state,obs,keys=runner
        patched={}
        for agent,learner in learners.items():
            params=dict(learner.params["params"])
            for field in ("critic_value","critic_clock_value"):
                if field in params:
                    params[field]=jax.tree.map(jax.numpy.zeros_like,params[field])
            patched[agent]=learner.replace(params={"params":params})
        return (patched,state,obs,keys)

    for index,seed in enumerate(report["seeds"]):
        modes=(baseline,candidate) if index%2==0 else (candidate,baseline)
        for mode in modes:
            case=report["cases"].setdefault(str(seed),{}).setdefault(mode,dict(status="training"))
            if case["status"] in {"passed_numerical_checks","training_rejected","evaluation_rejected"}:
                continue
            progress("training_ppo", policy=None, seed=seed, arm=mode)
            config=replace(cfg,CRITIC_MODE=mode)
            key=jax.random.PRNGKey(seed)
            streams=derive_random_streams(seed)
            runner=zero_readouts(initialize_runner_state(env,config,streams,key))
            episodes=initial_episode_state(config.NUM_ENVS)
            checkpoint=root/f"ppo-{seed}-{mode}.msgpack"
            completed=0
            if checkpoint.exists():
                saved=serialization.msgpack_restore(checkpoint.read_bytes())
                runner=serialization.from_state_dict(runner,saved["runner"])
                episodes=serialization.from_state_dict(episodes,saved["episodes"])
                completed=int(saved["completed"])
            if completed<updates:
                updater=jax.jit(make_train(env,config,streams,initial_runner_state=runner,
                                           retain_history=False)).lower(key,runner,episodes).compile()
            while completed<updates:
                started=perf_counter()
                try:
                    trained=jax.block_until_ready(updater(key,runner,episodes))
                    jax.effects_barrier()
                except Exception as error:
                    if not any(text in str(error) for text in
                               ("allocation integration failed","plant numerical biomass guard contacted")):
                        raise
                    case.update(status="training_rejected",error=str(error),completed_updates=completed)
                    save(report)
                    break
                runner=trained["runner_state"]
                episodes=trained["episode_state"]
                if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(trained)):
                    raise ValueError("Non-finite PPO chunk output")
                completed += chunk_updates
                payload=dict(completed=completed,runner=serialization.to_state_dict(runner),
                             episodes=serialization.to_state_dict(episodes))
                _atomic_write(checkpoint,serialization.msgpack_serialize(payload))
                case.update(status="training",completed_updates=completed,
                            last_chunk_seconds=perf_counter()-started)
                save(report)
                timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
                print(f"{timestamp} Seed {seed} {mode}: saved update {completed}/{updates}", flush=True)
                progress("training_ppo", seed=seed, arm=mode, completed_updates=completed)
            if case["status"]=="training_rejected":
                continue
            progress("evaluating_ppo", seed=seed, arm=mode)
            case.update(status="evaluating",completed_updates=completed)
            save(report)
            params={a:state.params for a,state in runner[0].items()}
            try:
                result=evaluate_policy_summary(env,params,actor=ActorCritic(**config.actor_configuration()),
                                               seed=report["evaluation_seed"],episodes=1)
            except EvaluationNumericalError as error:
                case.update(status="evaluation_rejected",failure=error.failure)
            else:
                case.update(status="passed_numerical_checks",evaluation=result)
            save(report)
    pairs = {}
    for seed, arms in report["cases"].items():
        if all(arms[mode]["status"] == "passed_numerical_checks" for mode in (baseline, candidate)):
            control = arms[baseline]["evaluation"]["fitness"]
            selected = arms[candidate]["evaluation"]["fitness"]
            pairs[seed] = {agent: selected[agent] - control[agent] for agent in env.agents}
    report["paired_fitness_differences"] = pairs
    if len(pairs) == len(report["seeds"]):
        report["mean_paired_fitness_difference"] = {
            agent: mean(row[agent] for row in pairs.values()) for agent in env.agents
        }
    report["status"] = "complete"
    save(report)

    return "completed"
