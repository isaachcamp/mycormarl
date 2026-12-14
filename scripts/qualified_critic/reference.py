"""Generate the early baseline actor pair for a fresh critic study."""

import json

from flax import serialization

from mycormarl.algos.ppo import PPOConfig
from mycormarl.environments.base_mycor import BaseMycorMarl
from mycormarl.fungus.traits import FungusTraits
from mycormarl.params import EnvConfig, SpeciesParams
from mycormarl.plant.traits import PlantTraits
from mycormarl.policy_artifacts import save_policy_artifact
from mycormarl.random_streams import derive_random_streams
from mycormarl.training import _atomic_write, _metadata, run_training


def generate_reference(output, settings, progress):
    environment = EnvConfig(**settings["environment"]).replace(observe_outgoing_trade=False)
    env = BaseMycorMarl(environment, SpeciesParams(PlantTraits(), FungusTraits()))
    config = PPOConfig(**settings["reference_ppo"], FINITE_HORIZON_RETURNS=True)
    seed = settings["initial_policy_seed"]
    transitions = settings["early_checkpoint_transitions"]
    rollout = config.NUM_ENVS * config.NUM_STEPS
    if rollout < 1 or not 0 < transitions < config.TOTAL_TIMESTEPS or transitions % rollout:
        raise ValueError("The early reference must stop at a whole PPO update before the schedule ends")
    updates = transitions // rollout
    metadata = _metadata(env, config, seed)
    plan = {
        key: metadata[key] for key in ("configuration", "dependencies", "source_tree_sha256")
    }
    plan["completed_updates"] = updates
    path = output / "reference-plan.json"
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError("Early reference training configuration or source changed")
    else:
        _atomic_write(path, (json.dumps(plan, indent=2) + "\n").encode())

    artifact = output / "early-policy.msgpack"
    if artifact.is_file():
        return artifact

    progress("training_early_reference", seed=seed, transitions=transitions)
    run_dir = output / "reference-training"
    checkpoint = run_dir / "latest.msgpack"
    if checkpoint.exists():
        # Recover an interrupted export without taking another optimizer step.
        saved = serialization.msgpack_restore(checkpoint.read_bytes())
        if saved["completed_updates"] != updates or any(
            saved["metadata"][key] != metadata[key] for key in plan if key != "completed_updates"
        ):
            raise ValueError("Saved early reference differs from the training plan")
        params = {agent: saved["runner_state"]["0"][agent]["params"] for agent in env.agents}
    else:
        result = run_training(
            env, config, seed=seed, run_dir=run_dir, chunk_updates=updates,
            max_chunks=1, resume=(run_dir / "run.json").is_file(), log_checkpoints=True,
        )
        if result["completed_updates"] != updates:
            raise RuntimeError("Early reference stopped at the wrong update")
        params = {agent: state.params for agent, state in result["runner_state"][0].items()}
    temporary = artifact.with_suffix(".tmp")
    save_policy_artifact(
        temporary, params, consumer_mode=environment.consumer_mode,
        ppo_config=config, random_streams=derive_random_streams(seed),
    )
    temporary.replace(artifact)
    return artifact
