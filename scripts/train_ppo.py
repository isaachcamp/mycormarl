"""Run a reproducible two-policy PPO smoke or development training job."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import jax

from mycormarl.algos.ppo import PPOConfig, make_train
from mycormarl.environments.base_mycor import BaseMycorMarl
from mycormarl.fungus.traits import FungusTraits
from mycormarl.params import EnvConfig, SpeciesParams
from mycormarl.plant.traits import PlantTraits
from mycormarl.random_streams import derive_random_streams
from mycormarl.policy_artifacts import save_policy_artifact


def main() -> None:
    """Train on a small explicit domain and save both policy parameter trees."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-timesteps", type=int, default=256)
    parser.add_argument("--num-steps", type=int, default=128)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mode",
        choices=("mixed", "plant-only", "fungus-only"),
        default="mixed",
        help="Consumer configuration; the fixed plant/fungus API is retained.",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/ppo_parameters.msgpack")
    )
    parser.add_argument(
        "--finite-horizon-returns", action="store_true",
        help="Treat the declared episode horizon as the PPO return boundary.",
    )
    parser.add_argument("--plant-initial-trade-rate", type=float, default=PPOConfig.PLANT_INITIAL_TRADE,
                        help="Initial location-mapped C-transfer rate in inverse days.")
    parser.add_argument("--fungus-initial-trade-rate", type=float, default=PPOConfig.FUNGUS_INITIAL_TRADE,
                        help="Initial location-mapped P-transfer rate in inverse days.")
    parser.add_argument("--trade-threshold", type=float, default=PPOConfig.TRADE_THRESHOLD,
                        help="Nonnegative shifted-softplus threshold in inverse days.")
    parser.add_argument("--trade-only", action="store_true",
                        help="Learn trade while retaining fixed biological rates.")
    args = parser.parse_args()
    config = EnvConfig(
        max_steps=args.num_steps,
        dt=0.025,
        soil_radius_cm=1.0,
        soil_depth_cm=1.0,
        radial_interval_cm=0.1,
        depth_interval_cm=0.1,
        consumer_mode=args.mode,
    )
    species = SpeciesParams(plant=PlantTraits(), fungus=FungusTraits())
    env = BaseMycorMarl(config, species)
    ppo = PPOConfig(
        TOTAL_TIMESTEPS=args.total_timesteps,
        NUM_STEPS=args.num_steps,
        NUM_ENVS=args.num_envs,
        NUM_MINIBATCHES=1,
        UPDATE_EPOCHS=1,
        FINITE_HORIZON_RETURNS=args.finite_horizon_returns,
        PLANT_INITIAL_TRADE=args.plant_initial_trade_rate,
        FUNGUS_INITIAL_TRADE=args.fungus_initial_trade_rate,
        TRADE_THRESHOLD=args.trade_threshold,
        TRADE_ONLY=args.trade_only,
    )
    random_streams = derive_random_streams(args.seed)
    output = jax.jit(make_train(env, ppo, random_streams))(jax.random.PRNGKey(args.seed))
    train_state = output["runner_state"][0]
    parameters = {name: state.params for name, state in train_state.items()}
    save_policy_artifact(
        args.output,
        parameters,
        consumer_mode=args.mode,
        ppo_config=ppo,
        random_streams=random_streams,
    )
    print(json.dumps({
        "agents": list(env.agents),
        "consumer_mode": args.mode,
        "output": str(args.output),
        "seed": args.seed,
        "total_timesteps": args.total_timesteps,
        "training_configuration": asdict(ppo),
        "trade_initialization": ppo.trade_initialization(),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
