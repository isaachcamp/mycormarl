"""Verify raw critic prediction invariance under loss normalization with LR zero."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

import jax
import jax.numpy as jnp
import numpy as np

from mycormarl.algos.ppo import (
    ActorCritic, PPOConfig, initialize_runner_state, make_train,
)
from mycormarl.environments.base_mycor import BaseMycorMarl
from mycormarl.params import EnvConfig, SpeciesParams
from mycormarl.plant.traits import PlantTraits
from mycormarl.fungus.traits import FungusTraits
from mycormarl.random_streams import derive_random_streams
from mycormarl.training import _metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    env=BaseMycorMarl(EnvConfig(max_steps=2, soil_radius_cm=.2,soil_depth_cm=.2,
                              radial_interval_cm=.1,depth_interval_cm=.1),
                     SpeciesParams(plant=PlantTraits(),fungus=FungusTraits()))
    config=PPOConfig(TOTAL_TIMESTEPS=8,NUM_STEPS=2,NUM_ENVS=1,
                     NUM_MINIBATCHES=1,UPDATE_EPOCHS=1,LR=0.,FINITE_HORIZON_RETURNS=True)
    seed=19; key=jax.random.PRNGKey(seed); streams=derive_random_streams(seed)
    initial=initialize_runner_state(env,config,streams,key)
    output=jax.block_until_ready(jax.jit(make_train(env,config,streams,initial_runner_state=initial))(
        key,initial))
    jax.effects_barrier()
    observations=jnp.array([[.2,.3,.4,.5,1.]])
    rows=[]
    for agent,trajectory in zip(('plant','fungus'),output['trajectories'],strict=True):
        before=initial[0][agent]; after=output['runner_state'][0][agent]
        _,v0=ActorCritic(activation=config.ACTIVATION).apply(before.params,observations)
        _,v1=ActorCritic(activation=config.ACTIVATION).apply(after.params,observations)
        # Check the real production rollout, not only a standalone network call.
        _,rollout_head=after.apply_fn(after.params,trajectory.obs)
        np.testing.assert_allclose(trajectory.value,rollout_head,rtol=1e-6,atol=1e-7)
        raw0,raw1=v0,v1
        np.testing.assert_allclose(raw0,raw1,rtol=1e-6,atol=1e-7)
        rows.append(dict(agent=agent, production_trajectory_matches_raw_head=True,
            parameters_unchanged=all(np.array_equal(x,y) for x,y in zip(
                jax.tree.leaves(before.params),jax.tree.leaves(after.params),strict=True)),
            same_observation=observations.tolist(),
            network_output_before=v0.tolist(),network_output_after=v1.tolist(),
            raw_value_before=raw0.tolist(),raw_value_after=raw1.tolist(),
            raw_value_change=(raw1-raw0).tolist(),
            normalizer_before={k:np.asarray(v).tolist() for k,v in asdict(before.critic_normalizer).items()},
            normalizer_after={k:np.asarray(v).tolist() for k,v in asdict(after.critic_normalizer).items()}))
    evidence=dict(metadata=_metadata(env,config,seed),observations=rows,
                  normalization_contract='raw_head_loss_only',
                  interpretation='PASS: changing loss statistics preserves raw predictions at LR=0; production rollout values match the raw network head.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n')
    print(json.dumps(rows),flush=True)


if __name__=='__main__':
    main()
