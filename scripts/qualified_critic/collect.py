"""Collect identical, qualified complete episodes for the critic comparison."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import jax
import jax.numpy as jnp
import numpy as np
from mycormarl.algos.ppo import ActorCritic, PPOConfig, initialize_runner_state
from mycormarl.checkpoint_evaluation import (
    _compact_endpoint, _finish_snapshot, _phosphorus_components, _plain, policy_actions,
)
from mycormarl.environments.base_mycor import BaseMycorMarl
from mycormarl.fungus.traits import FungusTraits
from mycormarl.params import EnvConfig, SpeciesParams
from mycormarl.plant.traits import PlantTraits
from mycormarl.policy_artifacts import load_policy_artifact
from mycormarl.random_streams import derive_random_streams
from mycormarl.training import _atomic_write



def collect(out, artifact, settings, progress, reference_origin):
    source = Path(__file__).resolve().parents[2]
    env = BaseMycorMarl(
        EnvConfig(**settings["environment"]).replace(observe_outgoing_trade=True),
        SpeciesParams(plant=PlantTraits(), fungus=FungusTraits()),
    )
    agents=env.agents
    include_soil = settings.get("compare_soil", False)
    cfg=PPOConfig(NUM_ENVS=1,NUM_STEPS=2,TOTAL_TIMESTEPS=2,NUM_MINIBATCHES=1,FINITE_HORIZON_RETURNS=True)
    fit_ids=settings["fit_episode_seeds"]
    test_ids=settings["holdout_episode_seeds"]
    protocol=dict(environment=asdict(env.config),species=asdict(env.species),actor_input_width=5,
                  critic_local_input_width=6,reference_seeds=fit_ids+test_ids,
                  fit_ids=fit_ids,test_ids=test_ids, frozen_policies=['initial','early'],
                  settings=settings, early_policy_origin=reference_origin,
                  fixed_actor_training_seed=settings["initial_policy_seed"],
                  early_checkpoint_transitions=settings["early_checkpoint_transitions"],
                  early_policy_sha256=sha256(artifact.read_bytes()).hexdigest(),
                  jax=jax.__version__,devices=[str(d) for d in jax.devices()],
                  source_sha256={str(p.relative_to(source)):sha256(p.read_bytes()).hexdigest()
                    for p in sorted([*(source/'src/mycormarl').rglob('*.py'),
                                 *(source/'scripts/qualified_critic').glob('*.py'),
                                 source/'scripts/qualified_critic_study.py'])})
    manifest=out/'protocol.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != json.loads(json.dumps(protocol)):
            raise ValueError("Study protocol, source, device, or early policy changed")
    else:
        _atomic_write(manifest,(json.dumps(protocol,indent=2)+'\n').encode())
    actor=ActorCritic(**cfg.actor_configuration())
    start=perf_counter()
    # Preserve the production baseline's five-input actors even though the recorded inputs include outgoing trade.
    baseline=BaseMycorMarl(env.config.replace(observe_outgoing_trade=False),env.species)
    initial=initialize_runner_state(baseline,cfg,derive_random_streams(settings["initial_policy_seed"]),
                                    jax.random.PRNGKey(settings["initial_policy_seed"]))[0]
    early = load_policy_artifact(artifact)
    if early.consumer_mode != env.config.consumer_mode:
        raise ValueError("Early policy consumer mode does not match the study environment")
    actors = {"initial": {a: state.params for a, state in initial.items()}, "early": early.parameters}
    for agent in agents:
        if actors["early"][agent]["params"]["policy_encoder_0"]["kernel"].shape[0] != 5:
            raise ValueError("The early policy must use the five-feature baseline actor inputs")
    print(f"Setup complete at {perf_counter()-start:.2f}s grid={env.grid_shape}",flush=True)
    del baseline,initial

    def rollout(params,key):
        key,reset=jax.random.split(key)
        obs,state=env.reset(reset)
        starting=_compact_endpoint(state)
        def step(carry,_):
            key,obs,state=carry
            def advance(_):
                key0,step_key=jax.random.split(key)
                actions,key1=policy_actions(actor,params,{a:obs[a][:5] for a in agents},"sampled-policy",key0)
                following,candidate,reward,_,info=env.step_env(step_key,state,actions)
                row=(jnp.stack([obs[a] for a in agents]),env.get_global_obs(state, obs, include_soil=include_soil),
                     jnp.stack([reward[a] for a in agents]),
                     jnp.stack([info['transitions'][a].operational_at_start for a in agents]),
                     jnp.stack([info[a]['allocation_converged'].all() for a in agents]),
                     info['plant']['biomass_guard_contact'].any())
                return (key1,following,candidate),row
            def padded(_):
                row=(jnp.stack([obs[a] for a in agents]),env.get_global_obs(state, obs, include_soil=include_soil),
                     jnp.zeros(2,jnp.float32),jnp.zeros(2,bool),jnp.ones(2,bool),jnp.asarray(False))
                return carry,row
            return jax.lax.cond(state.terminal,padded,advance,None)
        (_,_,final),rows=jax.lax.scan(step,(key,obs,state),None,length=env.max_episode_steps)
        return starting,_compact_endpoint(final),rows

    execute=jax.jit(rollout)
    for seed in fit_ids+test_ids:
        for name,params in actors.items():
            target=out/f'{name}-{seed}.npz'
            rejected=out/f'{name}-{seed}-rejected.json'
            if target.exists() or rejected.exists():
                continue
            progress('collecting_episode', policy=name, seed=seed)
            started=perf_counter()
            print(f"Collecting {name} episode {seed}",flush=True)
            beginning,end,rows=jax.device_get(execute(params,jax.random.PRNGKey(seed)))
            obs,global_obs,rewards,active,allocation,guard=rows
            endpoints=[_plain(e) for e in (beginning,end)]
            snapshots=[_finish_snapshot(e['snapshot']) for e in endpoints]
            totals=[sum(_phosphorus_components(s,env.species).values()) for s in snapshots]
            p_error=abs(totals[1]-totals[0])/max(abs(totals[0]),1e-30)
            stocks=[e['minimum_soil_amount_micromol'] for e in endpoints]
            for s in snapshots:
                stocks.extend(s['raw_biomass'].values())
                stocks.extend(x for pool in s['pools'].values() for x in pool.values())
            allocation_failed=np.flatnonzero(~allocation.all(axis=1))
            guard_failed=np.flatnonzero(guard)
            finite=all(np.isfinite(x).all() for x in (obs,global_obs,rewards,stocks,totals))
            metrics=dict(policy=name,seed=seed,steps=int(end['step']),
                         allocation_failed_at=(int(allocation_failed[0]+1) if len(allocation_failed) else None),
                         guard_contact_at=(int(guard_failed[0]+1) if len(guard_failed) else None),
                         endpoint_relative_p_error=(float(p_error) if np.isfinite(p_error) else None),
                         endpoint_minimum_stock=(float(min(stocks)) if finite else None),
                         finite=bool(finite),alive_at_end={a:not bool(end['dead'][a]) for a in agents},
                         seconds=perf_counter()-started)
            if len(allocation_failed) or len(guard_failed) or not finite or min(stocks)<0 or p_error>1e-5:
                _atomic_write(rejected,(json.dumps(metrics,indent=2,allow_nan=False)+'\n').encode())
                print(f"Rejected {metrics}",flush=True)
                continue
            totals= np.cumsum(np.where(active,rewards,0).astype(np.float64)[::-1],axis=0)[::-1]
            temp=target.with_suffix('.tmp')
            with temp.open('wb') as stream:
                np.savez_compressed(stream,obs=obs,global_obs=global_obs,reward=rewards,active=active,
                                    returns=totals,metadata=json.dumps(metrics))
            temp.replace(target)
            print(f"Saved {metrics}",flush=True)
