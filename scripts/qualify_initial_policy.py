"""Check initial/static latent-location references without accepting invalid episodes."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

import jax
from mycormarl.algos.ppo import ActorCritic,PPOConfig,initialize_runner_state
from mycormarl.checkpoint_evaluation import EvaluationNumericalError,evaluate_policy_summary
from mycormarl.environments.base_mycor import BaseMycorMarl
from mycormarl.params import EnvConfig,SpeciesParams
from mycormarl.plant.traits import PlantTraits
from mycormarl.fungus.traits import FungusTraits
from mycormarl.policy_artifacts import save_policy_artifact
from mycormarl.random_streams import derive_random_streams
from mycormarl.training import _metadata,_atomic_write
from mycormarl.learning_qualification import freeze_initial_stocks,qualify_policy,reproduction_heavy_reference


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--env-config',type=Path,help='EnvConfig overrides on production defaults.')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--evaluation-seed',type=int,help='Defaults to the initialization seed.')
    parser.add_argument('--reference',choices=('initial','static-reproduction-heavy'),default='initial')
    parser.add_argument('--refine',action='store_true',help='Check matched-stock spatial/temporal refinements.')
    args=parser.parse_args()
    if args.seed<0 or (args.evaluation_seed is not None and args.evaluation_seed<0):
        parser.error('seeds must be nonnegative')
    evaluation_seed=args.seed if args.evaluation_seed is None else args.evaluation_seed
    config=asdict(EnvConfig())
    if args.env_config:
        config.update(json.loads(args.env_config.read_text()))
    env=BaseMycorMarl(EnvConfig(**config),SpeciesParams(plant=PlantTraits(),fungus=FungusTraits()))
    if args.refine:
        env=freeze_initial_stocks(env)
    ppo=PPOConfig(TOTAL_TIMESTEPS=128,NUM_STEPS=128,NUM_ENVS=1,FINITE_HORIZON_RETURNS=True)
    streams=derive_random_streams(args.seed)
    runner=initialize_runner_state(env,ppo,streams,jax.random.PRNGKey(args.seed))
    parameters={agent:state.params for agent,state in runner[0].items()}
    del runner
    if args.reference=='static-reproduction-heavy':
        parameters=reproduction_heavy_reference(parameters)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    policy_path=args.output_dir/('initial-policy.msgpack' if args.reference=='initial' else 'static-policy.msgpack')
    save_policy_artifact(policy_path,parameters,consumer_mode=env.config.consumer_mode,ppo_config=ppo,random_streams=streams)
    metadata=_metadata(env,ppo,args.seed)
    metadata.update(purpose='initial/static latent-location reference; no optimization',
                    policy_sha256=hashlib.sha256(policy_path.read_bytes()).hexdigest(),
                    evaluation_protocol='latent-location',episodes=1,reference=args.reference,
                    evaluation_seed=evaluation_seed,refine=args.refine)
    (args.output_dir/'configuration.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(f'Evaluating {args.reference} for {env.config.max_steps*env.config.dt:g} days on {jax.devices()}',flush=True)
    start=time.perf_counter()
    def progress(stage,report):
        _atomic_write(args.output_dir/f'qualification-{stage}.json',
                      (json.dumps(report,indent=2,allow_nan=False)+'\n').encode())
        print(f'Completed {stage}: {report.get("status", "passes="+str(report.get("passes")))}; '
              f'{report["wall_seconds"]:.2f}s',flush=True)
    try:
        actor=ActorCritic(**ppo.actor_configuration())
        if args.refine:
            result=qualify_policy(env,parameters,episodes=1,seed=evaluation_seed,actor=actor,on_progress=progress)
            result['interpretation']='A frozen reference qualification, not a multi-seed learned baseline.'
            exit_code=0 if result['status']=='qualified' else 2
        else:
            summary=evaluate_policy_summary(env,parameters,episodes=1,seed=evaluation_seed,actor=actor)
            result=dict(status='passed_numerical_checks',summary=summary,
                        interpretation='A reference check, not a qualified learned baseline or spatial convergence claim.')
            exit_code=0
    except EvaluationNumericalError as error:
        result=dict(status='rejected',failure=error.failure,
                    interpretation='Invalid trajectory; no fitness accepted as a learning result.')
        exit_code=2
    result['wall_seconds']=time.perf_counter()-start
    (args.output_dir/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result),flush=True)
    raise SystemExit(exit_code)


if __name__=='__main__':
    main()
