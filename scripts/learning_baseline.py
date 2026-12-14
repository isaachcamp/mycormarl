"""Measure multi-seed IPPO learning at a fixed environment configuration."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def write_json(path,value):
    from mycormarl.training import _atomic_write
    _atomic_write(path,(json.dumps(value,indent=2,allow_nan=False)+'\n').encode())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_identity():
    digest=hashlib.sha256()
    for source in sorted((ROOT/'src/mycormarl').rglob('*.py')):
        digest.update(str(source.relative_to(ROOT/'src')).encode())
        digest.update(source.read_bytes())
    return dict(source_tree_sha256=digest.hexdigest(),script_sha256=sha(Path(__file__)),
                dependencies={n:version(n) for n in ('jax','jaxlib','flax','optax','jaxmarl')})


def worker(case_path):
    import jax
    from mycormarl.algos.ppo import ActorCritic,PPOConfig,initialize_runner_state
    from mycormarl.environments.base_mycor import BaseMycorMarl
    from mycormarl.params import EnvConfig,SpeciesParams
    from mycormarl.plant.traits import PlantTraits
    from mycormarl.fungus.traits import FungusTraits
    from mycormarl.learning_qualification import freeze_initial_stocks,reproduction_heavy_reference
    from mycormarl.checkpoint_evaluation import EvaluationNumericalError,evaluate_policy_summary
    from mycormarl.policy_artifacts import save_policy_artifact
    from mycormarl.random_streams import derive_random_streams
    from mycormarl.training import run_training

    case=json.loads(case_path.read_text()); directory=case_path.parent
    manifest=json.loads((directory.parent/'manifest.json').read_text())
    current_identity=source_identity()
    if current_identity!= {key:manifest['identity'][key] for key in current_identity}:
        raise ValueError('source/dependency identity changed during the baseline')
    settings=manifest['identity']['configuration']
    devices=jax.devices()
    if len(devices)!=1 or (devices[0].platform!='gpu' and not (settings['allow_cpu'] and devices[0].platform=='cpu')):
        raise SystemExit('Baseline requires exactly one JAX GPU; --allow-cpu is for explicit CPU trials')
    if not jax.local_devices(backend='cpu'):
        raise SystemExit('Numerical callbacks require a local CPU device')
    env=freeze_initial_stocks(BaseMycorMarl(EnvConfig(**settings['environment']),
        SpeciesParams(plant=PlantTraits(),fungus=FungusTraits())))
    config=PPOConfig(**settings['ppo']); streams=derive_random_streams(case['seed'])
    initial=initialize_runner_state(env,config,streams,jax.random.PRNGKey(case['seed']))
    initial_parameters={agent:state.params for agent,state in initial[0].items()}
    del initial  # Reference evaluation needs parameters, not a second batched soil state.
    actor=ActorCritic(**config.actor_configuration())
    result=dict(**case,complete=True,devices=[dict(platform=d.platform,kind=d.device_kind) for d in devices],
                configuration_file=str(directory/'run/run.json'))

    def evaluate(name,parameters):
        policy_path=directory/f'{name}-policy.msgpack'
        candidate=directory/f'.{name}-policy.candidate.msgpack'
        try:
            save_policy_artifact(candidate,parameters,consumer_mode=env.config.consumer_mode,ppo_config=config,random_streams=streams)
            policy_sha256=sha(candidate)
            if policy_path.exists():
                if sha(policy_path)!=policy_sha256:
                    raise ValueError('saved policy fingerprint differs; refusing evaluation reuse')
            else:
                candidate.replace(policy_path)
        finally:
            candidate.unlink(missing_ok=True)
        evaluation_path=directory/f'{name}-evaluation.json'
        evaluation_identity=dict(study=manifest['identity'],policy_sha256=policy_sha256,
                                 devices=result['devices'])
        reused=evaluation_path.exists()
        if reused:
            outcome=json.loads(evaluation_path.read_text())
            if (outcome.get('evaluation_identity')!=evaluation_identity
                    or outcome.get('status') not in ('passed_numerical_checks','rejected')):
                raise ValueError('completed evaluation identity differs; refusing cached results')
            print(f'Reusing completed {name} evaluation',flush=True)
        else:
            evaluation_start=time.perf_counter()
            outcome=dict(qualification_scope='numerical validity at the declared fixed configuration',
                         species=asdict(env.species),decision_interval_days=env.config.dt)
            try:
                summary=evaluate_policy_summary(env,parameters,actor=actor,
                    seed=settings['evaluation_seed'],episodes=settings['evaluation_episodes'])
            except EvaluationNumericalError as error:
                outcome.update(status='rejected',failure=error.failure)
            else:
                outcome.update(status='passed_numerical_checks',summary=summary)
            outcome.update(wall_seconds=time.perf_counter()-evaluation_start,evaluation_identity=evaluation_identity)
            write_json(evaluation_path,outcome)
        compact={key:value for key,value in outcome.items() if key!='evaluation_identity'}
        compact.update(policy_sha256=policy_sha256,policy_file=str(policy_path),
                       evaluation_file=str(evaluation_path),evaluation_reused=reused)
        return compact

    if case['seed']==settings['seeds'][0]:
        # Initial location heads are constant across initialization seeds. The
        # static control keeps their intensity/trade and changes only the share.
        static=reproduction_heavy_reference(initial_parameters)
        result['references']=dict(initial=evaluate('initial',initial_parameters),
                                  static_reproduction_heavy=evaluate('static',static))
    run_dir=directory/'run'
    start=time.perf_counter()
    resumed=(run_dir/'run.json').exists()
    result['training_resumed']=resumed
    try:
        output=run_training(env,config,seed=case['seed'],run_dir=run_dir,
            chunk_updates=settings['chunk_updates'],resume=resumed,
            record_performance=True)
    except (ValueError,RuntimeError) as error:
        numerical=('allocation integration failed','plant numerical biomass guard contacted','non-finite training output')
        if not any(message in str(error) for message in numerical):
            raise
        result.update(status='training_rejected',failure=dict(reason='training_numerical_failure',message=str(error)),
                      training_wall_seconds_this_invocation=time.perf_counter()-start)
    else:
        training_seconds=time.perf_counter()-start
        records=[json.loads(line) for line in (run_dir/'metrics.jsonl').read_text().splitlines()]
        parameters={agent:state.params for agent,state in output['runner_state'][0].items()}
        evaluation=evaluate('trained',parameters)
        result.update(status=evaluation['status'],evaluation=evaluation,
                      policy_sha256=evaluation['policy_sha256'],policy_file=evaluation['policy_file'],
                      completed_updates=output['completed_updates'],
                      training_wall_seconds_this_invocation=training_seconds,
                      training_compute_seconds=records[-1]['compute_elapsed_seconds'])
    write_json(directory/'result.json',result)
    print(json.dumps(dict(seed=case['seed'],status=result['status'])),flush=True)


def summarize(results,settings):
    valid=all(c['status']=='passed_numerical_checks' for c in results) and len(results)==len(settings['seeds'])
    runtime_consistent=bool(results) and all(c['devices']==results[0]['devices'] for c in results)
    references=results[0].get('references',{}) if results else {}
    reference_ready=any(q['status']=='passed_numerical_checks' for q in references.values())
    ready=valid and len(results)>=3 and reference_ready and runtime_consistent
    stats={}
    if valid:
        for agent in ('plant','fungus'):
            values=[c['evaluation']['summary']['fitness'][agent] for c in results]
            stats[agent]=dict(mean=statistics.mean(values),standard_deviation=statistics.stdev(values) if len(values)>1 else None,
                              minimum=min(values),maximum=max(values),seeds=settings['seeds'])
    complete=len(results)==len(settings['seeds'])
    status='completed' if ready else 'incomplete' if not complete else 'rejected'
    return dict(status=status,baseline_ready=ready,requested_seed_count=len(settings['seeds']),
                evaluation_scope='fixed_configuration_numerical_validity',
                completed_seed_count=len(results),numerically_valid_seed_count=sum(c['status']=='passed_numerical_checks' for c in results),
                runtime_consistent=runtime_consistent,numerically_valid_reference_available=reference_ready,
                statistics=stats,cases=results,
                interpretation='A fixed-configuration learning baseline requires at least three numerically valid seeds and a valid control on consistent devices. Resolution and timestep dependence are outside this assessment; readiness does not imply good or converged learning.')


def main():
    if len(sys.argv)==3 and sys.argv[1]=='--worker-case':
        worker(Path(sys.argv[2])); return
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--env-config',type=Path)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    parser.add_argument('--num-envs',type=int,default=32)
    parser.add_argument('--num-steps',type=int,default=128)
    parser.add_argument('--total-timesteps',type=int,default=1835008)
    parser.add_argument('--chunk-updates',type=int,default=256)
    parser.add_argument('--num-minibatches',type=int,default=4)
    parser.add_argument('--update-epochs',type=int,default=4)
    parser.add_argument('--learning-rate',type=float,default=2.5e-4)
    parser.add_argument('--clip-eps',type=float,default=.2)
    parser.add_argument('--gae-lambda',type=float,default=.95)
    parser.add_argument('--vf-coef',type=float,default=.5)
    parser.add_argument('--evaluation-seed',type=int,default=10000)
    parser.add_argument('--evaluation-episodes',type=int,default=1)
    parser.add_argument('--evaluation-scope',choices=('fixed_configuration_numerical_validity',),
                        default='fixed_configuration_numerical_validity',
                        help='Fixed grid/timestep with runtime validity checks; no resolution comparisons.')
    parser.add_argument('--allow-cpu',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if (len(set(args.seeds))!=len(args.seeds) or min(args.seeds)<0 or args.evaluation_seed<0
        or min(args.num_envs,args.num_steps,args.total_timesteps,args.chunk_updates,
               args.num_minibatches,args.update_epochs,args.evaluation_episodes)<1):
        parser.error('counts must be positive; seeds must be unique and nonnegative')
    if args.total_timesteps%(args.num_envs*args.num_steps) or args.num_steps%args.num_minibatches:
        parser.error('budget must contain whole PPO updates and rollout must divide into minibatches')
    if (not all(math.isfinite(v) for v in (args.learning_rate,args.clip_eps,args.gae_lambda,args.vf_coef))
        or args.learning_rate<0 or args.clip_eps<=0 or not 0<=args.gae_lambda<=1 or args.vf_coef<0):
        parser.error('invalid optimiser parameters')
    from mycormarl.params import EnvConfig
    from mycormarl.algos.ppo import PPOConfig
    from mycormarl.environments.base_mycor import BaseMycorMarl
    environment=asdict(EnvConfig())
    if args.env_config: environment.update(json.loads(args.env_config.read_text()))
    env_config=EnvConfig(**environment); BaseMycorMarl._validate_soil_config(env_config)
    ppo=asdict(PPOConfig(TOTAL_TIMESTEPS=args.total_timesteps,NUM_ENVS=args.num_envs,NUM_STEPS=args.num_steps,
        NUM_MINIBATCHES=args.num_minibatches,UPDATE_EPOCHS=args.update_epochs,LR=args.learning_rate,
        CLIP_EPS=args.clip_eps,GAE_LAMBDA=args.gae_lambda,VF_COEF=args.vf_coef,FINITE_HORIZON_RETURNS=True))
    settings=dict(environment=environment,ppo=ppo,seeds=args.seeds,chunk_updates=args.chunk_updates,
                  evaluation_seed=args.evaluation_seed,evaluation_episodes=args.evaluation_episodes,
                  evaluation_scope=args.evaluation_scope,allow_cpu=args.allow_cpu,
                  initial_stock_protocol='freeze_baseline_reset_pools',
                  static_reference_reproduction_share=.99)
    identity=dict(**source_identity(),configuration=settings)
    cases=[dict(id=f'seed-{seed}',seed=seed) for seed in args.seeds]
    output=args.output_dir.resolve()
    if args.resume:
        saved=json.loads((output/'manifest.json').read_text())
        if saved['identity']!=identity: parser.error('resume configuration/source/dependencies differ')
    else:
        output.mkdir(parents=True,exist_ok=False)
        revision=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,check=False).stdout.strip()
        write_json(output/'manifest.json',dict(identity=identity,cases=cases,environment=environment,source_revision=revision))
    if args.dry_run:
        print(json.dumps(dict(output_dir=str(output),cases=len(cases)))); return
    results=[]
    for case in cases:
        directory=output/case['id']; directory.mkdir(exist_ok=True)
        result_path=directory/'result.json'
        if not result_path.exists():
            write_json(directory/'case.json',case)
            print(f"Running seed {case['seed']}; log: {directory/'worker.log'}",flush=True)
            process_start=time.perf_counter()
            with (directory/'worker.log').open('a') as log:
                process=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker-case',str(directory/'case.json')],
                                       stdout=log,stderr=subprocess.STDOUT,check=False)
            write_json(directory/'worker-status.json',dict(exit_code=process.returncode,
                                                        process_wall_seconds=time.perf_counter()-process_start))
            if process.returncode:
                write_json(output/'results.json',summarize(results,settings))
                raise SystemExit(f"Worker failed; see {directory/'worker.log'}")
        result=json.loads(result_path.read_text())
        if result['id']!=case['id'] or result['seed']!=case['seed'] or not result['complete']:
            raise ValueError('cached result identity differs')
        for record in [result,*result.get('references',{}).values()]:
            if 'policy_file' in record and sha(Path(record['policy_file']))!=record['policy_sha256']:
                raise ValueError('saved policy fingerprint differs; refusing cached results')
        results.append(result)
        write_json(output/'results.json',summarize(results,settings))
    study=summarize(results,settings)
    print(json.dumps({key:value for key,value in study.items() if key!='cases'}),flush=True)
    if study['status']!='completed':
        raise SystemExit(2)


if __name__=='__main__': main()
