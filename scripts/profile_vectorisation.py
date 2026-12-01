"""Profile production PPO batching, compiled chunks, and host/checkpoint costs."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time

# Profile this checkout even when the dependency environment belongs to another worktree.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def worker(case_path):
    # Separate processes prevent compiled executables and allocator peaks leaking
    # between cases. Imports and initialisation are outside warmed timings.
    import jax
    from mycormarl.algos.ppo import PPOConfig
    from mycormarl.environments.base_mycor import BaseMycorMarl
    from mycormarl.params import EnvConfig, SpeciesParams
    from mycormarl.plant.traits import PlantTraits
    from mycormarl.fungus.traits import FungusTraits
    from mycormarl.training import run_training

    case = json.loads(case_path.read_text())
    directory = case_path.parent
    devices = jax.devices()
    gpu = len(devices) == 1 and devices[0].platform == 'gpu'
    if not gpu and not (case['allow_cpu'] and all(d.platform == 'cpu' for d in devices)):
        raise SystemExit('This profile requires exactly one JAX GPU; --allow-cpu is for local checks only')
    if not jax.local_devices(backend='cpu'):
        raise SystemExit('Numerical qualification callbacks require a local CPU device')
    env = BaseMycorMarl(EnvConfig(**case['environment']),
                       SpeciesParams(plant=PlantTraits(), fungus=FungusTraits()))
    config = PPOConfig(
        NUM_ENVS=case['num_envs'], NUM_STEPS=case['num_steps'],
        TOTAL_TIMESTEPS=case['updates'] * case['num_envs'] * case['num_steps'],
        NUM_MINIBATCHES=case['num_minibatches'], UPDATE_EPOCHS=case['update_epochs'],
        FINITE_HORIZON_RETURNS=True,
    )
    start = time.perf_counter()
    outcome = run_training(env, config, seed=case['seed'], run_dir=directory/'run',
                           chunk_updates=case['chunk_updates'], record_performance=True,
                           profile_dir=directory/'trace' if case['trace'] else None)
    training_wall = time.perf_counter() - start
    records = [json.loads(line) for line in (directory/'run/performance.jsonl').read_text().splitlines()]
    warmed = [r for r in records if not r['first_execution'] and not r['profiled']]
    transitions = sum(r['transitions'] for r in warmed)
    metrics = [json.loads(line) for line in (directory/'run/metrics.jsonl').read_text().splitlines()]
    peaks = [device['stats']['peak_bytes_in_use']
             for row in metrics if row.get('chunk')
             for device in row['chunk']['device_memory_stats']
             if device['stats'] and 'peak_bytes_in_use' in device['stats']]
    result = dict(
        id=case['id'], num_envs=case['num_envs'], num_steps=case['num_steps'],
        chunk_updates=case['chunk_updates'], seed=case['seed'],
        batch_size=case['num_envs'] * case['num_steps'],
        completed_updates=outcome['completed_updates'], training_wall_seconds=training_wall,
        devices=[dict(id=d.id, platform=d.platform, kind=d.device_kind) for d in devices],
        warmed_chunks=len(warmed), warmed_transitions=transitions,
        warmed_environment_transitions_per_second=transitions/sum(r['execution'] for r in warmed),
        warmed_pipeline_transitions_per_second=transitions/sum(r['pipeline'] for r in warmed),
        # Totals exclude profiled chunks; pipeline also includes minor bookkeeping.
        phase_seconds={name: sum(r[name] for r in records if not r['profiled'])
                       for name in ('compile','execution','host_validation','metrics','checkpoint')},
        warmed_phase_seconds={name: sum(r[name] for r in warmed)
                              for name in ('execution','host_validation','metrics','checkpoint')},
        peak_device_bytes_in_use=max(peaks) if peaks else None,
        checkpoint_bytes=records[-1]['checkpoint_bytes'],
        trace_directory=str(directory/'trace') if case['trace'] else None,
    )
    write_json(directory/'result.json', result)
    print(json.dumps(result), flush=True)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--worker-case':
        worker(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--env-config', type=Path, help='EnvConfig JSON overrides on production defaults.')
    parser.add_argument('--num-envs', nargs='+', type=int, default=[16,32,64])
    parser.add_argument('--chunk-updates', nargs='+', type=int, default=[1,4])
    parser.add_argument('--num-steps', type=int, default=128)
    parser.add_argument('--updates', type=int, default=32,
                        help='Same PPO update count per case; total transitions scale with num-envs.')
    parser.add_argument('--episode-steps', type=int, default=14600)
    parser.add_argument('--update-epochs', type=int, default=4)
    parser.add_argument('--num-minibatches', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--trace', action=argparse.BooleanOptionalAction, default=True,
                        help='Capture the second chunk separately from benchmark samples (default: on).')
    parser.add_argument('--allow-cpu', action='store_true', help='Permit CPU for local correctness checks.')
    parser.add_argument('--dry-run', action='store_true', help='Save the plan without constructing grids or running training.')
    args = parser.parse_args()
    counts = [*args.num_envs, *args.chunk_updates, args.num_steps, args.updates,
              args.episode_steps, args.update_epochs, args.num_minibatches]
    if min(counts) < 1:
        parser.error('all counts must be positive')
    if args.num_steps % args.num_minibatches:
        parser.error('num-steps must be divisible by num-minibatches')
    if any(args.updates % c or args.updates // c < 3 for c in args.chunk_updates):
        parser.error('updates must be divisible by each chunk size and contain at least three chunks')
    if len(set(args.num_envs)) != len(args.num_envs) or len(set(args.chunk_updates)) != len(args.chunk_updates):
        parser.error('environment counts and chunk sizes must be unique')
    from mycormarl.params import EnvConfig
    environment = asdict(EnvConfig())
    if args.env_config:
        environment.update(json.loads(args.env_config.read_text()))
    environment['max_steps'] = args.episode_steps
    environment = asdict(EnvConfig(**environment))
    from mycormarl.soil.phosphate_grid import validate_axisymmetric_grid_parameters
    validate_axisymmetric_grid_parameters(environment['soil_radius_cm'], environment['soil_depth_cm'],
                                          environment['radial_interval_cm'], environment['depth_interval_cm'])
    cases = [dict(id=f'n{n}-c{c}', num_envs=n, chunk_updates=c,
                  num_steps=args.num_steps, updates=args.updates,
                  num_minibatches=args.num_minibatches, update_epochs=args.update_epochs,
                  seed=args.seed, trace=args.trace, allow_cpu=args.allow_cpu,
                  environment=environment)
             for n in args.num_envs for c in args.chunk_updates]
    revision = subprocess.run(['git','rev-parse','HEAD'], cwd=Path(__file__).resolve().parents[1],
                              capture_output=True, text=True, check=False).stdout.strip()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = dict(environment=environment, cases=cases, source_revision=revision,
                    purpose='throughput and profiling; no policy evaluation')
    write_json(args.output_dir/'manifest.json', manifest)
    if args.dry_run:
        print(json.dumps(dict(output_dir=str(args.output_dir), cases=len(cases))))
        return
    results = []
    for case in cases:
        directory = args.output_dir/case['id']
        directory.mkdir()
        write_json(directory/'case.json', case)
        print(f"Profiling {case['id']}; log: {directory/'worker.log'}", flush=True)
        start = time.perf_counter()
        with (directory/'worker.log').open('w') as log:
            process = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                      '--worker-case', str(directory/'case.json')],
                                     stdout=log, stderr=subprocess.STDOUT, check=False)
        write_json(directory/'status.json', dict(exit_code=process.returncode,
                                                 process_wall_seconds=time.perf_counter()-start))
        if process.returncode:
            raise SystemExit(f"Case {case['id']} failed ({process.returncode}); see {directory/'worker.log'}")
        row = json.loads((directory/'result.json').read_text())
        results.append(row)
        write_json(args.output_dir/'results.json', results)
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
