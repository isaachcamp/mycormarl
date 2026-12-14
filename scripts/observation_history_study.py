"""Compare current local observations with history using the compact critic.

Uses the qualified study's OUTPUT --protocol JSON --resume CLI, status and
provenance files, per-case PPO checkpoints, and shared Slurm launcher.
"""

import argparse
import copy
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from flax import serialization
import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax

from mycormarl.algos.ppo import (
    ActorCritic, PPOConfig, initial_episode_state, initialize_runner_state, make_train,
)
from mycormarl.checkpoint_evaluation import EvaluationNumericalError, evaluate_policy_summary
from mycormarl.environments.base_mycor import BaseMycorMarl
from mycormarl.environments.observation_history import ObservationHistoryMycorMarl
from mycormarl.fungus.traits import FungusTraits
from mycormarl.params import EnvConfig, SpeciesParams
from mycormarl.plant.traits import PlantTraits
from mycormarl.random_streams import derive_random_streams
from mycormarl.training import _atomic_write


def save_json(path, value):
    _atomic_write(path, (json.dumps(value, indent=2, allow_nan=False) + '\n').encode())


def validate(settings):
    """Validate the paired treatment and whole-chunk budget before training."""
    counts = [settings['ppo_updates'], settings['ppo_chunk_updates'], settings['history_frames']]
    seeds = settings['ppo_seeds']
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in counts):
        raise ValueError('Use positive integer update counts and history_frames')
    if settings['history_frames'] < 2 or counts[0] % counts[1]:
        raise ValueError('History needs at least two frames and PPO needs whole chunks')
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Provide distinct nonempty paired PPO seeds')
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0
           for x in [*seeds, settings['ppo_evaluation_seed']]):
        raise ValueError('Seeds must be nonnegative integers')
    if settings['environment'].get('consumer_mode', 'mixed') != 'mixed':
        raise ValueError('The paired study requires both plant and fungus')
    values = dict(settings['ppo'])
    if {'TOTAL_TIMESTEPS', 'RUN_TIMESTEPS'} & values.keys():
        raise ValueError('Set the study budget with ppo_updates and ppo_chunk_updates')
    if values.get('CRITIC_MODE', 'compact') != 'compact':
        raise ValueError('Observation history is compared using the compact critic')
    if not values.get('FINITE_HORIZON_RETURNS', True):
        raise ValueError('The study uses finite-horizon returns')
    rollout = values['NUM_ENVS'] * values['NUM_STEPS']
    values.update(TOTAL_TIMESTEPS=rollout * counts[0], RUN_TIMESTEPS=rollout * counts[1],
                  FINITE_HORIZON_RETURNS=True, CRITIC_MODE='compact')
    config = PPOConfig(**values)
    if min(config.NUM_ENVS, config.NUM_STEPS, config.NUM_MINIBATCHES, config.UPDATE_EPOCHS) < 1:
        raise ValueError('PPO counts must be positive')
    if config.NUM_STEPS % config.NUM_MINIBATCHES:
        raise ValueError('NUM_STEPS must contain whole minibatches')
    return config


def matched_runners(environments, config, seed):
    """Match initial policies; only the history input rows add parameters."""
    streams = derive_random_streams(seed)
    key = jax.random.PRNGKey(seed)
    runners = {arm: initialize_runner_state(env, config, streams, key)
               for arm, env in environments.items()}
    baseline = runners['current'][0]
    for arm, runner in runners.items():
        learners = {}
        for agent, learner in runner[0].items():
            parameters = copy.deepcopy(baseline[agent].params)
            parameters['params']['critic_value'] = jax.tree.map(
                jnp.zeros_like, parameters['params']['critic_value'])
            if arm == 'history':
                kernel = parameters['params']['policy_encoder_0']['kernel']
                rows = environments[arm].observation_spaces[agent].shape[0] - kernel.shape[0]
                parameters['params']['policy_encoder_0']['kernel'] = jnp.concatenate(
                    (kernel, jnp.zeros((rows, kernel.shape[1]), dtype=kernel.dtype)))
            learners[agent] = learner.replace(params=parameters)
        runners[arm] = (learners, *runner[1:])
    # Unequal old frames prove that only current observations affect the initial actor.
    actor = ActorCritic(**config.actor_configuration())
    for agent in baseline:
        width = environments['current'].width
        current = jnp.arange(width, dtype=jnp.float32) / width
        history = jnp.concatenate([current / (i + 1)
                                   for i in range(environments['history'].observation_history_frames)])
        obs, state = environments['current'].reset(key)
        critic = environments['current'].get_global_obs(state, obs)
        outputs = [actor.apply(runners[arm][0][agent].params, x, critic)
                   for arm, x in [('current', current), ('history', history)]]
        for first, second in zip(jax.tree.leaves(outputs[0]), jax.tree.leaves(outputs[1]), strict=True):
            np.testing.assert_allclose(first, second, rtol=0, atol=1e-7)
    return runners


def protocol_identity(settings, env, config):
    sources = [*sorted((ROOT / 'src/mycormarl').rglob('*.py')), Path(__file__).resolve(),
               ROOT / 'scripts/slurm/observation_history_study.sbatch',
               ROOT / 'scripts/slurm/run_study_gpu.sh']
    return dict(
        format='mycormarl-observation-history-study-v1', settings=settings,
        environment=asdict(env.config), species=asdict(env.species), ppo=asdict(config),
        p_field=('uniform_initial_solution_p' if env.config.initial_solution_p_depth_profile is None
                 else 'depth_profile_initial_solution_p'),
        padding='repeat reset observation',
        history_order=[f't-{i}' for i in range(settings['history_frames'])],
        initialization='matched actor and compact critic parameters; zero extra rows and value readouts',
        evaluation_protocol='latent-location',
        runtime=dict(python=sys.version, jax=jax.__version__, flax=flax.__version__,
                     numpy=np.__version__, optax=optax.__version__,
                     devices=[str(d) for d in jax.devices()]),
        source_sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sources},
    )


def plain(tree):
    return jax.tree.map(lambda x: np.asarray(x).tolist(), tree)


def summarize(report, seeds, agents):
    """Do not pool a successful subset of a rejected paired experiment."""
    pairs = {}
    for seed in seeds:
        arms = report['cases'][str(seed)]
        if all(arms[a]['status'] == 'passed_numerical_checks' for a in ('current', 'history')):
            pairs[str(seed)] = {
                a: arms['history']['evaluation']['fitness'][a] - arms['current']['evaluation']['fitness'][a]
                for a in agents
            }
    report['paired_fitness_differences'] = pairs
    report['mean_paired_fitness_difference'] = {}
    report['fitness_summary'] = {}
    if len(pairs) != len(seeds):
        return 'rejected'
    report['mean_paired_fitness_difference'] = {a: mean(p[a] for p in pairs.values()) for a in agents}
    for agent in agents:
        means = {arm: mean(report['cases'][str(s)][arm]['evaluation']['fitness'][agent] for s in seeds)
                 for arm in ('current', 'history')}
        report['fitness_summary'][agent] = dict(
            current_mean=means['current'], history_mean=means['history'],
            percent_change_of_means=(100 * (means['history'] / means['current'] - 1)
                                     if means['current'] else None),
            improved_seeds=sum(p[agent] > 0 for p in pairs.values()),
        )
    return 'completed'


def paired_ppo(output, environments, config, settings, report, progress):
    updates, chunk = settings['ppo_updates'], settings['ppo_chunk_updates']
    report_path = output / 'report.json'
    protocol_hash = sha256(json.dumps(report['protocol'], sort_keys=True).encode()).hexdigest()
    for index, seed in enumerate(settings['ppo_seeds']):
        runners = matched_runners(environments, config, seed)
        for arm in (('current', 'history') if index % 2 == 0 else ('history', 'current')):
            case = report['cases'].setdefault(str(seed), {}).setdefault(arm, dict(status='training'))
            checkpoint = output / f'ppo-{seed}-{arm}.msgpack'
            if not checkpoint.exists() and (case.get('completed_updates', 0) or 'checkpoint_sha256' in case):
                raise ValueError(f'PPO checkpoint is missing: {checkpoint.name}')
            if case['status'] in {'passed_numerical_checks', 'training_rejected', 'evaluation_rejected'}:
                if case['status'] == 'passed_numerical_checks':
                    if case['completed_updates'] != updates or [x['completed_updates'] for x in case['chunks']] != list(range(chunk, updates + 1, chunk)):
                        raise ValueError('Completed checkpoint/report update counts changed')
                if case['status'] != 'training_rejected' or 'checkpoint_sha256' in case:
                    if not checkpoint.exists() or sha256(checkpoint.read_bytes()).hexdigest() != case.get('checkpoint_sha256'):
                        raise ValueError(f'PPO checkpoint changed or is missing: {checkpoint.name}')
                continue
            runner, episodes, completed, chunks = runners[arm], initial_episode_state(config.NUM_ENVS), 0, []
            if checkpoint.exists():
                saved = serialization.msgpack_restore(checkpoint.read_bytes())
                if saved['identity'] != dict(protocol_sha256=protocol_hash, seed=seed, arm=arm):
                    raise ValueError('PPO checkpoint identity changed')
                previous = case.get('completed_updates', 0)
                if int(saved['completed']) < previous or saved['chunks'][:len(case.get('chunks', []))] != case.get('chunks', []):
                    raise ValueError('PPO checkpoint/report history changed')
                if int(saved['completed']) == previous and 'checkpoint_sha256' in case:
                    if sha256(checkpoint.read_bytes()).hexdigest() != case['checkpoint_sha256']:
                        raise ValueError('PPO checkpoint changed')
                runner = serialization.from_state_dict(runner, saved['runner'])
                episodes = serialization.from_state_dict(episodes, saved['episodes'])
                completed, chunks = int(saved['completed']), saved['chunks']
                if completed > updates or [x['completed_updates'] for x in chunks] != list(range(chunk, completed + 1, chunk)):
                    raise ValueError('PPO checkpoint has inconsistent update counts')
            case.update(completed_updates=completed, chunks=chunks,
                        parameter_count_per_agent={a: sum(x.size for x in jax.tree.leaves(l.params))
                                                   for a, l in runner[0].items()})
            key, streams = jax.random.PRNGKey(seed), derive_random_streams(seed)
            if completed < updates:
                progress('training_ppo', seed=seed, arm=arm, completed_updates=completed)
                # Optimizer closures are static PyTree metadata: compile per case.
                updater = jax.jit(make_train(environments[arm], config, streams,
                                            initial_runner_state=runner, retain_history=False)).lower(key, runner, episodes).compile()
            while completed < updates:
                started = perf_counter()
                try:
                    trained = jax.block_until_ready(updater(key, runner, episodes))
                    jax.effects_barrier()
                    if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(trained)):
                        raise ValueError('Non-finite PPO chunk output')
                except Exception as error:
                    if not any(t in str(error) for t in ('allocation integration failed',
                               'plant numerical biomass guard contacted', 'Non-finite PPO chunk output')):
                        raise
                    case.update(status='training_rejected', error=str(error))
                    save_json(report_path, report)
                    break
                runner, episodes = trained['runner_state'], trained['episode_state']
                completed += chunk
                chunks.append(dict(completed_updates=completed, seconds=perf_counter() - started,
                                   metrics={a: plain(m._asdict()) for a, m in trained['metrics'].items()},
                                   episode_summaries=plain(trained['episode_summaries']),
                                   qualification=plain(trained['qualification'])))
                payload = dict(completed=completed, chunks=chunks,
                               identity=dict(protocol_sha256=protocol_hash, seed=seed, arm=arm),
                               runner=serialization.to_state_dict(runner),
                               episodes=serialization.to_state_dict(episodes))
                data = serialization.msgpack_serialize(payload)
                _atomic_write(checkpoint, data)
                case.update(status='training', completed_updates=completed, chunks=chunks,
                            checkpoint_sha256=sha256(data).hexdigest())
                save_json(report_path, report)
                timestamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
                print(f'{timestamp} Seed {seed} {arm}: saved update {completed}/{updates}', flush=True)
                progress('training_ppo', seed=seed, arm=arm, completed_updates=completed)
            if case['status'] == 'training_rejected':
                continue
            progress('evaluating_ppo', seed=seed, arm=arm)
            case.update(status='evaluating', checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest())
            save_json(report_path, report)
            try:
                case['evaluation'] = evaluate_policy_summary(
                    environments[arm], {a: l.params for a, l in runner[0].items()},
                    actor=ActorCritic(**config.actor_configuration()),
                    seed=settings['ppo_evaluation_seed'], episodes=1)
            except EvaluationNumericalError as error:
                case.update(status='evaluation_rejected', failure=error.failure)
            else:
                case['status'] = 'passed_numerical_checks'
            save_json(report_path, report)
    outcome = summarize(report, settings['ppo_seeds'], environments['current'].agents)
    report['status'] = 'complete'
    save_json(report_path, report)
    return outcome


def run(settings, output, *, resume=False):
    """Run or resume using the existing qualified-study Python API."""
    output = Path(output)
    if resume:
        if not all((output / f).is_file() for f in ('status.json', 'protocol.json', 'report.json')):
            raise ValueError('Resume requires an existing study status, protocol and report')
    else:
        output.mkdir(parents=True, exist_ok=False)
    state = {}

    def progress(phase, **context):
        state.clear()
        state.update(status='running', phase=phase,
                     updated_at=datetime.now(timezone.utc).isoformat(timespec='seconds'), **context)
        save_json(output / 'status.json', state)

    try:
        settings = json.loads(json.dumps(settings, allow_nan=False))
        config = validate(settings)
        # Compare requested treatment before constructing a potentially large grid.
        if resume and json.loads((output / 'protocol.json').read_text())['settings'] != settings:
            raise ValueError('Study settings changed')
        base = BaseMycorMarl(EnvConfig(**settings['environment']),
                            SpeciesParams(plant=PlantTraits(), fungus=FungusTraits()))
        protocol = json.loads(json.dumps(protocol_identity(settings, base, config)))
        if resume:
            if json.loads((output / 'protocol.json').read_text()) != protocol:
                raise ValueError('Study protocol, source, runtime or device changed')
            report = json.loads((output / 'report.json').read_text())
            if report['protocol'] != protocol:
                raise ValueError('Report protocol changed')
        else:
            save_json(output / 'protocol.json', protocol)
            report = dict(status='running', protocol=protocol, cases={})
            save_json(output / 'report.json', report)
        progress('setup')
        envs = {arm: ObservationHistoryMycorMarl(base, frames=frames)
                for arm, frames in [('current', 1), ('history', settings['history_frames'])]}
        outcome = paired_ppo(output, envs, config, settings, report, progress)
    except (Exception, KeyboardInterrupt) as error:
        state.update(status='failed', error=str(error), traceback=traceback.format_exc())
        save_json(output / 'status.json', state)
        raise
    save_json(output / 'status.json', dict(status=outcome, phase='finished'))
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--protocol', type=Path,
                        default=ROOT / 'docs/qualification/optimisation-experiments/observation-history-study/protocol.json')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run(json.loads(args.protocol.read_text()), args.output, resume=args.resume)


if __name__ == '__main__':
    main()
