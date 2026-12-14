"""The history study follows the qualified-study CLI and resumable API."""

import json
from pathlib import Path
import subprocess
import sys
import importlib.util

import pytest

from flax import serialization


def test_history_study_cli_two_seeds_resume_and_identity(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    settings = json.loads((repo / 'docs/qualification/optimisation-experiments/observation-history-study/protocol.json').read_text())
    settings['environment'].update(max_steps=4, soil_radius_cm=.2, soil_depth_cm=.2,
                                   radial_interval_cm=.1, depth_interval_cm=.1)
    settings.update(ppo_updates=2, ppo_chunk_updates=1, ppo_seeds=[42, 43])
    settings['ppo'].update(NUM_ENVS=1, NUM_STEPS=2, NUM_MINIBATCHES=1, UPDATE_EPOCHS=1)
    protocol = tmp_path / 'protocol.json'
    protocol.write_text(json.dumps(settings))
    output = tmp_path / 'study'
    command = [sys.executable, str(repo / 'scripts/observation_history_study.py'),
               str(output), '--protocol', str(protocol)]
    subprocess.run(command, check=True)
    report = json.loads((output / 'report.json').read_text())
    assert report['status'] == 'complete'
    assert report['protocol']['p_field'] == 'uniform_initial_solution_p'
    assert report['protocol']['settings'] == settings
    assert set(report['mean_paired_fitness_difference']) == {'plant', 'fungus'}
    checkpoints = {}
    for seed in settings['ppo_seeds']:
        for arm, width in [('current', 6), ('history', 18)]:
            case = report['cases'][str(seed)][arm]
            assert case['status'] == 'passed_numerical_checks'
            assert [row['completed_updates'] for row in case['chunks']] == [1, 2]
            checkpoint = output / f'ppo-{seed}-{arm}.msgpack'
            saved = serialization.msgpack_restore(checkpoint.read_bytes())
            assert saved['completed'] == 2
            assert all(x.shape == (1, width) for x in saved['runner']['2'].values())
            assert case['evaluation']['episodes'][0]['steps'] == 4
            checkpoints[checkpoint] = checkpoint.stat().st_mtime_ns
    subprocess.run([*command, '--resume'], check=True)
    assert {p: p.stat().st_mtime_ns for p in checkpoints} == checkpoints
    assert json.loads((output / 'status.json').read_text())['status'] == 'completed'
    # Recover a checkpoint that was saved before its report update committed.
    report['cases']['42']['current'].update(status='training', completed_updates=0, chunks=[],
                                          checkpoint_sha256='stale report digest')
    (output / 'report.json').write_text(json.dumps(report))
    subprocess.run([*command, '--resume'], check=True)
    recovered = json.loads((output / 'report.json').read_text())['cases']['42']['current']
    assert recovered['completed_updates'] == 2
    assert [x['completed_updates'] for x in recovered['chunks']] == [1, 2]
    assert {p: p.stat().st_mtime_ns for p in checkpoints} == checkpoints
    settings['environment']['initial_solution_p_depth_profile'] = [[0., 1.], [.2, .5]]
    protocol.write_text(json.dumps(settings))
    changed = subprocess.run([*command, '--resume'], capture_output=True, text=True)
    assert changed.returncode != 0 and 'changed' in changed.stderr
    assert {p: p.stat().st_mtime_ns for p in checkpoints} == checkpoints
    settings['environment']['initial_solution_p_depth_profile'] = None
    protocol.write_text(json.dumps(settings))
    checkpoint = next(iter(checkpoints))
    checkpoint.write_bytes(checkpoint.read_bytes() + b'tampered')
    tampered = subprocess.run([*command, '--resume'], capture_output=True, text=True)
    assert tampered.returncode != 0 and 'checkpoint' in tampered.stderr.lower()


def test_supplied_depth_profile_is_a_separate_recorded_treatment(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    settings = json.loads((repo / 'docs/qualification/optimisation-experiments/observation-history-study/protocol.json').read_text())
    profile = [[0., 1.], [.2, .5]]
    settings['environment'].update(max_steps=4, soil_radius_cm=.2, soil_depth_cm=.2,
                                   radial_interval_cm=.1, depth_interval_cm=.1,
                                   initial_solution_p_depth_profile=profile)
    settings.update(ppo_updates=1, ppo_chunk_updates=1, ppo_seeds=[42])
    settings['ppo'].update(NUM_ENVS=1, NUM_STEPS=2, NUM_MINIBATCHES=1, UPDATE_EPOCHS=1)
    protocol = tmp_path / 'profile.json'
    protocol.write_text(json.dumps(settings))
    output = tmp_path / 'study'
    subprocess.run([sys.executable, str(repo / 'scripts/observation_history_study.py'),
                    str(output), '--protocol', str(protocol)], check=True)
    report = json.loads((output / 'report.json').read_text())
    assert report['protocol']['p_field'] == 'depth_profile_initial_solution_p'
    assert report['protocol']['environment']['initial_solution_p_depth_profile'] == profile
    assert all(c['status'] == 'passed_numerical_checks' for c in report['cases']['42'].values())


def study_module():
    path = Path(__file__).resolve().parents[1] / 'scripts/observation_history_study.py'
    spec = importlib.util.spec_from_file_location('observation_history_study', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rejected_pair_does_not_produce_pooled_means():
    module = study_module()
    valid = dict(status='passed_numerical_checks', evaluation=dict(fitness=dict(plant=1., fungus=2.)))
    report = dict(cases={'42': dict(current=valid, history=valid),
                         '43': dict(current=valid, history=dict(status='evaluation_rejected'))})
    assert module.summarize(report, [42, 43], ['plant', 'fungus']) == 'rejected'
    assert report['mean_paired_fitness_difference'] == {}
    assert report['fitness_summary'] == {}


@pytest.mark.parametrize('change', [dict(ppo_seeds=[42, 42]), dict(ppo_chunk_updates=3)])
def test_invalid_protocol_rejected_before_training(change):
    module = study_module()
    settings = json.loads((Path(__file__).resolve().parents[1] /
                           'docs/qualification/optimisation-experiments/observation-history-study/protocol.json').read_text())
    settings.update(change)
    with pytest.raises(ValueError):
        module.validate(settings)
