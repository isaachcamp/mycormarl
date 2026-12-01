"""The profiling CLI exercises real training and retains interpretable evidence."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def cli(*arguments):
    return subprocess.run([sys.executable, str(ROOT/'scripts/profile_vectorisation.py'),
                           *map(str, arguments)], cwd=ROOT, capture_output=True, text=True,
                          env=dict(os.environ, JAX_PLATFORMS='cpu', PYTHONPATH=str(ROOT/'src')))


def test_dry_run_uses_production_grid_and_validates_matrix(tmp_path):
    output = tmp_path/'plan'
    result = cli('--output-dir', output, '--dry-run')
    assert result.returncode == 0, result.stderr
    manifest = json.loads((output/'manifest.json').read_text())
    assert manifest['environment']['radial_interval_cm'] == .05
    assert manifest['environment']['soil_radius_cm'] == 50.
    assert manifest['environment']['soil_depth_cm'] == 100.
    assert {(r['num_envs'], r['chunk_updates']) for r in manifest['cases']} == {
        (n, c) for n in (16,32,64) for c in (1,4)}
    assert not (output/'results.json').exists()
    bad = cli('--output-dir', tmp_path/'bad', '--updates', 4, '--dry-run')
    assert bad.returncode != 0
    assert not (tmp_path/'bad').exists()


def test_cpu_smoke_profiles_real_chunks_and_checkpoint_costs(tmp_path):
    env_config = tmp_path/'environment.json'
    env_config.write_text(json.dumps(dict(soil_radius_cm=.2, soil_depth_cm=.2,
                                          radial_interval_cm=.1, depth_interval_cm=.1)))
    output = tmp_path/'audit'
    result = cli('--output-dir', output, '--env-config', env_config,
                 '--allow-cpu', '--no-trace', '--num-envs', 2, '--num-steps', 2,
                 '--updates', 8, '--chunk-updates', 1, 2,
                 '--update-epochs', 1, '--num-minibatches', 1, '--episode-steps', 3)
    assert result.returncode == 0, result.stderr + result.stdout
    rows = json.loads((output/'results.json').read_text())
    assert len(rows) == 2
    for row in rows:
        assert row['devices'][0]['platform'] == 'cpu'
        assert row['completed_updates'] == 8
        assert row['warmed_environment_transitions_per_second'] > 0
        assert row['warmed_pipeline_transitions_per_second'] > 0
        assert row['warmed_chunks'] == 8 // row['chunk_updates'] - 1
        assert row['phase_seconds']['checkpoint'] > 0
        assert row['phase_seconds']['host_validation'] > 0
        assert row['checkpoint_bytes'] > 0
        run = output/row['id']/'run'
        assert (run/'latest.msgpack').exists()
        assert not (run/'evaluations').exists()
        performance = [json.loads(x) for x in (run/'performance.jsonl').read_text().splitlines()]
        assert sum(x['updates'] for x in performance) == 8
        assert all(not x['profiled'] for x in performance)
    from flax import serialization
    import numpy as np
    import jax
    a,b = [serialization.msgpack_restore((output/r['id']/'run/latest.msgpack').read_bytes())
           for r in rows]
    for x,y in zip(jax.tree.leaves(a['runner_state']),jax.tree.leaves(b['runner_state']),strict=True):
        np.testing.assert_allclose(x,y,rtol=1e-5,atol=1e-6)
    assert cli('--output-dir', output, '--dry-run').returncode != 0


def test_gpu_requirement_prevents_cpu_measurement(tmp_path):
    output = tmp_path/'cpu-rejected'
    result = cli('--output-dir', output, '--num-envs', 1, '--chunk-updates', 1,
                 '--num-steps', 2, '--updates', 4, '--num-minibatches', 1)
    assert result.returncode != 0
    assert 'requires exactly one JAX GPU' in (output/'n1-c1/worker.log').read_text()
    assert not (output/'results.json').exists()


def test_trace_is_retained_and_excluded_from_warmed_measurements(tmp_path):
    config = tmp_path/'tiny.json'
    config.write_text(json.dumps(dict(soil_radius_cm=.2, soil_depth_cm=.2,
                                      radial_interval_cm=.1, depth_interval_cm=.1)))
    output = tmp_path/'traced'
    result = cli('--output-dir', output, '--env-config', config, '--allow-cpu',
                 '--num-envs', 1, '--chunk-updates', 1, '--num-steps', 2,
                 '--updates', 4, '--update-epochs', 1, '--num-minibatches', 1)
    assert result.returncode == 0, result.stderr + result.stdout
    row, = json.loads((output/'results.json').read_text())
    assert row['warmed_chunks'] == 2
    records = [json.loads(x) for x in (output/'n1-c1/run/performance.jsonl').read_text().splitlines()]
    assert [r['profiled'] for r in records] == [False,True,False,False]
    traces = list(Path(row['trace_directory']).rglob('*.trace.json.gz'))
    assert traces
    import gzip
    events = json.loads(gzip.decompress(traces[0].read_bytes()))['traceEvents']
    assert {'ppo_chunk', 'host_validation', 'metrics_write', 'checkpoint'} <= {e.get('name') for e in events}
