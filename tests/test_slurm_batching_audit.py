"""Exercise the batch wrapper using scheduler/GPU stubs and the real sweep CLI."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/'scripts/slurm/batching_audit.sbatch'


@pytest.mark.parametrize(('device','arguments','exit_code','profile'), [
    ('gpu', ['--dry-run'], 0, None),
    ('gpu', ['--dry-run'], 0, 'vectorisation'),
    ('gpu', ['--dry-run'], 0, 'chunks'),
    ('gpu', ['--dry-run'], 0, 'baseline'),
    ('gpu', ['--dry-run'], 0, 'template'),
    ('cpu', ['--dry-run'], 1, 'template'),
    ('no-cpu', ['--dry-run'], 1, 'template'),
    ('gpu', ['--dry-run', '--env-config', 'CUSTOM_ENVIRONMENT'], 0, None),
    ('gpu', ['--dry-run', '--evaluation-interval-timesteps', '4096'], 0, None),
    ('cpu', ['--dry-run'], 1, None),
    ('no-cpu', ['--dry-run'], 1, None),
    ('unavailable', ['--dry-run'], 1, None),
    ('gpu', ['--not-an-audit-option'], 2, None),
])
def test_batch_wrapper_saves_outputs_and_propagates_failures(tmp_path, device, arguments, exit_code, profile):
    binaries = tmp_path/'bin'
    binaries.mkdir()
    for name, content in {
        'srun': '#!/bin/sh\n[ "$1" != "--unbuffered" ] || shift\nexec "$@"\n',
        'nvidia-smi': '#!/bin/sh\nprintf "simulated GPU diagnostic\\n"\n',
    }.items():
        path = binaries/name
        path.write_text(content)
        path.chmod(0o755)
    (tmp_path/'jax.py').write_text(
        'import os\n'
        'class Device:\n'
        '    id=0\n'
        '    platform="gpu" if os.environ["TEST_DEVICE"] == "no-cpu" else os.environ["TEST_DEVICE"]\n'
        '    device_kind="simulated device"\n'
        'def devices():\n'
        '    if os.environ["TEST_DEVICE"] == "unavailable":\n'
        '        raise RuntimeError("Backend cuda is not in the list of known backends: cpu, tpu")\n'
        '    return [Device()]\n'
        'def local_devices(backend=None):\n'
        '    if backend == "cpu":\n'
        '        if "cpu" not in os.environ["JAX_PLATFORMS"].split(","):\n'
        '            raise RuntimeError("CPU backend disabled for callbacks")\n'
        '        return [] if os.environ["TEST_DEVICE"] == "no-cpu" else [Device()]\n'
        '    return devices()\n'
    )
    # Only the GPU preflight uses the stub. Configuration generation and the
    # sweep CLI run with the real interpreter and installed project modules.
    python_wrapper = binaries/'python-wrapper'
    python_wrapper.write_text(
        '#!/bin/sh\n'
        'case "${2:-}" in\n'
        '  */runtime.json) export PYTHONPATH="$TEST_JAX_PATH" ;;\n'
        'esac\n'
        'exec "$TEST_REAL_PYTHON" "$@"\n'
    )
    python_wrapper.chmod(0o755)
    custom = tmp_path/'custom-environment.json'
    custom.write_text(json.dumps(dict(soil_radius_cm=30., soil_depth_cm=60.,
                                      radial_interval_cm=.1, depth_interval_cm=.1)))
    arguments = [str(custom) if item == 'CUSTOM_ENVIRONMENT' else item for item in arguments]
    scratch = tmp_path/'scratch'
    scratch.mkdir()
    output = tmp_path/'outputs with spaces'
    environment = dict(os.environ, SLURM_JOB_ID='1234', SLURM_SUBMIT_DIR=str(ROOT),
                       MYCORMARL_PYTHON=str(python_wrapper), TEST_REAL_PYTHON=sys.executable,
                       TEST_JAX_PATH=str(tmp_path), SLURM_TMPDIR=str(scratch),
                       TEST_DEVICE=device, PATH=str(binaries)+os.pathsep+os.environ['PATH'])
    profiling = profile is not None
    launchers = {'vectorisation': 'vectorisation_audit.sbatch', 'chunks': 'chunk_size_audit.sbatch', 'baseline': 'learning_baseline.sbatch', 'template': 'gpu_job_template.sbatch'}
    script = ROOT/'scripts/slurm'/launchers[profile] if profiling else SCRIPT
    if profile == 'template':
        foreign = tmp_path/'foreign/mycormarl'
        foreign.mkdir(parents=True)
        (foreign/'__init__.py').write_text('raise AssertionError("foreign checkout imported")\n')
        environment['PYTHONPATH'] = str(foreign.parent)
        profile = 'baseline'  # The template delegates to the fixed baseline workload.
    submitted_arguments = arguments
    result = subprocess.run(['bash', str(script), str(output), *submitted_arguments],
                            env=environment, capture_output=True, text=True)
    assert result.returncode == exit_code, result.stderr + result.stdout
    assert not list(scratch.iterdir()), 'temporary configuration/cache must be removed'
    job = output/'job-1234'
    assert (job/'exit-code.txt').read_text().strip() == str(exit_code)
    runtime = json.loads((job/'runtime.json').read_text())
    assert runtime['jax_platforms'] == 'cuda,cpu'
    if device == 'unavailable':
        assert runtime['devices'] == []
        assert 'known backends' in runtime['backend_error']
    else:
        assert runtime['devices'][0]['platform'] == ('gpu' if device == 'no-cpu' else device)
    assert (job/'source-revision.txt').read_text().strip()
    assert 'simulated GPU diagnostic' in (job/'nvidia-smi.txt').read_text()
    log = (job/'job.log').read_text()
    if exit_code == 0:
        assert runtime['callback_cpu_devices'] > 0
        manifest = json.loads((job/'audit/manifest.json').read_text())
        if profiling:
            assert len(manifest['cases']) == (3 if profile in ('chunks','baseline') else 6)
            if profile == 'baseline':
                assert [c['seed'] for c in manifest['cases']] == [42,43,44]
                assert manifest['identity']['configuration']['ppo']['FINITE_HORIZON_RETURNS']
                assert manifest['identity']['configuration']['chunk_updates']==256
                assert manifest['identity']['configuration']['ppo']['TOTAL_TIMESTEPS']==1835008
                assert manifest['identity']['configuration']['evaluation_scope']=='fixed_configuration_numerical_validity'
                assert '--evaluation-scope' in runtime['audit_arguments']
                assert 'relative_refinement_tolerance' not in manifest['identity']['configuration']
            if profile == 'chunks':
                assert {c['chunk_updates'] for c in manifest['cases']} == {128,256,448}
                assert all(c['num_envs'] == 32 and c['num_steps'] == 128
                           and c['updates'] == 1792 and not c['trace']
                           and c['update_epochs'] == 4 and c['num_minibatches'] == 4
                           and c['seed'] == 42 and c['environment']['max_steps'] == 14600
                           for c in manifest['cases'])
            assert '--evaluation-interval-timesteps' not in runtime['audit_arguments']
        else:
            assert len(manifest['runs']) == 18
        expected_interval = 4096 if '--evaluation-interval-timesteps' in arguments else 0
        assert all(row['evaluation_interval_timesteps'] == expected_interval for row in manifest.get('runs', []))
        if expected_interval == 0:
            assert all(row['evaluate_every_updates'] == 0 for row in manifest.get('runs', []))
        grid = manifest['environment'] if profiling else manifest['environment_overrides']
        if '--env-config' in arguments:
            assert grid == json.loads(custom.read_text())
        else:
            assert grid['soil_radius_cm'] == 50.
            assert grid['soil_depth_cm'] == 100.
            assert grid['radial_interval_cm'] == .05
            assert grid['depth_interval_cm'] == .05
            assert grid['dt'] == .025
        temporary_config = Path(runtime['audit_arguments'][1])
        assert runtime['audit_arguments'][0] == '--env-config'
        assert not temporary_config.exists()
        expected_count = 3 if profile in ('chunks','baseline') else 6
        assert (f'"cases": {expected_count}' if profiling else '"runs": 18') in log
        # A second invocation must not overwrite the same job's retained files.
        duplicate = subprocess.run(['bash', str(SCRIPT), str(output), '--dry-run'],
                                   env=environment, capture_output=True, text=True)
        assert duplicate.returncode != 0
        assert (job/'exit-code.txt').read_text().strip() == '0'
        if profile == 'baseline':
            # A resubmitted job keeps its own logs but resumes the old study.
            resumed_environment=dict(environment,SLURM_JOB_ID='1235',
                                     MYCORMARL_BASELINE_RESUME_DIR=str(job/'audit'))
            resumed=subprocess.run(['bash',str(script),str(output),*submitted_arguments],
                                   env=resumed_environment,capture_output=True,text=True)
            assert resumed.returncode==0,resumed.stderr+resumed.stdout
            assert not (output/'job-1235/audit').exists()
            assert (output/'job-1235/study-directory.txt').read_text().strip()==str(job/'audit')
            assert json.loads((output/'job-1235/runtime.json').read_text())['audit_arguments'][-1]=='--resume'
    elif device == 'unavailable':
        assert 'jax[cuda12]==' in log
        assert 'uv pip install' in log
        assert not (job/'audit').exists()
    elif device == 'no-cpu':
        assert 'local CPU device for numerical callbacks' in log
        assert not (job/'audit').exists()
    elif device == 'cpu':
        assert 'requires exactly one visible JAX GPU' in log
        assert not (job/'audit').exists()
    else:
        assert 'unrecognized arguments' in log
