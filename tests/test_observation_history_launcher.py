"""Verify shared study dispatch with scheduler/interpreter stubs, not a GPU."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize('device,child_exit', [('gpu', 0), ('gpu', 7), ('cpu', 0)])
def test_history_launcher_forwards_protocol_resume_and_exit_status(tmp_path, device, child_exit):
    root = Path(__file__).resolve().parents[1]
    binaries = tmp_path / 'bin'
    binaries.mkdir()
    inventory = binaries / 'nvidia-smi'
    inventory.write_text('#!/bin/sh\nprintf "stub GPU inventory\\n"\n')
    inventory.chmod(0o755)
    record = tmp_path / 'invocation.json'
    interpreter = binaries / 'python-stub'
    interpreter.write_text(
        f'#!{sys.executable}\n'
        'import os,sys,json\nfrom pathlib import Path\n'
        'assert os.environ["JAX_PLATFORMS"] == "cuda,cpu"\n'
        'if sys.argv[1] == "-c":\n'
        '    raise SystemExit(0 if os.environ["TEST_DEVICE"] == "gpu" else 1)\n'
        'Path(os.environ["TEST_RECORD"]).write_text(json.dumps(sys.argv[1:]))\n'
        'raise SystemExit(int(os.environ["TEST_EXIT"]))\n'
    )
    interpreter.chmod(0o755)
    output = tmp_path / 'output with spaces'
    protocol = tmp_path / 'custom protocol.json'
    protocol.write_text('{}')
    environment = dict(os.environ, SLURM_JOB_ID='history-1', SLURM_SUBMIT_DIR=str(tmp_path),
                       MYCORMARL_REPO_DIR=str(root), MYCORMARL_PYTHON=str(interpreter),
                       TEST_RECORD=str(record), TEST_DEVICE=device, TEST_EXIT=str(child_exit),
                       PATH=str(binaries) + os.pathsep + os.environ['PATH'])
    environment.pop('MYCORMARL_STUDY_RESUME_DIR', None)
    command = ['bash', str(root / 'scripts/slurm/observation_history_study.sbatch'),
               str(output), '--protocol', str(protocol)]
    result = subprocess.run(command, env=environment, capture_output=True, text=True)
    expected = 1 if device == 'cpu' else child_exit
    assert result.returncode == expected
    job = output / 'job-history-1'
    assert (job / 'exit-code.txt').read_text().strip() == str(expected)
    assert 'stub GPU inventory' in (job / 'job.log').read_text()
    if device == 'cpu':
        assert not record.exists()
        return
    assert json.loads(record.read_text()) == ['scripts/observation_history_study.py',
                                               '--protocol', str(protocol), str(job / 'study')]
    if child_exit:
        return
    original = tmp_path / 'original study'
    environment.update(SLURM_JOB_ID='history-2', MYCORMARL_STUDY_RESUME_DIR=str(original))
    resumed = subprocess.run(command, env=environment, capture_output=True, text=True)
    assert resumed.returncode == 0
    assert json.loads(record.read_text()) == ['scripts/observation_history_study.py',
                                               '--protocol', str(protocol), str(original), '--resume']
    assert (output / 'job-history-2/exit-code.txt').read_text().strip() == '0'
