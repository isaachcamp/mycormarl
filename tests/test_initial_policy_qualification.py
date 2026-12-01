"""The public reference gate retains successful and rejected numerical checks."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]


def test_static_reference_cli_preserves_a_real_refinement_rejection(tmp_path):
    config=tmp_path/'tiny.json'
    config.write_text(json.dumps(dict(max_steps=2,soil_radius_cm=.2,soil_depth_cm=.2,
                                     radial_interval_cm=.1,depth_interval_cm=.1)))
    output=tmp_path/'static'
    result=subprocess.run([sys.executable,str(ROOT/'scripts/qualify_initial_policy.py'),
        '--env-config',str(config),'--output-dir',str(output),'--reference','static-reproduction-heavy',
        '--evaluation-seed','10000','--refine'],cwd=ROOT,capture_output=True,text=True,
        env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),JAX_PLATFORMS='cpu'))
    # At this two-step horizon, the source/uptake lag is not temporally
    # converged. A valid policy artifact must not imply accepted refinement.
    assert result.returncode==2,result.stdout+result.stderr
    metadata=json.loads((output/'configuration.json').read_text())
    assert metadata['reference']=='static-reproduction-heavy'
    assert metadata['evaluation_seed']==10000
    assert metadata['refine']
    outcome=json.loads((output/'result.json').read_text())
    assert outcome['status']=='rejected_refinement'
    assert set(outcome['refinements'])=={'space','time','space_time'}
    assert any(not row['passes'] for row in outcome['refinements'].values())
    base=json.loads((output/'qualification-base.json').read_text())
    assert base['status']=='passed_numerical_checks'
    assert base['wall_seconds']>=0
    for stage in ('space','time','space_time'):
        report=json.loads((output/f'qualification-{stage}.json').read_text())
        assert report==outcome['refinements'][stage]


@pytest.mark.parametrize('invalid', [False,True])
def test_reference_gate_retains_policy_provenance_and_rejection_state(tmp_path,invalid):
    config=tmp_path/'environment.json'
    settings=dict(max_steps=2,soil_radius_cm=.2,soil_depth_cm=.2,
                  radial_interval_cm=.1,depth_interval_cm=.1)
    if invalid:
        settings.update(dt=1.,allocation_max_substeps=1)
    config.write_text(json.dumps(settings))
    output=tmp_path/'reference'
    result=subprocess.run([sys.executable,str(ROOT/'scripts/qualify_initial_policy.py'),
        '--env-config',str(config),'--output-dir',str(output)],
        cwd=ROOT,capture_output=True,text=True,
        env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),JAX_PLATFORMS='cpu'))
    assert result.returncode==(2 if invalid else 0), result.stdout+result.stderr
    record=json.loads((output/'result.json').read_text())
    metadata=json.loads((output/'configuration.json').read_text())
    assert (output/'initial-policy.msgpack').exists()
    import hashlib
    assert metadata['policy_sha256']==hashlib.sha256((output/'initial-policy.msgpack').read_bytes()).hexdigest()
    assert metadata['configuration']['ppo']['FINITE_HORIZON_RETURNS']
    assert metadata['episodes']==1
    if invalid:
        assert record['status']=='rejected'
        assert 'summary' not in record
        assert record['failure']['step']==1
        assert record['failure']['reason']=='allocation_integration'
    else:
        assert record['status']=='passed_numerical_checks'
        assert 'fitness' in record['summary']
