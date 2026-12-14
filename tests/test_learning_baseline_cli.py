"""Fixed-configuration learning outcomes retain numerical validity and provenance."""
import json
import os
from pathlib import Path
import subprocess
import sys
import importlib.util

ROOT=Path(__file__).resolve().parents[1]


def test_numerically_rejected_seed_prevents_pooled_learning_statistics():
    spec=importlib.util.spec_from_file_location('learning_baseline',ROOT/'scripts/learning_baseline.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cases=[dict(status=status,devices=['cpu']) for status in
           ('passed_numerical_checks','training_rejected','passed_numerical_checks')]
    study=module.summarize(cases,dict(seeds=[42,43,44]))
    assert study['status']=='rejected'
    assert not study['baseline_ready']
    assert study['statistics']=={}


def cli(*args):
    return subprocess.run([sys.executable,str(ROOT/'scripts/learning_baseline.py'),*map(str,args)],
        cwd=ROOT,capture_output=True,text=True,
        env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),JAX_PLATFORMS='cpu'))


def test_baseline_plan_uses_production_and_three_independent_seeds(tmp_path):
    output=tmp_path/'plan'
    result=cli('--output-dir',output,'--dry-run','--evaluation-scope','fixed_configuration_numerical_validity')
    assert result.returncode==0,result.stdout+result.stderr
    manifest=json.loads((output/'manifest.json').read_text())
    assert [c['seed'] for c in manifest['cases']]==[42,43,44]
    assert manifest['environment']['radial_interval_cm']==.05
    assert manifest['environment']['soil_radius_cm']==50.
    assert manifest['environment']['soil_depth_cm']==100.
    assert manifest['identity']['configuration']['ppo']['FINITE_HORIZON_RETURNS']
    assert manifest['identity']['configuration']['chunk_updates']==256
    assert manifest['identity']['configuration']['ppo']['TOTAL_TIMESTEPS']==1835008
    assert manifest['identity']['configuration']['evaluation_scope']=='fixed_configuration_numerical_validity'
    assert 'skip_refinement' not in manifest['identity']['configuration']
    assert 'relative_refinement_tolerance' not in manifest['identity']['configuration']
    assert not (output/'results.json').exists()


def test_public_baseline_cli_runs_all_seeds_and_resumes_without_retraining(tmp_path):
    config=tmp_path/'tiny.json'
    config.write_text(json.dumps(dict(max_steps=2,soil_radius_cm=.2,soil_depth_cm=.2,
                                     radial_interval_cm=.1,depth_interval_cm=.1)))
    output=tmp_path/'study'
    args=['--output-dir',output,'--env-config',config,'--allow-cpu',
          '--num-envs','1','--num-steps','2','--total-timesteps','4',
          '--num-minibatches','1','--update-epochs','1','--chunk-updates','1']
    result=cli(*args)
    assert result.returncode==0,result.stdout+result.stderr
    study=json.loads((output/'results.json').read_text())
    assert study['baseline_ready']
    assert study['status']=='completed'
    assert study['evaluation_scope']=='fixed_configuration_numerical_validity'
    assert [c['seed'] for c in study['cases']]==[42,43,44]
    assert all(c['status']=='passed_numerical_checks' for c in study['cases'])
    assert set(study['statistics'])=={'plant','fungus'}
    assert not list(output.glob('**/*qualification-space*.json'))
    assert not list(output.glob('**/*qualification-time*.json'))
    before={c['seed']:(output/c['id']/'run/metrics.jsonl').read_bytes() for c in study['cases']}
    for case in study['cases']:
        assert case['completed_updates']==2
        assert len(case['policy_sha256'])==64
        assert case['evaluation']['summary']['qualification']['endpoint_phosphorus_balance_passes']
        assert set(case['evaluation']['summary']['survival_fraction'])=={'plant','fungus'}
        assert 'refinements' not in case['evaluation']
    resumed=cli(*args,'--resume')
    assert resumed.returncode==0,resumed.stdout+resumed.stderr
    assert before=={c['seed']:(output/c['id']/'run/metrics.jsonl').read_bytes() for c in study['cases']}
    # Simulate interruption after evaluations/checkpoints but before the case
    # result is committed. Completed evaluations must survive worker restart.
    first=output/study['cases'][0]['id']
    reports=list(first.glob('*-evaluation.json'))
    saved_reports={p.name:(p.read_bytes(),p.stat().st_mtime_ns) for p in reports}
    (first/'result.json').unlink()
    recovered=cli(*args,'--resume')
    assert recovered.returncode==0,recovered.stdout+recovered.stderr
    assert saved_reports=={p.name:(p.read_bytes(),p.stat().st_mtime_ns) for p in reports}
    assert before=={c['seed']:(output/c['id']/'run/metrics.jsonl').read_bytes() for c in study['cases']}
    assert 'Reusing completed initial evaluation' in (first/'worker.log').read_text()
    # Matching experiment identity is required even when a complete-looking
    # evaluation report survives an interruption.
    case_record=(first/'result.json').read_bytes()
    report=first/'initial-evaluation.json'
    original=report.read_bytes()
    mismatched=json.loads(original)
    mismatched['evaluation_identity']['policy_sha256']='wrong-policy'
    report.write_text(json.dumps(mismatched))
    (first/'result.json').unlink()
    refused=cli(*args,'--resume')
    assert refused.returncode!=0
    assert 'completed evaluation identity differs' in (first/'worker.log').read_text()
    report.write_bytes(original)
    (first/'result.json').write_bytes(case_record)
    # Even development runs cannot silently change the experiment on resume.
    bad=cli(*args,'--resume','--seeds','43','44','45')
    assert bad.returncode!=0
    policy=Path(study['cases'][0]['policy_file'])
    policy.write_bytes(policy.read_bytes()+b'tampered')
    tampered=cli(*args,'--resume')
    assert tampered.returncode!=0
    assert 'saved policy fingerprint differs' in tampered.stderr


def test_cpu_cannot_silently_substitute_for_a_requested_gpu(tmp_path):
    config=tmp_path/'tiny.json'
    config.write_text(json.dumps(dict(max_steps=2,soil_radius_cm=.2,soil_depth_cm=.2,
                                     radial_interval_cm=.1,depth_interval_cm=.1)))
    output=tmp_path/'gpu-required'
    result=cli('--output-dir',output,'--env-config',config,'--seeds','42',
               '--num-envs','1','--num-steps','2','--total-timesteps','2',
               '--num-minibatches','1','--update-epochs','1')
    assert result.returncode!=0
    assert 'requires exactly one JAX GPU' in (output/'seed-42/worker.log').read_text()
    assert not json.loads((output/'results.json').read_text())['baseline_ready']
