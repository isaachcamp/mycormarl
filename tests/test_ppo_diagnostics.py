"""Analytical, mask-aware diagnostics and real compact PPO persistence."""
import json
import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mycormarl.algos import ppo
from test_ppo_actor import _small_environment


def test_policy_diagnostics_use_likelihood_ratio_and_only_valid_samples():
    # Ratios 1, 1.5, .5: two of three outside [.8,1.2]. Masked poison
    # cannot contribute. k1 may be signed; k3 is nonnegative per sample.
    old = jnp.zeros(4)
    new = jnp.array([0., np.log(1.5), np.log(.5), 1000.])
    result = jax.jit(ppo.policy_ratio_diagnostics)(
        new, old, jnp.array([True,True,True,False]), .2)
    assert result['clip_fraction'] == pytest.approx(2/3, abs=1e-7)
    assert result['approx_kl'] == pytest.approx(-np.log(.75)/3, abs=1e-7)
    assert result['approx_kl_nonnegative'] == pytest.approx(-np.log(.75)/3, abs=1e-7)
    empty = ppo.policy_ratio_diagnostics(new,old,jnp.zeros(4,dtype=bool),.2)
    assert all(float(x) == 0. for x in empty.values())
    signed = ppo.policy_ratio_diagnostics(jnp.array([np.log(1.5)]),jnp.zeros(1),jnp.ones(1,dtype=bool),.2)
    assert signed['approx_kl'] < 0
    assert signed['approx_kl_nonnegative'] > 0


def test_value_diagnostics_have_raw_units_and_exclude_padding():
    # Targets [1,3,5], predictions [2,3,4]: MSE=2/3, bias=0,
    # Var(target)=8/3, Var(error)=2/3 => explained variance=.75.
    values = jnp.array([2.,3.,4.,1e10])
    targets = jnp.array([1.,3.,5.,-1e10])
    valid = jnp.array([True,True,True,False])
    result = jax.jit(ppo.critic_prediction_diagnostics)(values,targets,valid)
    assert result['raw_value_mse'] == pytest.approx(2/3, abs=1e-6)
    assert result['raw_value_bias'] == pytest.approx(0., abs=1e-7)
    assert result['explained_variance'] == pytest.approx(.75, abs=1e-6)
    assert result['explained_variance_defined']
    scaled = ppo.critic_prediction_diagnostics(values*100,targets*100,valid)
    assert scaled['raw_value_mse'] == pytest.approx(10000*2/3, rel=1e-6)
    assert scaled['explained_variance'] == pytest.approx(.75, abs=1e-6)


@pytest.mark.parametrize('mask,targets', [([False,False],[1.,2.]),([True,False],[1.,2.]),([True,True],[2.,2.])])
def test_undefined_explained_variance_is_flagged_without_nonfinite_metrics(mask,targets):
    result = ppo.critic_prediction_diagnostics(jnp.array([3.,4.]),jnp.array(targets),jnp.array(mask))
    assert not result['explained_variance_defined']
    assert result['explained_variance'] == 0.
    assert all(np.isfinite(np.asarray(x)).all() for x in result.values())


@pytest.mark.parametrize('mode', ['mixed','plant-only','fungus-only'])
def test_compiled_diagnostics_are_finite_and_do_not_count_absent_agents(mode):
    config=ppo.PPOConfig(TOTAL_TIMESTEPS=8, NUM_STEPS=2, NUM_ENVS=2,
                         NUM_MINIBATCHES=2, UPDATE_EPOCHS=2,
                         FINITE_HORIZON_RETURNS=True)
    result=jax.block_until_ready(jax.jit(ppo.make_train(_small_environment(mode),config,retain_history=False))(
        jax.random.PRNGKey(19)))
    jax.effects_barrier()
    for agent in ('plant','fungus'):
        metrics=result['metrics'][agent]
        inactive=(mode=='plant-only' and agent=='fungus') or (mode=='fungus-only' and agent=='plant')
        for field in ('clip_fraction','approx_kl_nonnegative','gradient_norm','raw_value_mse',
                      'raw_value_bias','explained_variance','skipped_minibatches','omitted_critic_samples'):
            assert np.isfinite(np.asarray(getattr(metrics,field))).all()
        assert np.all(np.asarray(metrics.clip_fraction)>=0)
        assert np.all(np.asarray(metrics.clip_fraction)<=1)
        assert np.all(np.asarray(metrics.gradient_norm)>=0)
        if inactive:
            assert np.all(np.asarray(metrics.gradient_norm)==0)
            assert np.all(np.asarray(metrics.skipped_minibatches)==1)
            assert np.all(np.asarray(metrics.omitted_critic_samples)==0)
            assert not np.any(np.asarray(metrics.explained_variance_defined))
        else:
            assert np.any(np.asarray(metrics.gradient_norm)>0)


def test_public_cli_persists_compact_diagnostics(tmp_path):
    root=Path(__file__).resolve().parents[1]
    run=tmp_path/'run'
    process=subprocess.run([sys.executable,str(root/'scripts/train_ppo.py'),
        '--finite-horizon-returns','--total-timesteps','8','--num-envs','2',
        '--num-steps','2','--episode-steps','3','--num-minibatches','1',
        '--update-epochs','1','--chunk-updates','1','--run-dir',str(run),
        '--output',str(tmp_path/'policy.msgpack')],cwd=root,capture_output=True,text=True,
        env=dict(os.environ,PYTHONPATH=str(root/'src'),JAX_PLATFORMS='cpu'))
    assert process.returncode==0,process.stdout+process.stderr
    records=[json.loads(x) for x in (run/'metrics.jsonl').read_text().splitlines()]
    assert len(records)==2
    metadata=json.loads((run/'run.json').read_text())
    assert metadata['critic_configuration']==dict(output_units='raw_returns', normalization='loss_only', clipping_units='raw_returns')
    for row in records:
        for agent in ('plant','fungus'):
            assert {'approx_kl','approx_kl_nonnegative','clip_fraction','latent_entropy',
                    'value_loss','raw_value_mse','explained_variance','explained_variance_defined',
                    'gradient_norm','skipped_minibatches','omitted_critic_samples'} <= row['metrics'][agent].keys()


def test_action_jacobian_is_parameter_independent_for_latent_ppo_ratios():
    # In the interior, det(d action / d latent) = sigmoid(trade) *
    # intensity * sigmoid(intensity_latent) * share * (1-share).
    latent=jnp.array([-.7,.3,-.2])
    def transform(x):
        return ppo.latent_to_rate_action(x[0],x[1:])
    determinant=jnp.linalg.det(jax.jacfwd(transform)(latent))
    intensity=jax.nn.softplus(latent[1]); share=jax.nn.sigmoid(latent[2])
    expected=jax.nn.sigmoid(latent[0])*intensity*jax.nn.sigmoid(latent[1])*share*(1-share)
    np.testing.assert_allclose(determinant,expected,rtol=2e-6,atol=1e-8)
    old_logp=jnp.sum(ppo.normal_log_probability(latent,jnp.zeros(3),jnp.zeros(3)))
    new_logp=jnp.sum(ppo.normal_log_probability(latent,jnp.array([.1,-.3,.2]),jnp.zeros(3)))
    physical_ratio=jnp.exp((new_logp-jnp.log(determinant))-(old_logp-jnp.log(determinant)))
    np.testing.assert_allclose(physical_ratio,jnp.exp(new_logp-old_logp),rtol=1e-6)


def test_explained_variance_does_not_hide_a_constant_value_bias():
    targets = jnp.array([1.,3.,5.])
    result = ppo.critic_prediction_diagnostics(targets+10.,targets,jnp.ones(3,dtype=bool))
    assert result['explained_variance'] == pytest.approx(1.,abs=1e-6)
    assert result['raw_value_mse'] == pytest.approx(100.,abs=1e-6)
    assert result['raw_value_bias'] == pytest.approx(10.,abs=1e-6)
    bad = ppo.critic_prediction_diagnostics(-targets,targets,jnp.ones(3,dtype=bool))
    assert bad['explained_variance'] == pytest.approx(-3.,abs=1e-6)


def test_reported_gradient_norm_matches_first_adam_moment():
    config = ppo.PPOConfig(TOTAL_TIMESTEPS=4,NUM_STEPS=2,NUM_ENVS=2,
                           NUM_MINIBATCHES=1,UPDATE_EPOCHS=1,FINITE_HORIZON_RETURNS=True)
    output = jax.block_until_ready(jax.jit(ppo.make_train(_small_environment(),config))(
        jax.random.PRNGKey(23)))
    jax.effects_barrier()
    for agent in ('plant','fungus'):
        state = output['runner_state'][0][agent]
        assert state.step == 1
        # Default Adam beta1=.9, zero initial moment: mu=.1*gradient.
        expected = ppo.optax.global_norm(state.opt_state[0].mu)/.1
        np.testing.assert_allclose(output['metrics'][agent].gradient_norm,expected,rtol=3e-6,atol=1e-6)
