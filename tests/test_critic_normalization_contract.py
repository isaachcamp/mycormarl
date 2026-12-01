"""Raw return predictions must not change when only loss statistics change."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mycormarl.algos import ppo
from test_ppo_actor import _small_environment


@pytest.mark.parametrize('normalise', [True,False])
def test_zero_lr_predictions_match_raw_head_across_statistics_updates(normalise):
    config=ppo.PPOConfig(TOTAL_TIMESTEPS=8,NUM_STEPS=2,NUM_ENVS=1,
                         NUM_MINIBATCHES=1,UPDATE_EPOCHS=1,LR=0.,
                         FINITE_HORIZON_RETURNS=True,NORMALIZE_CRITIC_TARGETS=normalise)
    output=jax.block_until_ready(jax.jit(ppo.make_train(_small_environment(),config))(
        jax.random.PRNGKey(19)))
    jax.effects_barrier()
    for agent,trajectory in zip(('plant','fungus'),output['trajectories'],strict=True):
        state=output['runner_state'][0][agent]
        _,raw_head=state.apply_fn(state.params,trajectory.obs)
        np.testing.assert_allclose(trajectory.value,raw_head,rtol=1e-6,atol=1e-7)
        assert state.critic_normalizer.count==8
        # Each rollout starts from the same reset state; statistics evolve,
        # but these raw predictions must stay fixed without parameter learning.
        np.testing.assert_allclose(trajectory.obs[:,0,0],np.broadcast_to(trajectory.obs[0,0,0],trajectory.obs[:,0,0].shape),rtol=0,atol=0)
        np.testing.assert_allclose(trajectory.value[:,0,0],np.broadcast_to(trajectory.value[0,0,0],trajectory.value[:,0,0].shape),rtol=1e-6,atol=1e-7)


def test_loss_normalization_does_not_change_zero_lr_gae_or_targets():
    config=ppo.PPOConfig(TOTAL_TIMESTEPS=8,NUM_STEPS=2,NUM_ENVS=1,
                         NUM_MINIBATCHES=1,UPDATE_EPOCHS=1,LR=0.,FINITE_HORIZON_RETURNS=True)
    results=[]
    for normalise in (False,True):
        results.append(jax.block_until_ready(jax.jit(ppo.make_train(
            _small_environment(),replace(config,NORMALIZE_CRITIC_TARGETS=normalise)))(
                jax.random.PRNGKey(23))))
    jax.effects_barrier()
    for field in ('advantages','targets'):
        for agent in ('plant','fungus'):
            np.testing.assert_allclose(results[0][field][agent],results[1][field][agent],rtol=1e-6,atol=1e-7)


def test_value_clipping_uses_raw_return_units_before_loss_scaling():
    # Clipped predictions 1.5,3.5 have errors -2.5,-2.5 and dominate raw
    # predictions 3,5 with errors -1,-1. Loss=.5*6.25=3.125.
    raw=jnp.array([3.,5.,1000.]);old=jnp.array([1.,3.,-1000.]);targets=jnp.array([4.,6.,0.])
    valid=jnp.array([True,True,False])
    normalizer=ppo.CriticNormalizer(count=jnp.array(2.),mean=jnp.array(7.),mean_square=jnp.array(53.))
    loss=ppo.clipped_value_loss(raw,old,targets,valid,.5,normalizer,True)
    assert loss==pytest.approx(3.125/4,rel=1e-6)
    unscaled=ppo.clipped_value_loss(raw,old,targets,valid,.5,normalizer,False)
    assert unscaled==pytest.approx(3.125,rel=1e-6)
    # Changing the centering mean cannot change this loss.
    shifted=normalizer.replace(mean=jnp.array(0.),mean_square=jnp.array(4.))
    assert ppo.clipped_value_loss(raw,old,targets,valid,.5,shifted,True)==pytest.approx(float(loss),rel=1e-6)
    assert ppo.clipped_value_loss(raw,old,targets,jnp.zeros(3,dtype=bool),.5,normalizer,True)==0.


def test_normalized_value_loss_gradient_and_reward_unit_scaling():
    old = jnp.array([1.,3.]); targets = jnp.array([4.,6.]); valid = jnp.ones(2,dtype=bool)
    norm = ppo.CriticNormalizer(count=jnp.array(2.),mean=jnp.array(7.),mean_square=jnp.array(53.))
    def loss(values):
        return ppo.clipped_value_loss(values,old,targets,valid,.5,norm,True)
    # Inside the clip window, d(.5*mean((v-y)^2)/4)/dv=(v-y)/8.
    np.testing.assert_allclose(jax.grad(loss)(jnp.array([1.2,3.2])),jnp.array([-.35,-.35]),rtol=1e-6,atol=1e-7)
    # Beyond the window the clipped branch dominates, so its derivative is zero.
    np.testing.assert_array_equal(jax.grad(loss)(jnp.array([3.,5.])),jnp.zeros(2))
    norm_scaled = norm.replace(mean=norm.mean*100,mean_square=norm.mean_square*10000)
    scaled = ppo.clipped_value_loss(jnp.array([3.,5.])*100,old*100,targets*100,valid,50.,norm_scaled,True)
    np.testing.assert_allclose(scaled,loss(jnp.array([3.,5.])),rtol=1e-6,atol=1e-7)
