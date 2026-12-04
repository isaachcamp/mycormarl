"""Physical-time initialization and exact-zero learned trade contracts."""

import math

import jax
import jax.numpy as jnp
import pytest

from mycormarl.algos.ppo import ActorCritic, PPOConfig, initialize_runner_state
from mycormarl.environments.base_mycor import PLANT, FUNGUS
from mycormarl.policy_actions import trade_latent_to_rate
from test_stoichiometric_actions import pool_environment


@pytest.mark.parametrize("trade_only", [False, True])
@pytest.mark.parametrize("dt", [.025, .05])
def test_default_initialization_preserves_historical_fixed_interval_fractions(dt, trade_only):
    config = PPOConfig(TRADE_ONLY=trade_only, NUM_ENVS=1)
    env = pool_environment(dt=dt)
    states, _, observations, _ = initialize_runner_state(
        env, config, rng=jax.random.PRNGKey(1)
    )
    for agent, fraction in ((PLANT, .05), (FUNGUS, .75)):
        policy, _ = states[agent].apply_fn(states[agent].params, observations[agent])
        rate = trade_latent_to_rate(policy.trade_loc, config.TRADE_THRESHOLD)
        assert float(rate[0]) == pytest.approx(-math.log1p(-fraction)/.025, rel=2e-6)
        assert float(-jnp.expm1(-rate[0]*.025)) == pytest.approx(fraction, rel=2e-6)


def test_physical_initial_rate_overrides_remain_explicit():
    config = PPOConfig(PLANT_INITIAL_TRADE=.3, FUNGUS_INITIAL_TRADE=4., NUM_ENVS=1)
    env = pool_environment(dt=.1)
    states, _, observations, _ = initialize_runner_state(env, config, rng=jax.random.PRNGKey(2))
    for agent, expected in ((PLANT, .3), (FUNGUS, 4.)):
        policy, _ = states[agent].apply_fn(states[agent].params, observations[agent])
        assert float(trade_latent_to_rate(policy.trade_loc, config.TRADE_THRESHOLD)[0]) == pytest.approx(expected, rel=2e-6)


@pytest.mark.parametrize("substeps", [1, 2])
def test_corrected_rates_transfer_declared_fractions_in_isolated_environment(substeps):
    config = PPOConfig()
    env = pool_environment(dt=.025/substeps, fungus=dict(initial_c_pool=1., initial_p_pool=2.))
    _, state = env.reset(jax.random.PRNGKey(0))
    actions = {PLANT: jnp.array([config.PLANT_INITIAL_TRADE,0.,0.]),
               FUNGUS: jnp.array([config.FUNGUS_INITIAL_TRADE,0.,0.])}
    for step in range(substeps):
        _, state, _, _, info = env.step_env(jax.random.PRNGKey(step+1), state, actions)
        assert bool(info[PLANT]['allocation_converged'])
    assert float(state.plant_c_pool[0]) == pytest.approx(2.*.95, abs=2e-6)
    assert float(state.fungus_p_pool[0]) == pytest.approx(2.*.25, abs=2e-6)
    assert float(state.fungus_c_pool[0]) == pytest.approx(1.+2.*.05, abs=2e-6)
    assert float(state.plant_p_pool[0]) == pytest.approx(1.+2.*.75, abs=2e-6)
