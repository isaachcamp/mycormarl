"""Exact cessation, shared evaluation mapping, and PPO learning at zero."""

import math
from dataclasses import replace

from flax import serialization
import jax
import jax.numpy as jnp
import pytest

from mycormarl.algos.ppo import (
    ActorCritic, PPOConfig, initialize_runner_state, latent_to_rate_action, make_train,
)
from mycormarl.checkpoint_evaluation import policy_actions
from mycormarl.environments.base_mycor import BaseMycorMarl, PLANT, FUNGUS
from mycormarl.policy_actions import trade_latent_to_rate
from mycormarl.policy_artifacts import load_policy_artifact, save_policy_artifact
from mycormarl.fungus.traits import FungusTraits
from test_stoichiometric_actions import pool_environment


@pytest.mark.parametrize("trade_only", [False, True])
@pytest.mark.parametrize("threshold", [.000001, .01, .2, .68002, math.log(2), 1., 10., 100.])
def test_zero_initial_rate_is_exact_in_float32_actor_and_evaluation(trade_only, threshold):
    actor = ActorCritic(initial_trade=0., trade_only=trade_only,
                        trade_threshold=threshold)
    observations = {a: jnp.zeros((2, 6)) for a in (PLANT, FUNGUS)}
    parameters = {a: actor.init(jax.random.PRNGKey(i), observations[a])
                  for i, a in enumerate(observations)}
    actions, _ = jax.jit(lambda params: policy_actions(
        actor, params, observations, "latent-location", jax.random.PRNGKey(9)
    ))(parameters)
    for agent in observations:
        policy, _ = actor.apply(parameters[agent], observations[agent])
        assert jnp.array_equal(trade_latent_to_rate(policy.trade_loc, threshold),
                               jnp.zeros(2))
        assert jnp.array_equal(actions[agent][..., 0], jnp.zeros(2))


def test_threshold_has_exact_zero_region_continuous_onset_and_legacy_limit():
    tau = .01
    boundary = math.log(math.expm1(tau))
    latents = jnp.array([-20., boundary-.001, boundary+.001, 0., 10.])
    rates = jax.jit(lambda z: trade_latent_to_rate(z, tau))(latents)
    assert rates[:2].tolist() == [0., 0.]
    assert 0. < float(rates[2]) < 1.1e-5
    assert jnp.all(jnp.diff(rates) >= 0.)
    assert jnp.allclose(trade_latent_to_rate(latents, 0.), jax.nn.softplus(latents))


@pytest.mark.parametrize("tau", [-.01, math.inf, math.nan])
def test_invalid_thresholds_fail_before_training_or_actor_use(tau):
    with pytest.raises(ValueError, match="threshold"):
        PPOConfig(TRADE_THRESHOLD=tau)
    with pytest.raises(ValueError, match="threshold"):
        ActorCritic(trade_threshold=tau).init(jax.random.PRNGKey(0), jnp.zeros(5))


@pytest.mark.parametrize("trade_only", [False, True])
@pytest.mark.parametrize("protocol", ["latent-location", "sampled-policy"])
def test_policy_evaluation_executes_the_same_thresholded_mapping(trade_only, protocol):
    actor = ActorCritic(trade_only=trade_only, trade_threshold=.2, initial_trade=.1)
    obs = {a: jnp.zeros(5) for a in (PLANT, FUNGUS)}
    params = {a: actor.init(jax.random.PRNGKey(i), obs[a]) for i,a in enumerate(obs)}
    key = jax.random.PRNGKey(33)
    actions, _ = policy_actions(actor, params, obs, protocol, key)
    for agent in obs:
        policy, _ = actor.apply(params[agent], obs[agent])
        trade = policy.trade_loc
        biology = policy.biological_rate_loc
        if protocol == "sampled-policy":
            key, tk, bk = jax.random.split(key, 3)
            trade += jnp.exp(policy.trade_log_std)*jax.random.normal(tk, trade.shape)
            if not trade_only:
                biology += jnp.exp(policy.biological_rate_log_std)*jax.random.normal(bk, biology.shape)
        assert float(actions[agent][0]) == pytest.approx(float(trade_latent_to_rate(trade, .2)), abs=1e-7)
        if not trade_only:
            assert jnp.allclose(actions[agent], latent_to_rate_action(trade, biology, trade_threshold=.2))


@pytest.mark.parametrize("plant_zero,fungus_zero", [(True,False),(False,True),(True,True)])
def test_independent_cessation_conserves_resources_and_retains_fungal_biology(plant_zero, fungus_zero):
    env = pool_environment(dt=.025, fungus=dict(initial_c_pool=1., initial_p_pool=2., kappa_c=.01))
    _, state = env.reset(jax.random.PRNGKey(0))
    rates = {PLANT: 0. if plant_zero else 2., FUNGUS: 0. if fungus_zero else 3.}
    actions = {a: jnp.array([rate, 0., 0.]) for a,rate in rates.items()}
    _, final, _, _, info = env.step_env(jax.random.PRNGKey(1), state, actions)
    assert not bool(final.fungus_dead[0])
    assert float(info[FUNGUS]['maint_c_used'][0]) > 0.
    assert float(info[FUNGUS]['trade_out'][0]) == (0. if fungus_zero else pytest.approx(float(info[PLANT]['trade_in'][0])))
    assert float(info[PLANT]['trade_out'][0]) == (0. if plant_zero else pytest.approx(float(info[FUNGUS]['trade_in'][0])))
    for agent, zero in ((PLANT, plant_zero),(FUNGUS, fungus_zero)):
        outgoing = float(info[agent]['trade_out'][0])
        if zero:
            assert outgoing == 0.
        else:
            assert outgoing > 0.
    initial_c = float(state.plant_c_pool[0]+state.fungus_c_pool[0])
    final_c = float(final.plant_c_pool[0]+final.fungus_c_pool[0])
    assert final_c + float(info[FUNGUS]['maint_c_used'][0]) == pytest.approx(initial_c, abs=1e-6)
    assert float(final.plant_p_pool[0]+final.fungus_p_pool[0]) == pytest.approx(3., abs=1e-6)


def test_zero_exchange_keeps_established_fungal_soil_uptake():
    env = pool_environment(dt=.025,
                           fungus=dict(initial_c_pool=1., initial_p_pool=2.,
                                       jmax=FungusTraits().jmax))
    env = BaseMycorMarl(replace(env.config, initial_solution_p_um=1.), env.species)
    _, state = env.reset(jax.random.PRNGKey(0))
    outcomes = []
    for rate in (0., 2.):
        actions = {a:jnp.array([rate,0.,0.]) for a in (PLANT,FUNGUS)}
        _, final, _, _, info = env.step_env(jax.random.PRNGKey(1),state,actions)
        assert not bool(final.fungus_dead[0])
        assert jnp.array_equal(final.fungus_biomass,state.fungus_biomass)
        assert float(info[FUNGUS]['direct_p_uptake_mg'][0]) > 0.
        outcomes.append(final.soil_labile_p)
    # Pool-difference uptake diagnostics lose low bits when adding tiny uptake
    # to different float32 stocks. Compare the actual soil inventories instead.
    assert jnp.array_equal(outcomes[0],outcomes[1])


@pytest.mark.parametrize("trade_only", [False, True])
@pytest.mark.parametrize("initial_rate", [0., .000001])
def test_chosen_zero_actions_remain_in_ppo_updates_and_resume_with_contract(trade_only, initial_rate):
    env = pool_environment(dt=.025, max_steps=2, fungus=dict(initial_c_pool=1., initial_p_pool=2.))
    cfg = PPOConfig(TOTAL_TIMESTEPS=8, RUN_TIMESTEPS=4, NUM_STEPS=2, NUM_ENVS=2,
                    NUM_MINIBATCHES=1, UPDATE_EPOCHS=1, FINITE_HORIZON_RETURNS=True,
                    PLANT_INITIAL_TRADE=initial_rate, FUNGUS_INITIAL_TRADE=initial_rate,
                    TRADE_THRESHOLD=.01, TRADE_ONLY=trade_only)
    initial = initialize_runner_state(env, cfg, rng=jax.random.PRNGKey(5))
    result = jax.jit(make_train(env,cfg,initial_runner_state=initial))(jax.random.PRNGKey(5))
    for agent, trajectory in zip((PLANT,FUNGUS), result['trajectories']):
        zero = trajectory.rate_action[...,0] == 0.
        assert bool(jnp.any(zero))
        assert bool(jnp.all(trajectory.trade_actor_valid[zero]))
        assert bool(jnp.all(jnp.isfinite(trajectory.trade_log_probability)))
        before = initial[0][agent].params['params']['trade_head']['bias']
        after = result['runner_state'][0][agent].params['params']['trade_head']['bias']
        assert not jnp.array_equal(before,after)
        assert bool(jnp.all(jnp.isfinite(result['metrics'][agent].total_loss)))
    # Round-trip the actual optimizer/environment/RNG state, not only weights.
    restored = serialization.from_bytes(initial, serialization.to_bytes(result['runner_state']))
    resumed = jax.jit(make_train(env,cfg,initial_runner_state=restored))(jax.random.PRNGKey(5))
    assert int(resumed['runner_state'][0][PLANT].step) == 2
    bad = replace(cfg, TRADE_THRESHOLD=.02)
    with pytest.raises(Exception, match="trade.*contract"):
        rejected = jax.jit(make_train(env,bad,initial_runner_state=restored))(jax.random.PRNGKey(5))
        jax.block_until_ready(rejected)


@pytest.mark.parametrize("trade_only", [False, True])
@pytest.mark.parametrize("initial_rate", [0., .1])
def test_saved_policy_reconstructs_identical_actions_in_both_protocols(tmp_path, trade_only, initial_rate):
    cfg = PPOConfig(TRADE_ONLY=trade_only, TRADE_THRESHOLD=.2,
                    PLANT_INITIAL_TRADE=initial_rate, FUNGUS_INITIAL_TRADE=initial_rate)
    actor = ActorCritic(**cfg.actor_configuration(), initial_trade=initial_rate)
    observations = {a:jnp.zeros(5) for a in (PLANT,FUNGUS)}
    parameters = {a:actor.init(jax.random.PRNGKey(i), observations[a]) for i,a in enumerate(observations)}
    path = tmp_path / 'policies.msgpack'
    save_policy_artifact(path, parameters, consumer_mode='mixed', ppo_config=cfg)
    loaded = load_policy_artifact(path)
    for protocol in ('latent-location','sampled-policy'):
        expected, _ = policy_actions(actor,parameters,observations,protocol,jax.random.PRNGKey(8))
        actual, _ = policy_actions(loaded.actor(),loaded.parameters,observations,protocol,jax.random.PRNGKey(8))
        for agent in observations:
            assert jnp.array_equal(actual[agent],expected[agent])
