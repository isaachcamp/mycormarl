"""Critic-side observations keep local actors and the pre-reset boundary intact."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mycormarl.environments.policy_interval import PolicyIntervalMycorMarl
from test_stoichiometric_actions import pool_environment


@pytest.mark.parametrize("held", [False, True])
def test_global_snapshot_keeps_terminal_clock_separate_from_reset(held):
    base = pool_environment(dt=.05, max_steps=3 if held else 1)
    env = (PolicyIntervalMycorMarl(base, decision_interval_days=.1, max_episode_steps=2)
           if held else base)
    key = jax.random.PRNGKey(42)
    obs, state = env.reset(key)
    initial = env.get_global_obs(state, obs)
    assert initial[0] == 1
    np.testing.assert_array_equal(initial[1:6], obs["plant"])
    np.testing.assert_array_equal(initial[6:11], obs["fungus"])
    np.testing.assert_array_equal(initial[11:13], [1, 1])
    np.testing.assert_allclose(initial[13:19], np.log1p([1, 2, 1, 1, 0, 0]))
    actions = {agent: jnp.zeros(3) for agent in env.agents}
    if held:
        obs, state, _, dones, info = env.step(key, state, actions, include_global_observation=True)
        assert not dones["__all__"]
        assert float(info["final_global_observation"][0]) == pytest.approx(1 / 3)
    obs, state, _, dones, info = env.step(key, state, actions, include_global_observation=True)
    assert dones["__all__"]
    assert info["final_global_observation"][0] == 0
    assert env.get_global_obs(state, obs)[0] == 1
    assert obs["plant"].shape == (5,)


@pytest.mark.parametrize("mode", ["compact", "clock_residual", "compact_soil"])
def test_ppo_uses_shared_global_values_and_local_actions(mode):
    from dataclasses import replace

    from mycormarl.algos.ppo import PPOConfig, initialize_runner_state, make_train

    env = pool_environment(dt=.05, max_steps=2)
    key = jax.random.PRNGKey(42)
    config = PPOConfig(
        NUM_ENVS=1, NUM_STEPS=3, TOTAL_TIMESTEPS=3, NUM_MINIBATCHES=1,
        UPDATE_EPOCHS=1, FINITE_HORIZON_RETURNS=True,
    )
    local = jax.jit(make_train(env, config))(key)
    config = replace(config, CRITIC_MODE=mode)
    initial = initialize_runner_state(env, config, rng=key)
    trained = jax.jit(make_train(env, config, initial_runner_state=initial))(key, initial)
    plant, fungus = trained["trajectories"]
    np.testing.assert_array_equal(plant.critic_obs, fungus.critic_obs)
    np.testing.assert_array_equal(plant.critic_obs[0, :, 0, 0], [1, .5, 1])
    np.testing.assert_array_equal(plant.bootstrap_critic_obs[0, :, 0, 0], [.5, 0, .5])
    for agent, row, reference in zip(env.agents, (plant, fungus), local["trajectories"], strict=True):
        assert row.obs.shape[-1] == 5
        np.testing.assert_allclose(row.rate_action, reference.rate_action, rtol=4e-7)
        np.testing.assert_allclose(
            trained["targets"][agent][0, 1], row.reward[0, 1], atol=1e-7,
        )
        old_state, new_state = initial[0][agent], trained["runner_state"][0][agent]
        _, before = old_state.apply_fn(old_state.params, row.obs, row.critic_obs)
        _, after = new_state.apply_fn(new_state.params, row.obs, row.critic_obs)
        np.testing.assert_allclose(before, row.value, atol=1e-6)
        assert not np.allclose(before, after)


def test_saved_residual_critic_does_not_change_actor_evaluation(tmp_path):
    from mycormarl.algos.ppo import PPOConfig
    from mycormarl.checkpoint_evaluation import evaluate_checkpoint, evaluate_checkpoint_summary
    from mycormarl.training import run_training
    from test_ppo_actor import _small_environment

    env = _small_environment()
    config = PPOConfig(
        NUM_ENVS=1, NUM_STEPS=2, TOTAL_TIMESTEPS=2, NUM_MINIBATCHES=1,
        UPDATE_EPOCHS=1, FINITE_HORIZON_RETURNS=True, CRITIC_MODE="clock_residual",
    )
    run_training(env, config, seed=42, run_dir=tmp_path)
    checkpoint = tmp_path / "latest.msgpack"
    assert len(evaluate_checkpoint(checkpoint, env, episodes=1).episodes) == 1
    assert set(evaluate_checkpoint_summary(checkpoint, env, episodes=1)["fitness"]) == set(env.agents)


def test_local_critic_reports_errors_by_episode_quarter():
    from mycormarl.algos.ppo import PPOConfig, make_train

    env = pool_environment(dt=.05, max_steps=2)
    config = PPOConfig(
        NUM_ENVS=1, NUM_STEPS=3, TOTAL_TIMESTEPS=3, NUM_MINIBATCHES=1,
        UPDATE_EPOCHS=1, FINITE_HORIZON_RETURNS=True,
    )
    result = jax.jit(make_train(env, config))(jax.random.PRNGKey(42))
    for agent, row in zip(env.agents, result["trajectories"], strict=True):
        metrics = result["metrics"][agent].critic_by_age
        np.testing.assert_array_equal(metrics["count"][0], [2, 0, 1, 0])
        error = np.asarray(row.value[0, :, 0] - result["targets"][agent][0, :, 0])
        np.testing.assert_allclose(metrics["rmse"][0, 2], abs(error[1]), atol=1e-7)
        np.testing.assert_allclose(metrics["bias"][0, 2], error[1], atol=1e-7)
        assert metrics["target_variance"][0, 2] == 0
