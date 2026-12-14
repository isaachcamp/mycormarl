"""Policy history keeps current compact critic inputs and episode boundaries."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mycormarl.environments.observation_history import ObservationHistoryMycorMarl
from mycormarl.environments.base_mycor import BaseMycorMarl
from mycormarl.environments.policy_interval import PolicyIntervalMycorMarl
from mycormarl.params import EnvConfig, SpeciesParams
from mycormarl.plant.traits import PlantTraits
from mycormarl.fungus.traits import FungusTraits


def environment(steps=3, frames=3, held=False):
    base = BaseMycorMarl(EnvConfig(
        max_steps=steps * (2 if held else 1), soil_radius_cm=.2, soil_depth_cm=.2,
        radial_interval_cm=.1, depth_interval_cm=.1, observe_outgoing_trade=True,
    ), SpeciesParams(plant=PlantTraits(), fungus=FungusTraits()))
    if held:
        base = PolicyIntervalMycorMarl(base, decision_interval_days=.05, max_episode_steps=steps)
    return ObservationHistoryMycorMarl(base, frames=frames)


@pytest.mark.parametrize('held', [False, True])
def test_history_orders_three_frames_and_preserves_terminal_bootstrap(held):
    env = environment(held=held)
    key = jax.random.PRNGKey(3)
    obs, state = env.reset(key)
    initial = obs
    actions = {a: jnp.ones(3) * .1 for a in env.agents}
    for step in range(3):
        previous = obs
        obs, state, _, done, info = env.step(key, state, actions, include_global_observation=True)
        terminal = {a: t.final_observation for a, t in info['transitions'].items()}
        for agent in env.agents:
            np.testing.assert_array_equal(terminal[agent][6:], previous[agent][:12])
            if step < 2:
                np.testing.assert_array_equal(obs[agent], terminal[agent])
            else:
                np.testing.assert_array_equal(obs[agent], initial[agent])
        assert bool(done['__all__']) == (step == 2)
        assert info['final_global_observation'].shape == (21,)
    assert env.get_global_obs(state, obs)[0] == 1
    assert info['final_global_observation'][0] == 0


def test_current_critic_ignores_history_and_single_frame_matches_base():
    env = environment(frames=1)
    key = jax.random.PRNGKey(3)
    obs, state = env.reset(key)
    reference_obs, reference_state = env.base.reset(key)
    actions = {a: jnp.ones(3) * .1 for a in env.agents}
    for _ in range(4):
        obs, state, rewards, done, info = env.step(key, state, actions, include_global_observation=True)
        ref, reference_state, rr, rd, ri = env.base.step(key, reference_state, actions, include_global_observation=True)
        for actual, expected in zip(jax.tree.leaves((obs, state.base, rewards, done, info)),
                                    jax.tree.leaves((ref, reference_state, rr, rd, ri)), strict=True):
            np.testing.assert_array_equal(actual, expected)
    env = environment()
    obs, state = env.reset(key)
    changed = {a: x.at[6:].set(123) for a, x in obs.items()}
    for include_soil in (False, True):
        np.testing.assert_array_equal(env.get_global_obs(state, obs, include_soil=include_soil),
                                      env.get_global_obs(state, changed, include_soil=include_soil))


@pytest.mark.parametrize('frames', [True, 0, -1, 1.5])
def test_history_requires_positive_integral_frames(frames):
    with pytest.raises(ValueError, match='positive integer'):
        environment(frames=frames)


def test_wrapper_preserves_environment_lookup_api():
    env = environment()
    obs, state = env.reset(jax.random.PRNGKey(2))
    assert env.agent_classes == env.base.agent_classes
    for agent in env.agents:
        assert env.observation_space(agent).shape == (18,)
        assert env.action_space(agent) is env.base.action_space(agent)
        np.testing.assert_array_equal(env.get_obs(state)[agent], obs[agent])
