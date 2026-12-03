import math

import jax
import jax.numpy as jnp
import pytest

from mycormarl.environments.base_mycor import FUNGUS, PLANT
from mycormarl.environments.policy_interval import PolicyIntervalMycorMarl
from test_stoichiometric_actions import pool_environment


@pytest.mark.parametrize("rate", [0., 2.])
def test_outgoing_trade_at_policy_interval_and_reset(rate):
    numerical = pool_environment(
        dt=.05, max_steps=2, plant=dict(initial_c_pool=1.),
        fungus=dict(initial_p_pool=1.), observe_outgoing_trade=True,
    )
    env = PolicyIntervalMycorMarl(numerical, decision_interval_days=.1, max_episode_steps=1)
    key = jax.random.PRNGKey(0)
    initial, state = env.reset(key)
    actions = {agent: jnp.array([rate, 0., 0.]) for agent in env.agents}
    observed, _, _, dones, info = env.step(key, state, actions)
    assert dones["__all__"]
    for agent in (PLANT, FUNGUS):
        assert initial[agent].shape == (6,)
        assert initial[agent][-1] == 0.
        assert observed[agent] == pytest.approx(initial[agent])
        # The fixture starts with one unit of the traded resource for each agent.
        # A constant first-order rate leaves exp(-rate * 0.1) after two substeps.
        expected = 1. - math.exp(-rate * .1)
        assert info[agent]["trade_out"][0] == pytest.approx(expected, abs=2e-6)
        assert info["transitions"][agent].final_observation[-1] == pytest.approx(
            expected / (1. + expected), abs=2e-6
        )


def test_outgoing_trade_training_checkpoint_declares_observations(tmp_path):
    from dataclasses import replace

    from mycormarl.checkpoint_evaluation import evaluate_checkpoint, evaluate_checkpoint_summary
    from mycormarl.environments.base_mycor import BaseMycorMarl
    from mycormarl.training import run_training
    from test_ppo_actor import _small_environment
    from test_training_history import config

    baseline = _small_environment()
    env = BaseMycorMarl(
        baseline.config.replace(observe_outgoing_trade=True), baseline.species
    )
    result = run_training(
        env, replace(config(), TOTAL_TIMESTEPS=2), seed=7, run_dir=tmp_path
    )
    assert result["completed_updates"] == 1
    checkpoint = tmp_path / "latest.msgpack"
    assert len(evaluate_checkpoint(checkpoint, env, episodes=1).episodes) == 1
    evaluate_checkpoint_summary(checkpoint, env, episodes=1)
    for evaluate in (evaluate_checkpoint, evaluate_checkpoint_summary):
        with pytest.raises(ValueError, match="observation contract"):
            evaluate(checkpoint, baseline, episodes=1)
