"""Evaluation rejects invalid trajectories with their first failure context."""
import jax
import pytest

from mycormarl.checkpoint_evaluation import evaluate_policy_summary
from test_numerical_workflow_failures import policy
from test_stoichiometric_actions import pool_environment


@pytest.mark.parametrize('failure', ['guard','allocation'])
def test_summary_retains_first_failing_step_and_state(failure):
    settings = dict(plant=dict(biomass_cap=1.001)) if failure=='guard' else dict(allocation_max_substeps=1)
    env = pool_environment(dt=1.,max_steps=3,**settings)
    actor,parameters = policy(env)
    with pytest.raises(ValueError,match=failure) as caught:
        evaluate_policy_summary(env,parameters,episodes=1,actor=actor)
    detail = caught.value.failure
    assert detail['episode'] == 1
    assert detail['step'] == 1
    assert detail['time_days'] == pytest.approx(1.)
    assert detail['reason'] == ('biomass_guard_contact' if failure=='guard' else 'allocation_integration')
    assert {'plant_biomass_g','fungus_biomass_g','plant_c_pool','plant_p_pool',
            'fungus_c_pool','fungus_p_pool'} <= detail['state'].keys()
    assert 'step 1' in str(caught.value)
    if failure=='guard':
        assert detail['biomass_guard_contact']
        assert detail['state']['plant_biomass_g'] == pytest.approx(1.001,abs=1e-5)
    else:
        assert not detail['allocation_converged']


def test_guard_context_is_from_the_first_contact_not_the_last_scan_state():
    from mycormarl.algos.ppo import ActorCritic
    env = pool_environment(dt=1.,max_steps=4,plant=dict(biomass_cap=1.3))
    actor = ActorCritic(initial_trade=.05)
    observations,_ = env.reset(jax.random.PRNGKey(0))
    parameters={agent:actor.init(jax.random.PRNGKey(i+1),observations[agent])
                for i,agent in enumerate(env.agents)}
    with pytest.raises(ValueError,match='guard') as caught:
        evaluate_policy_summary(env,parameters,episodes=1,actor=actor)
    assert caught.value.failure['step']==2
    assert caught.value.failure['time_days']==pytest.approx(2.)
