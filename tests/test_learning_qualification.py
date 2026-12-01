"""A policy is qualified only after matched-stock, matched-cadence refinement checks."""
import jax
import pytest

from mycormarl.environments.base_mycor import BaseMycorMarl
from mycormarl.params import EnvConfig,SpeciesParams
from mycormarl.plant.traits import PlantTraits
from mycormarl.fungus.traits import FungusTraits
from mycormarl.algos.ppo import ActorCritic
from test_checkpoint_evaluation import _parameters


def environment():
    return BaseMycorMarl(EnvConfig(max_steps=4,dt=.025,soil_radius_cm=.2,soil_depth_cm=.2,
                                  radial_interval_cm=.1,depth_interval_cm=.1),SpeciesParams(
        plant=PlantTraits(initial_c_pool=.01,initial_p_pool=.01,kappa_c=0.,kappa_p=0.,kleaf=0.,jmax=0.),
        fungus=FungusTraits(initial_c_pool=.01,initial_p_pool=.01,kappa_c=0.,kappa_p=0.,jmax=0.)))


def test_static_reference_sets_constant_share_without_changing_input_parameters():
    import jax.numpy as jnp
    import numpy as np
    from mycormarl.learning_qualification import reproduction_heavy_reference
    env=environment();parameters=_parameters(env)
    before=jax.tree.map(lambda x:np.array(x,copy=True),parameters)
    static=reproduction_heavy_reference(parameters)
    for original,copied in zip(jax.tree.leaves(parameters),jax.tree.leaves(before),strict=True):
        np.testing.assert_array_equal(original,copied)
    actor=ActorCritic()
    for agent in ('plant','fungus'):
        for obs in (jnp.zeros((1,5)),jnp.ones((1,5))):
            original,_=actor.apply(parameters[agent],obs)
            actual,_=actor.apply(static[agent],obs)
            np.testing.assert_array_equal(actual.trade_loc,original.trade_loc)
            assert float(jax.nn.softplus(actual.biological_rate_loc[0,0]))==pytest.approx(float(jnp.log(2.)))
            assert float(jax.nn.sigmoid(actual.biological_rate_loc[0,1]))==pytest.approx(.99)


def test_qualification_checks_space_time_and_combined_refinements():
    from mycormarl.learning_qualification import qualify_policy
    env=environment()
    progress=[]
    result=qualify_policy(env,_parameters(env),actor=ActorCritic(),seed=5,
                          on_progress=lambda stage,report:progress.append((stage,report)))
    assert result['status']=='qualified'
    assert [stage for stage,_ in progress]==['base','space','time','space_time']
    assert progress[0][1]['status']=='passed_numerical_checks'
    assert all(report['wall_seconds']>=0 for _,report in progress)
    assert all(report['passes'] for _,report in progress[1:])
    assert set(result['refinements'])=={'space','time','space_time'}
    assert all(row['passes'] for row in result['refinements'].values())
    for name,row in result['refinements'].items():
        assert row['summary']['episodes'][0]['duration_days']==pytest.approx(.1)
        assert row['decision_interval_days']==.025
        assert row['environment']['dt']==(.025 if name=='space' else .0125)
        assert row['summary']['episodes'][0]['phosphorus_account']['initial_total_mg']==pytest.approx(
            result['summary']['episodes'][0]['phosphorus_account']['initial_total_mg'],rel=1e-6)


def test_disabling_refinement_is_explicitly_not_a_qualified_baseline():
    from mycormarl.learning_qualification import qualify_policy
    env=environment()
    result=qualify_policy(env,_parameters(env),actor=ActorCritic(),seed=5,refine=False)
    assert result['status']=='development_only'
    assert result['refinements']=={}


def test_initial_stock_resolution_freezes_maintenance_derived_pools():
    from mycormarl.learning_qualification import freeze_initial_stocks
    base=environment()
    species=base.species.replace(plant=base.species.plant.replace(initial_c_pool=None,kappa_c=.01))
    env=BaseMycorMarl(base.config,species)
    frozen=freeze_initial_stocks(env)
    _,original=env.reset(jax.random.PRNGKey(0)); _,resolved=frozen.reset(jax.random.PRNGKey(0))
    assert frozen.species.plant.initial_c_pool==pytest.approx(float(original.plant_c_pool[0]))
    assert float(resolved.plant_c_pool[0])==float(original.plant_c_pool[0])


def test_episode_disagreements_cannot_cancel_in_the_mean():
    import copy
    from mycormarl.learning_qualification import compare_policy_endpoints
    from mycormarl.checkpoint_evaluation import evaluate_policy_summary
    env=environment()
    source=evaluate_policy_summary(env,_parameters(env),episodes=2,seed=5)
    candidate=copy.deepcopy(source);reference=copy.deepcopy(source)
    for episode in reference['episodes']:
        episode['fitness']['plant']=1.
    candidate['episodes'][0]['fitness']['plant']=.9
    candidate['episodes'][1]['fitness']['plant']=1.1
    comparison=compare_policy_endpoints(candidate,reference)
    assert not comparison['passes']
    assert comparison['maximum_relative_change']==pytest.approx(.1)


def test_unsupported_environment_is_rejected_instead_of_replacing_its_physics():
    from mycormarl.learning_qualification import freeze_initial_stocks,qualify_policy
    class DifferentPhysics(BaseMycorMarl):
        pass
    base=environment();subclass=DifferentPhysics(base.config,base.species)
    with pytest.raises(TypeError,match='canonical'):
        freeze_initial_stocks(subclass)
    with pytest.raises(TypeError,match='bare'):
        qualify_policy(subclass,_parameters(subclass),actor=ActorCritic(),seed=5)
