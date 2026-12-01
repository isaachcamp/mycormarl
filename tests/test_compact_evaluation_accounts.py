"""Compact evaluations preserve lifetimes and independently recomputable P accounts."""
import jax
import pytest

from mycormarl.checkpoint_evaluation import evaluate_policy_summary,evaluate_policy_parameters
from mycormarl.environments.base_mycor import BaseMycorMarl
from mycormarl.params import EnvConfig,SpeciesParams
from mycormarl.plant.traits import PlantTraits
from mycormarl.fungus.traits import FungusTraits
from mycormarl.soil.phosphate_units import MICROMOL_P_TO_MG_P
from test_checkpoint_evaluation import _parameters


def environment(mode='mixed',death=False):
    return BaseMycorMarl(EnvConfig(max_steps=3,dt=.05,soil_radius_cm=.2,soil_depth_cm=.2,
                                  radial_interval_cm=.1,depth_interval_cm=.1,consumer_mode=mode),
        SpeciesParams(plant=PlantTraits(kappa_c=0.,kappa_p=0.),
                      fungus=FungusTraits(initial_c_pool=0.,kappa_c=100. if death else 0.,kappa_p=0.)))


def accounted(snapshot,species):
    total=snapshot['soil_inventory_micromol']*MICROMOL_P_TO_MG_P
    total+=sum(snapshot['loss_counters'].values())
    for agent in ('plant','fungus'):
        total+=snapshot['pools'][agent]['phosphorus']
        total+=snapshot['raw_biomass'][agent]*getattr(species,agent).gamma_p
    return total


@pytest.mark.parametrize('mode,death',[('mixed',False),('plant-only',False),('mixed',True)])
def test_compact_accounts_and_survival_match_full_trace(mode,death):
    env=environment(mode,death);parameters=_parameters(env)
    full=evaluate_policy_parameters(env,parameters,episodes=1,seed=7).episodes[0]
    compact=evaluate_policy_summary(env,parameters,episodes=1,seed=7)
    episode,=compact['episodes']
    assert episode['duration_days']==pytest.approx(full.summary['duration_days'])
    assert episode['phosphorus_account']['initial_total_mg']==pytest.approx(accounted(full.initial_state,env.species),rel=1e-6)
    assert episode['phosphorus_account']['final_total_mg']==pytest.approx(accounted(full.trace[-1]['state'],env.species),rel=1e-6)
    assert episode['phosphorus_account']['relative_error']<=1e-5
    for stage in ('initial','final'):
        assert sum(episode['phosphorus_account'][f'{stage}_components_mg'].values())==pytest.approx(episode['phosphorus_account'][f'{stage}_total_mg'],rel=1e-7)
    assert compact['qualification']['endpoint_phosphorus_balance_passes']
    for agent in ('plant','fungus'):
        life=episode['survival'][agent]
        assert episode['fitness'][agent]==pytest.approx(full.summary['cumulative_reproductive_fitness'][agent],rel=1e-6,abs=1e-10)
        assert life['biologically_terminated']==full.summary['biologically_terminated'][agent]
        expected_time=sum(.05 for row in full.trace if row['operational_at_start'][agent])
        assert life['observed_lifetime_days']==pytest.approx(expected_time)
        if mode=='plant-only' and agent=='fungus':
            assert not life['present_at_reset']
            assert life['termination_time_days'] is None
            assert compact['survival_fraction'][agent] is None
        elif death and agent=='fungus':
            assert life['termination_time_days']==pytest.approx(.05)
            assert not life['alive_at_end']
            assert compact['survival_fraction'][agent]==0.
        else:
            assert life['alive_at_end']
            assert life['termination_time_days'] is None
            assert compact['survival_fraction'][agent]==1.


def test_compact_evaluation_rejects_an_unaccounted_phosphorus_source():
    class LeakingEnvironment(BaseMycorMarl):
        def step_env(self,key,state,actions):
            obs,state,rewards,dones,infos=super().step_env(key,state,actions)
            return obs,state.replace(plant_p_pool=state.plant_p_pool+.01),rewards,dones,infos
    base=environment();env=LeakingEnvironment(base.config,base.species)
    with pytest.raises(ValueError,match='phosphorus') as caught:
        evaluate_policy_summary(env,_parameters(env),episodes=1)
    assert caught.value.failure['reason']=='phosphorus_balance'
    assert caught.value.failure['measurement']=='endpoint_only'


def test_compact_lifetime_uses_physical_time_for_a_short_held_interval():
    from mycormarl.environments.policy_interval import PolicyIntervalMycorMarl
    env=PolicyIntervalMycorMarl(environment(),decision_interval_days=.1,max_episode_steps=2)
    result=evaluate_policy_summary(env,_parameters(env),episodes=1)
    episode,=result['episodes']
    assert episode['duration_days']==pytest.approx(.15)
    for life in episode['survival'].values():
        assert life['observed_lifetime_days']==pytest.approx(.15)


def test_terminal_padding_freezes_state_and_preserves_sampled_episode_rng():
    base=environment()
    env=BaseMycorMarl(base.config,SpeciesParams(
        plant=PlantTraits(initial_c_pool=0.,kappa_c=100.,kappa_p=0.),
        fungus=FungusTraits(initial_c_pool=0.,kappa_c=100.,kappa_p=0.)))
    parameters=_parameters(env)
    full=evaluate_policy_parameters(env,parameters,episodes=2,protocol='sampled-policy',seed=11)
    summary=evaluate_policy_summary(env,parameters,episodes=2,protocol='sampled-policy',seed=11)
    for actual,expected in zip(summary['episodes'],full.episodes,strict=True):
        assert actual['steps']==1
        assert actual['numerical_steps']==1
        assert actual['duration_days']==pytest.approx(.05)
        for agent in ('plant','fungus'):
            assert actual['actions'][agent]==pytest.approx(expected.trace[0]['actions'][agent],rel=1e-6)
            assert actual['final_raw_biomass'][agent]==pytest.approx(expected.summary['final_raw_biomass'][agent])
            assert actual['survival'][agent]['termination_time_days']==pytest.approx(.05)


@pytest.mark.parametrize('invalid', ['nonfinite','negative'])
def test_compact_evaluation_rejects_invalid_endpoint_stocks(invalid):
    import jax.numpy as jnp
    class InvalidEnvironment(BaseMycorMarl):
        def step_env(self,key,state,actions):
            obs,state,rewards,dones,infos=super().step_env(key,state,actions)
            value=jnp.nan if invalid=='nonfinite' else -1.
            return obs,state.replace(plant_p_pool=jnp.full_like(state.plant_p_pool,value)),rewards,dones,infos
    base=environment();env=InvalidEnvironment(base.config.replace(max_steps=1),base.species)
    with pytest.raises(ValueError) as caught:
        evaluate_policy_summary(env,_parameters(env),episodes=1)
    assert caught.value.failure['reason']==('nonfinite_output' if invalid=='nonfinite' else 'negative_stock')
    assert caught.value.failure['measurement']=='endpoint_only'
