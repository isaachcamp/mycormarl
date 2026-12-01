"""Matched-stock endpoint qualification for a frozen learned policy."""
from dataclasses import asdict
import math
import time

import jax

from mycormarl.checkpoint_evaluation import EvaluationNumericalError,evaluate_policy_summary
from mycormarl.environments.base_mycor import BaseMycorMarl
from mycormarl.environments.policy_interval import PolicyIntervalMycorMarl
from mycormarl.soil.phosphate_qualification import reference_relative_change

_REFINEMENT_ENVIRONMENTS = {}


def reproduction_heavy_reference(initial_parameters):
    """Copy initialized policies and set constant ln(2) intensity / .99 share."""
    import jax.numpy as jnp
    from flax.core import unfreeze
    static={agent:unfreeze(params) for agent,params in initial_parameters.items()}
    for params in static.values():
        head=params['params']['biological_rate_head']
        head['kernel']=jnp.zeros_like(head['kernel'])
        head['bias']=jnp.asarray([0.,math.log(.99/.01)],dtype=head['bias'].dtype)
    return static


def freeze_initial_stocks(environment):
    """Resolve maintenance-derived free pools once at the baseline timestep.

    Halving numerical dt must not halve the physical initial resource stocks.
    Explicit stocks also preserve inactive-agent reset semantics.
    """
    if type(environment) is not BaseMycorMarl:
        raise TypeError('stock resolution requires the canonical numerical environment')
    if all(getattr(getattr(environment.species,a),f'initial_{resource}_pool') is not None
           for a in ('plant','fungus') for resource in ('c','p')):
        return environment
    _,state=environment.reset(jax.random.PRNGKey(0))
    species=environment.species.replace(**{
        a:getattr(environment.species,a).replace(
            initial_c_pool=float(getattr(state,f'{a}_c_pool')[0]),
            initial_p_pool=float(getattr(state,f'{a}_p_pool')[0]))
        for a in ('plant','fungus')})
    return BaseMycorMarl(environment.config,species)


def _refinements(environment):
    if environment in _REFINEMENT_ENVIRONMENTS:
        return _REFINEMENT_ENVIRONMENTS[environment]
    configurations={}
    for name,space,time in (('space',True,False),('time',False,True),('space_time',True,True)):
        config=environment.config.replace(
            radial_interval_cm=environment.config.radial_interval_cm/(2 if space else 1),
            depth_interval_cm=environment.config.depth_interval_cm/(2 if space else 1),
            dt=environment.config.dt/(2 if time else 1),
            max_steps=environment.config.max_steps*(2 if time else 1))
        numerical=BaseMycorMarl(config,environment.species)
        # This is offline numerical qualification, not a training clock option.
        evaluation=(PolicyIntervalMycorMarl(numerical,decision_interval_days=environment.config.dt,
                    max_episode_steps=environment.max_episode_steps) if time else numerical)
        configurations[name]=evaluation
    _REFINEMENT_ENVIRONMENTS[environment]=configurations
    return configurations


def _endpoint_metrics(summary):
    metrics={}
    for index,episode in enumerate(summary['episodes']):
        for agent in ('plant','fungus'):
            prefix=f'episode-{index}/{agent}'
            metrics[f'{prefix}_fitness']=episode['fitness'][agent]
            metrics[f'{prefix}_living_biomass']=episode['final_living_biomass'][agent]
            metrics[f'{prefix}_raw_biomass']=episode['final_raw_biomass'][agent]
            for resource in ('carbon','phosphorus'):
                metrics[f'{prefix}_{resource}_pool']=episode['final_state']['pools'][agent][resource]
            metrics[f'{prefix}_lifetime_days']=episode['survival'][agent]['observed_lifetime_days']
    return metrics


def compare_policy_endpoints(candidate,reference,relative_tolerance=.05):
    """Compare paired episodes separately, so opposite errors cannot cancel."""
    if len(candidate['episodes'])!=len(reference['episodes']):
        raise ValueError('qualification episode counts differ')
    left,right=_endpoint_metrics(candidate),_endpoint_metrics(reference)
    changes={key:reference_relative_change(left[key],right[key],1e-10) for key in left}
    pairs=list(zip(candidate['episodes'],reference['episodes'],strict=True))
    same_survival=all(
        a['survival'][agent][field]==b['survival'][agent][field]
        for a,b in pairs for agent in ('plant','fungus')
        for field in ('alive_at_end','biologically_terminated','present_at_reset'))
    same_organism_stocks=all(
        a['initial_state']['raw_biomass'][agent]==b['initial_state']['raw_biomass'][agent]
        and a['initial_state']['pools'][agent]==b['initial_state']['pools'][agent]
        for a,b in pairs for agent in ('plant','fungus'))
    soil_changes=[reference_relative_change(a['initial_state']['soil_inventory_micromol'],
                   b['initial_state']['soil_inventory_micromol'],1e-10) for a,b in pairs]
    return dict(relative_changes=changes,maximum_relative_change=max(changes.values()),
                same_survival=same_survival,initial_organism_stocks_match=same_organism_stocks,
                maximum_initial_soil_relative_change=max(soil_changes),initial_soil_relative_tolerance=1e-6,
                passes=(same_survival and same_organism_stocks and max(soil_changes)<=1e-6
                        and all(v<=relative_tolerance for v in changes.values())))


def qualify_policy(environment,parameters,*,actor,seed,episodes=1,refine=True,
                   relative_tolerance=.05,on_progress=None):
    """Check numerical validity and targeted endpoint refinement agreement.

    Every variant uses the same policy, physical domain, initial stocks, horizon
    and feedback interval. This qualifies reported endpoints, not all transient
    states or ecological realism. No failed candidate contributes accepted fitness.
    An optional callback receives completed stage evidence, not overall acceptance.
    """
    if type(environment) is not BaseMycorMarl:
        raise TypeError('qualification requires a bare numerical environment; feedback cadence is fixed internally')
    if not math.isfinite(relative_tolerance) or relative_tolerance<=0:
        raise ValueError('relative_tolerance must be finite and positive')
    environment=freeze_initial_stocks(environment)
    start=time.perf_counter()
    try:
        base=evaluate_policy_summary(environment,parameters,episodes=episodes,seed=seed,actor=actor)
    except EvaluationNumericalError as error:
        if on_progress is not None:
            on_progress('base',dict(status='rejected',failure=error.failure,
                                    wall_seconds=time.perf_counter()-start))
        return dict(status='rejected',failure=error.failure,refinements={})
    base_wall_seconds=time.perf_counter()-start
    if on_progress is not None:
        on_progress('base',dict(status='passed_numerical_checks',summary=base,wall_seconds=base_wall_seconds))
    result=dict(status='development_only' if not refine else 'qualified',summary=base,
                refinements={},relative_tolerance=relative_tolerance,absolute_metric_floor=1e-10,
                qualification_scope='endpoint fitness, biomass, free pools and survival under spatial/temporal refinement; endpoint P accounts',
                species=asdict(environment.species),decision_interval_days=environment.config.dt,
                base_wall_seconds=base_wall_seconds)
    if not refine:
        return result
    for name,variant in _refinements(environment).items():
        start=time.perf_counter()
        row=dict(environment=asdict(variant.config),decision_interval_days=environment.config.dt)
        try:
            reference=evaluate_policy_summary(variant,parameters,episodes=episodes,seed=seed,actor=actor)
        except EvaluationNumericalError as error:
            row.update(passes=False,failure=error.failure)
        else:
            row.update(summary=reference,**compare_policy_endpoints(base,reference,relative_tolerance))
        row['wall_seconds']=time.perf_counter()-start
        result['refinements'][name]=row
        if on_progress is not None:
            on_progress(name,row)
    if not all(row['passes'] for row in result['refinements'].values()):
        result['status']='rejected_refinement'
    return result
