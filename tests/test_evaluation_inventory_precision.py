"""Reported soil inventory must not invent a mismatch between production grids."""
import jax
import numpy as np
import pytest

from mycormarl.checkpoint_evaluation import _state_snapshot,_compact_endpoint,_finish_snapshot,_plain
from mycormarl.environments.base_mycor import BaseMycorMarl
from mycormarl.params import EnvConfig,SpeciesParams
from mycormarl.plant.traits import PlantTraits
from mycormarl.fungus.traits import FungusTraits


@pytest.mark.parametrize('spacing',[.05,.025])
def test_production_inventory_reporting_agrees_with_independent_float64_sum(spacing):
    env=BaseMycorMarl(EnvConfig(max_steps=1,radial_interval_cm=spacing,
                              depth_interval_cm=spacing),SpeciesParams(plant=PlantTraits(),fungus=FungusTraits()))
    _,state=env.reset(jax.random.PRNGKey(0))
    reference=float(np.sum(np.asarray(state.soil_labile_p),dtype=np.float64))
    snapshot=_state_snapshot(state)
    assert snapshot['soil_inventory_micromol']==pytest.approx(reference,rel=1e-7)
    assert not any('partial' in name for name in snapshot)
    compiled=_finish_snapshot(_plain(jax.jit(_compact_endpoint)(state))['snapshot'])
    assert compiled['soil_inventory_micromol']==pytest.approx(reference,rel=1e-7)
    # Accuracy must not depend on having short physical rows in the grid.
    long_row=state.replace(soil_labile_p=state.soil_labile_p.reshape((1,-1)))
    assert _state_snapshot(long_row)['soil_inventory_micromol']==pytest.approx(reference,rel=1e-7)
