
from __future__ import annotations
import math
from typing import Dict, Tuple, Optional
from functools import partial
from enum import IntEnum

import chex
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
from mycormarl.environments.autoreset import AutoResetMixin
from jaxmarl.environments.spaces import Box
import jax
import jax.numpy as jnp

from mycormarl import fungus, plant
from mycormarl.params import EnvConfig, SpeciesParams
from mycormarl.allocation import integrate_allocation
from mycormarl.soil import (
    axisymmetric_cylindrical_cell_volumes,
    axisymmetric_diffusion_conductances,
    axisymmetric_edges_from_intervals,
    axisymmetric_radial_face_areas,
    axisymmetric_vertical_face_areas,
    evolve_soil_p,
    explicit_diffusion_cfl_seconds,
    initial_labile_p_from_micromolar,
    required_diffusion_substeps,
    validate_axisymmetric_grid_parameters,
    validate_diffusion_parameters,
    validate_linear_buffer_parameters,
)
from mycormarl.plant import photosynthesise
from mycormarl.observations import actor_observation, bounded_saturating_ratio
from mycormarl.soil.observations import SoilObservationGrid
from mycormarl.state import State
from mycormarl.transition import Transition


PLANT = "plant"
FUNGUS = "fungus"
AGENTS = (PLANT, FUNGUS)

class Actions(IntEnum):
    # Rate action: independent first-order rates in d^-1.
    trade = 0
    growth = 1
    reproduction = 2


class BaseMycorMarl(AutoResetMixin, MultiAgentEnv):
    def __init__(
        self,
        config: Optional[EnvConfig] = None,
        species: Optional[SpeciesParams] = None,
        max_episode_steps: Optional[int] = None,
    ) -> None:
        super().__init__(num_agents=2)
        self.config = config or EnvConfig()
        self.agents = list(AGENTS)
        self.plant_active = self.config.consumer_mode != "fungus-only"
        self.fungus_active = self.config.consumer_mode != "plant-only"

        if species is not None:
            self.species = species
        else:
            raise ValueError("Species parameters must be provided.")

        plant.validate_plant_growth_geometry_traits(self.species.plant)
        fungus.validate_fungus_growth_geometry_traits(self.species.fungus)
        if self.config.consumer_mode == "fungus-only" and self.species.fungus.irm_fraction != 0.0:
            raise ValueError("fungus irm_fraction must be zero in fungus-only mode")
        self._validate_soil_config(self.config)
        self.r_edges, self.z_edges = axisymmetric_edges_from_intervals(
            self.config.soil_radius_cm,
            self.config.soil_depth_cm,
            self.config.radial_interval_cm,
            self.config.depth_interval_cm,
        )
        self.cell_volumes = axisymmetric_cylindrical_cell_volumes(
            self.r_edges, self.z_edges
        )
        self.soil_observation_grid = SoilObservationGrid(self.r_edges, self.z_edges)
        self.radial_face_areas = axisymmetric_radial_face_areas(
            self.r_edges, self.z_edges
        )
        self.vertical_face_areas = axisymmetric_vertical_face_areas(
            self.r_edges, self.z_edges
        )
        (
            self.radial_diffusion_conductance,
            self.vertical_diffusion_conductance,
        ) = axisymmetric_diffusion_conductances(
            self.r_edges,
            self.z_edges,
            self.radial_face_areas,
            self.vertical_face_areas,
            self.config.phosphate_diffusion_coefficient_cm2_s,
            self.config.theta_water,
            self.config.phosphate_impedance_factor,
        )
        self.diffusion_cfl_seconds = float(
            explicit_diffusion_cfl_seconds(
                self.cell_volumes,
                self.config.theta_water,
                self.config.b_p,
                self.radial_diffusion_conductance,
                self.vertical_diffusion_conductance,
            )
        )
        self.soil_substeps = required_diffusion_substeps(
            self.config.dt,
            self.diffusion_cfl_seconds,
            self.config.diffusion_cfl_safety,
        )
        self.soil_substep_days = self.config.dt / self.soil_substeps
        self.grid_shape = (
            self.r_edges.shape[0] - 1,
            self.z_edges.shape[0] - 1,
        )

        obs_dim = 6 if config.observe_outgoing_trade else 5

        self.action_set = jnp.array(
            [Actions.trade, Actions.growth, Actions.reproduction]
        )

        self.observation_spaces = {
            PLANT: Box(low=0.0, high=1.0, shape=(obs_dim,), dtype=jnp.float32),
            FUNGUS: Box(low=0.0, high=1.0, shape=(obs_dim,), dtype=jnp.float32),
        }
        # Rate action in d^-1: trade, growth, reproduction.
        self.action_spaces = {
            PLANT: Box(low=0.0, high=jnp.inf, shape=self.action_set.shape, dtype=jnp.float32),
            FUNGUS: Box(low=0.0, high=jnp.inf, shape=self.action_set.shape, dtype=jnp.float32),
        }

        # Environment parameters
        self.max_episode_steps = (
            self.config.max_steps
            if max_episode_steps is None
            else max_episode_steps
        )

    @property
    def agent_classes(self) -> dict:
        return {PLANT: [PLANT], FUNGUS: [FUNGUS]}

    def get_obs(self, state: State) -> Dict[str, chex.Array]:
        """Reconstruct bounded actor observations entirely from environment state."""
        # Keep policy-input scaling independent of the numerical growth guard.
        plant_biomass_reference = (
            self.species.plant.biomass_observation_reference
        )

        # Preserve the legacy biomass encoding independently of IRM allocation.
        fungus_biomass_reference = (
            0.5
            * fungus.fungal_biomass_for_colony_radius(
                self.config.soil_radius_cm,
                self.species.fungus.replace(irm_fraction=0.0),
            )
        )

        association = (
            jnp.asarray(self.plant_active and self.fungus_active)
            & ~state.plant_dead
            & ~state.fungus_dead
        )

        observations = {
            PLANT: actor_observation(
                biomass=state.plant_biomass,
                biomass_reference=plant_biomass_reference,
                c_pool=state.plant_c_pool,
                gamma_c=self.species.plant.gamma_c,
                p_pool=state.plant_p_pool,
                gamma_p=self.species.plant.gamma_p,
                last_received=state.plant_last_p_received,
                maintenance_need=(
                    self.species.plant.kappa_p
                    * state.plant_biomass
                    * self.config.dt
                ),
                association=association,
                operational=~state.plant_dead,
            ),
            FUNGUS: actor_observation(
                biomass=state.fungus_biomass,
                biomass_reference=fungus_biomass_reference,
                c_pool=state.fungus_c_pool,
                gamma_c=self.species.fungus.gamma_c,
                p_pool=state.fungus_p_pool,
                gamma_p=self.species.fungus.gamma_p,
                last_received=state.fungus_last_c_received,
                maintenance_need=(
                    self.species.fungus.kappa_c
                    * state.fungus_biomass
                    * self.config.dt
                ),
                association=association,
                operational=~state.fungus_dead,
            ),
        }

        if self.config.observe_outgoing_trade:
            for agent, sent, dead in (
                (PLANT, state.plant_last_c_sent, state.plant_dead),
                (FUNGUS, state.fungus_last_p_sent, state.fungus_dead),
            ):
                # Scale relative to one native resource unit (g C or mg P).
                feature = bounded_saturating_ratio(sent, jnp.asarray(1.0))
                observations[agent] = jnp.concatenate(
                    (observations[agent], jnp.where(dead, 0.0, feature))
                )
        return observations

    def episode_fraction(self, state: State) -> chex.Array:
        """Fraction of the numerical episode horizon already elapsed."""
        return jnp.clip(state.step / self.max_episode_steps, 0.0, 1.0)

    def get_global_obs(
        self, state: State, observations: Dict[str, chex.Array], *, include_soil=False,
    ) -> chex.Array:
        """Return time remaining, both local observations, and organism state."""
        remaining = 1.0 - self.episode_fraction(state)
        operational = jnp.concatenate((
            self.plant_active & ~state.plant_dead,
            self.fungus_active & ~state.fungus_dead,
        ))
        stocks = jnp.concatenate((
            state.plant_biomass, state.plant_c_pool, state.plant_p_pool,
            state.fungus_biomass, state.fungus_c_pool, state.fungus_p_pool,
        ))
        compact = jnp.concatenate((
            jnp.reshape(remaining, (1,)),
            observations[PLANT], observations[FUNGUS],
            operational.astype(jnp.float32),
            jnp.log1p(stocks),
        )).astype(jnp.float32)
        if include_soil:
            spatial = self.soil_observation_grid.observation(
                state, self.cell_volumes, self.config, self.species,
            )
            return jnp.concatenate((compact, spatial.ravel()))
        return compact

    def _initial_state(self) -> State:
        """Build biological pools, P state, and biomass-derived geometry.

        Grid geometry created during environment construction is combined with
        configured solution µM and buffering to store ``soil_labile_p``.
        Concentration remains derived; initial biomass is converted into 2D
        root/hyphal density; cumulative P-loss/export diagnostics start at
        zero.
        """
        soil_labile_p = initial_labile_p_from_micromolar(
            self.r_edges,
            self.z_edges,
            self.config.initial_solution_p_um,
            self.config.theta_water,
            self.config.b_p,
            self.config.initial_solution_p_depth_profile,
        )

        # Positive initial biomass only if the organism is active.
        plant_biomass = jnp.array([
            self.species.plant.initial_biomass if self.plant_active else 0.0
        ])
        fungus_biomass = jnp.array([
            self.species.fungus.initial_biomass if self.fungus_active else 0.0
        ])

        # Calculate root density fields from initial biomass.
        root_length_density = plant.density_field_from_biomass(
            plant_biomass,
            self.species.plant,
            self.r_edges,
            self.z_edges,
        )
        hyphae_length_density = fungus.density_field_from_biomass(
            fungus_biomass,
            self.species.fungus,
            self.r_edges,
            self.z_edges,
        )

        def reset_pool(
            pool: float | None, kappa: float, biomass: float, active: bool
        ) -> float:
            if not active:
                return 0.0
            if pool is not None:
                return pool
            return kappa * biomass * self.config.dt

        return State(
            terminal=False,
            step=0,
            plant_biomass=plant_biomass,
            fungus_biomass=fungus_biomass,
            plant_history_max_biomass=plant_biomass,
            fungus_history_max_biomass=fungus_biomass,
            plant_c_pool=jnp.array([reset_pool(
                self.species.plant.initial_c_pool, self.species.plant.kappa_c,
                self.species.plant.initial_biomass, self.plant_active,
            )]),
            plant_p_pool=jnp.array([reset_pool(
                self.species.plant.initial_p_pool, self.species.plant.kappa_p,
                self.species.plant.initial_biomass, self.plant_active,
            )]),
            fungus_c_pool=jnp.array([reset_pool(
                self.species.fungus.initial_c_pool, self.species.fungus.kappa_c,
                self.species.fungus.initial_biomass, self.fungus_active,
            )]),
            fungus_p_pool=jnp.array([reset_pool(
                self.species.fungus.initial_p_pool, self.species.fungus.kappa_p,
                self.species.fungus.initial_biomass, self.fungus_active,
            )]),
            plant_last_p_received=jnp.array([0.0]),
            fungus_last_c_received=jnp.array([0.0]),
            plant_last_c_sent=jnp.array([0.0]),
            fungus_last_p_sent=jnp.array([0.0]),
            soil_labile_p=soil_labile_p,
            root_length_density=root_length_density,
            hyphae_length_density=hyphae_length_density,
            cumulative_direct_plant_p_uptake_micromol=jnp.array([0.0]),
            cumulative_plant_p_mortality_loss_mg=jnp.array([0.0]),
            cumulative_fungus_p_mortality_loss_mg=jnp.array([0.0]),
            cumulative_plant_p_maintenance_loss_mg=jnp.array([0.0]),
            cumulative_fungus_p_maintenance_loss_mg=jnp.array([0.0]),
            cumulative_plant_p_reproduction_export_mg=jnp.array([0.0]),
            cumulative_fungus_p_reproduction_export_mg=jnp.array([0.0]),
            plant_dead=jnp.array([not self.plant_active]),
            fungus_dead=jnp.array([not self.fungus_active])
        )

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey) -> Tuple[Dict[str, chex.Array], State]:
        state = self._initial_state()

        obs = self.get_obs(state)
        return obs, state

    def step_env(
            self,
            key: chex.PRNGKey,
            state: State,
            actions: Dict[str, chex.Array]
        ) -> Tuple[Dict[str, chex.Array], State, Dict[str, float], Dict[str, bool], Dict]:
        """Apply valid three-rate actions over one numerical step.

        Pay maintenance and determine death, then integrate coupled trade,
        growth and reproduction. Add photosynthate, rebuild living uptake
        geometry and evolve soil P. Returns observations, state, rewards,
        dones and infos. Whole-system P includes recorded losses/exports.
        """
        for agent in AGENTS:
            if actions[agent].shape != (3,):
                raise ValueError(f"{agent} Rate action must have shape (3,)")
        plant_guard_at_start = state.plant_biomass >= self.species.plant.biomass_cap
        plant_operational_at_start = jnp.logical_and(
            self.plant_active, jnp.logical_not(state.plant_dead)
        )
        fungus_operational_at_start = jnp.logical_and(
            self.fungus_active, jnp.logical_not(state.fungus_dead)
        )

        plant_maintenance = self._pay_maintenance(
            state.plant_biomass,
            state.plant_c_pool,
            state.plant_p_pool,
            self.species.plant,
            plant_operational_at_start,
        )
        fungus_maintenance = self._pay_maintenance(
            state.fungus_biomass,
            state.fungus_c_pool,
            state.fungus_p_pool,
            self.species.fungus,
            fungus_operational_at_start,
        )

        plant_biomass_after_maintenance = plant_maintenance["biomass"]
        fungus_biomass_after_maintenance = fungus_maintenance["biomass"]

        # Death is absorbing; retain residual biomass and pools for P accounting.
        plant_dead = jnp.logical_or(
            state.plant_dead,
            jnp.logical_or(
                not self.plant_active,
                plant_biomass_after_maintenance
                < self.species.plant.death_fraction
                * jnp.maximum(state.plant_history_max_biomass, 1e-8),
            ),
        )
        fungus_dead = jnp.logical_or(
            state.fungus_dead,
            jnp.logical_or(
                not self.fungus_active,
                fungus_biomass_after_maintenance
                < self.species.fungus.death_fraction
                * jnp.maximum(state.fungus_history_max_biomass, 1e-8),
            ),
        )

        # Re-check operational status after maintenance and death.
        plant_operational_at_end = jnp.logical_and(
            self.plant_active, jnp.logical_not(plant_dead)
        )
        fungus_operational_at_end = jnp.logical_and(
            self.fungus_active, jnp.logical_not(fungus_dead)
        )

        # These isolated-pool proposals describe cancellation diagnostics only.
        # Actual trade competes with biology in the coupled allocation below.
        trading_enabled = jnp.logical_and(
            plant_operational_at_end, fungus_operational_at_end
        )
        plant_trade_fraction = -jnp.expm1(
            -actions[PLANT][Actions.trade] * self.config.dt
        )
        fungus_trade_fraction = -jnp.expm1(
            -actions[FUNGUS][Actions.trade] * self.config.dt
        )
        plant_c_trade_proposed = jnp.where(
            plant_operational_at_start,
            plant_trade_fraction * plant_maintenance["c_pool"],
            0.0,
        )
        fungus_p_trade_proposed = jnp.where(
            fungus_operational_at_start,
            fungus_trade_fraction * fungus_maintenance["p_pool"],
            0.0,
        )
        # Add a flag to indicate whether a trade was proposed but cancelled due
        # to one party dying or being non-operational.
        trade_cancelled = jnp.logical_and(
            jnp.logical_and(
                plant_operational_at_start, fungus_operational_at_start
            ),
            jnp.logical_and(
                jnp.logical_not(trading_enabled),
                jnp.logical_or(
                    plant_c_trade_proposed > 0.0,
                    fungus_p_trade_proposed > 0.0,
                ),
            ),
        )

        # Update state with post-maintenance biomass and pools, then apply growth
        # and reproduction.
        allocation_state = state.replace(
            plant_biomass=plant_biomass_after_maintenance,
            fungus_biomass=fungus_biomass_after_maintenance,
            plant_c_pool=plant_maintenance["c_pool"],
            plant_p_pool=plant_maintenance["p_pool"],
            fungus_c_pool=fungus_maintenance["c_pool"],
            fungus_p_pool=fungus_maintenance["p_pool"],
            plant_dead=plant_dead,
            fungus_dead=fungus_dead,
        )
        # Transfers and biology share the same evolving pools; incoming trade
        # participates under the held action during this allocation interval.
        plant_step, fungus_step, transfers = self._allocate_both(allocation_state, actions)
        plant_c_trade_out, fungus_p_trade_out = transfers

        # The allocation integrator already limits the realised growth extent
        # to the numerical guard; retain the guard on the final biomass too.
        plant_biomass = jnp.minimum(
            plant_biomass_after_maintenance + plant_step["growth"],
            self.species.plant.biomass_cap,
        )
        fungus_biomass = fungus_biomass_after_maintenance + fungus_step["growth"]
        plant_history_max = jnp.maximum(state.plant_history_max_biomass, plant_biomass)
        fungus_history_max = jnp.maximum(state.fungus_history_max_biomass, fungus_biomass)

        state = allocation_state.replace(
            plant_biomass=plant_biomass,
            fungus_biomass=fungus_biomass,
            plant_history_max_biomass=plant_history_max,
            fungus_history_max_biomass=fungus_history_max,
            plant_c_pool=plant_step["c_pool"],
            plant_p_pool=plant_step["p_pool"],
            fungus_c_pool=fungus_step["c_pool"],
            fungus_p_pool=fungus_step["p_pool"],
            plant_last_p_received=jnp.where(
                plant_operational_at_end, fungus_p_trade_out, 0.0
            ),
            fungus_last_c_received=jnp.where(
                fungus_operational_at_end, plant_c_trade_out, 0.0
            ),
            plant_last_c_sent=plant_c_trade_out,
            fungus_last_p_sent=fungus_p_trade_out,
            # P accounting vars.
            cumulative_plant_p_mortality_loss_mg=(
                state.cumulative_plant_p_mortality_loss_mg
                + plant_maintenance["mortality_biomass"]
                * self.species.plant.gamma_p
            ),
            cumulative_fungus_p_mortality_loss_mg=(
                state.cumulative_fungus_p_mortality_loss_mg
                + fungus_maintenance["mortality_biomass"]
                * self.species.fungus.gamma_p
            ),
            cumulative_plant_p_maintenance_loss_mg=(
                state.cumulative_plant_p_maintenance_loss_mg
                + plant_maintenance["p_used"]
            ),
            cumulative_fungus_p_maintenance_loss_mg=(
                state.cumulative_fungus_p_maintenance_loss_mg
                + fungus_maintenance["p_used"]
            ),
            cumulative_plant_p_reproduction_export_mg=(
                state.cumulative_plant_p_reproduction_export_mg
                + plant_step["reproduction_p"]
            ),
            cumulative_fungus_p_reproduction_export_mg=(
                state.cumulative_fungus_p_reproduction_export_mg
                + fungus_step["reproduction_p"]
            ),
        )

        # New resources acquired during the transition are added after
        # allocation, so they are first visible to the policy at t + 1.
        plant_carbon_fixed = jnp.where(
            state.plant_dead,
            0.0,
            photosynthesise(state, self.species.plant, self.config),
        )
        state = state.replace(plant_c_pool=state.plant_c_pool + plant_carbon_fixed)

        # Density fields should reflect the post-allocation biomass before soil
        # uptake is calculated.
        state = state.replace(
            root_length_density=plant.density_field_from_biomass(
                jnp.where(state.plant_dead, 0.0, state.plant_biomass),
                self.species.plant,
                self.r_edges,
                self.z_edges,
            ),
            hyphae_length_density=fungus.density_field_from_biomass(
                jnp.where(state.fungus_dead, 0.0, state.fungus_biomass),
                self.species.fungus,
                self.r_edges,
                self.z_edges,
            ),
        )
        plant_p_before_uptake = state.plant_p_pool
        fungus_p_before_uptake = state.fungus_p_pool
        state = self.step_phosphorus_field(state)
        plant_direct_uptake_mg = state.plant_p_pool - plant_p_before_uptake
        fungus_direct_uptake_mg = state.fungus_p_pool - fungus_p_before_uptake

        state = state.replace(step=state.step + 1)

        done = self.is_terminal(state)
        state = state.replace(terminal=done)

        obs = self.get_obs(state)

        rewards = {
            PLANT: plant_step["reward"],
            FUNGUS: fungus_step["reward"],
        }
        dones = {
            PLANT: plant_dead.squeeze(),
            FUNGUS: fungus_dead.squeeze(),
            "__all__": done,
        }

        def completed_transition(
            requested_action,
            operational_at_start,
            operational_at_end,
            final_observation,
        ):
            realised_action = jnp.concatenate(
                [
                    jnp.atleast_1d(
                        jnp.where(
                            trading_enabled,
                            requested_action[Actions.trade],
                            0.0,
                        )
                    ),
                    jnp.where(
                        operational_at_end,
                        requested_action[Actions.growth :],
                        0.0,
                    ),
                ]
            )
            return Transition(
                requested_action=requested_action,
                realised_action=realised_action,
                operational_at_start=operational_at_start.squeeze(),
                operational_at_end=operational_at_end.squeeze(),
                allocation_executed=operational_at_end.squeeze(),
                trade_executed=trading_enabled.squeeze(),
                truncated=state.step >= self.max_episode_steps,
                final_observation=final_observation,
            )

        infos = {
            PLANT: {
                **plant_step["info"],
                **plant_maintenance["info"],
                "biomass": state.plant_biomass,
                "biomass_guard_contact": plant_guard_at_start | (state.plant_biomass >= self.species.plant.biomass_cap),
                "c_pool": state.plant_c_pool,
                "p_pool": state.plant_p_pool,
                "proposed_trade_out": plant_c_trade_proposed,
                "trade_out": plant_c_trade_out,
                "trade_in": fungus_p_trade_out,
                "trade_cancelled": trade_cancelled,
                "direct_p_uptake_mg": plant_direct_uptake_mg,
                "carbon_fixed": plant_carbon_fixed,
                "maintenance_p_required_mg": plant_maintenance["info"]["maint_p"],
            },
            FUNGUS: {
                **fungus_step["info"],
                **fungus_maintenance["info"],
                "biomass": state.fungus_biomass,
                "c_pool": state.fungus_c_pool,
                "p_pool": state.fungus_p_pool,
                "proposed_trade_out": fungus_p_trade_proposed,
                "trade_out": fungus_p_trade_out,
                "trade_in": plant_c_trade_out,
                "trade_cancelled": trade_cancelled,
                "direct_p_uptake_mg": fungus_direct_uptake_mg,
                "maintenance_p_required_mg": fungus_maintenance["info"]["maint_p"],
            },
            "transitions": {
                PLANT: completed_transition(
                    actions[PLANT],
                    plant_operational_at_start,
                    plant_operational_at_end,
                    obs[PLANT],
                ),
                FUNGUS: completed_transition(
                    actions[FUNGUS],
                    fungus_operational_at_start,
                    fungus_operational_at_end,
                    obs[FUNGUS],
                ),
            },
        }

        return (
            jax.lax.stop_gradient(obs),
            jax.lax.stop_gradient(state),
            rewards,
            dones,
            infos,
        )

    def step_phosphorus_field(self, state: State) -> State:
        """Apply cached diffusion and blended P uptake to the soil state."""
        return evolve_soil_p(
            state,
            self.config.dt,
            self.species,
            self.cell_volumes,
            self.config.theta_water,
            self.config.b_p,
            self.radial_diffusion_conductance,
            self.vertical_diffusion_conductance,
            self.soil_substeps,
            self.config.phosphate_diffusion_coefficient_cm2_s,
            self.config.phosphate_impedance_factor,
            self.config.uptake_reference_time_days,
            self.config.uptake_transition_exponent,
        )

    def _pay_maintenance(
        self,
        biomass: chex.Array,
        c_pool: chex.Array,
        p_pool: chex.Array,
        traits,
        operational: chex.Array,
    ) -> dict:
        """Pay unavoidable maintenance from start-of-step free pools."""
        active_biomass = jnp.where(operational, biomass, 0.0)
        required_c = traits.kappa_c * active_biomass * self.config.dt
        required_p = traits.kappa_p * active_biomass * self.config.dt
        c_used = jnp.minimum(c_pool, required_c)
        p_used = jnp.minimum(p_pool, required_p)
        c_deficit = required_c - c_used
        p_deficit = required_p - p_used
        mortality_biomass = jnp.maximum(
            c_deficit / traits.gamma_c,
            p_deficit / traits.gamma_p,
        )
        mortality_biomass = jnp.minimum(mortality_biomass, active_biomass)
        return {
            "biomass": jnp.where(
                operational, biomass - mortality_biomass, biomass
            ),
            "c_pool": jnp.where(operational, c_pool - c_used, c_pool),
            "p_pool": jnp.where(operational, p_pool - p_used, p_pool),
            "p_used": p_used,
            "mortality_biomass": mortality_biomass,
            "info": {
                "maint_c": required_c,
                "maint_p": required_p,
                "maint_c_used": c_used,
                "maint_p_used": p_used,
                "c_deficit": c_deficit,
                "p_deficit": p_deficit,
            },
        }

    def _allocate_both(self, state, actions):
        operational = jnp.stack((~state.plant_dead, ~state.fungus_dead)).reshape(2)
        rates = jnp.where(operational[:, None], jnp.stack([actions[a] for a in AGENTS]), 0.)
        rates = rates.at[:, 0].set(jnp.where(jnp.all(operational), rates[:, 0], 0.))
        pools = jnp.stack((jnp.concatenate((state.plant_c_pool, state.plant_p_pool)),
                           jnp.concatenate((state.fungus_c_pool, state.fungus_p_pool))))
        traits = (self.species.plant, self.species.fungus)
        costs = jnp.asarray([[t.gamma_c, t.gamma_p] for t in traits])
        scales = jnp.asarray([t.reproduction_cost_scale for t in traits])
        room = jnp.array([jnp.maximum(self.species.plant.biomass_cap-state.plant_biomass[0], 0.), jnp.inf])
        result, converged, substeps = integrate_allocation(
            pools, rates, costs, scales, room, self.config.dt,
            self.config.allocation_rate_step, self.config.allocation_max_substeps,
        )

        def outcome(i):
            t = traits[i]
            c_pool, p_pool = result[i, 0:1], result[i, 1:2]
            growth, reproductive_expenditure = result[i, 2:3], result[i, 3:4]
            reproduction = result[i, 7:8]
            gc, gp = growth*t.gamma_c, growth*t.gamma_p
            rc = reproductive_expenditure*t.gamma_c
            rp = reproductive_expenditure*t.gamma_p
            return dict(c_pool=c_pool, p_pool=p_pool, growth=growth,
                        reproduction_p=rp, reward=reproduction.squeeze(), info={
                            "growth": growth, "growth_c_allocated": result[i, 5:6],
                            "growth_p_allocated": result[i, 6:7], "growth_c_used": gc,
                            "growth_p_used": gp, "reproduction_c": rc,
                            "reproduction_p": rp,
                            "reproductive_fitness_from_components": reproduction,
                            "allocation_converged": converged,
                            "allocation_substeps": substeps,
                        })
        return outcome(0), outcome(1), (result[0, 4:5], result[1, 4:5])

    @staticmethod
    def _validate_soil_config(config: EnvConfig) -> None:
        """Validate all reset-critical soil scalars before allocating arrays.

        This is the configuration boundary for grid geometry, the initial
        solution-P treatment, linear buffering, diffusion, and CFL safety.
        Numerical helpers can therefore stay branch-free and JAX-compatible.
        """
        validate_axisymmetric_grid_parameters(
            config.soil_radius_cm,
            config.soil_depth_cm,
            config.radial_interval_cm,
            config.depth_interval_cm,
        )
        validate_linear_buffer_parameters(config.theta_water, config.b_p)
        validate_diffusion_parameters(
            config.phosphate_diffusion_coefficient_cm2_s,
            config.theta_water,
            config.phosphate_impedance_factor,
            config.diffusion_cfl_safety,
        )
        if not math.isfinite(config.dt) or config.dt <= 0.0:
            raise ValueError("dt must be finite and greater than zero")
        if not math.isfinite(config.allocation_rate_step) or not 0.0 < config.allocation_rate_step <= 1.0:
            raise ValueError("allocation_rate_step must be finite and within (0, 1]")
        if (isinstance(config.allocation_max_substeps, bool)
                or not isinstance(config.allocation_max_substeps, int)
                or not 0 < config.allocation_max_substeps < 2**31):
            raise ValueError("allocation_max_substeps must be a positive 32-bit integer")
        if config.consumer_mode not in {"mixed", "plant-only", "fungus-only"}:
            raise ValueError(
                "consumer_mode must be 'mixed', 'plant-only', or 'fungus-only'"
            )
        if (
            isinstance(config.max_steps, bool)
            or not isinstance(config.max_steps, int)
            or config.max_steps <= 0
        ):
            raise ValueError("max_steps must be a positive integer")
        if (
            not math.isfinite(config.uptake_reference_time_days)
            or config.uptake_reference_time_days <= 0.0
        ):
            raise ValueError(
                "uptake_reference_time_days must be finite and greater than zero"
            )
        if (
            not math.isfinite(config.uptake_transition_exponent)
            or config.uptake_transition_exponent <= 0.0
        ):
            raise ValueError(
                "uptake_transition_exponent must be finite and greater than zero"
            )
        if not math.isfinite(config.initial_solution_p_um) or (
            config.initial_solution_p_um < 0.0
        ):
            raise ValueError(
                "initial_solution_p_um must be finite and non-negative"
            )
        profile = config.initial_solution_p_depth_profile
        if profile is not None:
            try:
                knots = tuple((float(depth), float(factor)) for depth, factor in profile)
            except (TypeError, ValueError) as error:
                raise ValueError("initial_solution_p_depth_profile must contain depth/factor pairs") from error
            if len(knots) < 2:
                raise ValueError("initial_solution_p_depth_profile requires at least two knots")
            if knots[-1][0] < config.soil_depth_cm:
                raise ValueError("initial_solution_p_depth_profile does not cover soil_depth_cm")
            if any(
                not math.isfinite(depth) or not math.isfinite(factor) or factor < 0.0
                for depth, factor in knots
            ) or any(right[0] <= left[0] for left, right in zip(knots, knots[1:])):
                raise ValueError("initial_solution_p_depth_profile requires increasing finite depths and non-negative factors")

    def is_terminal(self, state: State) -> chex.Array:
        return state.terminal | \
               (state.step >= self.max_episode_steps) | \
               jnp.all(jnp.concatenate([state.plant_dead, state.fungus_dead]))
