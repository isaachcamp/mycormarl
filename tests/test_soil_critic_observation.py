import jax
import jax.numpy as jnp
import numpy as np

from test_stoichiometric_actions import pool_environment


def maps(env, soil_factors=None):
    obs, state = env.reset(jax.random.PRNGKey(0))
    if soil_factors is not None:
        state = state.replace(soil_labile_p=state.soil_labile_p * soil_factors)
    compact = env.get_global_obs(state, obs)
    expanded = jax.jit(lambda state, obs: env.get_global_obs(state, obs, include_soil=True))(state, obs)
    np.testing.assert_array_equal(expanded[:len(compact)], compact)
    return np.asarray(expanded[len(compact):]).reshape(4, 8, 16), state


def test_uniform_phosphorus_scale_is_shared_across_starting_concentrations():
    # Construct uniform fields at two different concentrations using the same encoding.
    template = pool_environment(dt=.05)
    config = template.config.replace(soil_radius_cm=8, soil_depth_cm=16,
                                     radial_interval_cm=.25, depth_interval_cm=.5)
    configs = (config.replace(initial_solution_p_um=x) for x in (1., 10.))
    for concentration, settings in zip((1., 10.), configs, strict=True):
        env = type(template)(settings, template.species)
        fields, state = maps(env)
        nonempty = np.asarray(env.soil_observation_grid.volume) > 0
        np.testing.assert_allclose(np.expm1(fields[0][nonempty]), concentration, rtol=2e-5)
        np.testing.assert_allclose(np.expm1(fields[1]).sum(), np.asarray(state.soil_labile_p).sum(), rtol=2e-6)


def test_equal_total_phosphorus_fields_keep_their_depth_pattern():
    from mycormarl.environments.base_mycor import BaseMycorMarl

    template = pool_environment()
    env = BaseMycorMarl(template.config.replace(
        soil_radius_cm=8, soil_depth_cm=16, radial_interval_cm=.25, depth_interval_cm=.5,
        initial_solution_p_um=2,
    ), template.species)
    factors = jnp.where(jnp.arange(32)[None, :] < 16, 1.5, .5)
    top, _ = maps(env, factors)
    bottom, _ = maps(env, factors[:, ::-1])
    np.testing.assert_allclose(np.expm1(top[1]).sum(), np.expm1(bottom[1]).sum(), rtol=2e-6)
    np.testing.assert_allclose(np.expm1(top[0, -1, :8]), 3., rtol=2e-5)
    np.testing.assert_allclose(np.expm1(bottom[0, -1, :8]), 1., rtol=2e-5)


def test_geometry_channels_are_volume_weighted():
    env = pool_environment()
    obs, state = env.reset(jax.random.PRNGKey(0))
    volume = np.asarray(env.soil_observation_grid.volume)
    state = state.replace(
        root_length_density=jnp.ones_like(state.root_length_density) * env.species.plant.root_length_density,
        hyphae_length_density=jnp.ones_like(state.hyphae_length_density) * env.species.fungus.saturation_density / 2,
    )
    fields = np.asarray(env.get_global_obs(state, obs, include_soil=True)[-512:]).reshape(4, 8, 16)
    np.testing.assert_allclose(fields[2], volume > 0, atol=1e-6)
    np.testing.assert_allclose(fields[3], (volume > 0) / 2, atol=1e-6)
