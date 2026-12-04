"""Conservative coarse soil observations from the numerical radius–depth grid."""

import jax
import jax.numpy as jnp
import numpy as np

from mycormarl.soil.phosphate_units import (
    MICROMOLAR_TO_MICROMOL_PER_CM3,
    labile_capacity_factor,
)


class SoilObservationGrid:
    """Aggregate whole annular cells into fixed 8 × 16 regions."""

    radial_bins = 8
    depth_bins = 16
    feature_count = 4 * radial_bins * depth_bins

    def __init__(self, r_edges, z_edges):
        r, z = np.asarray(r_edges, dtype=np.float64), np.asarray(z_edges, dtype=np.float64)
        radial_edges = r[-1] * np.linspace(0, 1, self.radial_bins + 1) ** 2
        depth_edges = np.linspace(0, z[-1], self.depth_bins + 1)
        radial_index = np.searchsorted(radial_edges[1:-1], (r[1:] + r[:-1]) / 2)
        depth_index = np.searchsorted(depth_edges[1:-1], (z[1:] + z[:-1]) / 2)
        areas = np.bincount(radial_index, np.pi * np.diff(r**2), self.radial_bins)
        depths = np.bincount(depth_index, np.diff(z), self.depth_bins)
        self.radial_index = jnp.asarray(radial_index, dtype=jnp.int32)
        self.depth_index = jnp.asarray(depth_index, dtype=jnp.int32)
        self.volume = jnp.asarray(areas[:, None] * depths[None, :], dtype=jnp.float32)
        cells_per_bin = len(depth_index) // self.depth_bins
        self.regular_depth = np.array_equal(
            depth_index, np.repeat(np.arange(self.depth_bins), cells_per_bin)
        )

    def sum_cells(self, field):
        if self.regular_depth:
            by_depth = field.reshape(field.shape[0], self.depth_bins, -1).sum(axis=-1)
        else:
            by_depth = jax.ops.segment_sum(
                field.T, self.depth_index, self.depth_bins, indices_are_sorted=True,
            ).T
        return jax.ops.segment_sum(
            by_depth, self.radial_index, self.radial_bins, indices_are_sorted=True,
        )

    def observation(self, state, cell_volumes, config, species):
        """Return fixed-scale concentration, stock, root and hyphal maps."""
        inventory = self.sum_cells(state.soil_labile_p)
        volume = jnp.where(self.volume > 0, self.volume, 1)
        capacity = labile_capacity_factor(config.theta_water, config.b_p)
        concentration_um = inventory / volume / (capacity * MICROMOLAR_TO_MICROMOL_PER_CM3)
        root = self.sum_cells(state.root_length_density * cell_volumes) / volume
        hypha = self.sum_cells(state.hyphae_length_density * cell_volumes) / volume
        return jnp.stack((
            jnp.log1p(concentration_um),  # Fixed reference of 1 µM.
            jnp.log1p(inventory),  # Fixed reference of 1 µmol P per region.
            root / species.plant.root_length_density,
            hypha / species.fungus.saturation_density,
        ))
