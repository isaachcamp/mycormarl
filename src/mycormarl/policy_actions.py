"""Learned trade actions in physical inverse-day units."""

import math

import numpy as np

import jax
import jax.numpy as jnp


DEFAULT_TRADE_THRESHOLD = .01
ACTOR_CONTRACT_VERSION = 3


INITIAL_TRADE_REFERENCE_DAYS = .025
INITIAL_TRADE_FRACTIONS = {"plant": .05, "fungus": .75}
INITIAL_TRADE_RATES = {
    agent: -math.log1p(-fraction) / INITIAL_TRADE_REFERENCE_DAYS
    for agent, fraction in INITIAL_TRADE_FRACTIONS.items()
}


def validate_trade_threshold(threshold: float) -> None:
    if not math.isfinite(threshold) or threshold < 0.:
        raise ValueError("trade threshold must be finite and nonnegative")


def initial_trade_location(rate: float, threshold: float) -> float:
    """Stable inverse softplus, including large physical rate targets."""
    validate_trade_threshold(threshold)
    if not math.isfinite(rate) or rate < 0. or rate + threshold <= 0.:
        raise ValueError("initial trade rate must be finite, nonnegative, and positive when threshold is zero")
    target = rate + threshold
    location = target + math.log(-math.expm1(-target))
    if rate == 0.:
        # Allow for float32 rounding of the boundary, threshold and softplus.
        # One latent ULP is insufficient near zero, where softplus is ~log(2).
        location -= 4 * np.finfo(np.float32).eps * max(1., abs(location))
    return location


def trade_latent_to_rate(latent, threshold=DEFAULT_TRADE_THRESHOLD):
    """Map a Gaussian latent to an inverse-day rate with an exact-zero region.

    Threshold is validated at configuration/actor boundaries, keeping this
    numerical transform compatible with JIT and vectorization.
    """
    return jnp.maximum(0., jax.nn.softplus(jnp.asarray(latent, dtype=jnp.float32)) - threshold)


def validate_actor_configuration(configuration) -> None:
    """Reject missing action semantics rather than guessing at saved weights."""
    if not isinstance(configuration, dict) or set(configuration) != {
        "activation", "trade_only", "trade_threshold"
    }:
        raise ValueError("actor configuration must declare activation, trade_only, and trade_threshold")
    if configuration["activation"] not in {"relu", "tanh"}:
        raise ValueError("actor activation is unsupported")
    if not isinstance(configuration["trade_only"], bool):
        raise ValueError("actor trade-only setting must be boolean")
    validate_trade_threshold(configuration["trade_threshold"])


def trade_initialization_metadata(plant_rate: float, fungus_rate: float) -> dict:
    """Describe each physical target without attributing overrides to fractions."""
    return {
        agent: {
            "location_mapped_rate_per_day": rate,
            "source": "historical-pool-fraction" if rate == INITIAL_TRADE_RATES[agent]
            else "physical-rate-override",
            "reference_interval_days": INITIAL_TRADE_REFERENCE_DAYS
            if rate == INITIAL_TRADE_RATES[agent] else None,
            "isolated_pool_fraction": INITIAL_TRADE_FRACTIONS[agent]
            if rate == INITIAL_TRADE_RATES[agent] else None,
        }
        for agent, rate in (("plant", plant_rate), ("fungus", fungus_rate))
    }
