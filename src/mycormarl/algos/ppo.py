
from dataclasses import dataclass
import math
from typing import Dict, List, NamedTuple, Tuple

import jax
import jax.numpy as jnp
import flax.linen as nn
from flax.linen.initializers import constant
from flax.training.train_state import TrainState
from flax import struct
import optax

from mycormarl.environments.base_mycor import FUNGUS, PLANT
from mycormarl.random_streams import RandomStreamContract
from mycormarl.trade_only import fixed_allocation_rate_action
from mycormarl.transition import Transition
from mycormarl.policy_actions import (
    ACTOR_CONTRACT_VERSION, DEFAULT_TRADE_THRESHOLD, INITIAL_TRADE_RATES,
    initial_trade_location, trade_initialization_metadata, trade_latent_to_rate,
    validate_actor_configuration,
)


def _require_numerical_qualification(allocation_ok, guard_contact):
    """Reject a failed compiled chunk before callers can checkpoint its output."""
    if not bool(allocation_ok):
        raise ValueError('allocation integration failed: exhausted budget or non-finite result')
    if bool(guard_contact):
        raise ValueError('plant numerical biomass guard contacted')


def _require_policy_contract(matches):
    if not bool(matches):
        raise ValueError("incompatible trade policy contract in resumed state")


class PolicyParameters(NamedTuple):
    """Gaussian trade latent and two biological latents (intensity, share)."""

    trade_loc: jax.Array
    trade_log_std: jax.Array
    biological_rate_loc: jax.Array
    biological_rate_log_std: jax.Array


class PPOStepFields(NamedTuple):
    """Learning controls derived from one environment transition."""

    critic_valid: jax.Array
    biological_rate_actor_valid: jax.Array
    trade_actor_valid: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    bootstrap_valid: jax.Array
    gae_trace_continues: jax.Array
    bootstrap_observation: jax.Array


def transition_to_ppo_fields(
    transition: Transition,
    *,
    finite_horizon_returns: bool = False,
) -> PPOStepFields:
    """Convert algorithm-independent lifecycle facts into PPO controls.

    Continuing tasks bootstrap through administrative truncations. A declared
    finite-horizon return instead treats that same boundary as terminal.
    """
    critic_valid = transition.operational_at_start
    terminated = transition.operational_at_start & ~transition.operational_at_end
    return PPOStepFields(
        critic_valid=critic_valid,
        biological_rate_actor_valid=transition.allocation_executed,
        trade_actor_valid=transition.trade_executed,
        terminated=terminated,
        truncated=transition.truncated,
        bootstrap_valid=(
            transition.operational_at_end
            & ~(finite_horizon_returns & transition.truncated)
        ),
        gae_trace_continues=(
            critic_valid & ~terminated & ~transition.truncated
        ),
        bootstrap_observation=transition.final_observation,
    )


def discount_from_half_life(
    dt_days: float,
    half_life_days: float | None,
) -> float:
    """Convert a physical reward half-life to one environment-step discount."""
    dt_days = float(dt_days)
    if not math.isfinite(dt_days) or dt_days <= 0.0:
        raise ValueError("dt_days must be positive")
    if half_life_days is None:
        return 1.0
    half_life_days = float(half_life_days)
    if half_life_days == math.inf:
        return 1.0
    if not math.isfinite(half_life_days) or half_life_days <= 0.0:
        raise ValueError("half_life_days must be positive, infinite, or None")
    return math.exp(-math.log(2.0) * dt_days / half_life_days)


@jax.named_call
def calculate_gae(
    *,
    rewards: jax.Array,
    values: jax.Array,
    bootstrap_values: jax.Array,
    critic_valid: jax.Array,
    bootstrap_valid: jax.Array,
    gae_trace_continues: jax.Array,
    gamma: float,
    gae_lambda: float,
) -> tuple[jax.Array, jax.Array]:
    """Calculate masked GAE from explicit bootstrap and trace controls."""

    def _step(next_advantage, step):
        reward, value, bootstrap_value, valid, bootstrap, trace = step
        delta = reward + gamma * bootstrap * bootstrap_value - value
        advantage = valid * (
            delta + gamma * gae_lambda * trace * next_advantage
        )
        return advantage, advantage

    initial_advantage = jnp.zeros_like(values[-1])
    _, advantages = jax.lax.scan(
        _step,
        initial_advantage,
        (
            rewards,
            values,
            bootstrap_values,
            critic_valid,
            bootstrap_valid,
            gae_trace_continues,
        ),
        reverse=True,
    )
    return advantages, advantages + values


def masked_mean(values: jax.Array, mask: jax.Array) -> jax.Array:
    """Return the mean over valid samples, or zero when none are valid."""
    mask = jnp.asarray(mask, dtype=bool)
    weights = mask.astype(values.dtype)
    count = jnp.sum(weights)
    return jnp.sum(jnp.where(mask, values, 0.0)) / jnp.maximum(count, 1.0)


def masked_normalize(values: jax.Array, mask: jax.Array) -> jax.Array:
    """Normalise valid values and return zero for every invalid sample."""
    mask = jnp.asarray(mask, dtype=bool)
    mean = masked_mean(values, mask)
    variance = masked_mean(jnp.square(values - mean), mask)
    normalized = (values - mean) / (jnp.sqrt(variance) + 1e-8)
    return jnp.where(mask, normalized, 0.0)


def policy_ratio_diagnostics(log_probability, old_log_probability, valid, clip_eps):
    """Masked PPO ratio diagnostics in nats; k1 can be negative on a sample.

    k3 = exp(log_ratio) - 1 - log_ratio is nonnegative per sample. Clip fraction
    counts ratios outside the clip interval, not only active surrogate clipping.
    Mask before exponentiation so irrelevant padded values cannot overflow.
    """
    log_ratio = jnp.where(valid, log_probability - old_log_probability, 0.0)
    ratio_minus_one = jnp.expm1(log_ratio)
    return dict(
        approx_kl=masked_mean(-log_ratio, valid),
        approx_kl_nonnegative=masked_mean(ratio_minus_one - log_ratio, valid),
        clip_fraction=masked_mean((jnp.abs(ratio_minus_one) > clip_eps).astype(jnp.float32), valid),
    )


def critic_prediction_diagnostics(values, targets, valid):
    """Rollout critic predictions versus fixed raw GAE targets, before updates.

    MSE has squared reproductive-return units; bias has return units. Explained
    variance is dimensionless. Empty/single/constant targets have no defined
    explained variance: store a finite zero plus an explicit definition flag.
    """
    error = jnp.where(valid, values - targets, 0.0)
    bias = masked_mean(error, valid)
    target_mean = masked_mean(targets, valid)
    target_variance = masked_mean(jnp.square(targets - target_mean), valid)
    error_variance = masked_mean(jnp.square(error - bias), valid)
    defined = (jnp.sum(valid) > 1) & (target_variance > 0.0)
    explained = 1.0 - error_variance / jnp.where(defined, target_variance, 1.0)
    return dict(
        raw_value_mse=masked_mean(jnp.square(error), valid),
        raw_value_bias=bias,
        explained_variance=jnp.where(defined, explained, 0.0),
        explained_variance_defined=defined,
    )


def normal_log_probability(
    sample: jax.Array,
    location: jax.Array,
    log_std: jax.Array,
) -> jax.Array:
    """Return elementwise log density under a diagonal Gaussian latent policy."""
    standardised = (sample - location) * jnp.exp(-log_std)
    return -0.5 * jnp.square(standardised) - log_std - 0.5 * jnp.log(2.0 * jnp.pi)


def latent_to_rate_action(
    trade_latent: jax.Array,
    biological_rate_latent: jax.Array,
    *,
    trade_threshold: float = DEFAULT_TRADE_THRESHOLD,
) -> jax.Array:
    """Map trade, total-biology and reproductive-share latents to rates."""
    trade_latent = jnp.asarray(trade_latent, dtype=jnp.float32)
    biological_rate_latent = jnp.asarray(biological_rate_latent, dtype=jnp.float32)
    if biological_rate_latent.shape[-1:] != (2,):
        raise ValueError("expected two biological latents: total intensity and reproductive share")
    trade_rate = trade_latent_to_rate(trade_latent, trade_threshold)[..., None]
    intensity = jax.nn.softplus(biological_rate_latent[..., 0])
    reproduction_share = jax.nn.sigmoid(biological_rate_latent[..., 1])
    biological_rates = jnp.stack((intensity*(1-reproduction_share),
                                  intensity*reproduction_share), axis=-1)
    return jnp.concatenate((trade_rate, biological_rates), axis=-1)


CRITIC_MODES = ("local", "compact", "clock_residual", "compact_soil")


@dataclass(frozen=True)
class PPOConfig:
    """Typed configuration for the two-policy PPO training loop."""

    TOTAL_TIMESTEPS: int = 5_000_000
    RUN_TIMESTEPS: int | None = None
    NUM_STEPS: int = 128
    NUM_ENVS: int = 16
    NUM_ACTORS: int = 2
    UPDATE_EPOCHS: int = 4
    NUM_MINIBATCHES: int = 4
    DISCOUNT_HALF_LIFE_DAYS: float | None = None
    GAE_LAMBDA: float = 0.95
    VF_COEF: float = 0.5
    CLIP_EPS: float = 0.2
    ACTIVATION: str = "tanh"
    LR: float = 2.5e-4
    PLANT_INITIAL_TRADE: float = INITIAL_TRADE_RATES[PLANT]
    FUNGUS_INITIAL_TRADE: float = INITIAL_TRADE_RATES[FUNGUS]
    # Scale the critic loss only; the network always predicts raw returns.
    NORMALIZE_CRITIC_TARGETS: bool = True
    FINITE_HORIZON_RETURNS: bool = False
    TRADE_ONLY: bool = False
    CRITIC_MODE: str = "local"
    TRADE_THRESHOLD: float = DEFAULT_TRADE_THRESHOLD

    def __post_init__(self):
        validate_actor_configuration(self.actor_configuration())
        for rate in (self.PLANT_INITIAL_TRADE, self.FUNGUS_INITIAL_TRADE):
            initial_trade_location(rate, self.TRADE_THRESHOLD)

    def actor_configuration(self) -> dict:
        return dict(activation=self.ACTIVATION, trade_only=self.TRADE_ONLY,
                    trade_threshold=self.TRADE_THRESHOLD)

    def policy_contract(self, agent) -> dict:
        """Serialized numerical contract checked before continuing a runner."""
        rate = self.PLANT_INITIAL_TRADE if agent == PLANT else self.FUNGUS_INITIAL_TRADE
        return {key: jnp.asarray(value) for key, value in dict(
            version=ACTOR_CONTRACT_VERSION, trade_threshold=self.TRADE_THRESHOLD,
            initial_trade_rate=rate, trade_only=self.TRADE_ONLY,
            activation=0 if self.ACTIVATION == "relu" else 1,
        ).items()}

    def trade_initialization(self) -> dict:
        """Physical initial rates and the fixed historical default declaration."""
        return trade_initialization_metadata(self.PLANT_INITIAL_TRADE, self.FUNGUS_INITIAL_TRADE)


@struct.dataclass
class CriticNormalizer:
    """Per-policy running moments for valid raw return targets."""

    count: jax.Array
    mean: jax.Array
    mean_square: jax.Array


class IPPOTrainState(TrainState):
    """Independent PPO optimizer state plus its critic return scale."""

    critic_normalizer: CriticNormalizer
    policy_contract: dict


def initial_critic_normalizer() -> CriticNormalizer:
    """Create an empty running return summary with a finite fallback scale."""
    zero = jnp.asarray(0.0, dtype=jnp.float32)
    return CriticNormalizer(count=zero, mean=zero, mean_square=zero)


def update_critic_normalizer(
    normalizer: CriticNormalizer,
    targets: jax.Array,
    valid: jax.Array,
) -> CriticNormalizer:
    """Merge valid raw targets into one agent's running moments."""
    valid = jnp.asarray(valid, dtype=bool)
    weights = valid.astype(targets.dtype)
    batch_count = jnp.sum(weights)
    total_count = normalizer.count + batch_count
    batch_sum = jnp.sum(jnp.where(valid, targets, 0.0))
    batch_square_sum = jnp.sum(jnp.where(valid, jnp.square(targets), 0.0))
    mean = (normalizer.count * normalizer.mean + batch_sum) / jnp.maximum(
        total_count, 1.0
    )
    mean_square = (
        normalizer.count * normalizer.mean_square + batch_square_sum
    ) / jnp.maximum(total_count, 1.0)
    return CriticNormalizer(
        count=total_count,
        mean=jnp.where(batch_count > 0.0, mean, normalizer.mean),
        mean_square=jnp.where(
            batch_count > 0.0, mean_square, normalizer.mean_square
        ),
    )


def critic_normalizer_scale(normalizer: CriticNormalizer) -> jax.Array:
    """Return a finite scale without inventing variance for one sample."""
    variance = jnp.maximum(
        normalizer.mean_square - jnp.square(normalizer.mean), 0.0
    )
    return jnp.where(normalizer.count > 1.0, jnp.sqrt(variance + 1e-8), 1.0)


def normalize_critic_values(
    values: jax.Array, normalizer: CriticNormalizer
) -> jax.Array:
    return (values - normalizer.mean) / critic_normalizer_scale(normalizer)


def denormalize_critic_values(
    values: jax.Array, normalizer: CriticNormalizer
) -> jax.Array:
    return values * critic_normalizer_scale(normalizer) + normalizer.mean


def clipped_value_loss(values, old_values, targets, valid, clip_eps, normalizer,
                       normalize_targets):
    """Clipped critic loss with raw-unit clipping and optional loss-only scaling.

    The value head always predicts raw returns. Normalization statistics never
    enter rollout/bootstrap inference or reparameterize weights/Adam state.
    """
    clipped = old_values + jnp.clip(values - old_values, -clip_eps, clip_eps)
    value_error, clipped_error = values-targets, clipped-targets
    if normalize_targets:
        # Centering cancels from the difference. Scale errors directly to
        # avoid subtracting two separately centered large floating-point values.
        scale = critic_normalizer_scale(normalizer)
        value_error, clipped_error = value_error/scale, clipped_error/scale
    return 0.5 * masked_mean(jnp.maximum(jnp.square(value_error),
                                        jnp.square(clipped_error)), valid)


class ActorCritic(nn.Module):
    """Shared network architecture used by each independent actor--critic."""

    activation: str = "relu"
    initial_trade: float = 0.1
    trade_only: bool = False
    trade_threshold: float = DEFAULT_TRADE_THRESHOLD
    critic_time_residual: bool = False

    @nn.compact
    def __call__(
        self, obs: jax.Array, critic_obs: jax.Array | None = None, *, actor_only: bool = False,
    ) -> tuple[PolicyParameters, jax.Array | None]:
        """Return latent policy parameters and a value in raw return units."""
        location = initial_trade_location(self.initial_trade, self.trade_threshold)
        activation = getattr(jax.nn, self.activation, jax.nn.relu)

        policy_features = nn.Dense(64, name="policy_encoder_0")(obs)
        policy_features = activation(policy_features)
        policy_features = nn.Dense(64, name="policy_encoder_1")(policy_features)
        policy_features = activation(policy_features)
        trade_loc = nn.Dense(
            1,
            kernel_init=constant(0.0),
            bias_init=constant(location),
            name="trade_head",
        )(policy_features)[..., 0]
        if self.trade_only:
            biological_rate_loc = jnp.zeros(obs.shape[:-1] + (2,))
        else:
            biological_rate_loc = nn.Dense(
                2,
                kernel_init=constant(0.0),
                bias_init=constant(0.0),
                name="biological_rate_head",
            )(policy_features)
        trade_log_std = self.param("trade_log_std", constant(0.0), (1,))
        biological_rate_log_std = (
            jnp.zeros(2) if self.trade_only else self.param(
                "biological_rate_log_std", constant(0.0), (2,)
            )
        )
        policy = PolicyParameters(
            trade_loc=trade_loc,
            trade_log_std=jnp.broadcast_to(trade_log_std[0], trade_loc.shape),
            biological_rate_loc=biological_rate_loc,
            biological_rate_log_std=jnp.broadcast_to(
                biological_rate_log_std, biological_rate_loc.shape
            ),
        )

        if actor_only:
            return policy, None

        critic_inputs = obs if critic_obs is None else critic_obs
        critic = nn.Dense(64, name="critic_0")(critic_inputs)
        critic = activation(critic)
        critic = nn.Dense(64, name="critic_1")(critic)
        critic = activation(critic)
        critic = nn.Dense(1, name="critic_value")(critic)

        if self.critic_time_residual:
            clock = activation(nn.Dense(16, name="critic_clock_0")(critic_inputs[..., :1]))
            critic = nn.Dense(1, name="critic_clock_value")(clock) + critic

        return policy, jnp.squeeze(critic, axis=-1)


class Trajectory(NamedTuple):
    """PPO rollout fields for one policy, distinct from environment transitions."""

    latent_trade_action: jnp.ndarray
    latent_biological_rate_action: jnp.ndarray
    rate_action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    trade_log_probability: jnp.ndarray
    biological_rate_log_probability: jnp.ndarray
    obs: jnp.ndarray
    info: dict
    critic_valid: jnp.ndarray
    biological_rate_actor_valid: jnp.ndarray
    trade_actor_valid: jnp.ndarray
    terminated: jnp.ndarray
    truncated: jnp.ndarray
    bootstrap_valid: jnp.ndarray
    gae_trace_continues: jnp.ndarray
    bootstrap_observation: jnp.ndarray
    critic_obs: jnp.ndarray | None = None
    bootstrap_critic_obs: jnp.ndarray | None = None
    episode_quarter: jnp.ndarray | None = None


class PPOUpdateMetrics(NamedTuple):
    """Per-species PPO losses and rollout-validity diagnostics."""

    total_loss: jnp.ndarray
    value_loss: jnp.ndarray
    actor_loss: jnp.ndarray
    learning_rate: jnp.ndarray
    approx_kl: jnp.ndarray
    latent_entropy: jnp.ndarray
    clip_fraction: jnp.ndarray
    approx_kl_nonnegative: jnp.ndarray
    gradient_norm: jnp.ndarray
    skipped_minibatches: jnp.ndarray
    omitted_critic_samples: jnp.ndarray
    raw_value_mse: jnp.ndarray
    raw_value_bias: jnp.ndarray
    explained_variance: jnp.ndarray
    explained_variance_defined: jnp.ndarray
    critic_valid_count: jnp.ndarray
    biological_rate_actor_valid_count: jnp.ndarray
    trade_actor_valid_count: jnp.ndarray
    critic_valid_fraction: jnp.ndarray
    biological_rate_actor_valid_fraction: jnp.ndarray
    trade_actor_valid_fraction: jnp.ndarray
    raw_return_mean: jnp.ndarray
    normalized_return_mean: jnp.ndarray
    raw_critic_mean: jnp.ndarray
    normalized_critic_mean: jnp.ndarray
    critic_target_scale: jnp.ndarray
    critic_by_age: dict[str, jax.Array]


def batchify(
    x: Dict[str, jax.Array],
    agent_list: List[str],
    num_envs: int,
    num_actors: int,
) -> jax.Array:
    """Stack per-agent observations as ``(actors, environments, features)``."""
    # I've adapted this as it was collapsing the envs dimension – I don't know how it
    # worked for their code...
    x_inter = jnp.stack([x[a] for a in agent_list])
    return x_inter.reshape((num_actors, num_envs, -1))

def unbatchify(
    x: jax.Array,
    agent_list: List[str],
    num_envs: int,
    num_actors: int,
) -> Dict[str, jax.Array]:
    """Convert an actor-major batch back to the environment's agent mapping."""
    x = x.reshape((num_actors, num_envs, -1))
    return {a: x[i] for i, a in enumerate(agent_list)}


def initialize_runner_state(
    env,
    config: PPOConfig,
    random_streams: RandomStreamContract | None = None,
    rng: jax.Array | None = None,
):
    """Create a fresh, reproducible PPO runner state without an update.

    This keeps network/optimizer initialisation and the first environment reset
    outside the expensive PPO-update executable. Study runners can initialise
    each seed with named streams while sharing one updater across replicates.
    """
    if random_streams is None:
        if rng is None:
            raise ValueError("initialization without named streams requires rng")
        rng, plant_rng, fungus_rng = jax.random.split(rng, 3)
        action_rng = environment_rng = minibatch_rng = rng
    else:
        plant_rng = random_streams.key("plant_initialization")
        fungus_rng = random_streams.key("fungal_initialization")
        action_rng = random_streams.key("policy_action_sampling")
        environment_rng = random_streams.key("environment_variation")
        minibatch_rng = random_streams.key("minibatch_ordering")

    rollout_timesteps = config.NUM_STEPS * config.NUM_ENVS
    total_optimizer_steps = (
        config.TOTAL_TIMESTEPS // rollout_timesteps
        * config.NUM_MINIBATCHES * config.UPDATE_EPOCHS
    )

    def linear_schedule(count):
        return config.LR * jnp.maximum(0.0, 1.0 - count / total_optimizer_steps)

    environment_rng, reset_key = jax.random.split(environment_rng)
    reset_rng = jax.random.split(reset_key, config.NUM_ENVS)
    obs, env_state = jax.vmap(env.reset, in_axes=(0,))(reset_rng)
    init_x = jnp.zeros((1, env.observation_spaces[PLANT].shape[0]))
    init_critic_obs = (
        None if config.CRITIC_MODE == "local"
        else jax.vmap(
            lambda state, observations: env.get_global_obs(
                state, observations, include_soil=config.CRITIC_MODE == "compact_soil",
            )
        )(env_state, obs)[:1]
    )
    policies = {
        PLANT: ActorCritic(
            activation=config.ACTIVATION,
            initial_trade=config.PLANT_INITIAL_TRADE,
            trade_only=config.TRADE_ONLY,
            critic_time_residual=config.CRITIC_MODE == "clock_residual",
            trade_threshold=config.TRADE_THRESHOLD,
        ),
        FUNGUS: ActorCritic(
            activation=config.ACTIVATION,
            initial_trade=config.FUNGUS_INITIAL_TRADE,
            trade_only=config.TRADE_ONLY,
            critic_time_residual=config.CRITIC_MODE == "clock_residual",
            trade_threshold=config.TRADE_THRESHOLD,
        ),
    }
    train_state = {
        PLANT: IPPOTrainState.create(
            apply_fn=policies[PLANT].apply,
            params=policies[PLANT].init(plant_rng, init_x, init_critic_obs),
            tx=optax.adam(learning_rate=linear_schedule),
            critic_normalizer=initial_critic_normalizer(),
            policy_contract=config.policy_contract(PLANT),
        ),
        FUNGUS: IPPOTrainState.create(
            apply_fn=policies[FUNGUS].apply,
            params=policies[FUNGUS].init(fungus_rng, init_x, init_critic_obs),
            tx=optax.adam(learning_rate=linear_schedule),
            critic_normalizer=initial_critic_normalizer(),
            policy_contract=config.policy_contract(FUNGUS),
        ),
    }
    return train_state, env_state, obs, (action_rng, environment_rng, minibatch_rng)


def initial_episode_state(num_envs):
    """Small per-environment counters carried across rollouts and checkpoints."""
    return {
        agent: {"fitness": jnp.zeros(num_envs),
                "length": jnp.zeros(num_envs, dtype=jnp.int32)}
        for agent in (PLANT, FUNGUS)
    }


def update_episode_state(state, rewards, fields):
    """Aggregate completed organism lifetimes without keeping their traces.

    A biological death ends that organism's summary immediately. An already
    dead or absent organism does not produce another summary at truncation.
    """
    updated, summaries = {}, {}
    for agent in (PLANT, FUNGUS):
        valid = fields[agent].critic_valid
        finished = valid & (fields[agent].terminated | fields[agent].truncated)
        fitness = state[agent]["fitness"] + jnp.where(valid, rewards[agent], 0.)
        length = state[agent]["length"] + valid.astype(jnp.int32)
        summaries[agent] = {
            "count": finished.astype(jnp.int32),
            "fitness_sum": jnp.where(finished, fitness, 0.),
            "length_sum": jnp.where(finished, length, 0),
            "biological_terminations": (finished & fields[agent].terminated).astype(jnp.int32),
            "administrative_truncations": (finished & fields[agent].truncated).astype(jnp.int32),
        }
        updated[agent] = {"fitness": jnp.where(finished, 0., fitness),
                          "length": jnp.where(finished, 0, length)}
    return updated, summaries


def make_train(
    env,
    config,
    random_streams: RandomStreamContract | None = None,
    initial_runner_state=None,
    *,
    retain_history: bool = True,
):
    """Build a JIT-compatible independent-PPO trainer for the fixed agent API.

    Each policy consumes its own bounded observation and learns only from the
    validity, bootstrap, and trace controls derived from typed Transitions.
    The returned training output contains both policy states, trajectories,
    losses, advantages, targets, and returns for smoke validation. Set
    ``retain_history=False`` for compact production chunks. Pass the returned
    ``episode_state`` as the third dynamic argument when continuing a chunk to
    preserve episode summaries spanning rollouts. The runner-state ABI stays
    unchanged for existing callers.
    """

    if config.CRITIC_MODE not in CRITIC_MODES:
        raise ValueError(f"CRITIC_MODE must be one of {CRITIC_MODES}")
    global_critic = config.CRITIC_MODE != "local"

    soil_critic = config.CRITIC_MODE == "compact_soil"

    def global_observation(state, observations):
        return env.get_global_obs(state, observations, include_soil=soil_critic)

    def step_with_global_obs(key, state, actions):
        return env.step(
            key, state, actions, include_global_observation=True, include_soil_observation=soil_critic,
        )

    batch_step = jax.vmap(step_with_global_obs if global_critic else env.step)

    gamma = discount_from_half_life(
        getattr(env, "decision_interval_days", env.config.dt),
        config.DISCOUNT_HALF_LIFE_DAYS,
    )
    if gamma == 1.0 and not config.FINITE_HORIZON_RETURNS:
        configured_consumers = []
        if env.config.consumer_mode in ("mixed", "plant-only"):
            configured_consumers.append((PLANT, env.species.plant))
        if env.config.consumer_mode in ("mixed", "fungus-only"):
            configured_consumers.append((FUNGUS, env.species.fungus))
        for agent, traits in configured_consumers:
            if (
                traits.initial_biomass <= 0.0
                or traits.kappa_p <= 0.0
                or traits.death_fraction <= 0.0
            ):
                raise ValueError(
                    "undiscounted PPO requires a guaranteed finite lifetime "
                    f"for each configured consumer; {agent} does not satisfy it"
                )

    if config.NUM_ACTORS != len(env.agents):
        raise ValueError("NUM_ACTORS must match the environment agent count")
    if config.NUM_STEPS % config.NUM_MINIBATCHES != 0:
        raise ValueError("NUM_STEPS must be divisible by NUM_MINIBATCHES")
    rollout_timesteps = config.NUM_STEPS * config.NUM_ENVS
    if config.TOTAL_TIMESTEPS < rollout_timesteps:
        raise ValueError("TOTAL_TIMESTEPS must contain at least one PPO update")
    configured_run_timesteps = getattr(config, "RUN_TIMESTEPS", None)
    run_timesteps = (
        config.TOTAL_TIMESTEPS
        if configured_run_timesteps is None
        else configured_run_timesteps
    )
    if run_timesteps < rollout_timesteps or run_timesteps % rollout_timesteps:
        raise ValueError("RUN_TIMESTEPS must contain whole PPO updates")
    local_width = 6 if env.config.observe_outgoing_trade else 5
    observation_shape = (local_width * getattr(env, "observation_history_frames", 1),)
    if any(env.observation_spaces[agent].shape != observation_shape for agent in env.agents):
        raise ValueError("actor-critic observation spaces must match the environment contract")

    NUM_UPDATES = (
        run_timesteps // config.NUM_STEPS // config.NUM_ENVS
    )
    MINIBATCH_SIZE = rollout_timesteps // config.NUM_MINIBATCHES

    total_optimizer_steps = (
        config.TOTAL_TIMESTEPS // rollout_timesteps
        * config.NUM_MINIBATCHES * config.UPDATE_EPOCHS
    )

    def linear_schedule(count):
        return config.LR * jnp.maximum(0.0, 1.0 - count / total_optimizer_steps)

    # Keep resumed state as a dynamic JAX argument so callers can reuse one
    # compiled executable across updates instead of recompiling per checkpoint.
    resume_mode = initial_runner_state is not None

    def train(rng, resumed_runner_state=initial_runner_state, resumed_episode_state=None):
        """
        Main training function for PPO. 
        --- Steps ---
        1. Initialize the actor-critic network and training state.
        2. Initialize the environment.
        3. Scan over the number of updates:
            a. For each update, perform a full step to update the environment and network.
            b. Calculate advantages using Generalized Advantage Estimation (GAE).
        4. Return the final training state and metrics.
        
        Plant and fungal policies consume their own vectorised observations.
        """
        # Initialize independent plant and fungus networks.  The optional
        # runner state is used by the study checkpoint seam to continue the
        # same optimizer, environment, and named-RNG state.
        plant_policy = ActorCritic(
            activation=config.ACTIVATION,
            initial_trade=config.PLANT_INITIAL_TRADE,
            trade_only=config.TRADE_ONLY,
            critic_time_residual=config.CRITIC_MODE == "clock_residual",
            trade_threshold=config.TRADE_THRESHOLD,
        )
        fungus_policy = ActorCritic(
            activation=config.ACTIVATION,
            initial_trade=config.FUNGUS_INITIAL_TRADE,
            trade_only=config.TRADE_ONLY,
            critic_time_residual=config.CRITIC_MODE == "clock_residual",
            trade_threshold=config.TRADE_THRESHOLD,
        )

        if not resume_mode:
            train_state, env_state, obs, runner_rngs = initialize_runner_state(
                env, config, random_streams, rng
            )
            action_rng, environment_rng, minibatch_rng = runner_rngs
        else:
            if resumed_runner_state is None:
                raise ValueError("resumed trainer requires runner state")
            train_state, env_state, obs, runner_rngs = resumed_runner_state
            for agent in (PLANT, FUNGUS):
                expected = config.policy_contract(agent)
                actual = train_state[agent].policy_contract
                if set(actual) != set(expected):
                    raise ValueError("incompatible trade policy contract in resumed state")
                matches = jnp.all(jnp.stack([actual[k] == expected[k] for k in expected]))
                jax.debug.callback(_require_policy_contract, matches)
            action_rng, environment_rng, minibatch_rng = runner_rngs

        episode_state = resumed_episode_state
        if episode_state is None:
            episode_state = initial_episode_state(config.NUM_ENVS)

        def _update_step(carry, x):
            """
            Full update step for environment and network.
            Collects trajectories using lax.scan, calculates GAE advantages.
            """
            runner_state, episode_state = carry
            def _env_step(carry, x):
                """
                Execute a single step in the environment.
                
                1. Sample actions from the actor network.
                2. Step the environment with the sampled actions.
                3. Collect Transition for the trajectory.
                """
                runner_state, episode_state = carry
                train_state, env_state, last_obs, rngs = runner_state
                action_rng, environment_rng, minibatch_rng = rngs
                action_rng, plant_act_rng, fungus_act_rng = jax.random.split(
                    action_rng, 3
                )
                plant_trade_rng, plant_allocation_rng = jax.random.split(plant_act_rng)
                fungus_trade_rng, fungus_allocation_rng = jax.random.split(fungus_act_rng)

                # Batch observations for the independent plant and fungal policies.
                obs_batch = batchify(
                    last_obs, env.agents, config.NUM_ENVS, config.NUM_ACTORS
                )
                plant_obs_batch, fungus_obs_batch = obs_batch[0], obs_batch[1]
                critic_obs = (
                    jax.vmap(global_observation)(env_state, last_obs) if global_critic else None
                )
                episode_quarter = jnp.minimum((4 * env.episode_fraction(env_state)).astype(jnp.int32), 3)

                # Keep each factor's sampling and likelihood explicit in the rollout.
                plant_policy_parameters, plant_value = plant_policy.apply(
                    train_state[PLANT].params, plant_obs_batch, critic_obs
                )
                plant_latent_trade = plant_policy_parameters.trade_loc + jnp.exp(
                    plant_policy_parameters.trade_log_std
                ) * jax.random.normal(
                    plant_trade_rng, plant_policy_parameters.trade_loc.shape
                )
                plant_latent_biological_rate = jax.lax.cond(
                    config.TRADE_ONLY,
                    lambda _: jnp.zeros_like(plant_policy_parameters.biological_rate_loc),
                    lambda _: plant_policy_parameters.biological_rate_loc
                    + jnp.exp(plant_policy_parameters.biological_rate_log_std)
                    * jax.random.normal(plant_allocation_rng, plant_policy_parameters.biological_rate_loc.shape),
                    operand=None,
                )
                plant_trade_log_probability = normal_log_probability(
                    plant_latent_trade,
                    plant_policy_parameters.trade_loc,
                    plant_policy_parameters.trade_log_std,
                )
                plant_biological_rate_log_probability = jax.lax.cond(
                    config.TRADE_ONLY,
                    lambda _: jnp.zeros_like(plant_trade_log_probability),
                    lambda _: jnp.sum(normal_log_probability(
                        plant_latent_biological_rate, plant_policy_parameters.biological_rate_loc,
                        plant_policy_parameters.biological_rate_log_std), axis=-1),
                    operand=None,
                )
                plant_rate_action = (
                    fixed_allocation_rate_action(trade_latent_to_rate(plant_latent_trade, config.TRADE_THRESHOLD))
                    if config.TRADE_ONLY else latent_to_rate_action(
                        plant_latent_trade, plant_latent_biological_rate, trade_threshold=config.TRADE_THRESHOLD
                    )
                )

                fungus_policy_parameters, fungus_value = fungus_policy.apply(
                    train_state[FUNGUS].params, fungus_obs_batch, critic_obs
                )
                fungus_latent_trade = fungus_policy_parameters.trade_loc + jnp.exp(
                    fungus_policy_parameters.trade_log_std
                ) * jax.random.normal(
                    fungus_trade_rng, fungus_policy_parameters.trade_loc.shape
                )
                fungus_latent_biological_rate = jax.lax.cond(
                    config.TRADE_ONLY,
                    lambda _: jnp.zeros_like(fungus_policy_parameters.biological_rate_loc),
                    lambda _: fungus_policy_parameters.biological_rate_loc
                    + jnp.exp(fungus_policy_parameters.biological_rate_log_std)
                    * jax.random.normal(fungus_allocation_rng, fungus_policy_parameters.biological_rate_loc.shape),
                    operand=None,
                )
                fungus_trade_log_probability = normal_log_probability(
                    fungus_latent_trade,
                    fungus_policy_parameters.trade_loc,
                    fungus_policy_parameters.trade_log_std,
                )
                fungus_biological_rate_log_probability = jax.lax.cond(
                    config.TRADE_ONLY,
                    lambda _: jnp.zeros_like(fungus_trade_log_probability),
                    lambda _: jnp.sum(normal_log_probability(
                        fungus_latent_biological_rate, fungus_policy_parameters.biological_rate_loc,
                        fungus_policy_parameters.biological_rate_log_std), axis=-1),
                    operand=None,
                )
                fungus_rate_action = (
                    fixed_allocation_rate_action(trade_latent_to_rate(fungus_latent_trade, config.TRADE_THRESHOLD))
                    if config.TRADE_ONLY else latent_to_rate_action(
                        fungus_latent_trade, fungus_latent_biological_rate, trade_threshold=config.TRADE_THRESHOLD
                    )
                )

                # Unbatchify the actions to match the environment's expected input format
                env_act = unbatchify(
                    jnp.stack([plant_rate_action, fungus_rate_action]),
                    env.agents, config.NUM_ENVS, config.NUM_ACTORS
                )

                environment_rng, _rng = jax.random.split(environment_rng)
                rng_step = jax.random.split(_rng, config.NUM_ENVS)
                with jax.named_scope("environment_step"):
                    obs, env_state, reward, _, info = batch_step(
                        rng_step, env_state, env_act
                    )
                plant_fields = transition_to_ppo_fields(
                    info["transitions"][PLANT],
                    finite_horizon_returns=config.FINITE_HORIZON_RETURNS,
                )
                fungus_fields = transition_to_ppo_fields(
                    info["transitions"][FUNGUS],
                    finite_horizon_returns=config.FINITE_HORIZON_RETURNS,
                )

                # Collect Trajectory object
                plant_trajectory = Trajectory(
                    latent_trade_action=plant_latent_trade,
                    latent_biological_rate_action=plant_latent_biological_rate,
                    rate_action=plant_rate_action,
                    value=plant_value,
                    reward=reward[PLANT].reshape((config.NUM_ENVS,)),
                    trade_log_probability=plant_trade_log_probability,
                    biological_rate_log_probability=plant_biological_rate_log_probability,
                    obs=plant_obs_batch,
                    info=info[PLANT],
                    critic_valid=plant_fields.critic_valid,
                    biological_rate_actor_valid=(
                        jnp.zeros_like(plant_fields.biological_rate_actor_valid)
                        if config.TRADE_ONLY else plant_fields.biological_rate_actor_valid
                    ),
                    trade_actor_valid=plant_fields.trade_actor_valid,
                    terminated=plant_fields.terminated,
                    truncated=plant_fields.truncated,
                    bootstrap_valid=plant_fields.bootstrap_valid,
                    gae_trace_continues=plant_fields.gae_trace_continues,
                    bootstrap_observation=plant_fields.bootstrap_observation,
                    critic_obs=critic_obs,
                    bootstrap_critic_obs=info.get("final_global_observation"),
                    episode_quarter=episode_quarter,
                )
                fungus_trajectory = Trajectory(
                    latent_trade_action=fungus_latent_trade,
                    latent_biological_rate_action=fungus_latent_biological_rate,
                    rate_action=fungus_rate_action,
                    value=fungus_value,
                    reward=reward[FUNGUS].reshape((config.NUM_ENVS,)),
                    trade_log_probability=fungus_trade_log_probability,
                    biological_rate_log_probability=fungus_biological_rate_log_probability,
                    obs=fungus_obs_batch,
                    info=info[FUNGUS],
                    critic_valid=fungus_fields.critic_valid,
                    biological_rate_actor_valid=(
                        jnp.zeros_like(fungus_fields.biological_rate_actor_valid)
                        if config.TRADE_ONLY else fungus_fields.biological_rate_actor_valid
                    ),
                    trade_actor_valid=fungus_fields.trade_actor_valid,
                    terminated=fungus_fields.terminated,
                    truncated=fungus_fields.truncated,
                    bootstrap_valid=fungus_fields.bootstrap_valid,
                    gae_trace_continues=fungus_fields.gae_trace_continues,
                    bootstrap_observation=fungus_fields.bootstrap_observation,
                    critic_obs=critic_obs,
                    bootstrap_critic_obs=info.get("final_global_observation"),
                    episode_quarter=episode_quarter,
                )

                runner_state = (
                    train_state,
                    env_state,
                    obs,
                    (action_rng, environment_rng, minibatch_rng),
                )

                episode_state, endings = update_episode_state(
                    episode_state, reward,
                    {PLANT: plant_fields, FUNGUS: fungus_fields},
                )
                return (runner_state, episode_state), (
                    plant_trajectory, fungus_trajectory, endings,
                )

            # Scan over the number of steps to collect trajectories for parallel envs, per update.
            with jax.named_scope("rollout"):
                (runner_state, episode_state), (plant_traj, fungus_traj, endings) = jax.lax.scan(
                    _env_step, (runner_state, episode_state), None, config.NUM_STEPS
                )
            episodes = jax.tree.map(lambda values: jnp.sum(values), endings)
            qualification = {
                "allocation_converged": (
                    jnp.all(plant_traj.info['allocation_converged'])
                    & jnp.all(fungus_traj.info['allocation_converged'])
                ),
                "biomass_guard_contact": jnp.any(plant_traj.info['biomass_guard_contact']),
            }

            train_state, env_state, last_obs, rngs = runner_state
            _, plant_bootstrap_values = plant_policy.apply(
                train_state[PLANT].params, plant_traj.bootstrap_observation,
                plant_traj.bootstrap_critic_obs,
            )
            _, fungus_bootstrap_values = fungus_policy.apply(
                train_state[FUNGUS].params, fungus_traj.bootstrap_observation,
                fungus_traj.bootstrap_critic_obs,
            )
            plant_advantages, plant_targets = calculate_gae(
                rewards=plant_traj.reward,
                values=plant_traj.value,
                bootstrap_values=plant_bootstrap_values,
                critic_valid=plant_traj.critic_valid,
                bootstrap_valid=plant_traj.bootstrap_valid,
                gae_trace_continues=plant_traj.gae_trace_continues,
                gamma=gamma,
                gae_lambda=config.GAE_LAMBDA,
            )
            fungus_advantages, fungus_targets = calculate_gae(
                rewards=fungus_traj.reward,
                values=fungus_traj.value,
                bootstrap_values=fungus_bootstrap_values,
                critic_valid=fungus_traj.critic_valid,
                bootstrap_valid=fungus_traj.bootstrap_valid,
                gae_trace_continues=fungus_traj.gae_trace_continues,
                gamma=gamma,
                gae_lambda=config.GAE_LAMBDA,
            )

            train_state = {
                PLANT: train_state[PLANT].replace(
                    critic_normalizer=update_critic_normalizer(
                        train_state[PLANT].critic_normalizer,
                        plant_targets,
                        plant_traj.critic_valid,
                    )
                ),
                FUNGUS: train_state[FUNGUS].replace(
                    critic_normalizer=update_critic_normalizer(
                        train_state[FUNGUS].critic_normalizer,
                        fungus_targets,
                        fungus_traj.critic_valid,
                    )
                ),
            }

            # UPDATE NETWORK
            def _update_epoch(update_state, unused):
                def _update_minibatch(agent_train_state, batch_info):
                    traj_batch, advantages, targets = batch_info

                    def _loss_fn(params, traj_batch, gae, targets):
                        """
                        Calculate the loss for the PPO update. Same implementation as in original
                        Schulman et al. (2017) PPO paper (section 5, eq.(9)).
                        
                        Loss = -L_actor + L_value
                        """
                        # RERUN NETWORK
                        policy_parameters, value = agent_train_state.apply_fn(
                            params, traj_batch.obs, traj_batch.critic_obs
                        )
                        trade_log_probability = normal_log_probability(
                            traj_batch.latent_trade_action,
                            policy_parameters.trade_loc,
                            policy_parameters.trade_log_std,
                        )
                        biological_rate_log_probability = (
                            jnp.zeros_like(traj_batch.trade_log_probability)
                            if config.TRADE_ONLY else jnp.sum(
                                normal_log_probability(
                                    traj_batch.latent_biological_rate_action,
                                    policy_parameters.biological_rate_loc,
                                    policy_parameters.biological_rate_log_std,
                                ), axis=-1,
                            )
                        )

                        # Predictions/old values/targets are raw returns. Apply
                        # the current per-agent scale only inside the loss.
                        value_loss = clipped_value_loss(
                            value, traj_batch.value, targets, traj_batch.critic_valid,
                            config.CLIP_EPS, agent_train_state.critic_normalizer,
                            config.NORMALIZE_CRITIC_TARGETS,
                        )

                        # CALCULATE ACTOR LOSS
                        actor_valid = (
                            traj_batch.trade_actor_valid if config.TRADE_ONLY
                            else traj_batch.biological_rate_actor_valid
                        )
                        log_probability = (
                            trade_log_probability if config.TRADE_ONLY else
                            biological_rate_log_probability + jnp.where(
                                traj_batch.trade_actor_valid, trade_log_probability, 0.0
                            )
                        )
                        old_log_probability = (
                            traj_batch.trade_log_probability if config.TRADE_ONLY else
                            traj_batch.biological_rate_log_probability + jnp.where(
                                traj_batch.trade_actor_valid,
                                traj_batch.trade_log_probability, 0.0
                            )
                        )
                        ratio = jnp.exp(log_probability - old_log_probability)
                        gae = masked_normalize(gae, actor_valid)
                        loss_actor1 = ratio * gae
                        loss_actor2 = (
                            jnp.clip(
                                ratio,
                                1.0 - config.CLIP_EPS,
                                1.0 + config.CLIP_EPS,
                            )
                            * gae
                        )
                        loss_actor = masked_mean(
                            -jnp.minimum(loss_actor1, loss_actor2),
                            actor_valid,
                        )
                        policy_diagnostics = policy_ratio_diagnostics(
                            log_probability, old_log_probability, actor_valid, config.CLIP_EPS,
                        )
                        normal_entropy = lambda log_std: (
                            log_std + 0.5 * (1.0 + jnp.log(2.0 * jnp.pi))
                        )
                        latent_entropy = masked_mean(
                            normal_entropy(policy_parameters.trade_log_std)
                            if config.TRADE_ONLY else
                            jnp.sum(normal_entropy(policy_parameters.biological_rate_log_std), axis=-1)
                            + jnp.where(
                                traj_batch.trade_actor_valid,
                                normal_entropy(policy_parameters.trade_log_std), 0.0
                            ),
                            actor_valid,
                        )
                        total_loss = loss_actor + config.VF_COEF * value_loss
                        return total_loss, (
                            value_loss, loss_actor, policy_diagnostics['approx_kl'], latent_entropy,
                            policy_diagnostics['clip_fraction'], policy_diagnostics['approx_kl_nonnegative'],
                        )

                    def _apply_update(state):
                        grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                        (total_loss, losses), grads = grad_fn(
                            state.params, traj_batch, advantages, targets
                        )
                        return state.apply_gradients(grads=grads), (
                            total_loss,
                            *losses,
                            optax.global_norm(grads),
                            jnp.asarray(0, dtype=jnp.int32),
                            jnp.asarray(0, dtype=jnp.int32),
                        )

                    def _skip_update(state):
                        zero = jnp.asarray(0.0)
                        return state, (
                            zero, zero, zero, zero, zero, zero, zero, zero,
                            jnp.asarray(1, dtype=jnp.int32), jnp.sum(traj_batch.critic_valid),
                        )

                    return jax.lax.cond(
                        jnp.any(
                            traj_batch.trade_actor_valid if config.TRADE_ONLY
                            else traj_batch.biological_rate_actor_valid
                        ),
                        _apply_update,
                        _skip_update,
                        agent_train_state,
                    )

                agent_train_state, traj_batch, advantages, targets, rng = update_state
                rng, _rng = jax.random.split(rng)

                # Flatten time and vector-environment axes into one independent
                # sample axis before shuffling. Every trajectory field (masks,
                # actions, observations, returns) must follow this convention.
                batch_size = MINIBATCH_SIZE * config.NUM_MINIBATCHES
                permutation = jax.random.permutation(_rng, batch_size)
                batch = (traj_batch, advantages, targets)

                batch = jax.tree_util.tree_map(
                    lambda x: x.reshape((batch_size,) + x.shape[2:]), batch
                )

                # Shuffle the batch.
                shuffled_batch = jax.tree_util.tree_map(
                    lambda x: jnp.take(x, permutation, axis=0), batch
                )
                minibatches = jax.tree_util.tree_map(
                    lambda x: jnp.reshape(
                        x, [config.NUM_MINIBATCHES, -1] + list(x.shape[1:])
                    ),
                    shuffled_batch,
                )
                agent_train_state, total_loss = jax.lax.scan(
                    _update_minibatch, agent_train_state, minibatches
                )
                update_state = (agent_train_state, traj_batch, advantages, targets, rng)
                return update_state, total_loss

            # Update the plant policy network.
            update_plant_state = (
                train_state[PLANT],
                plant_traj,
                plant_advantages,
                plant_targets,
                rngs[2],
            )
            with jax.named_scope("plant_optimisation"):
                update_plant_state, plant_loss_info = jax.lax.scan(
                    _update_epoch, update_plant_state, None, config.UPDATE_EPOCHS
                )

            # Update the fungus policy network.
            update_fungus_state = (
                train_state['fungus'], fungus_traj,
                fungus_advantages, fungus_targets,
                update_plant_state[-1]
            )
            with jax.named_scope("fungus_optimisation"):
                update_fungus_state, fungus_loss_info = jax.lax.scan(
                    _update_epoch, update_fungus_state, None, config.UPDATE_EPOCHS
                )

            train_state = {
                PLANT: update_plant_state[0],
                FUNGUS: update_fungus_state[0],
            }
            rngs = (rngs[0], rngs[1], update_fungus_state[-1])

            def _metrics(trajectory, targets, loss_info, state):
                (total_loss, value_loss, actor_loss, approx_kl, latent_entropy,
                 clip_fraction, approx_kl_nonnegative, gradient_norm,
                 skipped_minibatches, omitted_critic_samples) = loss_info
                sample_count = trajectory.critic_valid.size
                critic_count = jnp.sum(trajectory.critic_valid)
                allocation_count = jnp.sum(
                    trajectory.biological_rate_actor_valid
                )
                trade_count = jnp.sum(trajectory.trade_actor_valid)
                normalizer = state.critic_normalizer

                def by_age(quarter):
                    valid = trajectory.critic_valid & (trajectory.episode_quarter == quarter)
                    error = trajectory.value - targets
                    target_mean = masked_mean(targets, valid)
                    return dict(
                        count=jnp.sum(valid),
                        rmse=jnp.sqrt(masked_mean(jnp.square(error), valid)),
                        bias=masked_mean(error, valid),
                        target_variance=masked_mean(jnp.square(targets - target_mean), valid),
                    )

                return PPOUpdateMetrics(
                    critic_by_age=jax.vmap(by_age)(jnp.arange(4)),
                    total_loss=total_loss,
                    value_loss=value_loss,
                    actor_loss=actor_loss,
                    learning_rate=linear_schedule(state.step),
                    approx_kl=approx_kl,
                    latent_entropy=latent_entropy,
                    clip_fraction=clip_fraction,
                    approx_kl_nonnegative=approx_kl_nonnegative,
                    gradient_norm=gradient_norm,
                    skipped_minibatches=skipped_minibatches,
                    omitted_critic_samples=omitted_critic_samples,
                    **critic_prediction_diagnostics(trajectory.value, targets, trajectory.critic_valid),
                    critic_valid_count=critic_count,
                    biological_rate_actor_valid_count=allocation_count,
                    trade_actor_valid_count=trade_count,
                    critic_valid_fraction=critic_count / sample_count,
                    biological_rate_actor_valid_fraction=(
                        allocation_count / sample_count
                    ),
                    trade_actor_valid_fraction=trade_count / sample_count,
                    raw_return_mean=masked_mean(targets, trajectory.critic_valid),
                    normalized_return_mean=masked_mean(
                        normalize_critic_values(targets, normalizer),
                        trajectory.critic_valid,
                    ),
                    raw_critic_mean=masked_mean(
                        trajectory.value, trajectory.critic_valid
                    ),
                    normalized_critic_mean=masked_mean(
                        normalize_critic_values(trajectory.value, normalizer),
                        trajectory.critic_valid,
                    ),
                    critic_target_scale=critic_normalizer_scale(normalizer),
                )

            plant_metrics = _metrics(
                plant_traj, plant_targets, plant_loss_info, train_state[PLANT]
            )
            fungus_metrics = _metrics(
                fungus_traj, fungus_targets, fungus_loss_info, train_state[FUNGUS]
            )

            runner_state = (train_state, env_state, last_obs, rngs)
            if not retain_history:
                return (runner_state, episode_state), (
                    (plant_metrics, fungus_metrics), episodes, qualification,
                )
            return (runner_state, episode_state), (
                (plant_traj, fungus_traj),
                (plant_metrics, fungus_metrics),
                (plant_advantages, fungus_advantages),
                (plant_targets, fungus_targets),
                episodes, qualification,
            )

        # Scan over update steps. Each stochastic subsystem retains its own key.
        if not resume_mode:
            runner_rngs = (action_rng, environment_rng, minibatch_rng)
        runner_state = (train_state, env_state, obs, runner_rngs)
        (runner_state, episode_state), history = jax.lax.scan(
            _update_step, (runner_state, episode_state), None, NUM_UPDATES
        )
        if retain_history:
            ((plant_traj, fungus_traj), (plant_metrics, fungus_metrics),
             (plant_advantages, fungus_advantages), (plant_targets, fungus_targets),
             episodes, qualification) = history
        else:
            (plant_metrics, fungus_metrics), episodes, qualification = history
        jax.debug.callback(
            _require_numerical_qualification,
            jnp.all(qualification['allocation_converged']),
            jnp.any(qualification['biomass_guard_contact']),
        )
        compact = {
            "runner_state": runner_state,
            "episode_state": episode_state,
            "episode_summaries": episodes,
            "qualification": qualification,
            "metrics": {PLANT: plant_metrics, FUNGUS: fungus_metrics},
        }
        if not retain_history:
            return compact

        return {
            **compact,
            "trajectories": (plant_traj, fungus_traj),
            "metrics": {PLANT: plant_metrics, FUNGUS: fungus_metrics},
            "advantages": {
                PLANT: plant_advantages,
                FUNGUS: fungus_advantages,
            },
            "targets": {PLANT: plant_targets, FUNGUS: fungus_targets},
            # GAE lambda-returns are the critic regression targets.
            "returns": {PLANT: plant_targets, FUNGUS: fungus_targets},
        }

    return train
