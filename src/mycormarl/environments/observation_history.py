"""Local policy history over an unchanged numerical environment and critic view."""

from functools import partial

from flax import struct
import jax
import jax.numpy as jnp
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
from jaxmarl.environments.spaces import Box

from mycormarl.environments.autoreset import AutoResetMixin


@struct.dataclass
class ObservationHistoryState:
    """Biological state and episode-local frames, retained across PPO chunks."""

    base: object
    observations: dict

    def __getattr__(self, name):
        return getattr(self.base, name)


class ObservationHistoryMycorMarl(AutoResetMixin, MultiAgentEnv):
    """Prepend current local observations to the previous ``frames - 1`` views.

    Reset repeats the initial observation. Terminal transition observations
    retain pre-reset history; AutoResetMixin selects fresh history for the
    next episode. Global critics continue to receive current observations.
    One frame is an identity wrapper. Frames count policy decisions, including
    when the underlying environment holds actions across numerical substeps.
    """

    def __init__(self, base, *, frames=3):
        if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
            raise ValueError("frames must be a positive integer")
        super().__init__(num_agents=base.num_agents)
        self.base = base
        self.agents = base.agents
        self.action_spaces = base.action_spaces
        self.observation_history_frames = frames
        self.width = base.observation_spaces[self.agents[0]].shape[0]
        self.observation_spaces = {
            a: Box(low=0., high=1., shape=(self.width * frames,), dtype=jnp.float32)
            for a in self.agents
        }

    def __getattr__(self, name):
        return getattr(self.base, name)

    @property
    def agent_classes(self):
        return self.base.agent_classes

    def get_obs(self, state):
        return state.observations

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key):
        observations, state = self.base.reset(key)
        history = {a: jnp.tile(x, self.observation_history_frames)
                   for a, x in observations.items()}
        return history, ObservationHistoryState(state, history)

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key, state, actions):
        observations, following, rewards, dones, info = self.base.step_env(key, state.base, actions)
        retained = (self.observation_history_frames - 1) * self.width
        history = {a: jnp.concatenate((x, state.observations[a][:retained]))
                   for a, x in observations.items()}
        info = dict(info)
        info['transitions'] = {
            a: transition.replace(final_observation=history[a])
            for a, transition in info['transitions'].items()
        }
        return history, ObservationHistoryState(following, history), rewards, dones, info

    def episode_fraction(self, state):
        return self.base.episode_fraction(state.base)

    def get_global_obs(self, state, observations, *, include_soil=False):
        current = {a: x[:self.width] for a, x in observations.items()}
        return self.base.get_global_obs(state.base, current, include_soil=include_soil)
