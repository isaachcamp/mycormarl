"""Versioned persistence for independent-PPO policy parameters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from flax import serialization

from mycormarl.algos.ppo import ActorCritic, PPOConfig
from mycormarl.policy_actions import validate_actor_configuration


POLICY_ARTIFACT_FORMAT = "mycormarl-ippo-policy"
POLICY_ARTIFACT_VERSION = 1
ACTOR_INTERFACE_VERSION = "three-latent-zero-trade-rate-v3"
ENVIRONMENT_STATE_SCHEMA_VERSION = "state-v2"


@dataclass(frozen=True)
class PolicyArtifact:
    """A loaded policy bundle and the contracts required to use it safely."""

    parameters: Mapping[str, Any]
    consumer_mode: str
    actor_interface_version: str
    environment_state_schema_version: str
    actor_configuration: Mapping[str, Any]
    training_configuration: Mapping[str, Any]
    trade_initialization: Mapping[str, Any]
    random_streams: Mapping[str, Any] | None = None

    def actor(self) -> ActorCritic:
        """Reconstruct evaluation with the saved threshold and control mode."""
        return ActorCritic(**self.actor_configuration)


def save_policy_artifact(
    path: str | Path,
    parameters: Mapping[str, Any],
    *,
    consumer_mode: str,
    ppo_config: PPOConfig,
    random_streams: Any = None,
) -> None:
    """Save policy parameters with explicit interface compatibility metadata."""
    payload = {
        "format": POLICY_ARTIFACT_FORMAT,
        "format_version": POLICY_ARTIFACT_VERSION,
        "actor_interface_version": ACTOR_INTERFACE_VERSION,
        "environment_state_schema_version": ENVIRONMENT_STATE_SCHEMA_VERSION,
        "consumer_mode": consumer_mode,
        "parameters": parameters,
        "actor_configuration": ppo_config.actor_configuration(),
        "training_configuration": asdict(ppo_config),
        "trade_initialization": ppo_config.trade_initialization(),
    }
    if random_streams is not None:
        payload["random_streams"] = (
            random_streams.to_dict()
            if hasattr(random_streams, "to_dict")
            else random_streams
        )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(serialization.msgpack_serialize(payload))


def load_policy_artifact(path: str | Path) -> PolicyArtifact:
    """Load a policy bundle produced for the current public interfaces."""
    payload = serialization.msgpack_restore(Path(path).read_bytes())
    if (
        not isinstance(payload, dict)
        or payload.get("format") != POLICY_ARTIFACT_FORMAT
    ):
        raise ValueError(
            "incompatible unversioned policy artifact; retrain and save with "
            "the current actor interface"
        )
    if payload.get("format_version") != POLICY_ARTIFACT_VERSION:
        raise ValueError(
            "incompatible policy artifact format version; use a matching "
            "MycorMARL release"
        )
    if payload.get("actor_interface_version") != ACTOR_INTERFACE_VERSION:
        raise ValueError(
            "incompatible actor interface version; retrain the saved policy"
        )
    if (
        payload.get("environment_state_schema_version")
        != ENVIRONMENT_STATE_SCHEMA_VERSION
    ):
        raise ValueError(
            "incompatible environment state schema version; saved environment "
            "state and policies must be regenerated"
        )
    configuration = payload.get("actor_configuration")
    validate_actor_configuration(configuration)
    try:
        config = PPOConfig(**payload["training_configuration"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("incompatible policy training configuration") from error
    if (configuration != config.actor_configuration()
            or payload.get("trade_initialization") != config.trade_initialization()):
        raise ValueError("inconsistent policy action contract or initialization provenance")
    return PolicyArtifact(
        parameters=payload["parameters"],
        consumer_mode=payload["consumer_mode"],
        actor_interface_version=payload["actor_interface_version"],
        environment_state_schema_version=payload[
            "environment_state_schema_version"
        ],
        actor_configuration=configuration,
        training_configuration=payload["training_configuration"],
        trade_initialization=payload["trade_initialization"],
        random_streams=payload.get("random_streams"),
    )
