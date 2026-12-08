"""Public checkpoint-evaluation contracts."""

import jax
import pytest
from flax import serialization
from flax.core import freeze, unfreeze

import mycormarl.checkpoint_evaluation as checkpoint_evaluation_module
from mycormarl.algos.ppo import ActorCritic
from mycormarl.policy_artifacts import ACTOR_INTERFACE_VERSION
from mycormarl.checkpoint_evaluation import (
    LatentLocationEvaluation,
    SampledPolicyEvaluation,
    evaluate_checkpoint,
    evaluate_policy_summary,
    evaluate_policy_parameters,
    save_evaluation_artifact,
    save_evaluation_summary_artifact,
)
from mycormarl.environments.base_mycor import FUNGUS, PLANT, BaseMycorMarl
from mycormarl.fungus.traits import FungusTraits
from mycormarl.params import EnvConfig, SpeciesParams
from mycormarl.plant.traits import PlantTraits


def test_held_evaluation_reports_physical_duration_and_short_final_interval_growth_rates():
    import math
    from mycormarl.environments.policy_interval import PolicyIntervalMycorMarl
    from test_stoichiometric_actions import pool_environment
    env = PolicyIntervalMycorMarl(pool_environment(dt=.05,max_steps=3),
        decision_interval_days=.1,max_episode_steps=2)
    actor = ActorCritic()
    observations,_ = env.reset(jax.random.PRNGKey(0))
    parameters = {a:actor.init(jax.random.PRNGKey(i+1),observations[a]) for i,a in enumerate(env.agents)}
    episode = evaluate_policy_parameters(env,parameters,episodes=1,actor=actor).episodes[0]
    assert episode.summary['duration_days'] == pytest.approx(.15)
    assert [row['time_days'] for row in episode.trace] == pytest.approx([.1,.15])
    initial = episode.initial_state['living_biomass'][PLANT]
    first = episode.trace[0]['state']['living_biomass'][PLANT]
    final = episode.trace[1]['state']['living_biomass'][PLANT]
    assert episode.trace[0]['interval_rgr_per_day'][PLANT] == pytest.approx(math.log(first/initial)/.1)
    assert episode.trace[1]['interval_rgr_per_day'][PLANT] == pytest.approx(math.log(final/first)/.05)
    assert episode.summary['episode_rgr_per_day'][PLANT] == pytest.approx(math.log(final/initial)/.15)


def _environment():
    return BaseMycorMarl(
        EnvConfig(
            max_steps=2,
            dt=0.05,
            soil_radius_cm=0.2,
            soil_depth_cm=0.2,
            radial_interval_cm=0.1,
            depth_interval_cm=0.1,
        ),
        SpeciesParams(PlantTraits(kappa_c=0.0, kappa_p=0.0), FungusTraits(kappa_c=0.0, kappa_p=0.0)),
    )


def _parameters(environment):
    actor = ActorCritic()
    observations, _ = environment.reset(jax.random.PRNGKey(0))
    return {
        agent: actor.init(jax.random.PRNGKey(index + 1), observations[agent])
        for index, agent in enumerate((PLANT, FUNGUS))
    }


def test_latent_location_evaluation_is_reproducible_at_declared_horizon():
    """The public evaluator transforms actor locations without sampling."""
    environment = _environment()
    parameters = _parameters(environment)

    first = evaluate_policy_parameters(
        environment, parameters, episodes=1, protocol="latent-location", seed=17
    )
    second = evaluate_policy_parameters(
        environment, parameters, episodes=1, protocol="latent-location", seed=17
    )

    assert first == second
    assert first.protocol == "latent-location"
    assert len(first.episodes) == 1
    assert len(first.episodes[0].trace) == 2
    assert first.episodes[0].trace[-1]["truncated"] is True
    for agent in (PLANT, FUNGUS):
        assert first.episodes[0].trace[0]['actions'][agent] == pytest.approx(
            [.1,.3465735903,.3465735903], abs=1e-7)


def test_training_checkpoint_with_old_four_rate_metadata_is_rejected(tmp_path):
    checkpoint = tmp_path / 'legacy-training.msgpack'
    checkpoint.write_bytes(serialization.msgpack_serialize({
        'format':'mycormarl-ppo-checkpoint', 'format_version':1,
        'metadata':{'actor_interface_version':'two-head-latent-v1',
                    'environment_state_schema_version':'state-v2'},
        'runner_state':{},
    }))
    with pytest.raises(ValueError, match='incompatible training checkpoint'):
        evaluate_checkpoint(checkpoint, _environment(), episodes=1)


def test_sampled_diagnostic_has_a_distinct_type_and_complete_recomputable_trace():
    """Stochastic diagnostics cannot be mistaken for primary learned outcomes."""
    environment = _environment()
    parameters = _parameters(environment)

    deterministic = evaluate_policy_parameters(
        environment, parameters, episodes=1, protocol="latent-location", seed=3
    )
    sampled = evaluate_policy_parameters(
        environment, parameters, episodes=1, protocol="sampled-policy", seed=3
    )

    assert isinstance(deterministic, LatentLocationEvaluation)
    assert isinstance(sampled, SampledPolicyEvaluation)
    assert type(deterministic) is not type(sampled)
    row = deterministic.episodes[0].trace[0]
    assert {
        "actions", "reproductive_fitness", "gross_growth", "limitation",
        "uptake_mg", "maintenance_p_required_mg", "transfers", "operational_at_start",
        "operational_at_end", "biological_termination", "truncated", "state",
    } <= row.keys()
    assert "uptake_sufficient" not in row
    assert {
        "raw_biomass", "living_biomass", "pools", "soil_inventory_micromol",
        "loss_counters",
    } <= row["state"].keys()
    summary = deterministic.episodes[0].summary
    assert {
        "cumulative_reproductive_fitness", "final_raw_biomass",
        "final_living_biomass", "cumulative_gross_growth", "episode_rgr_per_day",
    } <= summary.keys()


def test_checkpoint_evaluation_and_artifact_preserve_the_complete_trace(tmp_path):
    """A versioned trainer checkpoint produces a standalone scientific artifact."""
    environment = _environment()
    parameters = _parameters(environment)
    checkpoint = tmp_path / "checkpoint.msgpack"
    checkpoint.write_bytes(serialization.msgpack_serialize({
        "format": "mycormarl-ppo-checkpoint",
        "format_version": 1,
        "metadata": {
            "actor_interface_version": ACTOR_INTERFACE_VERSION,
            "environment_state_schema_version": "state-v2",
            "actor_configuration": {"activation": "relu", "trade_only": False, "trade_threshold": .01},
        },
        "runner_state": {
            "0": {
                agent: {"params": serialization.to_state_dict(parameters[agent])}
                for agent in (PLANT, FUNGUS)
            }
        },
    }))

    result = evaluate_checkpoint(checkpoint, environment, episodes=1, seed=8)
    artifact = tmp_path / "evaluation.json"
    save_evaluation_artifact(artifact, result, checkpoint=checkpoint)

    assert artifact.exists()
    assert '"protocol": "latent-location"' in artifact.read_text(encoding="utf-8")


@pytest.mark.parametrize("protocol", ["latent-location", "sampled-policy"])
def test_checkpoint_evaluation_reconstructs_the_saved_actor_activation(tmp_path, protocol):
    """Checkpoint evaluation must not apply tanh-trained weights with ReLU."""
    environment = _environment()
    actor = ActorCritic(activation="tanh", trade_threshold=.2)
    observations, _ = environment.reset(jax.random.PRNGKey(0))
    parameters = {
        agent: actor.init(jax.random.PRNGKey(index + 1), observations[agent])
        for index, agent in enumerate((PLANT, FUNGUS))
    }
    for agent in (PLANT, FUNGUS):
        mutable = unfreeze(parameters[agent])
        mutable["params"]["trade_head"]["kernel"] = (
            mutable["params"]["trade_head"]["kernel"] * 3.0 + 1.0
        )
        parameters[agent] = freeze(mutable)
    checkpoint = tmp_path / "checkpoint.msgpack"
    checkpoint.write_bytes(serialization.msgpack_serialize({
        "format": "mycormarl-ppo-checkpoint",
        "format_version": 1,
        "metadata": {
            "actor_interface_version": ACTOR_INTERFACE_VERSION,
            "environment_state_schema_version": "state-v2",
            "actor_configuration": {"activation": "tanh", "trade_only": False, "trade_threshold": .2},
        },
        "runner_state": {
            "0": {
                agent: {"params": serialization.to_state_dict(parameters[agent])}
                for agent in (PLANT, FUNGUS)
            }
        },
    }))

    # Compare actor reconstruction using the same restored array representation.
    # FrozenDict/JAX versus restored dict/NumPy inputs can compile with a
    # one-ULP action difference, unrelated to the saved actor configuration.
    restored = serialization.msgpack_restore(checkpoint.read_bytes())
    restored_parameters = {
        agent: restored["runner_state"]["0"][agent]["params"]
        for agent in (PLANT, FUNGUS)
    }
    expected = evaluate_policy_parameters(
        environment, restored_parameters, episodes=1, seed=8, actor=actor, protocol=protocol,
    )
    actual = evaluate_checkpoint(checkpoint, environment, episodes=1, seed=8, protocol=protocol)

    assert actual == expected


def test_checkpoint_evaluation_reconstructs_the_saved_trade_only_actor():
    """Scalar trade checkpoints must not be evaluated as full allocation actors."""
    actor = checkpoint_evaluation_module._actor_from_checkpoint_metadata({
        "actor_configuration": {"activation": "tanh", "trade_only": True, "trade_threshold": .01},
    })

    assert actor.trade_only is True


@pytest.mark.parametrize("configuration", [
    None,
    {"activation": "tanh", "trade_only": False},
    {"activation": "tanh", "trade_only": False, "trade_threshold": -.01},
])
def test_current_checkpoint_actor_requires_explicit_valid_threshold(configuration):
    with pytest.raises(ValueError):
        checkpoint_evaluation_module.actor_from_checkpoint_metadata({
            "actor_configuration": configuration,
        })


def test_checkpoint_summary_artifact_includes_final_biomass_for_post_analysis(tmp_path):
    """Compact checkpoint JSONs retain the biomass endpoints needed for plots."""
    environment = _environment()
    summary = evaluate_policy_summary(
        environment, _parameters(environment), episodes=1, seed=8,
    )
    artifact = tmp_path / "evaluation-summary.json"
    save_evaluation_summary_artifact(artifact, summary, checkpoint="checkpoint.msgpack")

    saved = __import__("json").loads(artifact.read_text(encoding="utf-8"))["summary"]
    assert set(saved["final_raw_biomass"]) == {PLANT, FUNGUS}
    assert set(saved["final_living_biomass"]) == {PLANT, FUNGUS}
    assert saved["final_living_biomass"][PLANT] > 0.0


def test_survivor_continues_after_partner_death_until_the_declared_horizon():
    """Biological death is not confused with the administrative horizon."""
    environment = BaseMycorMarl(
        EnvConfig(
            max_steps=2, dt=0.05, soil_radius_cm=0.2, soil_depth_cm=0.2,
            radial_interval_cm=0.1, depth_interval_cm=0.1,
        ),
        SpeciesParams(
            PlantTraits(kappa_c=0.0, kappa_p=0.0),
                FungusTraits(initial_c_pool=0.0, kappa_c=100.0, kappa_p=0.0),
        ),
    )

    result = evaluate_policy_parameters(
        environment, _parameters(environment), episodes=1, seed=5
    )

    first, second = result.episodes[0].trace
    assert first["biological_termination"][FUNGUS] is True
    assert first["truncated"] is False
    assert second["operational_at_start"][PLANT] is True
    assert second["operational_at_start"][FUNGUS] is False
    assert second["truncated"] is True


def test_public_policy_execution_seam_rejects_unknown_protocol():
    import pytest
    from mycormarl.checkpoint_evaluation import policy_actions
    with pytest.raises(ValueError, match="unsupported policy evaluation protocol"):
        policy_actions(None, {}, {}, "unknown", jax.random.PRNGKey(7))


def test_summary_evaluates_explicit_reset_results_without_reusing_old_conditions():
    from dataclasses import replace
    environment = _environment()
    parameters = _parameters(environment)
    default = evaluate_policy_summary(environment, parameters, episodes=1, seed=12)
    for concentration in (.1, 10., .1):
        reference_environment = BaseMycorMarl(
            replace(environment.config, initial_solution_p_um=concentration), environment.species)
        condition = reference_environment.reset(jax.random.PRNGKey(7))
        actual = evaluate_policy_summary(environment, parameters, episodes=1, seed=12,
                                         initial_condition=condition)
        expected = evaluate_policy_summary(reference_environment, parameters, episodes=1, seed=12)
        assert actual == expected
    assert evaluate_policy_summary(environment, parameters, episodes=1, seed=12) == default


def test_summary_requires_one_episode_for_an_explicit_reset_result():
    environment = _environment()
    with pytest.raises(ValueError, match='exactly one episode'):
        evaluate_policy_summary(environment, _parameters(environment), episodes=2,
                                initial_condition=environment.reset(jax.random.PRNGKey(0)))
