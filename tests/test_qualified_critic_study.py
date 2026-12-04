import json
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("compare_soil", [False, True])
def test_qualified_study_records_and_reuses_whole_episodes(tmp_path, compare_soil):
    repo = Path(__file__).resolve().parents[1]
    protocol = json.loads(
        (repo / "docs/qualification/qualified-critic-study/protocol.json").read_text()
    )
    protocol["environment"].update(
        max_steps=8, soil_radius_cm=.2, soil_depth_cm=.2,
        radial_interval_cm=.1, depth_interval_cm=.1,
    )
    protocol.update(
        fit_episode_seeds=[11], holdout_episode_seeds=[12],
        critic_fit_seeds=[13], critic_fit_updates=2, critic_fit_minibatch_size=4,
        early_checkpoint_transitions=8,
        reference_ppo=dict(TOTAL_TIMESTEPS=16, NUM_ENVS=1, NUM_STEPS=4,
                           NUM_MINIBATCHES=1, UPDATE_EPOCHS=1),
        ppo_updates=2, ppo_chunk_updates=1, ppo_seeds=[42, 43],
        ppo=dict(NUM_ENVS=1, NUM_STEPS=4, NUM_MINIBATCHES=1, UPDATE_EPOCHS=1),
    )
    config = tmp_path / "protocol.json"
    config.write_text(json.dumps(protocol))
    output = tmp_path / "study"
    command = [sys.executable, str(repo / "scripts/qualified_critic_study.py"),
               str(output), "--protocol", str(config)]
    if compare_soil:
        command.append("--compare-soil")
    subprocess.run(command, check=True)
    report = json.loads((output / "report.json").read_text())
    assert report["protocol"]["early_policy_origin"] == "trained_in_study"
    assert len(report["episodes"]) == 4 and report["rejected"] == []
    metrics = (output / "reference-training" / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(row)["timesteps"] for row in metrics] == [4, 8]
    for group in report["results"].values():
        assert group["fit_ids"] == [11] and group["test_ids"] == [12]
        for agent in group["agents"].values():
            expected = {"time_only", "compact", "compact_soil"} if compare_soil else {
                "time_only", "local", "compact", "clock_residual",
            }
            assert set(agent) == expected
            assert agent["compact"]["trials"][0]["pooled"]["count"] == 8
    assert json.loads((output / "status.json").read_text())["phase"] == "finished"
    episode = output / "initial-11.npz"
    saved_time = episode.stat().st_mtime_ns
    early = output / "early-policy.msgpack"
    original_policy = early.read_bytes()
    early.unlink()  # Simulate an interruption between checkpointing and policy export.
    subprocess.run([*command, "--resume"], check=True)
    assert early.read_bytes() == original_policy
    assert (output / "reference-training" / "metrics.jsonl").read_text().splitlines() == metrics
    assert episode.stat().st_mtime_ns == saved_time
