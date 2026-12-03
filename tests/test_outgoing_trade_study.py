from datetime import datetime, timedelta
import json
from pathlib import Path
import subprocess
import sys


def test_study_reports_paired_runs_and_whole_episode_diagnostics(tmp_path):
    config = tmp_path / "protocol.json"
    config.write_text(json.dumps({
        "environment": dict(max_steps=3, soil_radius_cm=.2, soil_depth_cm=.2,
                            radial_interval_cm=.1, depth_interval_cm=.1),
        "ppo": dict(NUM_ENVS=1, NUM_STEPS=2, NUM_MINIBATCHES=1,
                    UPDATE_EPOCHS=1, TOTAL_TIMESTEPS=4),
        "early_transitions": 2, "seeds": [42, 43],
        "fit_episodes": 2, "test_episodes": 1, "fit_steps": 2,
    }))
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "study"
    process = subprocess.run(
        [sys.executable, "scripts/outgoing_trade_study.py", str(config), str(output)],
        cwd=root, check=True, capture_output=True, text=True,
    )
    checkpoint_lines = [
        line for line in process.stdout.splitlines() if "checkpoint saved:" in line
    ]
    assert len(checkpoint_lines) == 8
    assert all(datetime.fromisoformat(line.split()[0]).utcoffset() == timedelta(0)
               for line in checkpoint_lines)
    assert any("outgoing_trade/43/latest.msgpack" in line and "update=2/2" in line
               for line in checkpoint_lines)
    result = json.loads((output / "report.json").read_text())
    assert result["status"] == "completed"
    assert result["protocol"]["early_transitions"] == 2
    assert (output / "early-policy.msgpack").is_file()
    assert set(result["frozen_policy"]) == {"initial", "early"}
    for diagnostic in result["frozen_policy"].values():
        assert set(diagnostic["fit_episode_ids"]).isdisjoint(diagnostic["test_episode_ids"])
        for agent in ("plant", "fungus"):
            metrics = diagnostic["agents"][agent]
            assert metrics["sample_count"] == 3
            assert metrics["target_variance"] >= 0
            for arm in ("baseline", "outgoing_trade"):
                assert metrics[arm]["rmse"] >= 0
    assert result["ppo_target_audit"]["lambda_one_matches_episode_returns"]
    assert [row["seed"] for row in result["paired_ppo"]] == [42, 43]
    for pair in result["paired_ppo"]:
        assert set(pair["fitness_change"]) == {"plant", "fungus"}
        for arm in ("baseline", "outgoing_trade"):
            assert pair[arm]["status"] == "passed_numerical_checks"
            assert set(pair[arm]["fitness"]) == {"plant", "fungus"}
            assert set(pair[arm]["survival_fraction"]) == {"plant", "fungus"}



def test_study_records_unexpected_setup_error(tmp_path):
    config = tmp_path / "protocol.json"
    config.write_text("{}")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "study"
    process = subprocess.run(
        [sys.executable, "scripts/outgoing_trade_study.py", str(config), str(output)],
        cwd=root, capture_output=True, text=True,
    )
    assert process.returncode == 1
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "failed"
    assert report["phase"] == "setup"
    assert report["failure"]["type"] == "KeyError"
    assert "seeds" in report["failure"]["traceback"]
