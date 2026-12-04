"""Compare local and time-aware critics on a shared qualified-grid study."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mycormarl.training import _atomic_write
from qualified_critic.collect import collect
from qualified_critic.paired_ppo import paired_ppo
from qualified_critic.reference import generate_reference
from qualified_critic.score import score


def validate(settings):
    fit = settings["fit_episode_seeds"]
    holdout = settings["holdout_episode_seeds"]
    if not fit or not holdout or len(set(fit + holdout)) != len(fit + holdout):
        raise ValueError("Use nonempty fit and holdout sets with distinct episode seeds")
    if not settings["critic_fit_seeds"] or not settings["ppo_seeds"]:
        raise ValueError("Provide critic fitting seeds and paired PPO seeds")
    if len(set(settings["ppo_seeds"])) != len(settings["ppo_seeds"]):
        raise ValueError("Paired PPO seeds must be unique")
    updates, chunk = settings["ppo_updates"], settings["ppo_chunk_updates"]
    if min(updates, chunk, settings["critic_fit_updates"], settings["critic_fit_minibatch_size"]) <= 0 or updates % chunk:
        raise ValueError("Use positive fitting counts and a whole number of PPO chunks")
    if settings["environment"].get("consumer_mode", "mixed") != "mixed":
        raise ValueError("The paired study requires both plant and fungus")


def run(settings, output, *, early_policy=None, resume=False):
    if resume:
        if not (output / "status.json").is_file():
            raise ValueError("Resume requires an existing study status file")
    else:
        output.mkdir(parents=True, exist_ok=False)
    state = {"status": "running"}

    def progress(phase, **context):
        state.clear()
        state.update(status="running", phase=phase,
                     updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), **context)
        save()

    def save():
        _atomic_write(output / "status.json",
                      (json.dumps(state, indent=2, allow_nan=False) + "\n").encode())

    progress("setup")
    try:
        validate(settings)
        reference_origin = "provided" if early_policy is not None else "trained_in_study"
        manifest = output / "protocol.json"
        if resume and manifest.exists():
            previous = json.loads(manifest.read_text())
            if previous["settings"] != settings or previous["early_policy_origin"] != reference_origin:
                raise ValueError("Study settings or reference origin changed")
        if early_policy is None:
            early_policy = generate_reference(output, settings, progress)
        collect(output, early_policy, settings, progress, reference_origin)
        fit = score(output, progress)
        outcome = paired_ppo(output, fit, progress)
    except (Exception, KeyboardInterrupt) as error:
        state.update(status="failed", error=str(error), traceback=traceback.format_exc())
        save()
        raise
    state.clear()
    state.update(status=outcome, phase="finished")
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--protocol", type=Path,
        default=ROOT / "docs/qualification/qualified-critic-study/protocol.json",
    )
    parser.add_argument("--early-policy", type=Path,
                        help="Reuse a versioned five-feature early policy instead of training one")
    parser.add_argument("--compare-soil", action="store_true",
                        help="Compare compact plus spatial soil observations against compact")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    settings = json.loads(args.protocol.read_text())
    if args.compare_soil:
        settings["compare_soil"] = True
    run(settings, args.output, early_policy=args.early_policy, resume=args.resume)


if __name__ == "__main__":
    main()
