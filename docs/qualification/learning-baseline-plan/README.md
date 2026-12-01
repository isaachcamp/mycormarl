# Production learning-baseline plan

This is a **dry-run manifest**, not an executed study or accepted learning result.
Generated through the public `scripts/learning_baseline.py --dry-run` interface
on 1 December 2026. `manifest.json` retains all effective environment/PPO settings,
training/evaluation seeds and source/dependency hashes from this checkout.

The manually submitted Orchid job uses:

- Training seeds 42, 43 and 44; paired evaluation seed 10000.
- The full production mixed environment: 50 cm radius × 100 cm depth,
  0.05 cm spatial spacing, 0.025 day timestep and 365-day episode horizon.
- 32 environments × 128 rollout steps, four epochs and four minibatches.
- 1,835,008 transitions (448 updates) per seed, with 256-update chunks and a
  final 192-update chunk; finite-horizon undiscounted returns.
- Initial/static controls and full frozen-policy numerical/refinement evaluation.

Once the pending audit/baseline files are committed, pushed and pulled into the
remote checkout, submit from that checkout:

```bash
sbatch scripts/slurm/learning_baseline.sbatch "$HOME/marl-baseline"
```

The earlier optimisation-only commit does not contain this baseline pipeline.
The Slurm job creates its own fresh study directory and manifest; do not submit
this retained preview directory as an executed or resumable result. Remote
source/dependency identities should be checked against the intended version.
Runtime and GPU provenance are recorded by the actual job, not this preview.

See [the protocol](../../learning-baseline.md) for output interpretation, failed
qualification handling and resubmission into an existing study.
