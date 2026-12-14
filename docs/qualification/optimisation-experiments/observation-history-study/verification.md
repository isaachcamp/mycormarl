# Repository integration verification — 4 December 2026

## Scope and provenance

The integration uses the existing `codex/marl-optimisation` worktree and
the qualified critic study's Python/CLI/Slurm interfaces. The historical
experiment remains identified as source `1854d18`, rather than being
relabeled as a run of the current integration. Compact historical evidence
and the original analysis/provenance/checkpoint audit are retained beside
the summary. The new default protocol explicitly records the uniform
initial-P field and the historical trade initialization rates.

No new full-grid scientific study, heterogeneous-field performance campaign,
or GPU job was run during integration. Tiny uniform/depth-profile fixtures
exercise the software API and do not extend the historical scientific claim.

## Checks run

The interpreter was the existing project `.venv/bin/python` at
`/Users/campbelli/Documents/MARL-community-assembly/code/mycormarl/.venv/bin/python`.
Commands ran in the optimisation worktree with `PYTHONPATH=src`,
`PYTHONDONTWRITEBYTECODE=1`, and a writable temporary Matplotlib cache.

```bash
python -m pytest -q -p no:cacheprovider \
  tests/test_observation_history.py \
  tests/test_observation_history_study.py \
  tests/test_observation_history_launcher.py \
  tests/test_compact_critic.py tests/test_soil_critic_observation.py
```

**26 passed in 129.90 seconds.** Coverage includes:

- Three-frame ordering across multiple policy steps; pre-reset terminal
  bootstrap history; reset isolation; held-action policy intervals.
- One-frame identity with the original environment across autoreset;
  unchanged compact and optional soil critic views; standard observation,
  action-space and agent-class lookups; invalid frame counts.
- Real two-seed, two-arm PPO training/evaluation through the public study
  CLI; correct six/eighteen-input checkpoint shapes; completed resume without
  checkpoint rewrites; recovery of checkpointed chunks missing from the report.
- Configuration/profile changes and tampered completed checkpoints rejected
  on resume; no aggregate means for a rejected subset of pairs.
- A real tiny depth-profile run labeled as a separate initial-P treatment.
- Scheduler/interpreter stubs checking protocol and resume forwarding,
  persistent logs/exit codes, CPU preflight rejection and child failure
  propagation. These are launcher contract checks, not GPU execution evidence.
- Existing compact, residual and spatial-soil critic contracts.

Additional regression command:

```bash
python -m pytest -q -p no:cacheprovider \
  tests/test_observation_history_launcher.py \
  tests/test_ppo_actor.py tests/test_decision_intervals.py
```

**21 passed in 62.50 seconds.** The three launcher cases overlap the main
suite; 44 distinct tests passed across these commands. The subsequent review
fixes affected only the new history wrapper/runner and were covered by the
final 26-test run. Existing unwrapped actor/interval behavior was unchanged.
The only emitted warning was the installed JAXopt deprecation warning.

`bash -n scripts/slurm/observation_history_study.sbatch` and
`git diff --check` passed. New Python sources parse and all protocol/evidence
JSON loads. The retained fitness values were compared with the original
sandbox results; means were independently recomputed with `math.fsum`.
The uniform initial concentration/profile, completed budgets and numerical
qualification flags were checked, and documentation links were verified.

## Review and fixes

No outstanding actionable findings remain after the final checks.

- Fixed inherited abstract `get_obs`/`agent_classes` methods with explicit
  implementations and a regression test for the environment lookup API.
- Checkpoint payloads carry chunk history plus case/protocol identity so a
  stale report can recover a newer checkpoint. Missing retained checkpoints
  fail rather than silently restarting a partially completed case. Completed
  checkpoint digests and update counts are verified before reuse.
- Compilation is per case, avoiding the original sandbox runner's optimizer
  closure metadata mismatch across seeds. Unexpected infrastructure failures
  retain a traceback; recognized numerical failures remain treatment rejections.
- No successful subset is pooled when any requested pair is rejected.
- Source/runtime/configuration identity is checked on resume. History remains
  actor-side; the compact critic sees current observations throughout.

Residual scientific limits are the three-seed, short-budget, fixed uniform
initial-P protocol and the added-capacity confound. Heterogeneous-field
usefulness and longer-term learning remain untested. A real Orchid GPU
submission was not performed. Unrelated pre-existing worktree changes were
preserved.

This file and the summary retain project-local continuity; no external
tracker, publication, commit, or push was performed for the integration.
