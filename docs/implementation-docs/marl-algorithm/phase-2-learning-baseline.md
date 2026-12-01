# Phase 2: trustworthy learning baseline

Execution Route: standard. Dependency: phase 1's audit and diagnostics.

First resolve normalization issue #103, then qualify evaluation and establish
actual multi-seed results. A small-grid CLI smoke is not the scientific baseline.
Do not mark this phase complete on pipeline implementation alone.

- [x] Define and test raw-return critic predictions with loss-only normalization.
  Updating target statistics must not change predictions, parameters or optimizer
  coordinates. Keep raw-unit value clipping and existing Adam/mask/RNG contracts.
- [x] Verify normalization-on/off parity at LR=0, wide reward scales, all consumer
  modes, nonzero-LR learning and checkpoint continuation. Retain before/after
  evidence for issue #103 and document why full PopArt was not introduced.
- [x] Reproduce and localize annual evaluation biomass-guard failures through the
  public evaluation path. Report invalid trajectories with their first failing
  physical time/state; do not raise the guard or silently shorten the horizon.
- [x] Establish a declared qualified evaluation protocol with reproductive fitness,
  survival and independently recomputable phosphorus accounts. Record uncertainty
  and any unresolved scientific limits before accepting learned outcomes.
- [ ] Run baseline training/evaluation across several named seeds, retaining full
  configuration, source/dependency identity, checkpoint/policy identity, training
  diagnostics and evaluation outcomes. Compare against initial/static references.
- [ ] Review results and pipeline, rerun affected tests and verify all phase tasks.

Initial stack is unchanged: JAX/Flax/Optax, bounded run_training checkpoints,
existing train/sweep CLIs and production checkpoint evaluation. No new dependency
or change to the declared finite-horizon reward objective is planned.

The raw-head choice preserves the existing network and optimizer coordinates:
V_theta(s) remains in raw return units; when enabled, the critic loss compares
(V-mu)/sigma with (target-mu)/sigma. This keeps centering/scaling out of inference
and GAE, unlike the previous normalized-head implementation. It is a correction
of that contract, not a claim of reward-scale-invariant Adam or a performance gain.

## Evidence and status

The first four tasks are implemented and checked, but this phase is incomplete:
no accepted multi-seed learned baseline has been produced.

- Normalization regression first failed on the old normalized-head path (six of
  eight rollout predictions differed from raw-head predictions), then passed with
  loss-only scaling. Dedicated checks include zero-LR inference and GAE parity,
  raw-unit clipping, exact loss derivatives, empty masks and return-unit scaling.
- The combined critic/actor/GAE/diagnostic/history/numerical-failure/sweep suite
  passed 82 tests in 138.48 s. The evaluation suite passed 25 tests in 23.48 s.
  Final first-failure/reference-CLI checks passed five tests in 19.20 s, including
  first contact at step two rather than the final state of a four-step scan.
- Final combined corrected-normalization / training-evaluation / saved-CLI-metrics
  integration check passed seven tests in 26.49s after the evaluation changes.
- The corrected fixed-observation probe reports exactly zero raw-value drift for
  both species, unchanged parameter leaves and agreement with actual production
  rollout predictions. Source/dependency evidence is retained separately from the
  original before-fix artifact.
- Production annual untrained-reference check completed, rejected at step13,815 /
  day345.375 with plant biomass50g and allocation convergence true. Full retained
  evidence: docs/qualification/initial-policy-annual/. Runtime205.67s onCPU.
  This reproduces the class of annual guard failure, not the original remote
  checkpoint's exact learned policy. The reference's location actions are constant
  across initialization seeds because their head kernels start at zero.
- New EvaluationNumericalError preserves first failing physical time/state and
  qualification flags without retaining soil-grid history. CLI writes rejected
  status and no accepted fitness result. Normal numerical checks stay active.

The baseline pipeline and declared protocol are now implemented; see
`docs/learning-baseline.md`. Compact evaluation retains independently recomputable
P accounts and per-episode survival. Matched-stock, matched-feedback spatial,
temporal and combined refinement checks compare paired episodes individually.
The accounts/qualification suite passed 13 tests in 17.33s. Public baseline CLI
checks passed four tests in 60.76s: three-seed development execution, resume
without retraining, changed configuration and tampered policy refusal, explicit
CPU/GPU selection, and rejected-development reporting. A broader checkpoint
evaluation / normalization / diagnostic / training-history / sweep run passed
47 tests in 115.13s. The final normalization probe again reports zero drift for
both agents with unchanged parameters and actual rollout/raw-head agreement;
the corrected artifact carries the source identity at that probe. The combined
baseline/Slurm wrapper suite passed 13 tests in 260.00s, including resubmission
to an existing study with separate job logs, production defaults, GPU/callback
requirements, argument failures, scratch cleanup and overwrite protection.

Inline review found and corrected episode-error cancellation, silent replacement
of custom environment physics during refinement, misleading development status
after numerical rejection, and resubmission selecting a fresh study directory.
These fixes have regression coverage. Qualified endpoint comparisons remain
narrower than universal transient convergence or ecological validation. Production
learned results and phase-level scientific review remain outstanding.

The public reference CLI now supports the same static reproduction-heavy policy
constructor used by the baseline, an explicit evaluation seed, and matched-stock
refinement. The affected reference/qualification/baseline suite passed 13 tests
in 164.79s. A two-step fixture correctly rejects temporal refinement; tests do
not assume a numerically valid policy must pass convergence. An annual production
CPU static-reference check completed with evaluation seed 10000. All four annual
trajectories survived without guards, with converged allocation and passing P
accounts. Endpoint changes were at most 1.55%, but the original overall result
was rejected solely by the initial-soil matching gate. That result is retained
unchanged in `docs/qualification/static-policy-annual/`.

Stage-reporting verification subsequently passed 13 tests in 237.06s. On resuming
the audit, review found that an interrupted worker repeated completed evaluations
before resuming training. A public-CLI interruption simulation reproduced report
rewrites. Evaluation reuse now validates study/source/dependencies, device and
exact policy identity, preserves completed reports/timings and refuses differing
saved policy bytes. The public baseline suite passed four tests in 215.20s,
including the reproduced interruption, unchanged report bytes/mtimes and training
metrics on recovery, mismatched cached identity refusal, tampered policy refusal,
and explicit GPU/CPU requirements.
The production baseline uses the selected 256-update chunks from ADR-0023; its
unchanged 448-update learning budget ends with a 192-update partial chunk.

The annual static-reference package has been retained as a source archive. Its
36 Python modules reproduce the exact package hash in the experiment's recorded
configuration, verified by reading the archive back. This is a hash-verified
reconstruction of the pre-stage-reporting source, not a live-process capture.
The experiment is terminal and was not restarted after observation timeouts.
Production GPU execution remains a separate step from the local qualification
diagnosis and pipeline verification.

The user selected manual Orchid submission. The launcher explicitly declares
all three seeds, production settings, budget and chunk size. Local scheduler/
baseline verification passed five tests in 563.14s before the reporting fix.

The annual rejection exposed a reporting issue: whole-grid float32 summation
invented a 1.66e-6 cross-grid initial-stock difference, while an independent
float64 sum of the same float32 cells differs by only 7.81e-10. Reporting now
returns 1,024-cell device partial sums and combines them with host `math.fsum`.
No state, numerical integration or qualification tolerance was changed. Direct
and compiled production-grid checks agree with independent sums within 8.63e-9;
cross-grid reported difference is 4.86e-9. The original result remains rejected,
and new full qualification is required in the production study.

The first reporting/evaluation/refinement regression run passed 29 tests in
40.67s. Final compiled production-size/long-row reporting, reference CLI,
three-seed baseline/recovery and all Slurm wrapper checks passed 19 tests in
472.11s. Only the existing JAXopt deprecation warning remains. Syntax, shell
syntax, source-plan identity, retained diagnosis and documentation links checked.
No local verification processes remain running.
Suggestions 3–5 are outside the user's current scope; stop after this baseline.

The local baseline workflow and manual-submission handover are ready. Actual
production multi-seed results remain outstanding; these checks do not mark the
scientific baseline or phase complete. The selected manual execution route is
`sbatch scripts/slurm/learning_baseline.sbatch "$HOME/marl-baseline"` after this
code is available in the remote checkout. Review the study's full `results.json`
and evaluation reports before accepting any learned baseline.

Next: run the several-seed production baseline with qualified final policy evaluation,
including survival and independently recomputable P accounts. Keep the declared
annual horizon and record invalid candidates explicitly; do not infer that all
trained policies fail merely because the untrained reference does. Resolve any
scientific qualification limits before accepting baseline outcomes or moving to
learning/tuning comparisons. A shorter scientific horizon, if chosen later, must
be explicit and must not be presented as a repaired annual evaluation.
