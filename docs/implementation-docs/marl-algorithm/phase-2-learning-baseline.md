# Phase 2: fixed-configuration learning baseline

Execution Route: standard. Dependency: the committed PPO audit and raw-critic
correction. Current scope confirmed by the user on 2 December 2026: establish
learning performance at the chosen production grid and timestep. Spatial and
numerical-timestep convergence studies are outside this MARL work.

- [v] Keep raw-return critic predictions with loss-only normalization; audit
  commit `602be91` includes tests of prediction invariance, clipping and continuation.
- [v] Retain numerical validity checks: allocation, biomass guard, finite outputs,
  nonnegative endpoint stocks and phosphorus accounting.
- [v] Preserve invalid initial-policy outcomes and a valid static comparator;
  do not use an invalid annual initial-policy fitness as the reference.
- [v] Collect the three production training seeds with configurations, source/
  dependency identities, policy identities, runtime and final annual evaluations.
- [v] Assess fitness, survival and resource accounts at the fixed configuration,
  retaining all seeds and reporting the mean and sample standard deviation.
- [v] Remove spatial/timestep refinement calls and acceptance gates from the
  learning-baseline command. Keep historical results unchanged and document the
  revised assessment scope separately.
- [v] Verify the public CLI, numerical rejection, identity/cache recovery, declared
  production defaults and Slurm submission under the fixed-configuration scope.

## Evidence

The actual A100 study is job 9944044, source revision `ec24228`. All three seeds
completed 448 PPO updates / 1,835,008 transitions at N32/T128, with 256-update
chunks. Each final policy completed a deterministic annual evaluation with both
agents alive, no guards, converged allocation, valid endpoint stocks and passing
P balance. The static reproduction-heavy comparator passes these checks; the
initial untrained reference is invalid at day 345.375 because of guard contact.

The [baseline evidence folder](../../learning-baseline/README.md)
contains the planning preview, historical diagnostics and fixed-configuration
assessment for job 9944044. The original overall rejection came from the earlier,
broader resolution-refinement contract. The original results and executed manifest
are not present in this checkout; `fixed-configuration-assessment.json` retains
their hashes, the user's scope change and an assessment based only on existing
base-configuration numerical checks. It is not a new training or evaluation run.

Plant final-policy fitness: mean 0.09442041, sample SD 0.00721996. Fungal fitness:
mean 0.04258954, sample SD 0.04124379. Plant outcomes are below the static control
in every seed; fungal outcomes vary widely. See the learning assessment in that
same directory. No favorable subset was selected.

## Verification and limits

The fixed-scope regression tests first failed against the old refinement gate.
After changing the baseline command to call only the ordinary summary evaluator,
public CLI and baseline Slurm checks passed five tests in 190.01s. They include
an actual three-seed tiny CPU workflow, pooled statistics, unchanged evaluations/
metrics after recovery, refusal of mismatched identities and tampered policies,
GPU requirements, and absence of refinement outputs. A source change cannot
silently resume an old refinement-protocol manifest. Independent resolution
qualification tools remain separate and are not invoked by this job.

Earlier evaluation tests also verified precise inventory reporting using bounded
float32 device sums and host `math.fsum`. That reporting fix changes neither
physics nor runtime validity thresholds. No new resolution experiments were run
for the fixed-configuration reassessment.

This establishes an end-of-training performance baseline at one sample budget.
It does not show a fitness learning curve, demonstrate optimization convergence,
establish optimal policies or explain the cause of seed variation. The supplied
summary files do not contain the per-update training diagnostic history.
Suggestions 3–5 and additional experiments remain outside the authorised work.
