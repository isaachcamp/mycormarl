# Qualified learning baseline

`scripts/learning_baseline.py` runs independent PPO training seeds and evaluates
their final frozen policies. This is phase 2 of the
[algorithm plan](implementation-docs/marl-algorithm/plan.md). The pipeline is
implemented; an accepted production multi-seed learned baseline is still pending.
The [annual initial-policy probe](qualification/initial-policy-annual/README.md)
reached the numerical biomass guard on day 345.375. Its fitness is rejected.

## Declared experiment

Defaults are seeds 42, 43 and 44, 32 environments, 128 rollout steps, four epochs,
four minibatches, and 1,835,008 transitions per seed (448 PPO updates).
Checkpoint chunks contain at most 256 updates, following
[ADR-0023](adr/0023-use-256-update-training-chunks.md). The existing 448-update
budget ends with a shorter 192-update chunk. The training defaults retain learning
rate 0.00025, clip 0.2, GAE lambda 0.95 and value coefficient 0.5. These are a
declared starting point, not tuned recommendations or a claim of convergence.

The environment is the production mixed-consumer model: 50 cm radius, 100 cm
depth, 0.05 cm radial/depth spacing, 0.025 day steps and a 365-day episode.
The objective is the undiscounted finite-horizon reproductive return, with zero
continuation at its administrative boundary. Training/evaluation do not change
the 50 g plant numerical guard. Environment JSON overrides are explicit and
retained; changing the horizon defines a different experiment.

Primary evaluation uses latent-location actions, paired evaluation seed 10000,
and one complete episode per trained policy. This measures variability across
training seeds; it does not estimate sampled-policy variability. With the
default uniform reset, repeating deterministic evaluations adds no independent
initial-condition uncertainty. An initial-policy reference and a static control
are evaluated once: the static control preserves the initial trade/intensity
heads and uses a 0.99 reproductive expenditure share for both agents. It is a
declared comparator, not an optimal strategy. The initial location heads are
constant across initialization seeds.

## Qualification and retained evidence

Every policy evaluation checks allocation convergence, absence of numerical
biomass-guard contact, finite reported outputs, nonnegative endpoint stocks and
endpoint phosphorus conservation. The ledger includes soil P, free organism P,
structural P (including residual dead biomass), and cumulative reproductive,
maintenance-loss and mortality exports. Components are saved in mg P so the
initial/final totals can be recomputed independently. The relative balance
tolerance is 1e-5; absolute error is also retained because a large soil inventory
can hide small organism-scale errors. Carbon pools are reported, but this is
not a complete carbon-flux ledger.
Inventory reporting sums fixed 1,024-cell float32 blocks on the device and
combines the partials with host `math.fsum`, avoiding inaccurate whole-grid
float32 reductions without changing simulated states or enabling float64 physics.
Only endpoint partials cross to the host; there is no soil-grid history.

Final-policy evaluation is repeated with space halved, numerical timestep halved,
and both halved. These are offline qualification checks of the same frozen
policy. Feedback remains every 0.025 day; the finer temporal integrator holds
each action over two numerical steps. Physical domain, duration, organism
stocks and paired reset seed are fixed. Default maintenance-derived initial
free pools are resolved once at baseline dt, then pinned explicitly for every
variant. Initial organism stocks must match exactly; initial soil inventory
must agree within 1e-6 relative tolerance for grid reduction rounding.

Each paired episode must agree within 5% of its refined reference on reproductive
fitness, raw and living biomass, free C/P pools and observed lifetime. Relative
differences use an absolute denominator floor of 1e-10 in each metric's reported
unit. Survival categories must match. Opposing errors in different episodes
cannot cancel through averaging. These checks qualify the reported endpoints
against the three tested refinements. They do not establish convergence of
every transient, ecological calibration, universal spatial adequacy, or learning
optimality. Death timing is measured at returned transition boundaries.

Numerical/refinement failures remain explicit rejected outcomes, with available
failure time/state evidence; no failed trajectory is assigned accepted fitness.
The root `results.json` declares `baseline_ready` only when at least three
requested seeds all qualify, devices are consistent, and at least one control
qualifies. It never aggregates a favorable subset. `--skip-refinement` is an
explicit development mode and cannot establish a qualified baseline. Numerical
rejections still produce rejected status and exit code 2 in development mode.

The manifest retains configuration, source-tree/script hashes and dependency
versions. Each seed retains training checkpoints, diagnostics, policy bytes and
SHA-256, full evaluation reports, worker log and runtime information. Compact
evaluation stores scalar histories and endpoints, not soil-grid history.
Completed evaluation stages also write atomic `NAME-qualification-STAGE.json`
reports and a worker-log timing entry. A base-stage pass means numerical checks
passed; overall qualification still requires all requested refinements. These
stage reports aid diagnosis after interruption; resume currently recomputes
unfinished evaluations rather than treating partial reports as accepted results.
`training_compute_seconds` is cumulative committed training compute, including
prior invocations after resume. `training_wall_seconds_this_invocation` excludes
evaluation; evaluation wall time is separate. Worker process time additionally
includes setup, references and imports. Compare these clocks consistently.

## Running and resuming

Preview the complete configuration without training or allocating the grid:

```bash
uv run python scripts/learning_baseline.py --output-dir /tmp/baseline-plan --dry-run
```

On Orchid, from this branch's checkout with CUDA-enabled JAX installed:

```bash
sbatch scripts/slurm/learning_baseline.sbatch "$HOME/marl-baseline"
```

The submission script declares the three seeds, N32/T128, 1,835,008 transitions
per seed, 256-update chunks, four epochs/minibatches and paired evaluation seed
10000 explicitly. It leaves full annual evaluation/refinement enabled. The final
192-update partial chunk preserves the declared learning budget. Additional CLI
arguments at the end of the submission command override these declared values
and define a different experiment.

For a scheduler-side preview with identical job arguments and GPU preflight,
append `--dry-run`. This creates a plan under a fresh job directory without
training; a later real submission creates a separate study. Before submission,
the audit/baseline files must be available in the remote checkout; the earlier
optimisation-only commit does not contain this unfinished baseline work.

The shared wrapper generates production configuration in temporary storage,
requires one JAX GPU plus a callback CPU device, records GPU/source diagnostics,
and removes temporary configuration/cache files afterwards. Retained study
results are under `OUTPUT_ROOT/job-JOBID/audit`; each submission has its own log.
Full refinement adds substantial evaluation cost, including an eight-million-cell
spatial grid; the two-hour request is a starting allocation, not measured runtime.

Once the previous job has ended, resume the same study in a new allocation:

```bash
MYCORMARL_BASELINE_RESUME_DIR="$HOME/marl-baseline/job-OLD_JOBID/audit" \
  sbatch scripts/slurm/learning_baseline.sbatch "$HOME/marl-baseline"
```

Pass the same experiment arguments used initially. The new job records its study
path in `study-directory.txt` and retains separate job logs. Source, dependencies
and configuration must match the manifest; mismatch fails visibly. Completed
cases are reused after policy-hash verification. Incomplete training resumes
through the public `run_training` checkpoint interface. If a worker is interrupted
before its case result is committed, completed control/final-policy evaluations
are also reused after checking study/source/dependency identity, device identity
and exact policy bytes. Evaluation files and their original measured wall times
are preserved; `evaluation_reused` distinguishes reuse from new computation.
Unfinished evaluations still restart, and partial stage reports are diagnostic
evidence rather than accepted cache entries. Rejected completed cases
remain rejected; resume does not silently change the experiment or retry them as
new candidates. Do not submit concurrent writers to the same study directory.

Direct CLI resume uses `--output-dir EXISTING_STUDY --resume` with the original
arguments. CPU trials require `--allow-cpu`. A tiny CPU smoke verifies mechanics;
it is not evidence for the annual production learning baseline.

To check the static comparator independently before launching training, use the
same public reference CLI and policy construction used by the study:

```bash
JAX_PLATFORMS=cpu uv run python scripts/qualify_initial_policy.py \
  --reference static-reproduction-heavy --evaluation-seed 10000 --refine \
  --output-dir /tmp/static-policy-annual
```

The output directory must be fresh. `--refine` pins baseline initial pools and
checks all three refinements; without it the CLI reports only whether the base
trajectory passed numerical checks. Both numerical and refinement rejections
exit with code 2 and retain their evidence. This reference check performs no
optimizer updates and cannot establish a learned baseline.
With `--refine`, completed stages are retained as `qualification-STAGE.json`
even before the final `result.json` exists.
