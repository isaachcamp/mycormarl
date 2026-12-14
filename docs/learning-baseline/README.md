# Fixed-configuration learning baseline

The baseline measures how independently trained plant and fungal policies perform
at the **chosen production grid and timestep**. Spatial-resolution and timestep
convergence are outside this MARL experiment. This scope was confirmed by the
user on 2 December 2026 and replaces the earlier refinement-based acceptance rule.

The first [three-seed results](learning-assessment.md)
now provide a valid fixed-configuration baseline. That means the runs are usable
for this comparison; it does not mean learning is good, converged or optimal.

## What is measured

Each training seed produces a final frozen policy evaluated over the declared
annual episode. Retain plant and fungal reproductive fitness, survival, final
biomass, resource accounts, training diagnostics and elapsed time. Compare each
seed and the mean/sample standard deviation against a fixed reference policy.
Three training seeds are three learning replicates, not independent environmental
replicates in the deterministic uniform-reset scenario.

The current experiment measures **end-of-training performance at one budget**.
It does not measure a fitness learning curve. Intermediate fitness evaluations
or results at several training budgets would be needed to establish whether
learning improved, plateaued or deteriorated over time. Per-update PPO diagnostic
metrics alone do not establish improvement in reproductive fitness.

## Algorithm and observations used by job 9944044

The recorded baseline uses **independent PPO (IPPO)**: one plant actor–critic
and one fungal actor–critic, with separate parameters and optimizers. Each
organism's actor and critic receive the **same five local observations**. The
critic estimates that organism's reproductive return from its own local view.

| Input, in order | Meaning and encoding |
| --- | --- |
| 1. Own biomass | Biomass divided by biomass plus its observation reference. |
| 2. Own free carbon | Free C divided by free C plus the C represented by current biomass (`gamma_c × biomass`). |
| 3. Own free phosphorus | Free P divided by free P plus the P represented by current biomass (`gamma_p × biomass`). |
| 4. Last received trade | Last incoming resource amount divided by that amount plus the corresponding step maintenance need: P received by the plant, C received by the fungus. |
| 5. Association available | Boolean indicating that both partners are configured as present and alive. |

Ratio encodings are bounded to `[0, 1]`, protected against zero denominators,
and observations are zeroed for non-operational organisms. The five inputs
exclude episode time, outgoing trade, partner observations, spatial soil-P
fields and observation history. Both actor and critic use only the current
local observation; this baseline has no centralized critic or recurrent state.

| Algorithm setting | Recorded baseline configuration |
| --- | --- |
| Networks | Separate actor and critic MLPs per organism, each with two 64-unit hidden layers and `tanh` activations; scalar critic output. |
| Policy | Three independent Gaussian latents: trade intensity, biological intensity and reproductive expenditure share. Learned, observation-independent log standard deviations, initialized to zero. |
| Physical actions | Full control (`TRADE_ONLY=False`). Softplus maps trade and biological intensity to rates; sigmoid maps reproductive share. Growth/reproduction split biological intensity by complementary shares. PPO scores sampled Gaussian latents. |
| Initial trade rates | Plant `0.05/day`, fungus `0.75/day`, mapped from initial latent locations. These are the historical rates used by this run. |
| Objective | Undiscounted finite-horizon return (`gamma=1`, `FINITE_HORIZON_RETURNS=True`), with zero continuation value at the declared episode boundary. GAE lambda `0.95`. |
| PPO update | Clip epsilon `0.2`; four epochs and four minibatches per rollout; normalized valid advantages. |
| Critic loss | Value coefficient `0.5`; raw-return predictions and clipping, with return-scale normalization applied only to the loss. |
| Optimizer | Separate Adam optimizers; initial learning rate `0.00025`, decaying linearly over the declared optimizer-step budget. |
| Entropy | Latent entropy is reported as a diagnostic; there is no entropy bonus in the training loss. |
| Sampling budget | 32 environments × 128 steps = 4,096 transitions per update; 448 updates = 1,835,008 transitions per training seed. |

These settings are verified against the run's source revision
[`ec24228fb54dc454579e7801bc6b59d080bab0a7`](https://github.com/isaachcamp/mycormarl/commit/ec24228fb54dc454579e7801bc6b59d080bab0a7):
`src/mycormarl/algos/ppo.py`, `src/mycormarl/observations.py` and
`src/mycormarl/environments/base_mycor.py`. The [preview manifest](preview-manifest.json)
records the matching declared hyperparameters and source revision, but is not
the executed job manifest. Later development adds other critic/observation
options, exact-zero trade and corrected historical-fraction initialization;
those changes must not be attributed to this baseline. Re-running today's CLI
with its defaults can therefore produce a different experiment.

## Declared configuration

The recorded baseline uses training seeds 42, 43 and 44, 32 environments, 128 rollout steps,
four epochs/minibatches and 1,835,008 transitions (448 updates) per seed. It uses
256-update chunks following [ADR-0023](../adr/0023-use-256-update-training-chunks.md),
with a final 192-update chunk. Learning rate is 0.00025, clipping 0.2, GAE lambda
0.95 and value coefficient 0.5. These are a starting configuration, not tuned
recommendations or a convergence claim.

The production mixed environment has 50 cm radius, 100 cm depth, 0.05 cm spatial
spacing, 0.025 day steps and a 365-day episode. The objective is the undiscounted
finite-horizon reproductive return. Both grid and timestep stay fixed during
training and evaluation. Environment overrides are explicit and retained.
Baseline reset free pools are resolved once and stored explicitly; this preserves
the existing initial stocks and makes their identity clear.

Evaluation uses deterministic latent-location actions, paired evaluation seed
10000 and one annual episode per trained policy. The initial-policy and static
reproduction-heavy references are evaluated once. The static reference preserves
initial trade rates and biological intensity, with reproductive expenditure
share 0.99 for both agents. It is a comparator, not an optimal policy.

## Runtime validity and reporting

Evaluation must have converged allocation, no numerical biomass-guard contact,
finite reported outputs, nonnegative endpoint stocks and passing endpoint P
balance. The relative P-balance tolerance remains 1e-5. The ledger includes soil,
free organism P, residual structural P and cumulative biological exports. Report
absolute errors too. These checks detect invalid simulation outputs; they do not
compare resolutions, establish ecological calibration or require improvement
against the control.

Inventory reporting uses 1,024-cell float32 device partials combined with host
`math.fsum`; model states and dynamics remain float32. There is no soil-grid
history. Invalid trajectories remain explicit rejected results and contribute no
pooled learning statistics. The initial untrained annual reference reaches the
plant guard and is invalid; the static control and all three learned policies
pass these fixed-configuration checks.

`baseline_ready` requires at least three completed, numerically valid seeds,
consistent devices and a numerically valid reference. `status: completed` means
the fixed-configuration study is available, **not that learning succeeded**.
Results include `evaluation_scope: fixed_configuration_numerical_validity`.
The baseline command does not call the spatial/timestep qualification helper,
and no longer accepts `--skip-refinement`: there are no refinement tests to skip.

Job 9944044 originally received a refinement-based rejection. The retained
[diagnostic metrics](diagnostic-metrics.json) record that historical assessment
of the same three training seeds used by the current fixed-configuration baseline.
They contain final fitness, biomass, pools, runtimes and refinement comparisons;
they are neither per-update PPO diagnostics (KL, entropy, losses) nor results from
the separate batching/optimisation experiments. Their `rejected_refinement`
statuses belong to the old acceptance rule; the current assessment is in
`fixed-configuration-assessment.json`.
A separate [fixed-configuration assessment](fixed-configuration-assessment.json)
records the revised scope, hashes of the untouched inputs and pooled statistics.
This is a reassessment of existing outputs, not a new training run.

## Run and resume

Preview without training:

```bash
uv run python scripts/learning_baseline.py --output-dir /tmp/baseline-plan --dry-run
```

On Orchid, after this code is available in the remote checkout:

```bash
sbatch scripts/slurm/learning_baseline.sbatch "$HOME/marl-baseline"
```

The launcher explicitly declares the three seeds, N32/T128, sample budget,
256-update chunks, epochs/minibatches and evaluation seed. It requires one GPU
and a CPU device for numerical callbacks, records runtime/source provenance and
cleans temporary inputs/caches. Results live under `OUTPUT_ROOT/job-JOBID/audit`.
No resolution variants are constructed or evaluated.

After the previous job has ended, resume the same study with its original arguments:

```bash
MYCORMARL_BASELINE_RESUME_DIR="$HOME/marl-baseline/job-OLD_JOBID/audit" \
  sbatch scripts/slurm/learning_baseline.sbatch "$HOME/marl-baseline"
```

Source, dependencies, configuration and exact policy identities must match.
Completed cases/evaluations are reused; incomplete training uses the public
checkpoint interface. A protocol/source mismatch is rejected, so old refinement-
protocol runs cannot silently resume under this definition. Their existing
results can be reassessed without retraining. Use one writer per study directory.

The manifest records configuration and source/dependency hashes. Case directories
retain policy bytes/hashes, evaluation reports, training checkpoints, compact
metrics and worker logs. `training_compute_seconds` is cumulative committed
compute; invocation training wall time excludes evaluation; evaluation wall time
is separate. Cached evaluation reports retain their original measured durations.
CPU execution requires `--allow-cpu`; a tiny CPU test validates mechanics at its
explicit settings and does not represent the production learning experiment.

## Retained evidence and provenance

This folder combines the planning preview and the assessment of Orchid A100
job **9944044**, produced from source revision `ec24228`. The preview and executed
job are different provenance records; the preview is not the executed manifest.

| File | Role |
| --- | --- |
| [preview-manifest.json](preview-manifest.json) | Dry-run configuration and source/dependency hashes generated on 1 December 2026 through `scripts/learning_baseline.py --dry-run`; not an executed or resumable study. |
| [learning-assessment.md](learning-assessment.md) | Interpretation of the three final-policy evaluations under the fixed-configuration scope. |
| [fixed-configuration-assessment.json](fixed-configuration-assessment.json) | Reassessment, numerical-validity checks, pooled statistics and hashes of the original job inputs. |
| [diagnostic-metrics.json](diagnostic-metrics.json) | Final metrics and refinement diagnostics for the same job 9944044, retaining the earlier rejection; not per-update PPO diagnostics or batching-experiment results. |
| [learning-fitness.png](learning-fitness.png) | Final learned-policy performance compared with the static reference. |

The preview records the production domain, seeds, rollout sizes and sample
budget described above. Its saved source/dependency identity and original
acceptance settings remain historical evidence; it must not be treated as an
up-to-date submission directory. The launcher creates a fresh manifest for an
actual job and records its runtime and GPU provenance there.

The original job `results.json`, executed `manifest.json` and historical
`analysis.md` are not present in this checkout. The reassessment retains the
original input hashes and remote run paths; `preview-manifest.json` does not
replace the missing executed manifest. All retained JSON and image artifacts
are unchanged by this documentation consolidation.
