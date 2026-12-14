# MycorMARL

MycorMARL is a JAX/JaxMARL model of plant–mycorrhizal resource exchange. Its
soil phosphate component stores finite labile P amounts on an axisymmetric
grid and couples buffered diffusion with root/fungal uptake and competition.
Agents command three per-day rates for simultaneous trade, growth and
stoichiometric reproductive output. Retained resources remain free stocks.

The importable Python package lives in `src/mycormarl/`. Install the project
with `uv sync`; public imports remain `mycormarl`.

## Start here

- [Model overview](docs/model-overview.md):
  shared state, axisymmetric geometry, and growth–phosphate coupling.
- [Growth model](docs/growth-model.md):
  resource allocation, biomass change, and root/fungal geometry.
- [Three-rate qualification](docs/qualification/three-rate-allocation.md):
  implemented action baseline, reference cases, resource budgets, workflow checks
  and measured short-run timings.
- [Static allocation experiments](docs/static-allocation.md):
  declared shares and interval-dependent total intensity, with reproducible examples.
- [Phosphate model](docs/phosphate-model.md):
  buffering, diffusion, uptake regimes, competition, and verification.
- [Module map](docs/module-map.md):
  code ownership, pipeline boundaries, executables, and test locations.
- [Current action/PPO contract](docs/adr/0020-use-three-rate-actions-and-stoichiometric-reproductive-output.md):
  sampling, lifecycle facts and the saved-policy compatibility break.
- [Independent PPO walking skeleton history](docs/implementation-docs/ippo-walking-skeleton.md):
  earlier actor/interface decisions, with superseded action portions identified.
- [Model Parameter Register](docs/model-parameter-register.md): register
  for all model parameters, estimated values and related literature.
- [Soil and historical coupled qualification](docs/qualification/phosphate-numerical-qualification.md):
  retained convergence, balance, sensitivity and performance evidence with its
  original source-model provenance.
- [Open questions](docs/open-questions.md):
  unresolved scientific, calibration, and modelling decisions.

Install and run the deterministic examples:

```bash
uv sync
uv run python scripts/phosphate_examples.py --mode all
```

Run the tests:

```bash
uv run python -m pytest -q
```

Check the four fixed-action biological reference runs:

```bash
uv run python scripts/biological_reference.py check
```

See [reference-check guidance](docs/biological-reference-checks.md) for the
baseline, sparse snapshots, tolerances and explicit regeneration workflow.

Run a small reproducible PPO development job and save a versioned bundle with
both policy parameter trees:

```bash
uv run python scripts/train_ppo.py --finite-horizon-returns \
  --mode mixed --total-timesteps 256 --num-steps 128 --num-envs 1 --seed 42
```

The CLI baseline is 16 environments × 128 rollout steps, four epochs and four
minibatches, with an independent episode horizon. See the
[PPO batching audit](docs/ppo-batching-audit.md) for configuration previews,
fixed-batch/fixed-rollout sweeps, timing and evaluation evidence. The
[PPO correctness audit](docs/ppo-correctness-audit.md) maps test coverage, retained
diagnostics, and the critic-normalization correction. The
[fixed-configuration learning baseline](docs/learning-baseline/README.md) defines the
multi-seed performance comparison, runtime checks and Orchid submission/resume commands. The
[vectorisation profile](docs/vectorisation-profile.md) adds an Orchid job for
compiled-chunk comparisons, host/checkpoint timings and JAX traces.
The [optimisation experiment summary](docs/optimisation-experiments.md) consolidates
the CPU audit, production A100 batching, bottleneck review and large-chunk results.
The [observation-history pilot](docs/qualification/optimisation-experiments/observation-history-study/README.md)
records the uniform-P result, its heterogeneous-field limitation, and the paired study runner.

Training now writes compact metrics and resumable checkpoints in bounded
chunks. See [training history and restart](docs/training-history.md) for
`--chunk-updates`, `--resume`, optional evaluation and debug output. Default
outputs live outside this checkout in `../mycormarl-data/training/`.

For a reusable remote submission, use the [Orchid GPU template](docs/orchid-gpu-template.md),
which retains the GPU/CPU preflight, environment selection, diagnostics and cleanup.

The trainer also accepts `--mode plant-only` and `--mode fungus-only` while
retaining the fixed two-agent API. Saved bundles must be loaded with
`mycormarl.policy_artifacts.load_policy_artifact`; unversioned policies and
artifacts from the previous actor or environment-state schema are rejected.

PPO initializes nominal plant 5% and fungal 75% isolated donor-pool turnover
over the fixed historical `0.025 day` reference interval: approximately
`2.0517/day` and `55.4518/day`. These are physical rate targets, independent
of the runtime timestep; competing biology changes realised transfer.
The trade mapping has an exact-zero region controlled by `TRADE_THRESHOLD`
(starting candidate `0.01/day`). The CLI exposes `--trade-threshold`,
`--plant-initial-trade-rate`, `--fungus-initial-trade-rate`, and `--trade-only`.
These changes leave exploration widths unchanged.

Programmatic policy saves now require `ppo_config=...` so that the threshold,
actor mode and initialization are recorded. For evaluation, reconstruct the
actor using the loaded policy artifact's `actor()` method. Resumable runner
states also retain their action contract and reject conflicting settings.
See [ADR-0023](docs/adr/0023-allow-exact-zero-trade-and-restore-fixed-reference-initialization.md)
for initialization, compatibility and initial zero-reachability limits.

`main.py` is a convenience alias for the example runner. Scientific runs
should construct explicit `EnvConfig`, `PlantTraits`, `FungusTraits`, and
`SpeciesParams` values so the parameterisation is recorded with the output.
`EnvConfig.consumer_mode` accepts `mixed`, `plant-only`, or `fungus-only`.
Independent modes retain the two-policy JaxMARL API while keeping the absent
partner permanently dormant.

The PPO command is an interface and numerical smoke check. It does not by
itself establish learning convergence, cooperation, robustness, or biological
optimality.

## Research and animations

[REDbyRBD](https://github.com/isaachcamp/REDbyRBD) owns studies, uncertainty screens,
foraging diagnostics, figures and the reproducible report.
[mycormarl-animations](https://github.com/isaachcamp/mycormarl-animations) owns
all animation scenes and builders. Both install an immutable core Git revision.
See [source version conventions](docs/reproducibility/version-control.md).

Historical local outputs and plots were relocated to the sibling data archive
`../mycormarl-data/exploration/mycormarl-checkout-2026-10-21/`.
Its `relocation.json` records original paths and file-preservation checks.
Historical analysis reports are archived in REDbyRBD under
`docs/archive/core-analysis-2026-08/`.

### Explicit-condition summary evaluation

`evaluate_policy_summary(env, parameters, episodes=1, initial_condition=(obs, state))`
accepts a compatible public environment reset result. Each call passes the reset
result into the compiled rollout, so changing conditions does not require a new
environment or bake the previous condition into compiled code. Omitting this
argument preserves normal independently reset evaluation. An explicit condition
requires exactly one episode. Treatment selection and study-specific metrics
remain downstream; the core evaluator retains its numerical qualification,
survival and resource-accounting outputs.
