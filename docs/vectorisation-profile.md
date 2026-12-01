# Profile PPO vectorisation on Orchid

Run [the profiling CLI](../scripts/profile_vectorisation.py) on the remote GPU to
identify the next useful performance change. The CPU checks validate the workflow;
they cannot establish A100 utilisation or speedup.

The existing trainer already batches environments with `vmap` and uses `lax.scan`
for rollouts, GAE, epochs, minibatches and updates. Successive environment states
and optimiser steps depend on their predecessors. This audit measures that path
without changing its numerical model, independent policies, masks or random streams.
Spatial resolution remains a separate investigation.

## Submit

After these changes are committed, pushed and pulled into the remote checkout:

```bash
cd /home/users/campbeis/mycormarl
sbatch scripts/slurm/vectorisation_audit.sbatch \
  /home/users/campbeis/jax-vectorisation
```

The launcher shares the batching audit's CUDA/CPU preflight, production configuration,
source/runtime diagnostics, unique job directory and temporary-cache cleanup. It
requires exactly one JAX GPU and retains CPU support for qualification callbacks.
It requests one GPU, four CPUs, 64 GB host memory and two hours. These are initial
resource requests, not measured requirements for the new matrix. Use persistent
storage with space for two full training-state checkpoints per case and trace files.
No packages are installed by the job. The CUDA setup is the same as the working
[batching audit](slurm-batching-audit.md).

The defaults are:

| Setting | Values |
|---|---|
| Parallel environments | 16, 32, 64 |
| Rollout length | 128 steps per environment |
| Updates per compiled chunk/checkpoint | 1, 4 |
| PPO updates per case | 32 |
| Epochs / minibatches | 4 / 4 |
| Seed | 42 |
| Episode horizon | 14,600 steps |
| Policy evaluation | Disabled |
| Profiler capture | Second chunk of each case |

There are six cases, each in a fresh process. Within an environment count, changing
chunk size preserves the update count, learning-rate schedule and random streams.
Across environment counts, the batch size and total collected transitions change;
this is a throughput experiment, not a controlled learning comparison. Each
environment advances 4,096 steps; it does not complete the default annual horizon.

The grid defaults to `EnvConfig()`: 50 cm radius, 100 cm depth, 0.05 cm radial/depth
spacing and 0.025-day steps. `--env-config` applies JSON overrides to those production
defaults and stores the complete effective configuration. It does not use the tiny
training CLI's fallback grid. `--episode-steps` takes precedence over JSON max_steps.

For a longer measurement:

```bash
sbatch scripts/slurm/vectorisation_audit.sbatch \
  /home/users/campbeis/jax-vectorisation --updates 64
```

Longer runs can encounter biological termination or the biomass guard. Qualification
checks remain enabled and failures stop the case. Successful short runs do not
qualify long-horizon trajectories.

To save a plan without training, append `--dry-run`. To avoid profiler overhead and
trace storage altogether, append `--no-trace`. Updates must divide evenly into each
chunk size and provide at least three chunks: one first execution, one optionally
traced chunk, and at least one ordinary warmed sample. The default provides six
ordinary warmed chunks for chunk size four.

## Read the results

Outputs live under `OUTPUT_ROOT/job-JOBID/audit/`:

- `manifest.json`: effective environment, matrix and source revision.
- `results.json`: incrementally saved successful case summaries. Check its length
  against `manifest.json`; a partial list is not a completed matrix.
- `n16-c1/worker.log`, `status.json`, `case.json`, `result.json`: case configuration,
  process exit status and timings. Cases stop on failure; prior successful results
  remain available. A fresh output directory is required; this audit has no resume.
- Each case's `run/`: normal training provenance, per-update metrics and latest /
  previous resumable checkpoints, plus `performance.jsonl` with per-chunk timings.
- Each case's `trace/`: JAX/XProf trace artifacts, including a Perfetto trace.

Each successful summary distinguishes:

- **Warmed execution throughput:** completed environment transitions divided by
  synchronised compiled execution time, including the numerical callback barrier.
- **Warmed pipeline throughput:** the same transitions divided by chunk time through
  host validation, metrics writing and checkpoint commitment. It excludes startup,
  imports, compilation/first execution, traced chunks, performance-log writes and
  final cleanup. It is not total job throughput.
- **Phase costs:** compilation, execution, host finiteness validation/transfers,
  metrics serialization/fsync, and checkpoint serialization/previous-file copy /
  atomic write/fsync. Phase totals exclude traced chunks; `warmed_phase_seconds`
  additionally excludes first execution. Checkpoint timing can include residual
  device-to-host work; it is not a pure filesystem bandwidth measurement.
- **Memory:** reported allocator peak, which can include profiler allocations, and
  actual latest-checkpoint bytes. Allocator peaks are not total GPU process memory.
- **Wall times:** training-call time in the case summary and whole subprocess time
  in `status.json`. Both include profiling overhead when capture is enabled.

The first execution and the captured chunk are excluded from both warmed rates.
Measurements synchronise with `jax.block_until_ready` and `jax.effects_barrier`.
This follows [JAX's profiling guidance](https://docs.jax.dev/en/latest/profiling.html).
The trace is diagnostic; use `--no-trace` for clean repeated throughput measurements.

Download a case's `trace/**/perfetto_trace.json.gz` and open it in
[Perfetto](https://ui.perfetto.dev), or use XProf as described in the JAX guide.
Look for device idle gaps, host callbacks, transfers, environment work, and policy
updates. Named JAX scopes identify `rollout`, `environment_step`, `calculate_gae`,
`plant_optimisation` and `fungus_optimisation`. Host trace annotations mark
`host_validation`, `metrics_write`, and `checkpoint`. XLA fusion can combine operations;
these names do not guarantee independently timed kernels. Verify that the trace
actually has GPU activity; profiler warnings in `worker.log` can indicate missing
GPU tracing support even when training itself uses CUDA.

Compare 16/32/64 environments at a fixed chunk size to assess batching saturation.
Compare chunk sizes at a fixed environment count to assess dispatch, callback,
host-validation and checkpoint overhead. Only restructure policy or soil work once
the trace identifies a meaningful cost. Keep correctness and numerical checks when
making any subsequent optimisation.

## Local correctness check

Use an explicit small environment JSON and permit CPU deliberately:

```bash
python scripts/profile_vectorisation.py --output-dir /tmp/mycormarl-profile-smoke \
  --env-config /path/to/small-environment.json --allow-cpu \
  --num-envs 2 --num-steps 4 --updates 8 --chunk-updates 1 2 \
  --num-minibatches 1 --update-epochs 1 --episode-steps 3 --no-trace
```

Without `--allow-cpu`, execution rejects CPU results. A dry run does not initialise
a device or allocate a grid. Local tests compare final state across chunk sizes and
exercise actual trace generation; they do not simulate GPU performance.
