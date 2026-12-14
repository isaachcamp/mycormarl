# Recent PPO optimisation experiments

Evidence consolidated on 1 December 2026. Scope: the recent JAX inspection,
retained-history work, A100 batching sweep, host/checkpoint bottleneck review,
and larger-chunk experiment. Algorithm-correctness findings are included where
they affect interpretation. Spatial-resolution experiments belong to a separate
investigation; they are not mixed into these speed comparisons.

**The best measured large-chunk configuration is 32 environments × 128 rollout
steps, with 448 updates per chunk.** It completed the common 7,340,032-transition
budget in 24.07 minutes. Compared with 128-update chunks, total training-call
time fell 8.83% and warmed pipeline throughput rose 9.66%. The measured warmed
checkpoint cycle is about six minutes. This is an operational setting supported
by these measurements, not an established optimum for learning.

**Selected operational setting: 256 updates per chunk**, following the user's
decision in [ADR-0023](adr/0023-use-256-update-training-chunks.md). Its shorter
3.55-minute mean checkpoint cycle is preferred to 448's 5.99-minute cycle;
the common-budget runtime penalty is only 40.69 seconds (2.82% relative to 448).

## Evidence and timing definitions

| Experiment | Retained evidence | What was measured |
| --- | --- | --- |
| Local JAX/history audit, 24 November | [Report](qualification/jax-performance-audit.md), [raw JSON](qualification/jax-performance-audit.json) | Tiny-grid CPU full/compact output, compilation, execution and logical returned bytes |
| First production A100 batching sweep | [18 supplied results](qualification/optimisation-experiments/a100-batching-study/a100-batching-results.json), job 7118057 | Six configurations × seeds 42/43/44; warmed compiled throughput, child-process wall time and allocator peak |
| A100 bottleneck/chunk profile | [Six supplied results](qualification/optimisation-experiments/a100-batching-study/a100-bottleneck-results.json), job 9689183 | 16/32/64 environments × chunk sizes 1/4; execution versus host/checkpoint costs |
| Larger A100 chunks | [Three supplied results](qualification/optimisation-experiments/a100-batching-study/a100-large-chunk-results.json), job ID not supplied | 32 environments × chunks 128/256/448, common 1,792-update budget, seed 42, traces disabled |

The three remote result arrays are preserved from the user's supplied outputs.
The older arrays were copied from their attachments; the latest was transcribed
from the message. Complete remote manifests, source hashes, per-chunk logs and
trace contents were not supplied. Production configuration below follows the
documented launchers; it cannot be independently reconstructed from the summary
arrays alone. These are historical runs, not benchmarks of every subsequent
local PPO correction.

A transition means one environment step containing both agents. It is not two
agent samples. An update collects `N × T` transitions: environment count `N`
times rollout length `T`. A chunk executes several sequential PPO updates before
returning to the host and committing a resumable checkpoint. Increasing chunk
size does not increase the per-update batch or reduce PPO update frequency.

The [profiler](../scripts/profile_vectorisation.py), `worker`, computes:

- **Warmed execution rate:** warmed transitions / synchronized compiled execution
  seconds, including the numerical callback barrier. This includes environment
  evolution and PPO work; it is not isolated environment-kernel throughput.
- **Warmed pipeline rate:** the same transitions / time through host validation,
  metrics and checkpoint commitment. First execution and any traced chunk are
  excluded. Performance-log writes and final cleanup are outside this clock.
- **Training-call rate:** all transitions / `training_wall_seconds`; includes
  initialization, compilation, first execution and persistence inside
  `run_training`, but excludes outer worker imports/startup. The older batching
  sweep's `wall_seconds` instead covers its child invocation.
- **Mean warmed checkpoint cycle:** warmed transitions / warmed pipeline rate /
  warmed chunk count. This is an average through checkpoint commitment, not a
  guaranteed interval or an observed maximum gap between checkpoints.

These clocks must not be interchanged. Phase timing boundaries are implemented
in [`run_training`](../src/mycormarl/training.py): execution is synchronized before
host finiteness checks, metrics and checkpoint serialization/copy/fsync. Host
validation may include transfers; checkpoint timing is not pure disk bandwidth.

## 1. JAX inspection and bounded history

The initial inspection found the main path already compiled and batched: `vmap`
over environments, batched network inputs, and `lax.scan` over rollouts, GAE,
epochs, minibatches and updates. Allocation and soil substeps also use JAX loops.
Sequential state and optimizer dependencies prevent simply vectorizing time.
There was no measured basis for a wholesale vectorisation rewrite.

The first concrete issue was unbounded retained update history. The CPU probe
selected final runner state and compact metrics inside the outer JIT, instead of
returning every trajectory, advantage and target. It used a 1 cm × 1 cm domain,
0.1 cm spacing (100 cells), 32 rollout steps, two updates, one epoch/minibatch,
and three timed warmed executions per executable.

| Environments | Full rate (transitions/s) | Compact rate | Full logical bytes | Compact logical bytes |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 18,098 | 20,982 | 251,107 | 226,083 |
| 4 | 40,297 | 39,963 | 330,124 | 230,028 |
| 16 | 70,920 | 84,992 | 646,192 | 245,808 |

At 16 environments the logical returned payload fell 62%. Short timings varied
with case/order; this does not establish a general speedup or peak-memory saving.
Full/compact final states and metrics matched within documented float32
tolerances. The subsequent production workflow introduced bounded chunks,
compact per-update metrics, latest/previous full restart checkpoints, and
optional debug history. Public-interface interruption/resume checks verify the
recovery mechanics; see [training history](training-history.md).

The often-quoted **71,000 CPU transitions/s belongs to this tiny experiment**.
Production uses a documented 50 cm radius × 100 cm depth domain, 0.05 cm spacing
(two million cells per environment), and different PPO work. These CPU and GPU
numbers do not measure hardware speedup for the same workload.

## 2. Production A100 environment-count sweep

All 18 supplied results explicitly report `platform=gpu` and
`NVIDIA A100-SXM4-40GB`. Thus these were GPU runs. Learning curves are empty:
the sweep provides throughput evidence, not fitness comparisons.

Rates below are arithmetic means across seeds 42, 43 and 44, with observed
minimum–maximum execution rates. The sweep's declared budget was 16,384
transitions per case; at this small budget compilation and checkpointing strongly
affect total wall time.

| Comparison | Environments | Rollout steps | Batch/update | Mean execution rate | Observed range | Mean child wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed batch | 8 | 256 | 2,048 | 4,918 | 4,861–4,974 | 49.81 |
| Shared baseline | 16 | 128 | 2,048 | 5,543 | 5,505–5,568 | 55.65 |
| Fixed batch | 32 | 64 | 2,048 | 5,970 | 5,963–5,983 | 75.16 |
| Fixed rollout | 4 | 128 | 512 | 4,038 | 3,959–4,141 | 59.66 |
| Fixed rollout | 8 | 128 | 1,024 | 4,821 | 4,780–4,861 | 58.34 |
| Fixed rollout | 32 | 128 | 4,096 | 6,144 | 6,142–6,147 | 56.15 |

More parallel environments improved compiled throughput over this tested range.
At fixed batch, 32 × 64 was about 21% faster in compiled throughput than 8 × 256,
but took longer end to end in this short run. Its larger restart state is one
reason execution rates alone were insufficient for operational selection; phase
costs were measured separately in the next experiment.

Neither suite establishes the best learning configuration. Fixed batch changes
trajectory length; fixed rollout changes batch size and update count at a given
transition budget. Lifecycle masks also affect the effective samples per policy.
See the [batching protocol](ppo-batching-audit.md).

## 3. Bottleneck review: frequent checkpoints dominated the pipeline

The next profile held rollout length at 128, epochs/minibatches at 4/4 and seed
at 42. Each case ran 32 updates; total transitions therefore varied with
environment count. The second chunk was traced and excluded, along with the
first chunk, from warmed rates. Trace paths are present in the summaries, but
the traces themselves have not been inspected for this report.

| Environments | Chunk updates | Execution rate | Pipeline rate | Training-call wall (s) | Latest checkpoint (decimal MB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1 | 5,459 | 775 | 108.58 | 384 |
| 16 | 4 | 5,618 | 1,585 | 70.90 | 384 |
| 32 | 1 | 6,063 | 755 | 202.36 | 768 |
| 32 | 4 | 6,161 | 2,156 | 97.11 | 768 |
| 64 | 1 | 6,435 | 638 | 432.35 | 1,536 |
| 64 | 4 | 6,486 | 1,607 | 184.86 | 1,536 |

At 32 environments, moving from one to four updates per chunk increased warmed
pipeline throughput 2.86-fold while compiled throughput rose only 1.6%. Warmed
checkpoint costs were 134.57 s at chunk 1 and 27.74 s at chunk 4; checkpointing
accounted for roughly 83% and 61% of their warmed pipeline times. This is the
measured bottleneck finding: frequent host/checkpoint work dominated useful
compiled execution. It is not proof of a particular slow filesystem or kernel.

The 64-environment/chunk-4 case improved compiled throughput only about 5% over
32 environments, while pipeline throughput fell about 25%. Checkpoints doubled
and reported allocator peak rose from about 3.63 to 7.22 GB. Thus 32 environments
was the best pipeline choice **within this small-chunk matrix**. We have not
tested 64 environments with the new large chunks, so a global optimum remains
unproven.

Inspection candidates such as allocation substeps, soil evolution, reset work
and separate policy updates remain candidates until a device trace or a
controlled component measurement attributes their costs. The supplied phase
summaries do not distinguish those parts of compiled execution.

## 4. New larger-chunk experiment

All three supplied cases report the A100 GPU, seed 42, 32 environments, 128
rollout steps, batch 4,096, and 1,792 completed updates. This is **7,340,032
transitions per case**. The launcher specifies four epochs/minibatches and the
production environment; traces were disabled. The chunk sizes produce 14, 7
and 4 checkpoint cycles, of which 13, 6 and 3 contribute to warmed estimates.

| Updates/chunk | Transitions/chunk | Total training time | Whole-call rate | Warm execution rate | Warm pipeline rate | Mean warm checkpoint cycle |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 524,288 | 26.40 min | 4,633/s | 5,522/s | 4,655/s | 112.6 s / 1.88 min |
| 256 | 1,048,576 | 24.75 min | 4,943/s | 5,557/s | 4,921/s | 213.1 s / 3.55 min |
| 448 | 1,835,008 | 24.07 min | 5,082/s | 5,430/s | 5,105/s | 359.5 s / 5.99 min |

![Large-chunk wall-time composition and warmed throughput](qualification/optimisation-experiments/a100-batching-study/a100-large-chunks.png)

The 448 case saved 139.81 s (2.33 min) versus 128 and 40.69 s versus 256.
Relative to 128, that is 8.83% less total time, or 9.68% higher whole-call
throughput. Warmed pipeline throughput improved 9.66%. Relative to 256, the
additional total-time saving is 2.74%. These are different denominators, so a
percentage reduction in runtime is not the same percentage gain in throughput.

| Total phase time (s) | Chunk 128 | Chunk 256 | Chunk 448 |
| --- | ---: | ---: | ---: |
| Compilation | 23.28 | 22.65 | 22.79 |
| Compiled execution | 1,320.70 | 1,306.39 | 1,320.72 |
| Host validation | 66.33 | 53.79 | 1.04 |
| Metrics | 29.85 | 30.75 | 31.22 |
| Checkpoint | 139.61 | 67.84 | 64.68 |

Execution totals are nearly unchanged; the 448 warmed execution rate is actually
slightly lower. Larger chunks improved the pipeline by amortizing returns to the
host, not by demonstrating faster environment or PPO kernels. Warmed windows
also start at different updates, so state-dependent work can differ.

Host validation drops disproportionately at 448: about 5.08, 8.93 and 0.26 s per
warmed chunk respectively. The summary does not explain this discontinuity.
Transfer/cache/timing-boundary behavior is a hypothesis, not a demonstrated
cause. The checks remain enabled in the inspected implementation. Per-chunk logs
and repeated runs would be needed to attribute the change confidently.

Checkpoint totals are not perfectly proportional to write count either: 448
has an unusually expensive first checkpoint relative to its warmed total. Its
warmed writes average 13.56 s each, versus 10.48 s at 128. Fewer writes help;
these data do not show that each write became cheaper. Checkpoint sizes remain
768.24 MB (about 732.65 MiB); latest plus previous payloads alone require about
1.54 GB per case, with temporary copies and logs adding storage needs.

Reported device allocator peaks remain essentially constant: 3.6344–3.6346 GB
(about 3.38 GiB). Larger chunks did not materially increase this reported peak.
It is not total GPU memory, process RSS, or evidence of high GPU utilization.

The original prediction was approximately five minutes between checkpoints at
448 updates. The measured warmed mean is approximately six minutes. A strict
five-minute target would suggest roughly 370–380 updates under these conditions,
but that is an interpolation, not another completed experiment. We selected
chunk 256 for its measured 3.55-minute cycle and small runtime penalty.

## 5. What is now worth optimizing

At chunk 448, compiled execution occupies 91.4% of total training-call wall time
and about 94.0% of warmed pipeline time. If all warmed overhead vanished while
execution stayed unchanged, the warmed rate could rise only from about 5,105
to 5,430 transitions/s: a 6.38% gain. This is an accounting upper bound for
overhead removal in this measurement, not a predicted speedup.

The bottleneck has therefore shifted: checkpoint amortization gave a large gain
from chunks 1 to 4 and smaller gains from 128 to 448. Further large speed gains
now require reducing compiled work or finding a better batching configuration.
Device profiling should establish whether soil, allocation, resets, policy work
or other operations dominate before restructuring them. Repeated untraced runs
would also distinguish reproducible gains from run order and storage variation.

The large-chunk trial has one seed/run per setting and only three warmed chunks
at 448. There are no per-chunk distributions, confidence intervals or repeated
job-level trials in the supplied data. It supports the practical choice among
these three settings; it does not establish statistical certainty or eliminate
the host-validation anomaly.

## 6. Scientific learning status

These performance experiments establish throughput and persistence costs; they
do not establish learning quality. The first sweep has empty learning curves,
and the profiling/chunk trials do not report qualified fitness comparisons.
The annual biomass-guard problem and accepted multi-seed learning baseline remain
separate work. Unfinished correctness/learning changes are outside this report's
commit bundle.

The next learning comparison must use qualified evaluations against both
transitions and elapsed time. Retain the declared finite-horizon objective,
then investigate batching for learning, partner nonstationarity and optimization/
exploration tuning in the agreed order. Faster sample collection alone does not
demonstrate better plant or fungal reproductive fitness.
