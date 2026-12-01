# ADR-0023: Use 256-update training chunks

**Status:** Accepted, 1 December 2026, by user decision after the A100 chunk trial.

Use **256 PPO updates per compiled training chunk and resumable checkpoint**
as the operational default for the training CLI and production learning baseline.
Prefer the shorter recovery interval over the small throughput advantage of
448-update chunks. Explicit chunk-size overrides and shorter final chunks remain
supported; the benchmark launcher retains all three experimental chunk sizes.

The [retained experiment](../optimisation-experiments.md#4-new-larger-chunk-experiment)
compared 128, 256 and 448 updates per chunk at 32 environments × 128 rollout
steps on an NVIDIA A100-SXM4-40GB, seed 42. All completed 1,792 PPO updates
(7,340,032 transitions). Chunk 256 took 1,485.01 seconds versus 1,444.33 seconds
at 448: **40.69 seconds / 2.82% more total time**. Its mean warmed checkpoint
cycle was **213.10 seconds (3.55 minutes)** versus 359.47 seconds (5.99 minutes).
At this batch size it collects 1,048,576 transitions between full checkpoints.

Checkpoint cycles are measured averages, not deadlines or maximum interruption
losses; runtime varies with numerical work, compilation and storage. The trial
has one run per setting and an unexplained host-validation timing discontinuity.
This is a practical throughput/recovery trade-off, not proof of an optimal
learning configuration or a universal chunk size for other workloads.

Chunking preserves the per-update batch, optimizer epochs/minibatches, total
training budget and declared finite-horizon objective. A budget not divisible by
256 ends with a shorter chunk, which may require another compilation. Benchmark
matrices and API/development callers may explicitly use other chunk sizes. This
decision does not introduce a separate checkpoint clock or change numerical
qualification checks. Existing source/configuration resume checks still apply.
