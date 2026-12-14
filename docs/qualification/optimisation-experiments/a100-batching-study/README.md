# Evidence for the optimisation summary

See [the consolidated report](../../../optimisation-experiments.md). Arrays preserve
the supplied results; this directory does not claim to contain complete remote
run directories or manifests.

- `a100-batching-results.json`: 18 rows copied from the user's job-7118057 attachment.
- `a100-bottleneck-results.json`: six rows copied from the user's job-9689183 attachment.
- `a100-large-chunk-results.json`: three rows transcribed from the latest supplied
  chunk results. No job ID or source manifest was provided with that array.
- `derived-chunk-metrics.json`: common-budget rates, chunk counts and warmed mean
  checkpoint cycles calculated from the latter array.
- `a100-large-chunks.png`: standalone plot of the common-budget phase totals and
  warmed execution/pipeline rates. The small residual between phase sum and
  training-call wall time is labelled other call overhead.

Derived quantities use `batch_size * completed_updates` transitions,
`completed_updates / chunk_updates` cycles, and
`warmed_transitions / warmed_pipeline_transitions_per_second / warmed_chunks`
seconds per warmed cycle. MB/GB in the report are decimal; MiB/GiB use powers of two.
