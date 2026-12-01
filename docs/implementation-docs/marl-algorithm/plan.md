# MARL algorithm audit and improvement

Execution Route: standard

Current authorised scope: commit the completed PPO audit, then finish the
trustworthiness baseline, on `codex/marl-optimisation`. The user explicitly
excluded suggestions 3–5 on 1 December 2026; do not start those experiments.
The running GPU chunk audit and the spatial-resolution investigation are separate.
The initial walking skeleton is a real compiled PPO run whose compact persisted
metrics can diagnose the policy and critic without retaining trajectories.

1. [v] Audit correctness and retain diagnostics. See [phase 1](phase-1-ppo-audit.md).
2. [ ] Resolve critic-normalization issue #103, then establish a multi-seed learning baseline with qualified evaluations,
   reproductive fitness, survival, and resource accounting. Resolve the annual
   biomass-guard failure without weakening the numerical guard. Record actual
   configuration, source, policies, evaluation seeds and uncertainty.

Batching-for-learning comparisons, partner-learning/observation experiments and
optimisation/exploration tuning are outside this scope. Discount sensitivity
remains separately tracked in GitHub issue #102.

Create detailed phase files when their dependencies and evidence are available.
A successful short numerical smoke is not a scientific learning baseline. No
phase is verified until its checks and review have completed.
