# Phase 1: PPO correctness and retained diagnostics

Dependencies: current three-rate action baseline (ADR-0020), environment/PPO
separation (ADR-0001), current lifecycle and finite-horizon contracts.

Scope: audit the existing IPPO implementation, add diagnostic coverage and compact
persistence, and document correctness risks and deliberate limitations. Preserve
objective, action semantics, optimisation settings and scientific guardrails.
Baseline learning experiments and algorithm tuning belong to later phases.

- [v] Trace action sampling/transforms/likelihoods and compare against PPO definitions.
- [v] Verify death, absent-agent, administrative-boundary and GAE/value-target tests.
- [v] Audit optimiser/update masks, critic normalisation and sampling/annealing.
- [v] Add mask-aware clipping, KL, value prediction and gradient diagnostics;
  keep raw units and validity/undefined flags explicit.
- [v] Verify diagnostics in a real compiled run and persisted compact CLI output,
  including inactive agents, critic-only death and checkpoint continuation.
- [v] Record an evidence-backed audit report with source/test mapping, primary
  references, deliberate design choices and remaining baseline blockers.
- [v] Review implementation and rerun focused/integration checks before verification.

Verification uses analytical numerical cases (float32 absolute/relative tolerances
specified in tests), fixed-seed small-grid JIT integration, existing lifecycle
and actor tests, and public training CLI/checkpoint interfaces. Scientific states
and optimiser settings are unchanged by diagnostics. The phase exit criterion is
an auditable coverage map and useful persisted diagnostics with passing tests;
known model/algorithm limitations must be explicit before phase 2 proceeds.

Implemented evidence: docs/ppo-correctness-audit.md; normalization reproduction and
issue #103; focused diagnostics and compact persistence checks. Verification and inline review completed. No blocking diagnostic-implementation
findings remain. The pre-existing normalization finding is tracked as issue #103
and is now corrected with raw predictions and loss-only scaling, supported by
the dedicated normalization regression suite and before/after probes. Phase 1 does not claim
that the algorithm or annual model is scientifically qualified.

Verification:
- Actor/diagnostic/lifecycle/GAE/autoreset/history suite: 59 passed in 85.36 s.
- Final diagnostic/numerical-failure/public-sweep suite: 30 passed in 67.14 s,
  including two additional diagnostic tests added after the first run.
- 79 unique tests across those runs; only the existing JAXopt deprecation warning.
- The independent pre-change/current state comparison passed at float32
  rtol=1e-5, atol=1e-6 for the recorded fixed-seed fixture.
- Parsed saved normalization evidence and confirmed LR=0, exact parameter/network
  equality, and raw-value drift for both agents. Python syntax and git diff checks pass.
- Review confirmed that losses/gradients/optimizer settings, random streams and
  environment dynamics are unchanged by added diagnostic outputs. Undefined
  explained variance has an explicit flag; skipped-update counters distinguish
  omitted critic samples from absent padding. No new dependencies or guard changes.

GPU diagnostics and long-horizon learned-policy behavior have not been measured
with these additions. Both are later verification scopes, not implied by CPU tests.

Commit-boundary verification: an isolated export of the staged audit files,
excluding unfinished baseline code, passed 66 diagnostic/normalization/GAE/actor/
autoreset/history tests in 160.27s. The normalization probe in that export reports
exactly zero raw prediction drift for both agents, unchanged parameters and
agreement with production rollout predictions. Its retained source hash identifies
the audit package independently of the evolving baseline checkout. The audit
commit includes this separately tested critic correction; diagnostic-only parity
does not imply unchanged learning semantics after the correction.
