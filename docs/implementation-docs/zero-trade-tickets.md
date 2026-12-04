# Tickets 104 and 105: initial rates and exact-zero trade

Branch: `codex/zero-trade-and-initial-rates`. Existing uncommitted soil-model
work is outside this change and must be preserved.

## Implementation and verification

- [v] #104: restore nominal 5%/75% isolated turnover over a fixed 0.025-day
  reference interval, preserve rate overrides, and record initialization.
- [v] #105: implement one thresholded trade transform across training and
  evaluation, preserve initial physical rates, and persist its contract.
- [v] Verify one-way and two-way cessation, conservation, and updates for
  deliberately chosen zero actions, including resumable state.
- [v] Run focused and broader policy checks; review and fix the final diff.

Each item advances to `[x]` after implementation and `[v]` after verification.
The reference interval is independent of numerical and policy timesteps.
Tau starts at 0.01/day, remains configurable, and is not biologically
calibrated. Exploration widths remain unchanged; REDbyRBD #42 owns that
experiment. Policies with incompatible or missing action contracts must fail
explicitly. Historical outcomes are not reinterpreted.

## Evidence and review notes

Initial #104 checks failed at the old 0.05/day default, then all five passed
after the fixed-reference conversion. The first combined initialization/zero
suite passed 18 tests, including actual PPO updates at zero and serialized
resume rejection. Added environment-level turnover/refinement checks and
save/load action comparisons cover both policy modes and protocols.

Regression review found two tests with old default-rate assumptions: one
critic-scale fixture now explicitly retains its small physical rates so its
scale-separation assertion remains meaningful, and the masked-trade test now
checks the corrected physical starting rate. No tolerance was relaxed.
The sampled checkpoint test compares the same restored array representation;
the original FrozenDict/JAX and restored dict/NumPy paths differed only by
2.98e-8 in one sampled command. Uptake persistence compares soil inventories
directly, avoiding cancellation in tiny pool-difference diagnostics.

Final verification must use an isolated export of the staged index as well
as the live working tree so unrelated uncommitted soil work cannot supply a
hidden dependency.

## Final verification

The isolated staged-index export passed **197 tests** in **191.14 seconds**:
initialization, zero-trade policy, policy artifacts, checkpoint evaluation,
PPO actors, trade-only control, PPO semantics, decision intervals, three-rate
intervals, numerical failure rejection, review regressions and stoichiometric
actions. This uses the committed soil baseline rather than the unrelated dirty
soil changes. Focused live-tree checks also passed after the fixture fixes.

A separate isolated CLI smoke run trained mixed trade-only policies for four
timesteps with tau `0.2/day`, then loaded the saved artifact and verified its
actor configuration, corrected defaults and initialization provenance against
the emitted training summary. The automated CLI test also covers the default
threshold and plant-only mode. These are numerical/interface smoke checks,
not evidence of learning convergence.

Final review checked every acceptance criterion in #104/#105, all training
and evaluation call sites, elemental transfer accounts, serialized resume
contracts, compatibility failure paths and domain documentation. No blocking
findings remain. `git diff --cached --check` passed. Full biological
qualification campaigns and increased-exploration studies were not run;
neither is part of these tickets. The known initial zero-reachability limit
is documented in ADR-0023 and remains an experiment in REDbyRBD #42.
