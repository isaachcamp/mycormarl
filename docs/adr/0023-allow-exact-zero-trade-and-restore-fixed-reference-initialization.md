# ADR-0023: Exact-zero trade and fixed-reference initialization

**Status:** Accepted, 2 December 2026. Implements issues #104 and #105.

## Decision

Learned trade uses `max(0, softplus(z) - tau)`, with finite nonnegative
`TRADE_THRESHOLD=tau` measured in inverse days. The starting candidate is
`0.01/day`; setting it to zero recovers the prior softplus transform.
Growth and reproduction transforms and all exploration widths remain unchanged.
This extends the strictly positive trade mapping in ADR-0020 and the
continuous-policy support described in ADR-0009.

Each organism chooses its own outgoing rate. Zero plant carbon donation does
not cancel fungal phosphorus donation, or vice versa. The fungus retains its
biomass, reserves, uptake and maintenance. Zero transfer is not zero AM
engagement or colonisation; ADR-0009's complete consumer-mode comparison
remains the association-off treatment.

Trade latents retain Gaussian likelihoods. PPO scores the sampled latent even
inside the exact-zero region; zero chosen transfer does not invalidate its
policy update when trade is biologically available. Training, full-control
and trade-only actors, latent-location evaluation and sampled evaluation all
use the same physical mapping. Thresholds act on inverse-day rates, not on
amounts integrated over a numerical step.

## Initialization and physical time

The historical actor used plant 5% and fungal 75% donor-pool fractions over
its `0.025 day` action interval. The migration to rate actions retained the
numbers `0.05` and `0.75` as inverse-day rates without preserving this
initialization intent. Restore the nominal isolated-pool conversion:

`k_initial = -log(1 - f) / T_reference`, with `T_reference = 0.025 day`.

Defaults are plant `2.0517317755/day` and fungus `55.4517744448/day`.
Changing the numerical timestep or policy holding interval does not change
these physical rates. Physical-rate overrides remain supported and are
identified separately from the historical fraction declaration in provenance.
Coupled growth/reproduction and received resources change realised transfer;
this conversion does not promise a fixed percentage in the coupled model or
reproduce historical full-model trajectories.

The initial latent location is inverse-softplus of `k_initial + tau`.
Its stable implementation avoids overflow at high rate targets. This
preserves the configured location-mapped physical rate, not the expected
sampled rate. Standalone actor construction retains its explicit `0.1/day`
default; PPO supplies the organism-specific defaults above.

An explicit zero initial rate requires a positive threshold. Its latent
location sits just inside the zero region with a margin of four float32
machine epsilons times `max(1, abs(location))`. This accounts for rounding in
the inverse, threshold and softplus; moving only one latent ULP can still
produce a small positive rate, especially near `tau = log(2)`. Positive
initial-rate targets retain the unadjusted inverse-softplus location.

## Persistence and compatibility

The actor contract is `three-latent-zero-trade-rate-v3`; the environment state
schema remains `state-v2`. Policy saves require the training configuration and
retain the actor settings, threshold and initialization provenance. Loading
rejects old interfaces, absent threshold settings, and inconsistent metadata.
Use the loaded artifact's `actor()` to reconstruct evaluation semantics.
Current training checkpoints must declare activation, trade-only mode and
threshold in their actor configuration; evaluation no longer guesses missing
actor settings. Existing historical checkpoints are not reinterpreted.

Resumable PPO states serialize their action-contract version, activation,
control mode, threshold and initial physical rate alongside optimizer state.
Continuation rejects a conflicting configuration. A saved state must be
restored using a template with the current schema; old runner states require
their original release rather than silently assuming a threshold.

## Limits and verification

Exact-zero support does not ensure practical initial reachability. With the
corrected defaults and unchanged unit latent standard deviation, the zero
boundary at tau `0.01/day` is approximately `-4.6002`, while plant/fungal
latent locations are approximately `1.9256` and `55.4618`. Initial zero
sampling is consequently extremely rare, particularly for the fungus.
The threshold is not biologically calibrated and these changes do not claim
improved convergence. Increased exploration belongs to REDbyRBD #42; the
previous suggestion of fungal standard deviation 2 was based on the obsolete
`0.75/day` starting rate and is not an agreed default.

Tests cover isolated reference-interval turnover under numerical refinement,
initial locations in both policy modes, exact-zero support and continuity,
one-way/two-way cessation with elemental conservation and retained fungal
maintenance, valid PPO updates at zero, action equality after save/load, both
evaluation protocols, and rejection of conflicting resume contracts.
