# PPO correctness and diagnostic audit

Audit date: 1 December 2026. Base commit: `08bdce0`. Scope: the current independent
plant/fungus PPO and its persisted diagnostics. The implementation uses JAX,
Flax and Optax already present in the project; no new dependencies are needed.
This is phase 1 of the [MARL work](implementation-docs/marl-algorithm/plan.md).
It is not evidence of converged learning or qualified annual trajectories.

## Status after the normalization correction

The finding below records the initial implementation. The subsequent local fix
uses a raw-return critic with loss-only normalization; see the
[current contract](critic-normalization.md) and
[corrected evidence](qualification/ppo-normalization-fix.json). The audit's
before-fix reproduction remains archived and must not be confused with current
behavior. The full learning baseline and annual guard investigation remain open.

## Main finding before baseline work

**At audit start, the critic target normalizer did not preserve raw value predictions when its
statistics changed.** With learning rate zero and exactly unchanged parameters,
a fixed observation gets different raw predictions after four PPO updates:

| Agent | Network output (unchanged) | Raw value before | Raw value after |
|---|---:|---:|---:|
| Plant | 0.199514061 | 0.199514061 | 0.003054667 |
| Fungus | -0.040118426 | -0.040118426 | -0.000007339 |

The implementation interprets the value-head output as normalized value,
collects rollout values with the old moments, updates running moments from raw
GAE targets, and reinterprets network output with the new moments. There is no
output-preserving critic-head rescaling. The next bootstrap predictions and
value clipping can therefore change through statistics alone. This is a
normalization-contract issue; the reproduction does not show how much it
changes learned performance or explain the separate biomass-guard failure.

The [audit script](../scripts/audit_ppo_normalization.py) now verifies the corrected contract:

```bash
python scripts/audit_ppo_normalization.py \
  --output /tmp/ppo-normalization-audit.json
```

[Retained evidence](qualification/ppo-normalization-audit.json) includes the
complete configuration, species, source hash, dependencies, device, fixed
observation and both agents' before/after values and unchanged-parameter checks.
Seed 19; one environment; two rollout steps; four updates; E1/M1; LR=0;
finite-horizon returns; a 0.2 cm × 0.2 cm CPU test domain at 0.1 cm spacing.

Tracked in [issue #103](https://github.com/isaachcamp/mycormarl/issues/103).
Resolve the contract with regression tests before accepting phase 2's learning
baseline. Output-preserving normalization is an established option; a raw-value
head with loss-only scaling is a different option with different conditioning.
The diagnostic-only phase left this choice open; the subsequent fix explicitly selected loss-only scaling, as described above. See
[van Hasselt et al., Learning values across many orders of magnitude](https://arxiv.org/abs/1602.07714).

## Correctness coverage

| Area | Implementation and evidence | Conclusion / limit |
|---|---|---|
| Action distribution | `normal_log_probability`, `ActorCritic`; tests in `test_ppo_actor.py` for known Gaussian density, sampled-factor likelihoods and two independent actors | Diagonal Gaussian latents are scored consistently in tested cases. |
| Action transformation | `latent_to_rate_action`; rollout action equality and Jacobian test in `test_ppo_diagnostics.py` | Softplus trade/intensity and sigmoid reproductive share produce the three nonnegative rates. No policy-side clipping/renormalization is introduced. Extreme floating-point saturation remains an exploration/numerical concern. |
| PPO likelihood ratio | `_loss_fn`: biological joint likelihood plus trade likelihood only when executed; trade-only mode uses its scalar likelihood | A parameter-independent invertible transform's Jacobian cancels between old/new policies at the same latent sample. Masked trade factors do not enter the ratio when bilateral trade did not execute. |
| Death vs padding | `transition_to_ppo_fields`; `test_rollout_distinguishes_death_transition_from_dead_padding`, `test_dead_or_absent_padding_is_invalid_for_all_learning` | Death-causing transition is critic-valid with zero bootstrap; already dead/absent padding is invalid. Whole-minibatch skip limitation below applies. |
| Administrative boundary | `test_jitted_truncation_targets_use_final_observation_and_stop_gae_trace`, `test_jitted_finite_horizon_targets_have_zero_administrative_continuation`, `test_autoreset_contract.py` | Continuing-task mode bootstraps from the final pre-reset observation and stops the trace. Declared finite-horizon mode has zero boundary continuation. Reset rewards cannot enter the prior episode's GAE. |
| GAE / value targets | `calculate_gae`; analytical boundary tests and compiled rollout tests in `test_ppo_semantics.py` | Reverse recurrence uses explicit validity/bootstrap/trace controls; targets are raw `advantage + old value` lambda-returns. They are not pure Monte Carlo returns for lambda below one. |
| Advantage masks | `masked_mean`, `masked_normalize`; tests for empty and padded samples, single-consumer modes and maintenance death | Only actor-valid samples contribute; minibatch-wise normalization is the current choice. A singleton valid actor sample has zero normalized advantage. |
| Minibatching / random state | `test_ppo_minibatches_flatten_time_and_environment_samples_together`, named streams, chunk/resume tests | Time/environment axes flatten together; full runner, optimizer, scale, episode and RNG state survive continuation. Shuffling and LR schedule remain as before this audit. |
| Independent actor/critic masks | `test_cancelled_trade_does_not_mask_executed_allocation`, death and single-consumer tests | Surviving biological allocation stays trainable after partner loss; an unexecuted trade factor is excluded from the loss. This is loss masking, not a general parameter-freeze guarantee under Adam momentum. |
| Critic target normalization | per-agent scale and resume tests; new fixed-observation LR=0 reproduction | Finiteness and continuation were covered; raw output preservation failed at audit start (issue #103). The subsequent loss-only correction is documented and tested separately. |
| Numerical failures | existing callback barrier, output finiteness and workflow tests | Invalid allocation or biomass-guard contact must abort before successful checkpointing; diagnostics do not relax those checks. |

For the full three-rate transform, write intensity `I=softplus(u)` and share
`s=sigmoid(v)`. Its interior Jacobian determinant is
`sigmoid(t) * I * sigmoid(u) * s * (1-s)`. This is independent of the policy
parameters, so using latent likelihood ratios is consistent. Differential
entropy reported in latent space is **not** entropy of the transformed rates.

The reference clipped surrogate and signed sampled KL/clip-fraction definitions
are in the [PPO paper](https://arxiv.org/abs/1707.06347) and
[OpenAI Spinning Up implementation](https://spinningup.openai.com/en/latest/_modules/spinup/algos/pytorch/ppo/ppo.html).
Our explicit finite-horizon boundary is the declared experiment objective;
it is not copied from a continuing-task timeout convention.

## Existing deliberate limitations

The historical [actor interface plan](implementation-docs/ippo-actor-interface-implementation-plan.md)
explicitly retains one Adam optimizer per species and skips the entire species
update when a minibatch has no actor-valid samples. This protects inactive
policies from momentum-only movement but can omit an isolated valid critic
sample at death. The existing death integration test intentionally expects
zero plant optimizer steps in that fixture. This audit preserves the choice
and exposes `skipped_minibatches` and `omitted_critic_samples` rather than
silently reporting zero loss without its reason.

Even when a trade factor's current gradient is zero, shared policy features or
Adam momentum can still change its prediction during a biological update.
A stricter frozen-head/optimizer-state contract would be a separate change.

Other retained choices to assess in later phases:

- Entropy is measured but has no bonus term in the loss.
- Gradient norms are measured; gradients are not clipped.
- No KL early stopping or adaptive learning-rate controller is added.
- Critic clipping uses `CLIP_EPS` in raw return units before target scaling;
  it shares a numeric setting with dimensionless policy-ratio clipping.
- Advantages normalize per minibatch, not once over the entire rollout.
- Five local observations intentionally omit full soil and partner state.
  Feed-forward local critics therefore face partial observability.

These choices need controlled learning experiments. They are not automatically
implementation errors merely because other PPO implementations differ.

## Retained diagnostics

`PPOUpdateMetrics` and the normal compact `metrics.jsonl` now retain:

| Field | Definition and interpretation |
|---|---|
| `approx_kl` | Existing sampled mean of old log probability minus new log probability over actor-valid samples. Can be negative on finite samples. |
| `approx_kl_nonnegative` | Mean `exp(log_ratio)-1-log_ratio` over actor-valid samples, a per-sample nonnegative KL estimator in exact arithmetic. |
| `clip_fraction` | Fraction of valid ratios outside `[1-CLIP_EPS,1+CLIP_EPS]`, not necessarily the fraction whose minimum surrogate branch changes. |
| `latent_entropy` | Differential Gaussian entropy in nats over executed latent factors. Existing metric; no regularization is enabled. |
| `gradient_norm` | L2 norm over all parameter gradients of the total species loss, including value weighting, before Adam; zero when the minibatch is skipped. |
| `value_loss` | Existing clipped, optionally normalized critic optimization loss; zero in skipped minibatches. |
| `raw_value_mse`, `raw_value_bias` | Full-rollout, critic-valid old predictions versus fixed raw GAE targets, before optimization. Units are squared reproductive return and reproductive return respectively. These remain visible even when a critic-only minibatch is skipped. |
| `explained_variance` | `1-Var(target-prediction)/Var(target)` over critic-valid rollout samples. Can be negative and ignores constant bias; inspect MSE/bias too. |
| `explained_variance_defined` | False for fewer than two valid samples or zero target variance. In those cases the numeric field is a finite zero placeholder, not a claim of zero explanatory ability. |
| `skipped_minibatches` | Indicator per epoch/minibatch: 1 if the complete optimizer step was skipped. |
| `omitted_critic_samples` | Critic-valid samples in a skipped minibatch. Summing counts optimization opportunities, including repeated samples across epochs. |

Existing actor/critic/trade valid counts/fractions, critic scale, raw/normalized
means, losses, learning rate and episode summaries remain. Minibatch diagnostics
retain axes `[update, epoch, minibatch]`; rollout-level prediction diagnostics
retain `[update]`. Compact JSON writes one update per row, removing the update
axis. Do not average skipped zeros as though they were performed optimizer steps.
No additional environment histories or trajectories are retained.

For comparison, [Stable Baselines3's PPO implementation](https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/ppo/ppo.html)
uses the nonnegative KL estimator, and its [explained-variance helper](https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/common/utils.html)
uses the same variance definition. This project's explicit undefined flag
keeps saved metrics finite without hiding that the statistic is unavailable.

## Verification and remaining uncertainty

Analytical tests cover known Gaussian ratios, masking, empty samples, clipping,
raw value units, explained variance and transform Jacobian cancellation. Fixed
seeds exercise mixed and both single-consumer modes, death/absent samples and
real public-CLI JSON persistence. Gradient norms are checked independently
against the first Adam moment. Existing actor, lifecycle, GAE and resume tests
are rerun alongside them; final test outcomes are recorded in phase 1 notes.

Before the normalization correction, a separate pre-change/diagnostic-only comparison loaded PPO from base commit `08bdce0`:
final runner state, episode state, qualification flags and episode summaries
match at `rtol=1e-5, atol=1e-6` for seed19, two updates, two environments,
E2/M2 on the small CPU grid. This establishes diagnostic parity for that fixture,
not bitwise equivalence or a GPU/long-horizon learning guarantee. The later normalization correction intentionally changes learning semantics and is verified separately.

The 365-day evaluation biomass-guard failure remains unresolved. No guard,
reward, objective, policy parameterization, optimizer setting, physics or
spatial resolution is changed by the diagnostic additions. The separately tested
loss-only correction addresses issue #103 and intentionally changes critic loss
semantics. Annual-reference qualification and a multi-seed learned baseline are
separate follow-up work; the audit does not establish their outcomes.
Partial observability, partner nonstationarity and long-horizon behavior remain
scientific questions for subsequent phases.
