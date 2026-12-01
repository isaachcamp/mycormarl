# Critic return units and loss normalization

The critic predicts **raw reproductive returns**. Its output, rollout values,
bootstrap values, GAE advantages and lambda-return targets share those units.
`NORMALIZE_CRITIC_TARGETS` controls only the value loss; it never changes the
meaning of network output or transforms parameters or Adam state.

For raw predictions `V`, stored old predictions `V_old`, fixed targets `Y` and
clip setting `epsilon`, compute:

```text
V_clip = V_old + clip(V - V_old, -epsilon, +epsilon)
L_value = 0.5 * masked_mean(max((V-Y)^2, (V_clip-Y)^2)) / sigma^2
```

The division applies when normalization is enabled. `sigma` is each species'
existing running target standard deviation, with the existing numerical floor.
Without normalization, omit the division. Implementation scales errors before
squaring; the centering mean cancels and does not enter the loss. Clipping stays
in **raw return units**, preserving the configured rule rather than changing
it to a normalized-space clip. Policy-ratio clipping is a separate dimensionless
operation despite sharing the numeric `CLIP_EPS` setting in this baseline.

The old implementation reinterpreted the same network output under new means
and scales, changing raw predictions without a parameter update. See the
[historical audit](ppo-correctness-audit.md) and
[issue #103](https://github.com/isaachcamp/mycormarl/issues/103).
[Before evidence](qualification/ppo-normalization-audit.json) is retained;
[corrected evidence](qualification/ppo-normalization-fix.json) verifies unchanged
predictions and actual production rollout/head agreement with LR=0.

Re-run the current contract check with:

```bash
python scripts/audit_ppo_normalization.py --output /tmp/ppo-normalization-check.json
```

This correction deliberately uses loss-only scaling instead of adding PopArt's
output-preserving affine reparameterization. Both can preserve raw predictions,
but a normalized-head approach would also require a deliberate optimizer-state
contract. Keeping the existing raw network/Adam coordinates makes this fix
smaller and explicit. It does **not** claim fully reward-scale-invariant Adam
or improved learning performance. PopArt's formulation and motivation are in
[van Hasselt et al.](https://arxiv.org/abs/1602.07714).

`run.json` and resumable checkpoint metadata record raw output units, loss-only
normalization and raw clipping units in `critic_configuration`. Existing strict
source identity prevents silently resuming a pre-fix run under changed training
semantics. Start a fresh baseline. Saved actor parameters can still be evaluated
for actions; this correction changes critic interpretation, not action mapping.

Regression coverage includes zero-learning-rate multi-update prediction
invariance, normalization-on/off GAE and target parity, known clipped losses
and derivatives, mask/empty cases, return-unit scaling, wide per-agent reward
scales and existing nonzero-learning-rate checkpoint continuation. Running
statistics remain per species and exclude dead/absent padding. The declared
whole-minibatch actor-valid guard is retained.

These tests establish numerical contracts, not a qualified long-horizon learning
baseline. The independent biomass guard and all numerical failure checks remain.
