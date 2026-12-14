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
[historical audit](../ppo-correctness-audit.md) and
[issue #103](https://github.com/isaachcamp/mycormarl/issues/103).
[Before evidence](before-fix.json) is retained;
[corrected evidence](after-fix.json) verifies unchanged
predictions and actual production rollout/head agreement with LR=0.

Run the maintained [regression tests](../../tests/test_critic_normalization_contract.py)
from the repository root:

```bash
python -m pytest -q tests/test_critic_normalization_contract.py
```

The standalone report-generation script has been retired. The saved reports are
historical evidence; running the regression tests validates the current code
without regenerating or overwriting them.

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

## Historical finding and retained evidence

The initial audit, recorded on 1 December 2026, reproduced prediction drift
with **learning rate zero and unchanged network parameters**. Updating the
running target mean and scale reinterpreted the value head as a different raw
return. This could change subsequent bootstrap values and value clipping
without any optimizer learning.

| Agent | Raw prediction before statistics updates | After updates, before the fix | After updates, with the fix |
| --- | ---: | ---: | ---: |
| Plant | 0.199514061 | 0.003054667 | 0.199514061 |
| Fungus | -0.040118426 | -0.000007339 | -0.040118426 |

Both retained experiments use seed 19, one environment, two rollout steps,
four updates, one epoch/minibatch, LR=0 and finite-horizon returns on a tiny
0.2 cm × 0.2 cm domain with 0.1 cm spacing. The reports retain their own
configuration, species, source identity, dependencies, device and fixed
observation. Their source identities remain authoritative; these reports
must not be relabelled as runs of today's checkout.

| File | Meaning |
| --- | --- |
| [before-fix.json](before-fix.json) | Original failure reproduction: unchanged parameters and network output, but drifting raw predictions as normalization statistics change. |
| [after-fix.json](after-fix.json) | Corrected contract: zero raw-prediction drift for both organisms, plus agreement between production rollout values and the raw network head. |

These files were previously named `ppo-normalization-audit.json` and
`ppo-normalization-fix.json` under `docs/qualification/`. They have been moved
and renamed without changing their contents. They diagnose a numerical
contract; they do not establish improved learning, explain the annual biomass
guard failure or constitute a scientific baseline. The broader
[PPO correctness audit](../ppo-correctness-audit.md) retains the other findings,
coverage and diagnostic definitions.
