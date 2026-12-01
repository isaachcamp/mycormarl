# Annual initial-policy qualification probe

Date: 1 December 2026. This is an **untrained latent-location reference**, not a
trained-policy baseline or a reconstruction of the remote job's learned weights.

Command from the audited checkout:

```bash
JAX_PLATFORMS=cpu python scripts/qualify_initial_policy.py \
  --output-dir docs/qualification/initial-policy-annual
```

The output directory must be fresh. The retained configuration records exact
source/dependency identity, default production geometry (50 cm radius, 100 cm
depth, 0.05 cm spacing), 0.025-day steps, 14,600-step horizon, species traits,
seed 42, finite-horizon objective declaration and policy SHA256. The saved
`initial-policy.msgpack` contains the exact reference parameters. No optimizer
update is performed.

**Result: rejected.** First biomass-guard contact is at step 13,815 / day 345.375:

| Quantity | At first guard contact |
|---|---:|
| Plant biomass | 50.0 g DM |
| Fungal biomass | 6.542945 g DM |
| Plant C pool | 5.328979 g C |
| Plant P pool | 6.841556 mg P |
| Fungal C pool | 0.230845 g C |
| Fungal P pool | 2.984211 mg P |
| Allocation integration converged | true |

The one-episode CPU check took 205.67 seconds including evaluation compilation.
See `result.json` for the machine-readable failure and `configuration.json` for
provenance. The CLI exits 2 on numerical rejection, saves no accepted fitness
summary, and retains the failure context without full soil-state history.

This demonstrates that training or the critic-normalization issue is not needed
to obtain a guard failure under the annual configuration: even the initial
reference can reach the numerical bound. It does not prove that every trained
policy fails, establish ecological carrying capacity, or justify raising the
guard. The corrected critic does not change this untrained actor's actions.

The initial location heads have zero kernels and fixed biases, so their actions
are constant across observations and initialization seeds. This is why a single
seed suffices for this specific untrained deterministic reference; a learned
baseline still requires independent training seeds and qualified evaluations.
Small CPU/GPU rounding differences may change the first-contact step; the saved
result is specific to this recorded CPU execution.
