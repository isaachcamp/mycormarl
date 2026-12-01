# Annual static-reference qualification

Status: **completed, rejected by the original initial-soil matching check**.
The original [result](result.json) is retained unchanged, including all four
annual evaluation summaries. Evaluation took 4,395.49 seconds (73.26 minutes)
on the recorded CPU, including compilation. This is not an accepted learned
baseline or a successful rerun under the corrected reporting code.

Command from this checkout (output directory must be fresh):

```bash
JAX_PLATFORMS=cpu python scripts/qualify_initial_policy.py \
  --output-dir docs/qualification/static-policy-annual \
  --reference static-reproduction-heavy --evaluation-seed 10000 --refine
```

The reference has fixed biological intensity `ln(2)` per day and reproductive
expenditure share 0.99 for both agents, preserving their initialized trade
rates. Initialization seed is 42; evaluation seed is 10000, matching the
planned learning study. No optimization is performed. Policy SHA-256 is
`75687dd704a2ec61541facb87bcc7a15dbf5605ba34ecf4a3d15b6f63e07608d`.

The production domain is 50 cm radius × 100 cm depth, baseline spacing 0.05 cm,
dt 0.025 day and horizon 365 days. Default maintenance-derived initial pools
are fixed at baseline dt. Qualification tests halved spatial spacing, halved
numerical dt and both together, keeping physical stocks, domain, duration and
feedback cadence fixed. Numerical guards remain active. Endpoint fitness,
biomass, pools and survival are compared per episode, with endpoint P accounts.

All four variants completed 365 days with both agents alive, no biomass-guard
contact, converged allocation, finite/nonnegative endpoint stocks and passing
endpoint phosphorus balance. These are **unaccepted diagnostic endpoints**:

| Variant | Plant fitness | Fungal fitness | Maximum endpoint relative change | Initial soil relative change | Original gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Baseline | 0.111542776 | 0.00748100225 | — | — | Numerical checks passed |
| Space halved | 0.111438736 | 0.00747985812 | 0.006616 | 1.6627e-6 | Rejected: initial soil |
| Time halved | 0.111554727 | 0.00748272426 | 0.008183 | 0 | Passed |
| Space and time halved | 0.111449979 | 0.00748077547 | 0.015494 | 1.6627e-6 | Rejected: initial soil |

All endpoint differences are below the declared 5% threshold; survival and
initial organism stocks match exactly. Rejection came solely from the reported
initial soil mismatch exceeding 1e-6. Independent sums of the same float32 reset
arrays in float64 show a physical-inventory difference of only 7.81e-10 relative.
The original whole-grid JAX float32 reductions report 187,945.96875 and
187,945.65625 micromol, while the independent sums give 187,945.795348 and
187,945.795495 micromol. This identifies a reporting-reduction error.

The corrected evaluator reduces fixed 1,024-cell blocks on the device and
combines their partial sums using host `math.fsum`. The unchanged float32 states
then give an initial cross-grid difference of 4.86e-9, with each inventory within
8.63e-9 of its independent float64 reference. No physical stocks or qualification
thresholds were adjusted. Retained [diagnosis](inventory-reduction-diagnosis.json)
records the values and reporting-source hash. Production-grid regression tests
cover both direct and compiled endpoint reporting and a long-row layout.
The new GPU baseline must perform fresh complete qualification; this initial-stock
diagnosis does not replace its annual evaluations or relabel the historical run.

This is a comparator qualification, not a multi-seed learned baseline. Source
and dependency identity are retained in `configuration.json`. This experiment
predates stage-report logging, so it wrote its outcome only at the end;
the current CLI also writes intermediate completed-stage reports for new runs.

The [source archive](source-snapshot.tar.gz) preserves all 36 package Python
modules at the recorded source identity. It was reconstructed by removing the
later stage-reporting additions, then verified against the package hash already
stored in `configuration.json`:
`2ec331be6d14b056c8cf723a5f1df1e283037bb8857fe75f691ce5f3d47d1f86`.
This is a hash-verified source reconstruction, not a live-process capture.
[Archive metadata](source-snapshot.json) also records its SHA-256.

To reproduce evaluation with that package, extract it into a fresh directory,
place its `src` first on `PYTHONPATH`, and load the saved policy and configured
environment rather than importing the evolving checkout. With the recorded
dependencies installed, the following runs the complete qualification again:

```bash
reference_source=$(mktemp -d)
tar -xzf docs/qualification/static-policy-annual/source-snapshot.tar.gz -C "$reference_source"
MYCORMARL_REFERENCE_DIR="$PWD/docs/qualification/static-policy-annual" \
  JAX_PLATFORMS=cpu PYTHONPATH="$reference_source/src" python - <<'PY'
import json, os
from pathlib import Path
from mycormarl.algos.ppo import ActorCritic
from mycormarl.environments.base_mycor import BaseMycorMarl
from mycormarl.params import EnvConfig, SpeciesParams
from mycormarl.plant.traits import PlantTraits
from mycormarl.fungus.traits import FungusTraits
from mycormarl.policy_artifacts import load_policy_artifact
from mycormarl.learning_qualification import qualify_policy

directory = Path(os.environ['MYCORMARL_REFERENCE_DIR'])
metadata = json.loads((directory/'configuration.json').read_text())
config = metadata['configuration']
environment = BaseMycorMarl(EnvConfig(**config['environment']), SpeciesParams(
    plant=PlantTraits(**config['species']['plant']),
    fungus=FungusTraits(**config['species']['fungus'])))
parameters = load_policy_artifact(directory/'static-policy.msgpack').parameters
result = qualify_policy(environment, parameters,
    actor=ActorCritic(**metadata['actor_configuration']),
    seed=metadata['evaluation_seed'], episodes=metadata['episodes'])
print(json.dumps(result, indent=2, allow_nan=False))
PY
```

CPU/device rounding may change reported values. This recipe does not overwrite
the retained experiment's configuration, policy or outcome.
