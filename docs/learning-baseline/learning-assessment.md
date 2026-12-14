# Fixed-configuration learning assessment

Scope confirmed by the user on 2 December 2026: measure learning at the chosen
production grid and timestep. Resolution and timestep sensitivity are separate
model questions and do not determine whether these runs are usable here.

**All three runs pass the numerical-validity checks at the fixed configuration.**
They provide a baseline for final policy performance after 1,835,008 transitions
per seed. They do not demonstrate consistently successful learning: plant fitness
is below the static comparator in every seed and fungal performance varies widely.

The algorithm was IPPO with separate plant and fungal actor–critics, using five
local observations for both actor and critic. See the [algorithm configuration](README.md#algorithm-and-observations-used-by-job-9944044)
for the observation definitions, networks, action mapping and hyperparameters.

## Performance

| Policy | Plant fitness | Fungal fitness | Plant versus static | Fungus versus static |
| --- | ---: | ---: | ---: | ---: |
| Static comparator | 0.11154452 | 0.00748100 | 1.000× | 1.000× |
| Seed 42 | 0.09047586 | 0.08341263 | 0.811× | 11.150× |
| Seed 43 | 0.10275336 | 0.00093755 | 0.921× | 0.125× |
| Seed 44 | 0.09003200 | 0.04341844 | 0.807× | 5.804× |

![Final learned-policy performance at fixed settings](learning-fitness.png)

Across the three training seeds, plant fitness has mean **0.09442041** and sample
standard deviation **0.00721996**. Fungal fitness has mean **0.04258954** and sample
standard deviation **0.04124379**. These describe variability across training
seeds in the same deterministic evaluation setting, not environmental variability
or precise confidence estimates from a large sample.

The plant mean is approximately 15.4% below the static comparator. Two fungal
outcomes are much better than static and one is much worse; the mean should be
read alongside those individual outcomes. The experiment does not establish a
consistent benefit for both organisms or identify why seeds differ.

All learned policies complete the annual evaluation with both organisms alive.
Allocation converges, no biomass guard is contacted, endpoint stocks are finite
and nonnegative, and phosphorus accounting passes. The static comparator also
passes. The initial untrained annual reference remains numerically invalid
because it reaches the plant biomass guard at day 345.375; it cannot provide a
valid full-year fitness comparison.

## What this establishes about learning

This is a reproducible **end-of-training performance baseline** at one training
budget: three independent seeds, fixed model settings, paired deterministic
evaluation and a fixed-policy comparator. It gives a starting point against
which later changes can be judged.

It does **not** show the trajectory of learning. The supplied results contain
final policy evaluations, not intermediate fitness evaluations. We therefore
cannot tell whether fitness improved steadily, plateaued, deteriorated late in
training or needs more transitions. Training diagnostics such as KL, clipping,
entropy and value error would help assess optimization behaviour, but would not
replace a fitness learning curve.

No retraining was needed for this assessment: it uses the existing annual
base-configuration evaluations. It does not alter policies, training settings,
numerical tolerances or historical result files.

## Provenance and the earlier rejection

The original job results and executed manifest reported rejection under the
earlier, broader refinement protocol. Those files and the historical analysis
are not present in this checkout. The retained [diagnostic metrics](diagnostic-metrics.json)
record the earlier assessment of these same runs, including refinement failures.
They are not per-update training diagnostics or evidence from the separate
optimisation experiments. The current assessment below reuses the original
base-configuration evaluations; see the [evidence index](README.md#retained-evidence-and-provenance)
for the available files and the separate dry-run preview.

The separate [fixed-configuration assessment](fixed-configuration-assessment.json)
records the user's scope decision, hashes of those original inputs, the retained
numerical-validity checks and the resulting pooled statistics. Its
`baseline_ready: true` means this fixed-configuration measurement is available;
it does not mean the policies are optimal, converged or better than the comparator.
