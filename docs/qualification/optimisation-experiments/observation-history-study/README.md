# Observation history with the compact critic

## Finding and scope

The 4 December 2026 sandbox experiment found **no clear, consistent benefit
from adding the previous two policy observations at the tested training
budget in a uniform-P initial condition**. Mean cumulative reproductive
fitness changed by **+0.02% for plant** and **+0.34% for fungus**; each organism
improved in only one of three paired training seeds.

This result **does not preclude useful observation history in heterogeneous
P fields**. No externally imposed spatial patches, depth gradient, or
time-varying P supply was tested. Those treatments require their own paired
comparisons; this pilot neither demonstrates nor rules out a benefit there.

"Uniform P" means that every cell initially had the same solution-P
concentration, **1 µM**, with `initial_solution_p_depth_profile: null`.
The finite-inventory soil model then evolved normally. Diffusion and uptake
could create endogenous spatial variation; the experiment did not enforce
a permanently uniform or replenished field. See the
[domain definition](../../../../CONTEXT.md#uniform-p-initial-condition).

## Observed results

The endpoint is cumulative reproductive fitness over one complete 120-day
latent-location evaluation episode per trained policy pair. Percent changes
in this table are ratios of the three-seed arithmetic means.

| Organism | Current observation mean ± sample SD | Three-frame mean ± sample SD | Change of means | Improved seeds |
|---|---:|---:|---:|---:|
| Plant | 0.05420779 ± 0.00208286 | 0.05421853 ± 0.00194340 | +0.0198% | 1/3 |
| Fungus | 0.009319731 ± 0.00168740 | 0.009351567 ± 0.00191544 | +0.3416% | 1/3 |

| Seed | Plant current | Plant history | Change | Fungus current | Fungus history | Change |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 0.05511511 | 0.05500071 | −0.2076% | 0.009010078 | 0.008771540 | −2.6475% |
| 43 | 0.05568308 | 0.05564897 | −0.0613% | 0.011140516 | 0.011489985 | +3.1369% |
| 44 | 0.05182517 | 0.05200592 | +0.3488% | 0.007808597 | 0.007793178 | −0.1975% |

All six training runs and evaluations passed their numerical checks. Both
organisms survived every evaluation. The worst relative endpoint phosphorus
account error was `7.4072e-9`, below the existing `1e-5` evaluation threshold.
The three current-observation baselines reproduced the preceding compact
critic pilot's fitness endpoints within `7e-7` relative error.

These are early-budget results: 19,456 environment transitions per arm and
seed, just over four 120-day episodes. They do not establish convergence,
longer-budget performance, or performance across environmental conditions.
There are only three training seeds and one fixed evaluation condition.
History adds 768 parameters per agent–critic network (10,439 to 11,207,
about 7.36%). Matching initial outputs removes an initialization confound,
but the experiment does not separate additional input information from
additional trainable capacity. No statistical significance is claimed.

## Experiment performed

- Original core snapshot: `1854d180d8868c1885377595882d337b22f11f7f`,
  with only the sandbox PPO observation-width validation seam changed.
- Mixed plant/fungus mode; 50 cm radius × 100 cm depth soil domain,
  0.05 cm spacing, 0.025-day numerical and policy steps; 4,800 steps per
  120-day episode. No resolution/timestep comparisons were performed.
- Current arm: six local inputs, including outgoing trade. History arm:
  18 inputs ordered current, previous, previous-previous. Older frames are
  0.025 and 0.05 day old, so the maximum lookback is 1.2 hours.
- Reset repeats the initial observation, and history clears at episode
  boundaries. Terminal bootstrap observations retain their pre-reset history.
  History persists across PPO chunks.
- Both arms train their own critic with the same 21-feature `compact`
  configuration: time remaining, both organisms' current local observations,
  operational flags, and log-transformed organism stocks. The critic receives
  no observation history or spatial-soil encoding.
- Matched training seeds 42, 43, 44. Actor and critic parameters are copied
  from the same-seed baseline; extra actor input rows and value readouts
  start at zero. Initial policy/value outputs are checked with unequal old
  frames. Arm order alternates across seeds.
- One environment, 128 steps per PPO update, 152 updates, four epochs and
  four minibatches. Learning rate 0.00025 anneals over the declared budget.
  Finite-horizon undiscounted returns; evaluation seed 42000.
- The original compact branch used initial trade rates 0.05/day for plant
  and 0.75/day for fungus. It predates the separate exact-zero trade and
  fixed-reference initialization change. The default protocol records the
  historical rates explicitly; the result must not be relabelled as evidence
  for a different action contract.

The initial sandbox runner stopped before seed 43's first update because an
executable cached across seeds encountered different optimizer-function
metadata. The replacement compiled per seed and arm, preserving the
completed seed-42 pair and consuming no seed-43 transitions before recovery.
The repository runner compiles per case as well. This was an orchestration
interruption, not a rejected biological/numerical trajectory.

## Repository runner and API

The implementation follows
[`qualified_critic_study.py`](../../../../scripts/qualified_critic_study.py)
and its paired-PPO helper rather than copying the hard-coded sandbox paths.
The command-line and Python entry points are:

```bash
python scripts/observation_history_study.py /path/to/new-study \
  --protocol docs/qualification/optimisation-experiments/observation-history-study/protocol.json
python scripts/observation_history_study.py /path/to/new-study \
  --protocol docs/qualification/optimisation-experiments/observation-history-study/protocol.json --resume
```

`run(settings, output, *, resume=False)` is the Python entry point, matching
the qualified runner's settings/output/resume convention. The default
[protocol](protocol.json) uses the same `environment`, `ppo`, `ppo_updates`,
`ppo_chunk_updates`, `ppo_seeds`, and `ppo_evaluation_seed` keys, plus
`history_frames`. It runs the paired history comparison directly; frozen
critic fitting and early-policy arguments belong to the critic study and
are not part of this experiment.

The reusable
[`ObservationHistoryMycorMarl`](../../../../src/mycormarl/environments/observation_history.py)
wrapper retains the supported environment reset/step/transition and global
observation APIs, including the optional soil view. One frame is an identity
wrapper; three frames add the previous two policy observations. Wrapping a
policy-interval environment counts policy decisions rather than numerical
substeps. The small PPO validation edit admits the declared wrapper width;
unwrapped observation contracts remain unchanged.

### Orchid GPU launcher

From the repository root in a CUDA-enabled environment:

```bash
sbatch scripts/slurm/observation_history_study.sbatch "$HOME/observation-history-results"
```

It uses the same `scripts/slurm/run_study_gpu.sh` helper as the qualified
critic study: one-GPU/CPU-backend preflight, persistent job logs, signal and
exit-code handling, and `OUTPUT_ROOT/job-JOB_ID/study` layout. Set
`MYCORMARL_PYTHON` if the executable is outside the checkout's `.venv`.
Resume with unchanged settings/source/runtime/device:

```bash
export MYCORMARL_STUDY_RESUME_DIR=/path/to/job-ID/study
sbatch scripts/slurm/observation_history_study.sbatch "$HOME/observation-history-results" \
  --protocol /path/to/the-same-protocol.json
```

Use one process per study directory. A fresh run requires a new output
directory. No GPU job or new full scientific training run was submitted
when integrating these scripts.

### Outputs and recovery

| File | Contract |
|---|---|
| `protocol.json` | Full settings, resolved environment/species/PPO configuration, initial-P treatment, runtime/device and source-file digests |
| `status.json` | Current phase/context, or traceback on an unexpected error; terminal `completed`/`rejected` with `phase: finished` |
| `report.json` | Per-seed/arm results, per-chunk named learning metrics, episode summaries, numerical flags, paired differences and aggregate fitness |
| `ppo-SEED-ARM.msgpack` | Resumable learner/optimizer, environment/history, RNG and partial-episode state; completed updates, chunk records and case/protocol identity |

Completed cases and checkpoints are reused on resume. The checkpoint carries
its chunk records so a report update lost after checkpointing does not
duplicate or discard learning diagnostics. Unexpected infrastructure errors
fail the study with a traceback; recognized numerical failures reject the
affected arm. Aggregate means are emitted only when every requested pair
passes, rather than pooling a successful subset. Completed checkpoint hashes
and source/configuration/runtime identity changes are rejected on resume.

The repository runner writes a new, explicit study format. It does not
silently import or resume the historical sandbox checkpoints, whose wrapper
class and output schema differ. Original measurements remain tied to their
original source; future runs produce separate result directories under the
checked-out source identity.

### Heterogeneous fields

For a separate depth-heterogeneity experiment, copy the protocol and supply
the existing `EnvConfig.initial_solution_p_depth_profile` option, for example:

```json
"initial_solution_p_depth_profile": [[0.0, 1.0], [100.0, 0.1]]
```

This is the environment's existing relative depth-profile API: concentration
is scaled from `initial_solution_p_um`. The runner records a supplied profile
as `depth_profile_initial_solution_p` instead of `uniform_initial_solution_p`.
It does not invent a general spatial-patch or time-varying-forcing API.
Changing the field is a new treatment and requires a fresh output directory;
it cannot resume/relabel the uniform-P evidence. Any usefulness of history
under that treatment remains an empirical question.

## Retained evidence

- [Historical results](historical-results.json): compact extraction of the
  original six cases, configuration, numerical checks and source digests.
  The omitted per-update metrics and detailed ledgers remain in the original
  bundle; the full original `results.json` SHA-256 is
  `8a45b7a8b27c745dcff7ce966707ceb0bceae48174629bf34d969561cd82a0e3`.
- [Historical analysis](historical-analysis.json): original paired values,
  means, sample deviations and relative effects.
- [Historical provenance](historical-provenance.json) and
  [checkpoint audit](historical-audit.json): original commands/runtime,
  script/source identity, recovery record and six checkpoint digests.

These `historical-*` files are repository evidence exports, not byte-identical
renames of the original files. Digests in the original provenance refer to
the original sandbox filenames retained inside the bundle.

The full original sandbox bundle, including source, tests, checkpoints,
per-update data and plot, is retained at
`/Users/campbelli/.codex/visualizations/2026/12/04/01a240b2-010d-7d72-a591-513198e546aa/observation-history-study/sandbox.tar.gz`.
This is an archival location, not an input path hard-coded into the runner.
Bundle SHA-256:
`bc79b0cd775165417e600a4b06eaaf8f3e8341209f547ee8910a789cb01e69e8`.

See [repository verification](verification.md) for API checks, regression
results and the final review record.
