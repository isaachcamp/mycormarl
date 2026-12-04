# Qualified-grid critic study

From the repository root on Orchid, using a CUDA-enabled checkout environment:

```bash
sbatch scripts/slurm/qualified_critic_study.sbatch "$HOME/qualified-critic-results"
```

The runner trains its own five-feature baseline actor pair to the early
checkpoint at 131,072 transitions. It saves that reference as
`early-policy.msgpack` and records the training settings and checkpoint
digest. This training run precedes the 20 frozen-policy evaluation episodes.
To reproduce a comparison with a specific existing reference, pass
`--early-policy /path/to/early-policy.msgpack`.

Set `MYCORMARL_PYTHON` if the Python executable is outside the checkout's
virtual environment. The launcher requests one Orchid GPU and uses the same
logging and signal handling as the outgoing-trade study.

The default protocol uses 120-day episodes in a soil cylinder with 50 cm
radius and 100 cm depth at 0.05 cm spacing on both axes. It collects six fit
and four held-out episodes for each frozen actor pair, fits the local,
compact, and clock-residual critics with zero value readouts, and scores
them on independently summed returns from the same whole held-out episodes.
A time-only comparator uses the mean return at each timestep from the fit set.

The PPO pilot runs if a candidate lowers held-out RMSE by at least 10% in at
least one organism/policy comparison and raises it by at most 5% in every
comparison. It selects the passing candidate with the lowest mean relative
error and compares it with the local critic on seeds 42–44. Both arms use
zero value readouts and six local actor inputs. The default pilot reproduces
the one-environment, 19,456-transition run. To change its budget or vector
environment count, copy the protocol and pass it to the launcher with `--protocol /path/to/protocol.json`.

Results live under `OUTPUT_ROOT/job-JOB_ID/study`. The study saves individual
episodes, `report.json` with frozen-policy results, `paired-ppo.json` with
paired training and evaluation results when applicable, and `status.json`
with the active phase or traceback. `job.log` and `exit-code.txt` are one
directory above the study.

To resume an interrupted study, use the same protocol, reference option, and
source files, and submit a fresh job with the original study directory:

```bash
export MYCORMARL_STUDY_RESUME_DIR=/path/to/job-ID/study
sbatch scripts/slurm/qualified_critic_study.sbatch "$HOME/qualified-critic-results"
```

A new job directory holds the new logs. The study reuses recorded episodes,
completed fits, and PPO checkpoints in the original directory. Run one job
per study directory at a time.

## Spatial phosphorus comparison

```bash
sbatch scripts/slurm/qualified_critic_study.sbatch "$HOME/qualified-critic-soil" --compare-soil
```

This compares the existing compact critic with `compact_soil` on shared
trajectories. The same prediction gate is applied relative to compact. If
the soil critic qualifies, the paired PPO pilot compares these two modes.
Keep the flag on resume. The training CLI also accepts
`--critic-mode compact_soil`.

The soil observation adds four aligned 8 × 16 maps to the compact snapshot.
Radial boundaries are closer together near the axis. Depth bands are uniform.
Each numerical cell is assigned once by its centre, and concentrations and
length densities are averaged using annular cell volumes.

- Dissolved P concentration uses log1p(concentration in µM / 1 µM).
- Labile P inventory uses log1p(inventory in µmol / 1 µmol), after summing
  the dissolved and buffered stock in each region.
- Root and external hyphal lengths are expressed as volume-weighted density
  divided by their respective model density scales.

These references are fixed across episodes. A 10 µM uniform reset therefore
encodes differently from a 1 µM reset, even when both have the same spatial
pattern. The encoding uses no per-episode mean, initial concentration
denominator, or clipping. The current study protocol uses fixed initial P.
