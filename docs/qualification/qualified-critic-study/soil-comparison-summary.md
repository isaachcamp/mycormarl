# Spatial phosphorus critic comparison

Orchid job **11508666**, 4 December 2026. The job completed and all 20
frozen-policy episodes passed numerical qualification. Adding the spatial
maps increased held-out prediction error in all four comparisons, so the
runner did not start a paired PPO pilot. The experiment yields a prediction
result for the fixed 1 µM setting.

## Design

The shared environment used 120-day episodes at 0.025 days per step, a soil
cylinder 50 cm in radius and 100 cm deep, and 0.05 cm spacing on both axes.
Every episode began with uniform dissolved phosphorus at 1 µM. Each frozen
actor pair provided six fitting episodes and four whole held-out episodes.
The first pair used the initial actors. The second used actors saved at
131,072 PPO transitions. Each neural critic was fitted with three
initialization seeds per policy pair.

Both critics received time remaining and organism state. The spatial
critic also received four aligned 8 × 16 maps of dissolved P concentration,
labile P inventory, root density, and external hyphal density. The P maps
use fixed physical reference scales across episodes.

## Results

| Frozen policy | Organism | Compact RMSE | Spatial RMSE | Change |
| --- | --- | ---: | ---: | ---: |
| Initial | Plant | 0.005417 | 0.006317 | +16.6% |
| Initial | Fungus | 0.001079 | 0.001248 | +15.6% |
| Early | Plant | 0.001611 | 0.002041 | +26.7% |
| Early | Fungus | 0.000315 | 0.000338 | +7.3% |

The spatial critic improved 5 of 16 held-out episode-by-organism
comparisons. In days 90–120, spatial RMSE was about 90% higher for the
early-policy plant and 54% higher for the initial-policy fungus. The maximum
relative endpoint phosphorus-balance error was 4.27 × 10⁻⁹.

The prediction gate required at least a 10% RMSE reduction in one comparison
and at most a 5% regression in every comparison. The spatial critic failed
both conditions. Fitness effects remain unmeasured.

## Interpretation and follow-up

At fixed initial P, the maps followed nearly the same temporal trajectory
across episodes. Sampling the saved dissolved concentration maps every two
days, differences between episodes at the same age accounted for about
0.026% of pooled within-bin concentration variance under the initial actors
and 0.015% under the early actors. The result has limited bearing on a
training regime with different starting P concentrations across episodes.

Keep compact as the comparator. Repeat the frozen-policy comparison with
varying uniform initial P, using matched trajectories across critics and
holding out whole episodes. Report pooled and per-organism error by starting
concentration and episode quarter. This will test whether the fixed-scale
maps add predictive value when initial P varies.

## Evidence

The local experiment archive is
`MARL-community-assembly/experiments/qualified-critic-soil/job-11508666/`.
Retain `job.log`, `exit-code.txt`, `study/protocol.json`,
`study/report.json`, `study/paired-ppo.json`, and the per-episode NPZ files.
The [runner documentation](README.md#spatial-phosphorus-comparison)
describes the inputs and submission command.
