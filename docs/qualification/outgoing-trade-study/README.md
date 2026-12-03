# Outgoing-trade observation study

Run from the repository root on the study device:

```sh
uv run python scripts/outgoing_trade_study.py \
  docs/qualification/outgoing-trade-study/protocol.json outputs/outgoing-trade-study
```

The protocol fixes 1.0 µM initial solution P, a 120-day episode horizon
(4,800 steps at 0.025 days per step), and a 128-step PPO rollout. The
diagnostic freezes the initial five-feature policies and the baseline policy
pair from seed 42 at 131,072 transitions. It samples each whole episode once
per policy pair, then compares value fits on those same observations and
independently summed undiscounted returns. The baseline value head sees a
zero-filled sixth column during this diagnostic, so both heads start from
identical parameters. Both fits use the same training-only return scaling,
Adam step size, sampled minibatches of up to 1,024 transitions and step budget. The reported errors are in raw return units.

The separate target audit compares masked GAE at lambda 1 with those episode
returns. The joint PPO comparison keeps the configured training lambda.
Its two arms train with their actual five- and six-feature input shapes.
Both use the same training seeds and deterministic evaluation episode seeds.
The report includes fitness, survival and numerical qualification per arm.
The expanded protocol is written before training, and each training run
retains its own checkpoints and provenance.

The Slurm launcher stores stdout and stderr in `job-<id>/job.log` and records
the exit status in `job-<id>/exit-code.txt` when the shell can run its exit
handler. In `job-<id>/study/report.json`, a running report records the current
phase and saves frozen-policy results and PPO arms as they finish. Unexpected
Python errors add a traceback and preserve those results. If the process is
killed before it can write an error, use the last recorded phase and Slurm
accounting to locate the interruption.
