# Orchid GPU job template

Copy [gpu_job_template.sbatch](../scripts/slurm/gpu_job_template.sbatch) to start
a MycorMARL GPU submission. Edit its `#SBATCH` requests and `workload_args` array.
It reuses the existing repository launchers, keeping our tested GPU setup,
diagnostics and cleanup in one place. The file is intended for this checkout;
copying it alone into an unrelated directory does not copy its helper scripts.

Use the updated fixed-configuration baseline code from this checkout. The
template passes `--evaluation-scope fixed_configuration_numerical_validity`
explicitly. An older baseline CLI that lacks that interface stops with an
unrecognized-argument error instead of running its old resolution tests.
The template puts the selected checkout's `src` first on `PYTHONPATH`, so a
shared virtualenv or inherited path does not import another checkout's defaults.

The default workload is the current three-seed learning baseline: N32/T128,
1,835,008 transitions per seed, four epochs/minibatches, 256-update chunks and
fixed production grid/timestep. It evaluates final policy performance and does
not run resolution studies, tuning or a larger training-budget experiment.
See [the baseline protocol](learning-baseline/README.md).

## Prepare and submit

Prepare the checkout's Python environment on the remote server before submission.
Use the CUDA-enabled JAX installation that passed our A100 runs. The job invokes
`.venv/bin/python` directly and does not install or synchronize dependencies.
An exact `uv sync` can remove CUDA extras installed outside the project lock;
check/reinstall them after syncing, or use an intentionally inexact sync to
retain those extras. Match CUDA wheels to the node driver using
[JAX's installation instructions](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu).

From the remote repository root:

```bash
sbatch scripts/slurm/gpu_job_template.sbatch "$HOME/marl-baseline"
```

Optional environment selection:

```bash
export MYCORMARL_REPO_DIR=/home/users/campbeis/mycormarl
export MYCORMARL_PYTHON="$MYCORMARL_REPO_DIR/.venv/bin/python"
sbatch scripts/slurm/gpu_job_template.sbatch "$HOME/marl-baseline"
```

The template requests one GPU, four CPUs, 64 GB host memory and two hours, using
the partition/account/QoS from [JASMIN's Orchid guidance](https://help.jasmin.ac.uk/docs/batch-computing/orchid-gpu-cluster/).
Override requests at submission when needed, for example `sbatch --time=04:00:00
...`. The ordinary Orchid QoS currently permits up to 24 hours. These requests
are editable allocations, not a claim about minimum memory or required runtime.
Only the template's header allocates resources; helper scripts run with `bash`
inside that allocation. No second job is submitted.

Append `--dry-run` for a manifest-only workload: the GPU preflight still runs
inside the allocation, but training does not. A real submission gets a separate
job directory. Arguments after the output root override the workload defaults.
The same grid/timestep stays in use unless an explicit environment override is
supplied. Slurm does not expand shell variables inside `#SBATCH` directives;
pass variable paths through the shell's `sbatch` options instead.

## The setup details we need to preserve

- `JAX_PLATFORMS=cuda,cpu` enables both GPU training and the CPU backend required
  by the numerical callbacks. CUDA-only configuration previously broke callbacks.
- Keep Slurm's `CUDA_VISIBLE_DEVICES` unchanged. Verify the actual JAX device,
  not just the GPU allocation or successful `nvidia-smi` output.
- Preflight requires exactly one visible JAX GPU and a local CPU device. Failed
  GPU initialization stops the job rather than producing a CPU benchmark.
- Use the selected virtualenv consistently. Plain CPU JAX without a registered
  CUDA plugin cannot initialize the CUDA backend.
- Store results on persistent storage. Only a unique job-owned scratch directory
  containing generated input and plotting-cache files is removed on ordinary
  exit, failure, or handled signals. Forced kills can bypass shell cleanup.
- A fresh `job-JOBID` directory prevents accidental overwrites. Each seed keeps
  policy/configuration identities, logs and resumable training checkpoints.

The shared launcher generates the production configuration automatically; no
hand-written environment JSON is needed. It also sets headless plotting,
unbuffered Python output and CPU thread count from the Slurm allocation.

## Diagnose a failed job

The scheduler log is `slurm-mycormarl-gpu-JOBID.out` in the submission directory.
It points to `OUTPUT_ROOT/job-JOBID/job.log`. That directory also retains
`runtime.json`, `nvidia-smi.txt`, source/worktree provenance, exit status and
`study-directory.txt`. Study outputs normally live in its `audit/` subdirectory.

Inspect the saved GPU, host, package and backend diagnostics before modifying
the environment. We previously observed a valid allocation on `gpuhost007` with
`nvidia-smi` errors and `CUDA_ERROR_NO_DEVICE`; allocation alone did not establish
a usable GPU. If that node is confirmed to be affected again, a temporary
submission override is:

```bash
sbatch --exclude=gpuhost007 scripts/slurm/gpu_job_template.sbatch "$HOME/marl-baseline"
```

No exclusion is hard-coded: this is a historical workaround, not a claim that
the node is currently faulty. It is not a reason to permit CPU fallback.

## Resume after the earlier job has ended

```bash
MYCORMARL_BASELINE_RESUME_DIR="$HOME/marl-baseline/job-OLD_JOBID/audit" \
  sbatch scripts/slurm/gpu_job_template.sbatch "$HOME/marl-baseline"
```

Use the original workload arguments and matching source/dependencies. The new
job keeps separate logs while reusing the existing study and verified completed
cases/evaluations. Partial training resumes from its checkpoint. Source or
protocol mismatches fail visibly; never run concurrent writers to one study.
