#!/bin/bash
# Copy this file and edit the resource requests and workload_args below.
# Submit from the repository root; #SBATCH directives do not expand $VARIABLES.
#SBATCH --job-name=mycormarl-gpu
#SBATCH --partition=orchid
#SBATCH --account=orchid
#SBATCH --qos=orchid
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
if [[ $# -lt 1 ]]; then
    printf 'Usage: sbatch %s OUTPUT_ROOT [learning_baseline.py overrides...]\n' "$0" >&2
    exit 2
fi
output_root="$1"  # Persistent storage, not /tmp or job scratch.
shift
repo_dir="${MYCORMARL_REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
repo_dir="$(cd "$repo_dir" && pwd -P)"
# The selected checkout supplies imports even when the virtualenv is shared.
export PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}"

# Prepare the environment BEFORE submission. The shared launcher uses
# MYCORMARL_PYTHON, or <repo>/.venv/bin/python, without running uv sync/install.
# Exact uv sync can remove separately installed JAX CUDA extras.
# Do not replace Slurm's CUDA_VISIBLE_DEVICES or hard-code a GPU number.
# Shared setup exports JAX_PLATFORMS=cuda,cpu: GPU training AND CPU callbacks.
# It checks exactly one JAX GPU plus a local CPU, records nvidia-smi/packages/
# source revision, propagates failures, and removes only its temporary inputs
# and Matplotlib cache. Results/checkpoints remain in OUTPUT_ROOT/job-JOBID/audit.
# See docs/orchid-gpu-template.md for setup, diagnostics and resume commands.

# Example workload: current fixed-grid, fixed-timestep learning baseline.
# No spatial/timestep refinement, larger-budget trial or automatic tuning.
# A chunk counts PPO updates, not environment steps; budget = 448 updates/seed.
workload_args=(
    --num-envs 32
    --num-steps 128
    --total-timesteps 1835008
    --chunk-updates 256
    --update-epochs 4
    --num-minibatches 4
    --seeds 42 43 44
    --evaluation-seed 10000
    --evaluation-episodes 1
    --evaluation-scope fixed_configuration_numerical_validity
)

# Only this outer script's #SBATCH directives allocate resources. Executing the
# existing launcher with bash reuses setup; it does not submit another Slurm job.
# Remaining submission arguments override workload_args (e.g. --dry-run).
exec bash "$repo_dir/scripts/slurm/learning_baseline.sbatch" \
    "$output_root" "${workload_args[@]}" "$@"
