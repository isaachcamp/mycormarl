#!/bin/bash
#SBATCH --job-name=mycormarl-baseline
#SBATCH --partition=orchid
#SBATCH --account=orchid
#SBATCH --qos=orchid
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-baseline-%j.out

# Fixed-grid, fixed-timestep learning baseline; no resolution comparisons.
# Keep the sample budget independent of the
# selected checkpoint chunk: 448 total updates end with a 192-update chunk.
# Reuse production defaults, GPU preflight, provenance and scratch cleanup.
set -euo pipefail
if [[ $# -lt 1 ]]; then
    printf 'Usage: sbatch %s OUTPUT_ROOT [learning_baseline.py arguments...]\n' "$0" >&2
    exit 2
fi
repo_dir="${MYCORMARL_REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
exec bash "$repo_dir/scripts/slurm/batching_audit.sbatch" "$1" --learning-baseline \
    --num-envs 32 --num-steps 128 --total-timesteps 1835008 \
    --chunk-updates 256 --update-epochs 4 --num-minibatches 4 \
    --seeds 42 43 44 --evaluation-seed 10000 --evaluation-episodes 1 \
    --evaluation-scope fixed_configuration_numerical_validity \
    "${@:2}"
