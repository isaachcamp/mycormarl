#!/bin/bash
#SBATCH --job-name=mycormarl-vectorisation
#SBATCH --partition=orchid
#SBATCH --account=orchid
#SBATCH --qos=orchid
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-vectorisation-%j.out

# Share the tested production-config, CUDA preflight, logging and cleanup path.
set -euo pipefail
if [[ $# -lt 1 ]]; then
    printf 'Usage: sbatch %s OUTPUT_ROOT [profile_vectorisation.py arguments...]\n' "$0" >&2
    exit 2
fi
repo_dir="${MYCORMARL_REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
exec bash "$repo_dir/scripts/slurm/batching_audit.sbatch" "$1" --vectorisation-profile "${@:2}"
