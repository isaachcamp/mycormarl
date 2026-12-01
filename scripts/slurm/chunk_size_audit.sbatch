#!/bin/bash
#SBATCH --job-name=mycormarl-chunks
#SBATCH --partition=orchid
#SBATCH --account=orchid
#SBATCH --qos=orchid
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-chunks-%j.out

# Compare checkpoint/chunk frequency using the existing production profiler.
set -euo pipefail
if [[ $# -lt 1 ]]; then
    printf 'Usage: sbatch %s OUTPUT_ROOT [profile_vectorisation.py arguments...]\n' "$0" >&2
    exit 2
fi
repo_dir="${MYCORMARL_REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# c448 targets roughly five minutes at the previously measured execution rate.
# 1792 updates gives four chunks for c448; omit the first from warmed rates.
# Later arguments can override these defaults for follow-up measurements.
exec bash "$repo_dir/scripts/slurm/vectorisation_audit.sbatch" "$1" \
    --num-envs 32 --num-steps 128 --chunk-updates 128 256 448 --updates 1792 \
    --episode-steps 14600 --update-epochs 4 --num-minibatches 4 \
    --seed 42 --no-trace "${@:2}"
