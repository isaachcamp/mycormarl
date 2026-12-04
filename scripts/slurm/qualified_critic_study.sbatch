#!/bin/bash
#SBATCH --job-name=mycormarl-qualified-critic
#SBATCH --partition=orchid
#SBATCH --account=orchid
#SBATCH --qos=orchid
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
if [[ $# -lt 1 ]]; then
    printf 'Usage: sbatch %s OUTPUT_ROOT [--early-policy ARTIFACT] [--protocol JSON] [--compare-soil]\n' "$0" >&2
    exit 2
fi
output_root="$1"
shift
cd "${MYCORMARL_REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ -n "${MYCORMARL_STUDY_RESUME_DIR:-}" ]]; then
    exec bash scripts/slurm/run_study_gpu.sh "$output_root" scripts/qualified_critic_study.py \
        --resume "$MYCORMARL_STUDY_RESUME_DIR" "$@"
fi
exec bash scripts/slurm/run_study_gpu.sh "$output_root" scripts/qualified_critic_study.py "$@"
