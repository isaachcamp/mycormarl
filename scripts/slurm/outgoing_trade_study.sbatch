#!/bin/bash
#SBATCH --job-name=mycormarl-outgoing-trade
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

if [[ $# -lt 1 || $# -gt 2 ]]; then
    printf 'Usage: sbatch %s OUTPUT_ROOT [PROTOCOL_JSON]\n' "$0" >&2
    exit 2
fi
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
output_root="$1"
protocol="${2:-docs/qualification/outgoing-trade-study/protocol.json}"
cd "${MYCORMARL_REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
exec bash scripts/slurm/run_study_gpu.sh "$output_root" scripts/outgoing_trade_study.py "$protocol"
