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
python_bin="${MYCORMARL_PYTHON:-$PWD/.venv/bin/python}"
job_dir="$output_root/job-$SLURM_JOB_ID"
mkdir -p "$output_root"
mkdir "$job_dir"
trap 'status=$?; printf "%s\n" "$status" > "$job_dir/exit-code.txt"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec > "$job_dir/job.log" 2>&1
printf '%s Starting outgoing-trade study with protocol %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$protocol"
printf 'Slurm job %s; hostname=%s; node list=%s; allocated GPU IDs=%s; CUDA_VISIBLE_DEVICES=%s\n' \
    "$SLURM_JOB_ID" "$(hostname)" "${SLURM_JOB_NODELIST:-unset}" \
    "${SLURM_JOB_GPUS:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}"
printf 'Node GPU inventory (index, UUID, PCI bus ID, name, driver version):\n'
if ! nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,driver_version --format=csv,noheader; then
    printf 'Could not query GPU inventory with nvidia-smi; continuing to JAX preflight.\n'
fi
export JAX_PLATFORMS=cuda,cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1

"$python_bin" -c 'import jax; assert len(jax.devices()) == 1 and jax.devices()[0].platform == "gpu" and jax.local_devices(backend="cpu"), "Expected one JAX GPU and a local CPU backend"'
"$python_bin" scripts/outgoing_trade_study.py "$protocol" "$job_dir/study"
