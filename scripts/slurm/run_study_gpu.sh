#!/bin/bash
# Run a study on the GPU allocation with persistent logs and signal handling.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
output_root="$1"
study_script="$2"
shift 2
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${MYCORMARL_PYTHON:-$PWD/.venv/bin/python}"
job_dir="$output_root/job-$SLURM_JOB_ID"
mkdir -p "$output_root"
mkdir "$job_dir"
trap 'status=$?; printf "%s\n" "$status" > "$job_dir/exit-code.txt"' EXIT
child_pid=
stop_job() {
    local status="$1"
    printf '%s Launcher received %s (exit %s)\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$2" "$status"
    if [[ -n "$child_pid" ]]; then
        kill -TERM "$child_pid" 2>/dev/null || true
    fi
    exit "$status"
}
trap 'stop_job 130 SIGINT' INT
trap 'stop_job 143 SIGTERM' TERM

run_child() {
    "$@" &
    child_pid=$!
    local status=0
    wait "$child_pid" || status=$?
    child_pid=
    return "$status"
}
exec > "$job_dir/job.log" 2>&1
printf '%s Starting %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$study_script"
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

run_child "$python_bin" -c 'import jax; assert len(jax.devices()) == 1 and jax.devices()[0].platform == "gpu" and jax.local_devices(backend="cpu"), "Expected one JAX GPU and a local CPU backend"'
study_dir="$job_dir/study"
if [[ "${1:-}" == --resume ]]; then
    study_dir="$2"
    shift 2
    run_child "$python_bin" "$study_script" "$@" "$study_dir" --resume
else
    run_child "$python_bin" "$study_script" "$@" "$study_dir"
fi
