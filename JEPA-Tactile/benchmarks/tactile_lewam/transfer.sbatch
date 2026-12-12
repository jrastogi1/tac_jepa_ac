#!/bin/bash
#SBATCH --job-name=lewam-pusht-transfer
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa4000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
set -euo pipefail
export LEWAM_RUNTIME="${LEWAM_RUNTIME:-${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht-lewam}"
export PUSHT_DATA="${PUSHT_DATA:-${SLURM_SUBMIT_DIR:-$PWD}/data}"
cd "${SLURM_SUBMIT_DIR:?}"
runtime="${LEWAM_RUNTIME:?}"
root="${1:?Push-T root}"
out="${2:?Experiment output}"
mkdir -p "$out/logs" "$out/profiling"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy MPLCONFIGDIR="$out/.matplotlib"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
IFS=, read -r gpu0 gpu1 <<< "${CUDA_VISIBLE_DEVICES:?}"
printf '%s\n' "$SLURM_JOB_ID" >> "$out/logs/slurm-jobs.txt"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$out/profiling/gpu-$SLURM_JOB_ID.csv"
nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used --format=csv -l 30 > "$out/profiling/utilization-$SLURM_JOB_ID.csv" &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true; date -Is > "$out/logs/job-$SLURM_JOB_ID-end.txt"' EXIT
date -Is > "$out/logs/job-$SLURM_JOB_ID-start.txt"
python="$runtime/transfer/bin/python"
"$python" -m pip freeze > "$out/profiling/transfer-dependencies.txt"
"$runtime/official/bin/python" -m pip freeze > "$out/profiling/official-dependencies.txt"
run() {
    local gpu="$1"
    shift
    CUDA_VISIBLE_DEVICES="$gpu" "$python" -u -m benchmarks.tactile_lewam.run --runtime "$runtime" --root "$root" \
      --source "${PUSHT_DATA:?}/pusht_expert_train.h5" --output "$run_out" "$@" "${extra[@]}"
}
pair_wait() {
    local status=0
    wait "$1" || status=$?
    wait "$2" || status=$?
    return "$status"
}
run_out="$out/smoke"
extra=(--smoke)
if [[ ! -s "$out/smoke-passed" ]]; then
    (run "$gpu0" --task preflight && run "$gpu0" --task cache-visual) &
    a=$!
    run "$gpu1" --task visual &
    b=$!
    pair_wait "$a" "$b"
    run "$gpu0" --task integration
    run "$gpu0" --task teacher
    run "$gpu0" --task teacher-gate
    run "$gpu0" --task cache-teacher
    run "$gpu0" --task student --variant curriculum &
    a=$!
    run "$gpu1" --task student --variant abrupt &
    b=$!
    pair_wait "$a" "$b"
    (run "$gpu0" --task validation --variant curriculum && run "$gpu0" --task final --variant curriculum) &
    a=$!
    run "$gpu1" --task diagnostic &
    b=$!
    pair_wait "$a" "$b"
    date -Is > "$out/smoke-passed"
fi
run_out="$out"
extra=()
(run "$gpu0" --task preflight && run "$gpu0" --task cache-visual) &
a=$!
(run "$gpu1" --task visual && run "$gpu1" --task native-gate) &
b=$!
pair_wait "$a" "$b"
run "$gpu0" --task integration
run "$gpu0" --task teacher
run "$gpu0" --task teacher-gate
run "$gpu0" --task cache-teacher
run "$gpu0" --task student --variant curriculum &
a=$!
run "$gpu1" --task student --variant abrupt &
b=$!
pair_wait "$a" "$b"
run "$gpu0" --task student --variant action-focused &
a=$!
(run "$gpu1" --task validation --variant curriculum && run "$gpu1" --task validation --variant abrupt) &
b=$!
pair_wait "$a" "$b"
run "$gpu0" --task validation --variant action-focused
(run "$gpu0" --task final --variant curriculum && run "$gpu0" --task final --variant action-focused) &
a=$!
(run "$gpu1" --task final --variant abrupt && run "$gpu1" --task diagnostic) &
b=$!
pair_wait "$a" "$b"
(run "$gpu0" --task visual-final && run "$gpu0" --task teacher-final) &
a=$!
run "$gpu1" --task references &
b=$!
pair_wait "$a" "$b"
"$python" -m benchmarks.tactile_lewam.report "$root" "$out"
# Lower-priority controls reuse the same setup and never gate the core report.
(run "$gpu0" --task student --variant scratch && run "$gpu0" --task validation --variant scratch &&
 run "$gpu0" --task final --variant scratch && run "$gpu0" --task student --variant flow-scratch &&
 run "$gpu0" --task validation --variant flow-scratch && run "$gpu0" --task final --variant flow-scratch) &
a=$!
(run "$gpu1" --task student --variant blind-self && run "$gpu1" --task validation --variant blind-self &&
 run "$gpu1" --task final --variant blind-self && run "$gpu1" --task integration --variant action-only-transfer &&
 run "$gpu1" --task teacher --variant action-only-transfer && run "$gpu1" --task cache-teacher --variant action-only-transfer &&
 run "$gpu1" --task student --variant action-only-transfer && run "$gpu1" --task validation --variant action-only-transfer &&
 run "$gpu1" --task final --variant action-only-transfer) &
b=$!
status=0
pair_wait "$a" "$b" || status=$?
"$python" -m benchmarks.tactile_lewam.report "$root" "$out"
exit "$status"
