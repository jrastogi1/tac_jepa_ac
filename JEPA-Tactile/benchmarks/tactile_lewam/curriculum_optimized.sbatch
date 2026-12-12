#!/bin/bash
#SBATCH --job-name=lewam-curriculum-optimized
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa4000:3
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
set -euo pipefail
export LEWAM_RUNTIME="${LEWAM_RUNTIME:-${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht-lewam}"
export PUSHT_DATA="${PUSHT_DATA:-${SLURM_SUBMIT_DIR:-$PWD}/data}"
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?}"
out="${2:?}"
original="${3:?}"
runtime="${LEWAM_RUNTIME:?}"
export LEWAM_RGB_STORE="$out/rgb-store"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy MPLCONFIGDIR="$out/.matplotlib"
IFS=, read -r gpu0 gpu1 gpu2 <<< "${CUDA_VISIBLE_DEVICES:?}"
run() {
    local gpu="$1"
    shift
    CUDA_VISIBLE_DEVICES="$gpu" "$runtime/transfer/bin/python" -u -m benchmarks.tactile_lewam.run \
        --runtime "$runtime" --root "$root" --source "${PUSHT_DATA:?}/pusht_expert_train.h5" \
        --output "$out" --variant curriculum "$@"
}
printf '%s\n' "$SLURM_JOB_ID" >> "$out/logs/slurm-jobs.txt"
nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used --format=csv -l 30 > "$out/profiling/utilization-$SLURM_JOB_ID.csv" &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true' EXIT
LEWAM_VERIFY_ONLY=1 run "$gpu0" --task student
echo "RGB equivalence and throughput checks passed"
checkpoint="$out/checkpoints/student/curriculum"
while [[ -n "$(squeue -h -j "$original" -t RUNNING,COMPLETING,PENDING,CONFIGURING)" ]]; do
    sleep 15
done
ln "$checkpoint/latest.pt" "$checkpoint/before-rgb-optimization-$SLURM_JOB_ID.pt"
run "$gpu0" --task student
evaluate() {
    local phase="$1"
    run "$gpu0" --task "$phase" --mode-filter direct &
    local a=$!
    run "$gpu1" --task "$phase" --mode-filter best_of_k &
    local b=$!
    run "$gpu2" --task "$phase" --mode-filter grad &
    local c=$!
    local status=0
    wait "$a" || status=$?
    wait "$b" || status=$?
    wait "$c" || status=$?
    return "$status"
}
evaluate validation
run "$gpu0" --task validation
evaluate final
"$runtime/transfer/bin/python" -m benchmarks.tactile_lewam.report "$root" "$out"
