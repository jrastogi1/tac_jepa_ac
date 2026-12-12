#!/bin/bash
#SBATCH --job-name=lewam-pusht-qualify
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa4000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
set -euo pipefail
export LEWAM_RUNTIME="${LEWAM_RUNTIME:-${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht-lewam}"
cd "${SLURM_SUBMIT_DIR:?}"
runtime="${LEWAM_RUNTIME:?}"
out="${1:?Experiment output}"
mkdir -p "$out/logs" "$out/profiling"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy MPLCONFIGDIR="$out/.matplotlib"
test -s "$runtime/official-dataset.sha256"
test -s "$runtime/datasets/pusht.h5"
printf '%s\n' "$SLURM_JOB_ID" >> "$out/logs/slurm-jobs.txt"
nvidia-smi --query-gpu=index,name,uuid,driver_version --format=csv > "$out/profiling/gpu-$SLURM_JOB_ID.csv"
IFS=, read -r gpu0 gpu1 <<< "${CUDA_VISIBLE_DEVICES:?}"
native_run() {
    local gpu="$1" mode="$2"
    CUDA_VISIBLE_DEVICES="$gpu" "$runtime/official/bin/python" -u -m benchmarks.tactile_lewam.official       --runtime "$runtime" --output "$out/evaluations/upstream-smoke" --mode "$mode" --smoke
    CUDA_VISIBLE_DEVICES="$gpu" "$runtime/official/bin/python" -u -m benchmarks.tactile_lewam.official       --runtime "$runtime" --output "$out/evaluations/upstream" --mode "$mode"
}
(native_run "$gpu0" direct && native_run "$gpu0" best_of_k) > "$out/logs/native-direct-best-$SLURM_JOB_ID.log" 2>&1 &
a=$!
native_run "$gpu1" grad > "$out/logs/native-grad-$SLURM_JOB_ID.log" 2>&1 &
b=$!
status=0
wait "$a" || status=$?
wait "$b" || status=$?
exit "$status"
