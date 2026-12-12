#!/bin/bash
#SBATCH --job-name=pusht-abrupt-2gpu
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa4000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --requeue
set -euo pipefail
export JEPA_TACTILE_ROOT="${JEPA_TACTILE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
root="${1:?}"
reference="${2:?}"
out="${3:?}"
shift 3
cd "$out/source"
runtime=${JEPA_TACTILE_ROOT}/data/tactile-pusht-lewam
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy MPLCONFIGDIR="$out/.matplotlib"
nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used --format=csv -l 10 > "$out/logs/gpu-$SLURM_JOB_ID.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
"$runtime/transfer/bin/python" -u -m scripts.abrupt_two_gpu.run "$root" "$reference" "$out" "$@"
