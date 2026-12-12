#!/bin/bash
#SBATCH --job-name=pusht-multiseed
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa4000:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:USR1@240
#SBATCH --requeue
set -euo pipefail
export JEPA_TACTILE_ROOT="${JEPA_TACTILE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
root="${1:?}"
out="${2:?}"
cd "$out/source"
runtime=${JEPA_TACTILE_ROOT}/data/tactile-pusht-lewam
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy MPLCONFIGDIR="$out/.matplotlib"
nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used --format=csv,noheader,nounits -l 5 \
    > "$out/logs/gpu-utilization-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
"$runtime/transfer/bin/python" -u -m scripts.final_multiseed.workflow "$root" "$out" &
pid=$!
trap 'kill -USR1 "$pid" 2>/dev/null || true' USR1
rc=0
while kill -0 "$pid" 2>/dev/null; do
    wait "$pid" && rc=0 || rc=$?
done
if [[ "$rc" == 75 && "${SLURM_RESTART_COUNT:-0}" -lt 2 ]]; then
    scontrol requeue "$SLURM_JOB_ID"
else
    exit "$rc"
fi
