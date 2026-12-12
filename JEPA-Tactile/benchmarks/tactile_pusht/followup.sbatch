#!/bin/bash
#SBATCH --job-name=pusht-followup
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa4000:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
set -euo pipefail
export PUSHT_RUNTIME="${PUSHT_RUNTIME:-${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht}"
export PUSHT_DATA="${PUSHT_DATA:-${SLURM_SUBMIT_DIR:-$PWD}/data}"
cd "${SLURM_SUBMIT_DIR:?}"
output="${1:?Follow-up output directory}"
mkdir -p "$output"
export PUSHT_GPU_COUNT=1 PUSHT_FOLLOWUP_GPUS=2 OMP_NUM_THREADS=2 SDL_VIDEODRIVER=dummy MPLCONFIGDIR="$output/.matplotlib"
printf '%s\n' "${SLURM_JOB_ID:?}" >> "$output/slurm-jobs.txt"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv > "$output/gpu-$SLURM_JOB_ID.csv"
python="$PUSHT_RUNTIME/.venv/bin/python"
root="$PWD/runs/tactile-pusht"
"$python" -u -m benchmarks.tactile_pusht.followup \
    --runtime "$PUSHT_RUNTIME" --source "$PUSHT_DATA/pusht_expert_train.h5" \
    --root "$root" --output "$output"
if [[ -n "${PUSHT_TEACHER_CACHE:-}" ]]; then
    "$python" -m benchmarks.tactile_pusht.cache_report "$root"
fi
