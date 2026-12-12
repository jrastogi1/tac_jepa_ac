#!/bin/bash
#SBATCH --job-name=pusht-planning-pilot
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa4000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:20:00
set -euo pipefail
export PUSHT_RUNTIME="${PUSHT_RUNTIME:-${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht}"
export PUSHT_DATA="${PUSHT_DATA:-${SLURM_SUBMIT_DIR:-$PWD}/data}"
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?Run root}"
out="$root/planning-pilot"
mkdir -p "$out"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy
export PUSHT_PILOT_START="$(date +%s)"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$out/gpu-$SLURM_JOB_ID.csv"
printf '%s\n' "$SLURM_JOB_ID" >> "$out/slurm-jobs.txt"
exec "${PUSHT_RUNTIME:?}/.venv/bin/python" -m torch.distributed.run --standalone --nproc-per-node=2 \
    --module benchmarks.tactile_pusht.planning_pilot --runtime "$PUSHT_RUNTIME" \
    --source "${PUSHT_DATA:?}/pusht_expert_train.h5" --root "$root" --output "$out"
