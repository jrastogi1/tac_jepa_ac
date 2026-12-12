#!/bin/bash
#SBATCH --job-name=pusht-teacher-cache
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
export PUSHT_RUNTIME="${PUSHT_RUNTIME:-${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht}"
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?Provide benchmark run root}"
cache="$root/followup/teacher-target-cache"
export OMP_NUM_THREADS=2 SDL_VIDEODRIVER=dummy
"${PUSHT_RUNTIME:?}/.venv/bin/python" -u -m benchmarks.tactile_pusht.teacher_cache \
    --runtime "$PUSHT_RUNTIME" --replay "$root/replay" --teacher "$root/teacher-joint/best.pt" \
    --followup "$root/followup" --cache "$cache"
