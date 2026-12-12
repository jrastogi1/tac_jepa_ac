#!/bin/bash
#SBATCH --job-name=pusht-teacher-dual
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa4000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
set -euo pipefail
export PUSHT_RUNTIME="${PUSHT_RUNTIME:-${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht}"
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?Experiment directory}"
original="${2:?Original teacher job ID}"
export PUSHT_GPU_COUNT=2 OMP_NUM_THREADS=2 SDL_VIDEODRIVER=dummy
python="$PUSHT_RUNTIME/.venv/bin/python"
smoke="$root/dual-smoke-$SLURM_JOB_ID"
"$python" -m benchmarks.tactile_pusht.train adapt --smoke --device cuda --steps 1 --batch-size 16 \
    --runtime "$PUSHT_RUNTIME" --replay "$root/replay-smoke" --output "$smoke"
touch "$root/dual-ready-$SLURM_JOB_ID"
while [[ ! -f "$root/dual-start-$SLURM_JOB_ID" ]]; do sleep 5; done
while [[ -n "$(squeue -h -j "$original" -o '%i' 2>/dev/null || true)" ]]; do sleep 2; done
exec bash benchmarks/tactile_pusht/teacher.sbatch "$root"
