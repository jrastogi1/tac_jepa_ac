#!/usr/bin/env bash
#SBATCH --job-name=can-pregrasp-bc
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/pregrasp-bc-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
output="data/pregrasp-can-bc-${SLURM_ARRAY_JOB_ID}/worker-${SLURM_ARRAY_TASK_ID}"
anchors=(data/pregrasp-can-anchors-v1)
if [ "$SLURM_ARRAY_TASK_ID" -eq 1 ]; then
  search="data/pregrasp-can-bc-${SLURM_ARRAY_JOB_ID}/seed0-anchors"
  bash scripts/sim_python.sh scripts/collect_pregrasps.py --output "$search" --worker 2 --attempts 6 --target 2 --seed 0 --fixed-reset-seed 0 --local-probability 0 --hand-ik --low-grasp
  anchors+=("$search")
fi
bash scripts/sim_python.sh scripts/collect_pregrasps.py --output "$output" --worker "$SLURM_ARRAY_TASK_ID" --attempts 120 --target 32 --seed "$((10000+1000*SLURM_ARRAY_TASK_ID))" --hand-ik --anchors-from "${anchors[@]}" --local-probability 1 --position-sigma .0015 --angle-sigma 1.5
