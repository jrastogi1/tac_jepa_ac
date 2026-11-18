#!/usr/bin/env bash
#SBATCH --job-name=can-pregrasp-bc-fine
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/pregrasp-bc-fine-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
output="data/pregrasp-can-bc-fine-${SLURM_ARRAY_JOB_ID}/worker-${SLURM_ARRAY_TASK_ID}"
bash scripts/sim_python.sh scripts/collect_pregrasps.py --output "$output" --worker "$SLURM_ARRAY_TASK_ID" --attempts 100 --target 32 --seed "$((20000+1000*SLURM_ARRAY_TASK_ID))" --hand-ik --anchors-from "data/pregrasp-can-anchor-family-${SLURM_ARRAY_TASK_ID}" --local-probability 1 --position-sigma .0005 --angle-sigma .5
