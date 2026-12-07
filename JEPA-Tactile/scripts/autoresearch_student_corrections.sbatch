#!/usr/bin/env bash
#SBATCH --job-name=tactile-corrections
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=logs/autoresearch-student-corrections-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/autoresearch_collect_rotation_paths.py \
  --split train --grasps 8 --action-scale 0.3 --candidates 64 --search-iterations 3 \
  --student-checkpoint runs/autoresearch-v1/frozen-students/anchor-iteration-550.pt \
  --output runs/autoresearch-v1/student-corrections/pilot
