#!/usr/bin/env bash
#SBATCH --job-name=reorient-heads
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:00:00
#SBATCH --output=logs/reorientation-heads-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/train_reorientation_goal_heads.py --models runs/reorientation-v2/size-20000 --data data/reorientation-shared-v1/transitions.npz
