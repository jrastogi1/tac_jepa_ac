#!/usr/bin/env bash
#SBATCH --job-name=can-pregrasps
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/pregrasps-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/collect_pregrasps.py --output "data/pregrasps-can-pilot-${SLURM_JOB_ID}" --attempts 12 --target 8 --seed 2 --candidate-offset 2 --hand-ik --pad-preload .02
