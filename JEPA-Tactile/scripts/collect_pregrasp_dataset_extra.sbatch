#!/usr/bin/env bash
#SBATCH --job-name=can-pregrasp-bc-extra
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/pregrasp-bc-extra-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/collect_pregrasps.py --output "data/pregrasp-can-bc-extra-${SLURM_JOB_ID}" --worker 3 --attempts 64 --target 24 --seed 30000 --hand-ik --anchors-from data/pregrasp-can-strong-anchor --local-probability 1 --position-sigma .0002 --angle-sigma .2 --closure-sigma 0 --reset-flush-steps 0
