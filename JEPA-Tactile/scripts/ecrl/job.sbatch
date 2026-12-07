#!/bin/bash
#SBATCH --job-name=ecrl-so3
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/ecrl-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export APPTAINERENV_SLURM_ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
exec bash scripts/spatial_tactile/container.sh scripts/ecrl/train.py "$@"
