#!/usr/bin/env bash
#SBATCH --job-name=relative-touch-fit
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=18G
#SBATCH --time=00:45:00
#SBATCH --output=logs/relative-touch-fit-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
exec bash scripts/spatial_tactile/container.sh scripts/relative_touch/fit.py --seed "${SLURM_ARRAY_TASK_ID:-0}" "$@"
