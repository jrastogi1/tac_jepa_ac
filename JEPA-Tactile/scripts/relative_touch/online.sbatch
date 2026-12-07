#!/usr/bin/env bash
#SBATCH --job-name=relative-touch-dagger
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:35:00
#SBATCH --output=logs/relative-touch-dagger-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
exec bash scripts/spatial_tactile/container.sh scripts/relative_touch/online.py "$@"
