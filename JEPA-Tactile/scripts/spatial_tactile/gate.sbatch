#!/usr/bin/env bash
#SBATCH --job-name=spatial-gate
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH --output=logs/spatial-tactile-gate-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
exec .venv/bin/python scripts/spatial_tactile/program.py "$@"
