#!/usr/bin/env bash
#SBATCH --job-name=motion-gate
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH --output=logs/motion-gate-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
exec .venv/bin/python scripts/tactile_motion_tracking/schedule.py "$@"
