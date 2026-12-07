#!/usr/bin/env bash
#SBATCH --job-name=track-followup-gate
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=logs/track-followup-gate-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
status=0
.venv/bin/python scripts/tactile_tracking_followup/schedule.py "$@" || status=$?
.venv/bin/python scripts/tactile_tracking_followup/status.py
exit "$status"
