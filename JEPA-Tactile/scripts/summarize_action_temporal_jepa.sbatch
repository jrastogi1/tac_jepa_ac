#!/usr/bin/env bash
#SBATCH --job-name=temporal-jepa-report
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/action-temporal-report-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export MPLCONFIGDIR="/tmp/action-temporal-report-${SLURM_JOB_ID}"
.venv-jai/bin/python scripts/summarize_action_temporal_jepa.py
