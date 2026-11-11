#!/usr/bin/env bash
#SBATCH --job-name=reorient-final
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/reorientation-final-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export MPLCONFIGDIR="/tmp/reorientation-final-${SLURM_JOB_ID}"
.venv-jai/bin/python scripts/audit_reorientation_budgets.py --data data/reorientation-shared-v1/transitions.npz --models runs/reorientation-v3
.venv-jai/bin/python scripts/summarize_reorientation.py --experiment runs/reorientation-v3
