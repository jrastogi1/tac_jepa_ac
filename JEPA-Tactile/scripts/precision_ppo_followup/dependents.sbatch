#!/usr/bin/env bash
#SBATCH --job-name=precision-phase-gate
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=logs/precision-gate-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
exec .venv/bin/python scripts/precision_ppo_followup/dependents.py "$@"
