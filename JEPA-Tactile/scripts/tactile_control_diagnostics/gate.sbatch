#!/usr/bin/env bash
#SBATCH --job-name=tactile-diagnostic-gate
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=logs/tactile-diagnostic-gate-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
exec .venv/bin/python scripts/tactile_control_diagnostics/program.py "$@"
