#!/usr/bin/env bash
#SBATCH --job-name=motion-cpu
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=00:55:00
#SBATCH --output=logs/motion-cpu-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
entry=$1
shift
export PYTHONPATH="${SLURM_SUBMIT_DIR}${PYTHONPATH:+:$PYTHONPATH}"
exec .venv/bin/python "scripts/tactile_motion_tracking/$entry" "$@"
