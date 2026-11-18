#!/usr/bin/env bash
#SBATCH --job-name=lewm-merge-replay
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=07:00:00
#SBATCH --output=logs/lewm-merge-replay-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
.venv-jai/bin/python scripts/merge_verified_lewm_expert.py "$@"
