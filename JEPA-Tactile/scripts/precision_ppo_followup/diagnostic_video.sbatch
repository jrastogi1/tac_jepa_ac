#!/usr/bin/env bash
#SBATCH --job-name=precision-failure-video
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:25:00
#SBATCH --output=logs/precision-failure-video-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export MPLCONFIGDIR="/tmp/precision-video-$SLURM_JOB_ID"
exec .venv/bin/python scripts/precision_ppo_followup/diagnostic_video.py "$@"
