#!/usr/bin/env bash
#SBATCH --job-name=oracle-pinch-debug
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/oracle-pinch-debug-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/diagnose_oracle_pinch.py --output "runs/oracle-pinch-debug-$SLURM_JOB_ID" "$@"
