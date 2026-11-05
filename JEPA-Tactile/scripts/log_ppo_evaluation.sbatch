#!/usr/bin/env bash
#SBATCH --job-name=ppo-diagnostics
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/ppo-diagnostics-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/log_ppo_evaluation.py --output "runs/ppo-staged-1k-diagnostics-${SLURM_JOB_ID}" --seed 10000
