#!/usr/bin/env bash
#SBATCH --job-name=history-shift-test
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:15:00
#SBATCH --output=logs/history-shift-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/diagnose_multistep_history_shift.py --seed "${SLURM_ARRAY_TASK_ID:?}" --output "runs/action-temporal-jepa-3000-v1/evaluation-v1/diagnostics/seed-${SLURM_ARRAY_TASK_ID}"
