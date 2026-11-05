#!/usr/bin/env bash
#SBATCH --job-name=progress-control-extra
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/progress-control-extra-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
case "${SLURM_ARRAY_TASK_ID:?}" in
 1) progress_horizon=1 ;;
 2) progress_horizon=3 ;;
 3) progress_horizon=5 ;;
esac
bash scripts/sim_python.sh scripts/evaluate_progress_control.py --extra-backbones --horizon "$progress_horizon" --output "${REORIENTATION_PROGRESS_RUN:-runs/reorientation-progress-v1}/control-extra-h$progress_horizon" --episodes 50
