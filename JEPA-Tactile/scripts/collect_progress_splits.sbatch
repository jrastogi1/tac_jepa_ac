#!/usr/bin/env bash
#SBATCH --job-name=progress-heldout
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=logs/progress-heldout-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
case "${SLURM_ARRAY_TASK_ID:?}" in
 1) progress_domain=validation; progress_split=validation; progress_states=20; progress_config=configs/reorientation-v1.json ;;
 2) progress_domain=test; progress_split=test; progress_states=22; progress_config=configs/reorientation-v1.json ;;
 3) progress_domain=unseen-large; progress_split=test; progress_states=22; progress_config=configs/diagnostic-unseen-large.json ;;
 4) progress_domain=unseen-aspect; progress_split=test; progress_states=22; progress_config=configs/diagnostic-unseen-aspect.json ;;
esac
bash scripts/sim_python.sh scripts/collect_progress_counterfactuals.py --output "${REORIENTATION_PROGRESS_RUN:-runs/reorientation-progress-v1}/data/$progress_domain" --split "$progress_split" --states "$progress_states" --config "$progress_config" --repeats 2
bash scripts/sim_python.sh scripts/audit_progress_counterfactuals.py "${REORIENTATION_PROGRESS_RUN:-runs/reorientation-progress-v1}/data/$progress_domain"
