#!/usr/bin/env bash
#SBATCH --job-name=contact-jepa-friction
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --array=1-3%2
#SBATCH --output=logs/contact-jepa-friction-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
for contact_friction in 0.6 1.4; do
  bash scripts/sim_python.sh scripts/evaluate_contact_jepa_friction.py \
    --run "runs/contact-jepa-online-v1/seed-${SLURM_ARRAY_TASK_ID:?}" \
    --seed "$SLURM_ARRAY_TASK_ID" --friction "$contact_friction" \
    --output "runs/contact-jepa-online-v1/seed-$SLURM_ARRAY_TASK_ID/friction-$contact_friction"
done
