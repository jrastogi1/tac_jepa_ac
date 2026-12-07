#!/usr/bin/env bash
#SBATCH --job-name=contact-jepa-generalization
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=1-3%2
#SBATCH --output=logs/contact-jepa-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
for contact_arm in terminal contact invariant shuffled mae random; do
  bash scripts/sim_python.sh scripts/autoresearch_contact_jepa.py \
    --output "runs/contact-jepa-v1/seed-${SLURM_ARRAY_TASK_ID:?}/$contact_arm" \
    --seed "$SLURM_ARRAY_TASK_ID" --arm "$contact_arm" --updates 750 --bc-updates 750
done
bash scripts/sim_python.sh scripts/evaluate_contact_jepa.py \
  --run "runs/contact-jepa-v1/seed-$SLURM_ARRAY_TASK_ID" \
  --seed "$SLURM_ARRAY_TASK_ID" \
  --output "runs/contact-jepa-v1/seed-$SLURM_ARRAY_TASK_ID/physical"
