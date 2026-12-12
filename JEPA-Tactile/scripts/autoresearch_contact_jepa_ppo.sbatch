#!/usr/bin/env bash
#SBATCH --job-name=contact-jepa-online
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --array=1-3%2
#SBATCH --output=logs/contact-jepa-online-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
for contact_arm in terminal contact mae random; do
  contact_prior="runs/contact-jepa-v1/seed-${SLURM_ARRAY_TASK_ID:?}/$contact_arm"
  bash scripts/sim_python.sh scripts/autoresearch_contact_jepa_ppo.py \
    --output "runs/contact-jepa-online-v1/seed-$SLURM_ARRAY_TASK_ID/$contact_arm" \
    --pretrained-actor "$contact_prior/actor.pt" --encoder "$contact_prior/encoder.pt" \
    --seed "$SLURM_ARRAY_TASK_ID" --iterations 100 --num-envs 128 \
    --jepa-weight 0 --decision-interval 5 --bc-anchor 1.0 --warm-log-std -1.8 \
    --bc-data runs/autoresearch-v1/rotation-paths/train/counterfactuals.npz
done
bash scripts/sim_python.sh scripts/evaluate_contact_jepa_online.py \
  --run "runs/contact-jepa-online-v1/seed-$SLURM_ARRAY_TASK_ID" \
  --seed "$SLURM_ARRAY_TASK_ID" \
  --output "runs/contact-jepa-online-v1/seed-$SLURM_ARRAY_TASK_ID/physical"
