#!/usr/bin/env bash
#SBATCH --job-name=gym-ppo-jepa-full
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/gym-ppo-jepa-full-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
RUN="runs/gym-ppo-training/fresh-jepa-seed-1-${SLURM_JOB_ID:?}"
INPUTS=runs/gym-ppo-training/inputs
# A fresh policy/critic; only the existing pretrained encoder is reused.
# No legacy imitation anchor or old-policy initialization is applied.
bash scripts/jai_gpu_python.sh scripts/validate_gym_contact_forces.py
bash scripts/jai_gpu_python.sh scripts/train_gym_reorientation_ppo.py \
  --output "$RUN" --encoder "$INPUTS/pretraining.pt" \
  --bank "$INPUTS/stable-grasps.pt" --protocol "$INPUTS/protocol.json" \
  --seed 1 --num-envs 128 --iterations 1000 --decision-interval 5 \
  --jepa-weight 0.1 --action-scale 0.3 --warm-log-std -1.8
# Select on native validation only, then evaluate the selected weights once.
bash scripts/jai_gpu_python.sh scripts/evaluate_gym_reorientation_ppo.py \
  --checkpoint "$RUN/best.pt" --bank "$INPUTS/stable-grasps.pt" \
  --protocol "$INPUTS/protocol.json" --output "$RUN/evaluation" \
  --selection 'Highest native validation success during fresh 1000-iteration PPO+JEPA training; test excluded from selection'
