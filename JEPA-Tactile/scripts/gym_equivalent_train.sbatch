#!/usr/bin/env bash
#SBATCH --job-name=gym-equiv-anchor-ppo
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/gym-equivalent-train-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
RUN=runs/gym-equivalent-v1
COMMON=(--require-native-inputs --encoder "$RUN/pretraining/seed-1/terminal-residual/pretraining.pt"
  --bank "$RUN/bootstrap/stable-grasps.pt" --protocol "$RUN/protocol.json"
  --seed 1 --num-envs 128 --decision-interval 5 --action-scale 0.3 --jepa-weight 0.1
  --bc-updates 2000 --bc-anchor 1.0 --warm-log-std -1.8
  --bc-data "$RUN/rotation-paths/train/counterfactuals.npz")
bash scripts/jai_gpu_python.sh scripts/train_gym_reorientation_ppo.py \
  "${COMMON[@]}" --output "$RUN/anchored" --iterations 200
# Exact optimizer/model/RNG continuation. BC is not repeated during resume.
bash scripts/jai_gpu_python.sh scripts/train_gym_reorientation_ppo.py \
  "${COMMON[@]}" --output "$RUN/continued" --iterations 1000 \
  --resume "$RUN/anchored/latest.pt" --archive-iterations 550
bash scripts/jai_gpu_python.sh scripts/evaluate_gym_reorientation_ppo.py \
  --checkpoint "$RUN/continued/best.pt" --bank "$RUN/bootstrap/stable-grasps.pt" \
  --protocol "$RUN/protocol.json" --output "$RUN/continued/evaluation" \
  --selection 'Best validation during native BC-warm-started anchored PPO, continued to 1000 iterations'
