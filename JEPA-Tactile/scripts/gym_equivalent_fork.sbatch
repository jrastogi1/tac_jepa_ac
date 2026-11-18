#!/usr/bin/env bash
#SBATCH --job-name=gym-equiv-fork550
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/gym-equivalent-fork-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
RUN=runs/gym-equivalent-v1
mkdir "$RUN/frozen-students"
cp "$RUN/continued/iteration-550.pt" "$RUN/frozen-students/anchor-iteration-550.pt"
sha256sum "$RUN/frozen-students/anchor-iteration-550.pt" > "$RUN/frozen-students/sha256.txt"
bash scripts/jai_gpu_python.sh scripts/train_gym_reorientation_ppo.py \
  --output "$RUN/fork550-jepa-seed-1" \
  --encoder "$RUN/pretraining/seed-1/terminal-residual/pretraining.pt" \
  --bank "$RUN/bootstrap/stable-grasps.pt" --protocol "$RUN/protocol.json" \
  --initialize-from "$RUN/frozen-students/anchor-iteration-550.pt" \
  --require-native-inputs --iterations 200 --seed 1 --num-envs 128 --decision-interval 5 \
  --action-scale 0.3 --jepa-weight 0.1 --bc-anchor 1.0 \
  --bc-data "$RUN/rotation-paths/train/counterfactuals.npz"
bash scripts/jai_gpu_python.sh scripts/evaluate_gym_reorientation_ppo.py \
  --checkpoint "$RUN/fork550-jepa-seed-1/best.pt" \
  --bank "$RUN/bootstrap/stable-grasps.pt" --protocol "$RUN/protocol.json" \
  --output "$RUN/fork550-jepa-seed-1/evaluation" \
  --selection 'Best native validation during the 200-iteration JEPA fork from native anchored iteration 550; no test selection'
