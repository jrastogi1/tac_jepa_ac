#!/usr/bin/env bash
#SBATCH --job-name=gym-equiv-bc-check
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/gym-equivalent-preflight-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
RUN=runs/gym-equivalent-v1
COMMON=(--require-native-inputs --encoder "$RUN/pretraining/seed-1/terminal-residual/pretraining.pt"
  --bank "$RUN/bootstrap/stable-grasps.pt" --protocol "$RUN/protocol.json"
  --seed 1 --num-envs 8 --decision-interval 5 --action-scale 0.3 --jepa-weight 0.1
  --bc-updates 2 --bc-anchor 1.0 --warm-log-std -1.8
  --bc-data "$RUN/rotation-paths/train/counterfactuals.npz")
bash scripts/jai_gpu_python.sh scripts/train_gym_reorientation_ppo.py \
  "${COMMON[@]}" --output "$RUN/preflight/initial" --iterations 1
bash scripts/jai_gpu_python.sh scripts/train_gym_reorientation_ppo.py \
  "${COMMON[@]}" --output "$RUN/preflight/resumed" --iterations 2 \
  --resume "$RUN/preflight/initial/latest.pt" --archive-iterations 2
# Test native model-weight forking without repeating cloning updates.
bash scripts/jai_gpu_python.sh scripts/train_gym_reorientation_ppo.py \
  --require-native-inputs --encoder "$RUN/pretraining/seed-1/terminal-residual/pretraining.pt" \
  --bank "$RUN/bootstrap/stable-grasps.pt" --protocol "$RUN/protocol.json" \
  --seed 1 --num-envs 8 --decision-interval 5 --action-scale 0.3 --jepa-weight 0.1 \
  --bc-anchor 1.0 --bc-data "$RUN/rotation-paths/train/counterfactuals.npz" \
  --output "$RUN/preflight/fork" --iterations 1 \
  --initialize-from "$RUN/preflight/resumed/iteration-2.pt"
