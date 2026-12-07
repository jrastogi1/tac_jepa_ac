#!/usr/bin/env bash
#SBATCH --job-name=tactile-jepa-continue
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/autoresearch-anchored-resume-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/autoresearch_train_tactile_ppo.py \
  --output runs/autoresearch-v1/tactile-ppo/macro-bc-anchor-jepa-seed-1-continued \
  --resume runs/autoresearch-v1/tactile-ppo/macro-bc-anchor-jepa-seed-1/latest.pt \
  --iterations 1000 --decision-interval 5 --bc-updates 2000 --bc-anchor 1.0 --warm-log-std -1.8 \
  --bc-data runs/autoresearch-v1/rotation-paths/train/counterfactuals.npz
