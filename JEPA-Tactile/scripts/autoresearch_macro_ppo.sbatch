#!/usr/bin/env bash
#SBATCH --job-name=tactile-jepa-macro
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/autoresearch-macro-ppo-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/autoresearch_train_tactile_ppo.py \
  --output runs/autoresearch-v1/tactile-ppo/macro-bc-jepa-seed-1 \
  --iterations 200 --decision-interval 5 --bc-updates 2000 \
  --bc-data runs/autoresearch-v1/rotation-paths/train/counterfactuals.npz
