#!/usr/bin/env bash
#SBATCH --job-name=tactile-jepa-ppo
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/autoresearch-tactile-ppo-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/autoresearch_train_tactile_ppo.py \
  --output "${AUTORESEARCH_PPO_OUTPUT:-runs/autoresearch-v1/tactile-ppo/jepa-seed-1}" \
  --jepa-weight "${AUTORESEARCH_JEPA_WEIGHT:-0.1}" --iterations 200
