#!/usr/bin/env bash
#SBATCH --job-name=tactile-refined-policy
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/autoresearch-refined-policy-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/autoresearch_train_tactile_ppo.py \
  --output runs/autoresearch-v1/tactile-ppo/refined-teacher-jepa-seed-1 \
  --iterations 200 --decision-interval 5 --bc-updates 2000 --bc-anchor 1.0 --warm-log-std -1.8 \
  --bc-goals collection --bc-data runs/autoresearch-v1/refined-paths/train/counterfactuals.npz
