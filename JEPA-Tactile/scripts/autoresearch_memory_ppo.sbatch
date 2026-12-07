#!/usr/bin/env bash
#SBATCH --job-name=tactile-memory-jepa
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/autoresearch-memory-ppo-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
jepa_modes=(encoder memory)
bash scripts/sim_python.sh scripts/autoresearch_train_memory_ppo.py \
  --output "runs/autoresearch-v1/tactile-ppo/goal-free-${jepa_modes[$SLURM_ARRAY_TASK_ID]}-jepa-seed-1" \
  --iterations 200 --decision-interval 5 --bc-updates 2000 --bc-anchor 1.0 --warm-log-std -1.8 \
  --jepa-mode "${jepa_modes[$SLURM_ARRAY_TASK_ID]}" \
  --bc-data runs/autoresearch-v1/rotation-paths/train/counterfactuals.npz
