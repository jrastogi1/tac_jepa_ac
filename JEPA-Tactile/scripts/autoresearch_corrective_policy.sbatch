#!/usr/bin/env bash
#SBATCH --job-name=tactile-corrective-policy
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:25:00
#SBATCH --output=logs/autoresearch-corrective-policy-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/autoresearch_train_corrective_ppo.py \
  --output runs/autoresearch-v1/tactile-ppo/fork550-corrective-jepa-seed-1 \
  --initialize-from runs/autoresearch-v1/frozen-students/anchor-iteration-550.pt \
  --iterations 200 --decision-interval 5 --bc-anchor 1.0 --jepa-weight 0.1 \
  --bc-data runs/autoresearch-v1/rotation-paths/train/counterfactuals.npz \
  --correction-data runs/autoresearch-v1/student-corrections/train/counterfactuals.npz \
  --correction-fraction 0.5
