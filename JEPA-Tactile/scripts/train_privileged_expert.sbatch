#!/usr/bin/env bash
#SBATCH --job-name=priv-rgb-touch-ppo
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/privileged-expert-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export JEPA_PPO_START_EPOCH="$(date +%s)"
bash scripts/jai_gpu_python.sh scripts/train_privileged_expert.py "$@"
