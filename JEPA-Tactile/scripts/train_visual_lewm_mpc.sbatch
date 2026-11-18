#!/usr/bin/env bash
#SBATCH --job-name=lewm-mpc
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=18:00:00
#SBATCH --output=logs/lewm-mpc-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/jai_gpu_python.sh scripts/train_visual_lewm_mpc.py "$@"
