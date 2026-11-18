#!/usr/bin/env bash
#SBATCH --job-name=lewm-rgb-replay
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/lewm-rgb-replay-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/jai_gpu_python.sh scripts/collect_visual_lewm.py "$@"
