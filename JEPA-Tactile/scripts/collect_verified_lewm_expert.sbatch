#!/usr/bin/env bash
#SBATCH --job-name=lewm-expert-replay
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/lewm-expert-replay-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/jai_gpu_python.sh scripts/collect_verified_lewm_expert.py "$@"
