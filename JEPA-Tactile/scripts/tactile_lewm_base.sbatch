#!/usr/bin/env bash
#SBATCH --job-name=tactile-lewm
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/lewm-base-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/jai_python.sh scripts/train_tactile_lewm.py --out "${1:?output directory}" --updates "${2:-24000}"
