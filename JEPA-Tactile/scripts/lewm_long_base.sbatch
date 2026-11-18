#!/usr/bin/env bash
#SBATCH --job-name=lewm-full-range
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/lewm-long-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
run="${1:?experiment directory}"
bash scripts/jai_gpu_python.sh scripts/collect_lewm_reorientation.py --out "$run/replay"
bash scripts/jai_python.sh scripts/train_tactile_lewm.py --collection "$run/replay" --out "$run/base" --updates 240000
