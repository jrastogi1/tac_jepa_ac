#!/usr/bin/env bash
#SBATCH --job-name=can-demo-video
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --constraint=Ampere
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/can-demo-video-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/render_python.sh scripts/record_scripted_pick.py --name successful-can-demonstration
.venv-jai/bin/python scripts/record_scripted_pick.py --name successful-can-demonstration --encode
