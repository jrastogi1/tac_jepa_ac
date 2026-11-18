#!/usr/bin/env bash
#SBATCH --job-name=reorient-videos
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --constraint=Ampere
#SBATCH --exclude=tron62,tron63,tron64,tron65,tron66,tron67,tron68,tron69
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/reorientation-videos-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/render_python.sh scripts/render_reorientation_videos.py
.venv-jai/bin/python scripts/render_reorientation_videos.py --encode
