#!/usr/bin/env bash
#SBATCH --job-name=reorient-video-poses
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:15:00
#SBATCH --output=logs/reorientation-video-poses-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/capture_reorientation_videos.py policies
bash scripts/sim_python.sh scripts/capture_reorientation_videos.py data
