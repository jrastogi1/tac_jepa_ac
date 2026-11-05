#!/usr/bin/env bash
#SBATCH --job-name=grasp-force-debug
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=logs/grasp-force-debug-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/inspect_grasp_forces.py --episode data/full-grasp-calibration-8156580/1/failed/episode-41000.npz --output "runs/grasp-force-debug-$SLURM_JOB_ID"
