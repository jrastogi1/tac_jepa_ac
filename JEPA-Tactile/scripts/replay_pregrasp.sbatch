#!/usr/bin/env bash
#SBATCH --job-name=can-pregrasp-replay
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=logs/pregrasp-replay-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/replay_pregrasp.py data/pregrasps-can-pilot-8134763/accepted/w00-t00001.npz --output data/pregrasps-can-pilot-8134763/replay-check.json
