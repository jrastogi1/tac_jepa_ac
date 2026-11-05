#!/usr/bin/env bash
#SBATCH --job-name=reorient-eval
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:15:00
#SBATCH --output=logs/reorientation-eval-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/reorientation_evaluate.py "$@"
