#!/usr/bin/env bash
#SBATCH --job-name=full-bc-smoke
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/full-bc-smoke-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/collect_full_demonstrations.py --output "data/full-bc-smoke-$SLURM_JOB_ID" --attempts 1 --steps 600 "$@"
