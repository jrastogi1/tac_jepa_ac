#!/usr/bin/env bash
#SBATCH --job-name=tactile-matched-audit
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=logs/autoresearch-matched-interventions-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/autoresearch_tactile_interventions.py \
  --checkpoint runs/autoresearch-v1/tactile-ppo/macro-bc-anchor-jepa-seed-1/best.pt \
  --output runs/autoresearch-v1/tactile-interventions/anchored-best-matched --matched-reset
