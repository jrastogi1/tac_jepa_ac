#!/usr/bin/env bash
#SBATCH --job-name=tactile-compare-forks
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=logs/autoresearch-compare-forks-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/autoresearch_compare_policies.py \
  --manifest runs/autoresearch-v1/fork-comparison-manifest.json \
  --output runs/autoresearch-v1/policy-comparison/fork550-final
