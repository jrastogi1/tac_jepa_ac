#!/usr/bin/env bash
#SBATCH --job-name=tactile-refined-paths
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/autoresearch-refined-paths-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
for reorient_split in train validation; do
  bash scripts/sim_python.sh scripts/autoresearch_collect_rotation_paths.py \
    --split "$reorient_split" --action-scale 0.3 --candidates 64 --search-iterations 3 \
    --output "runs/autoresearch-v1/refined-paths/$reorient_split"
done
