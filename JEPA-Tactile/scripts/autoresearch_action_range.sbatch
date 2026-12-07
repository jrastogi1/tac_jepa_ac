#!/usr/bin/env bash
#SBATCH --job-name=jepa-action-range
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/autoresearch-action-range-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
for reorient_scale in 0.3 0.45; do
  bash scripts/sim_python.sh scripts/autoresearch_collect_rotation_paths.py \
    --split train --grasps 8 --action-scale "$reorient_scale" \
    --output "runs/autoresearch-v1/action-range/scale-$reorient_scale"
done
