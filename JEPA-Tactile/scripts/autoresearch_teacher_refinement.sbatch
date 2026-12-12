#!/usr/bin/env bash
#SBATCH --job-name=tactile-teacher-cem
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/autoresearch-teacher-refinement-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
for reorient_scale in 0.3 0.45; do
  bash scripts/sim_python.sh scripts/autoresearch_collect_rotation_paths.py \
    --split train --grasps 8 --action-scale "$reorient_scale" --candidates 64 --search-iterations 3 \
    --output "runs/autoresearch-v1/teacher-refinement/scale-$reorient_scale"
done
