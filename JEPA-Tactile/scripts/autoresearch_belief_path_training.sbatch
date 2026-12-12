#!/usr/bin/env bash
#SBATCH --job-name=jepa-path-belief-fit
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/autoresearch-path-fit-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
reorient_root=runs/autoresearch-v1/rotation-belief-paths/seed-1
bash scripts/sim_python.sh scripts/autoresearch_train_rotation_belief.py \
  --extra-paths runs/autoresearch-v1/rotation-paths --output "$reorient_root" --updates 6000
for reorient_planner in cem library; do
  bash scripts/sim_python.sh scripts/autoresearch_evaluate_rotation_belief.py \
    --checkpoint "$reorient_root/model.pt" --output "$reorient_root/control-validation-$reorient_planner" \
    --planner "$reorient_planner"
done
