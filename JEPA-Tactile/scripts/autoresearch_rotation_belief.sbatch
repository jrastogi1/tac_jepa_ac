#!/usr/bin/env bash
#SBATCH --job-name=jepa-rotation-belief
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/autoresearch-belief-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
reorient_run="runs/autoresearch-v1/rotation-belief/seed-1"
bash scripts/sim_python.sh scripts/autoresearch_train_rotation_belief.py --output "$reorient_run" --updates 3000
bash scripts/sim_python.sh scripts/autoresearch_evaluate_rotation_belief.py --checkpoint "$reorient_run/model.pt" --output "$reorient_run/control-validation"
