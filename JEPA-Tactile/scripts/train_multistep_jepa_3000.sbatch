#!/usr/bin/env bash
#SBATCH --job-name=multistep-jepa-3000
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:20:00
#SBATCH --output=logs/multistep-jepa-3000-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
multistep_seed=${SLURM_ARRAY_TASK_ID:?}
multistep_run=runs/action-temporal-jepa-3000-v1
multistep_common=(--data data/reorientation-shared-v1/transitions.npz --index data/reorientation-temporal-v1/index.npz --variant jepa_action_multi --seed "$multistep_seed" --updates 3000 --batch 256 --device cuda --normalization-from "runs/reorientation-v3/size-20000/seed-$multistep_seed/jepa/model.pt")
bash scripts/sim_python.sh scripts/train_multistep_jepa_3000.py "${multistep_common[@]}" --reduction sum --resume "runs/action-temporal-jepa-v1/pretraining/seed-$multistep_seed/jepa_action_multi/pretraining.pt" --output "$multistep_run/sum-continued/seed-$multistep_seed"
bash scripts/sim_python.sh scripts/train_multistep_jepa_3000.py "${multistep_common[@]}" --reduction mean --output "$multistep_run/mean-fresh/seed-$multistep_seed"
