#!/usr/bin/env bash
#SBATCH --job-name=five-step-dynamics
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:20:00
#SBATCH --output=logs/five-step-dynamics-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
five_seed=${SLURM_ARRAY_TASK_ID:?}
five_root=runs/jepa-causal-planning-v1
for five_arm in action-k1 sum-3000 mean-3000; do
 bash scripts/sim_python.sh scripts/train_five_step_dynamics.py --source "$five_root/encoder-models/seed-$five_seed/$five_arm/model.pt" --output "$five_root/five-step/models/seed-$five_seed/$five_arm" --seed "$five_seed" --updates 2500 --batch 256 --device cuda
done
