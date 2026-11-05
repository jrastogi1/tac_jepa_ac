#!/usr/bin/env bash
#SBATCH --job-name=multistep-dynamics
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:20:00
#SBATCH --output=logs/multistep-dynamics-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
multistep_seed=${SLURM_ARRAY_TASK_ID:?}
multistep_root=runs/action-temporal-jepa-3000-v1
for multistep_pair in sum-continued:sum-3000 mean-fresh:mean-3000; do
 multistep_source=${multistep_pair%:*}
 multistep_arm=${multistep_pair#*:}
 bash scripts/sim_python.sh scripts/train_reorientation_models.py --data data/reorientation-shared-v1/transitions.npz --output "$multistep_root/evaluation-v1/models/seed-$multistep_seed/$multistep_arm" --kind jepa --size 20000 --seed "$multistep_seed" --pretrained-encoder "$multistep_root/$multistep_source/seed-$multistep_seed/pretraining.pt" --dynamics-updates 2500 --batch 256 --device cuda
done
