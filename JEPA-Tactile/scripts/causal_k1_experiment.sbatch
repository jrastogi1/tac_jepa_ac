#!/usr/bin/env bash
#SBATCH --job-name=causal-k1
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:20:00
#SBATCH --output=logs/causal-k1-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
causal_seed=${SLURM_ARRAY_TASK_ID:?}
causal_root=runs/jepa-causal-planning-v1/causal
bash scripts/sim_python.sh scripts/pretrain_action_temporal_jepa.py --data data/reorientation-shared-v1/transitions.npz --index data/reorientation-temporal-v1/index.npz --output "$causal_root/pretraining/seed-$causal_seed" --variant jepa_k1_pretrain_shuffled --seed "$causal_seed" --updates 1500 --batch 256 --device cuda --normalization-from "runs/reorientation-v3/size-20000/seed-$causal_seed/jepa/model.pt"
bash scripts/sim_python.sh scripts/train_reorientation_models.py --data data/reorientation-shared-v1/transitions.npz --output "$causal_root/models/seed-$causal_seed/shuffled" --kind jepa --size 20000 --seed "$causal_seed" --pretrained-encoder "$causal_root/pretraining/seed-$causal_seed/pretraining.pt" --dynamics-updates 2500 --batch 256 --device cuda
