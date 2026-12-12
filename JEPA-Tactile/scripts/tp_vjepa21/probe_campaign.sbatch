#!/bin/bash
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
models=(ema ema ema online raw S0 J1 E3)
steps=(0 2000 5000 5000 5000 5000 5000 5000)
idx="${SLURM_ARRAY_TASK_ID:?}"
bash scripts/tp_vjepa21/evaluate.sbatch "${1:?}" --model "${models[idx]}" --step "${steps[idx]}"
