#!/usr/bin/env bash
#SBATCH --job-name=progress-bc-subsets
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=logs/progress-bc-subsets-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/train_progress_bc.py --subset-replicates --seed "${SLURM_ARRAY_TASK_ID:?}" --updates 2000
