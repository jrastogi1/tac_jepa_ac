#!/usr/bin/env bash
#SBATCH --job-name=bc-pregrasp-eval
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/bc-pregrasp-eval-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
splits=(train validation)
split=${splits[$SLURM_ARRAY_TASK_ID]}
bash scripts/sim_python.sh scripts/evaluate_bc_policy.py --checkpoint runs/bc-pregrasp-v1/bc.pt --split "$split" --episodes 8 --output "runs/bc-pregrasp-v1/evaluation-safe-$split"
