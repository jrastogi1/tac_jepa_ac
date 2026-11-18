#!/usr/bin/env bash
#SBATCH --job-name=bc-warmstart-ppo
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/bc-warmstart-ppo-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/finetune_bc_ppo.py --resume --checkpoint runs/bc-warmstart-ppo-v1/recovered-bc.pt --transport-data data/bc-transport-v1 data/bc-transport-v2 --output runs/bc-warmstart-ppo-v1 --steps 10000
bash scripts/sim_python.sh scripts/evaluate_bc_policy.py --checkpoint runs/bc-warmstart-ppo-v1/policy.pt --split validation --episodes 8 --output runs/bc-warmstart-ppo-v1/evaluation-validation
