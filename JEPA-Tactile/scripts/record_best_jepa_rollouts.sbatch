#!/usr/bin/env bash
#SBATCH --job-name=best-jepa-rollouts
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:25:00
#SBATCH --output=logs/best-jepa-rollouts-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/capture_progress_policy_rollouts.py
bash scripts/render_python.sh scripts/render_progress_policy_rollouts.py
.venv-jai/bin/python scripts/render_progress_policy_rollouts.py --encode
