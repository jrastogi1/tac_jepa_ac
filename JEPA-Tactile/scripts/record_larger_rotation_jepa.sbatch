#!/usr/bin/env bash
#SBATCH --job-name=jepa-30deg-video
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=logs/jepa-30deg-video-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
rollout_output=runs/jepa-larger-rotation-30deg
bash scripts/sim_python.sh scripts/capture_progress_policy_rollouts.py --output "$rollout_output" --standard-only --goal-degrees 30 --steps 100 --render-episodes 1
bash scripts/render_python.sh scripts/render_progress_policy_rollouts.py --output "$rollout_output"
.venv/bin/python scripts/render_progress_policy_rollouts.py --output "$rollout_output" --encode
