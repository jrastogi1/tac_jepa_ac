#!/usr/bin/env bash
#SBATCH --job-name=ppo-eval-video
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/ppo-eval-video-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
name=ppo-grasp-privileged-parallel-6h-evaluation
bash scripts/sim_python.sh scripts/record_ppo_rollout.py --name "$name" --checkpoint runs/ppo-grasp-privileged-staged-parallel-6h-8118763/train/policy.pt --env-config configs/grasp-ppo-staged.json --label "PPO grasp | staged reward | 43741 steps | six-hour run | privileged critic"
.venv-jai/bin/python scripts/prepare_render_scene.py "assets/generated/$name-scene.usd" "assets/generated/$name-display.usd"
bash scripts/render_python.sh scripts/record_scripted_pick.py --name "$name"
.venv-jai/bin/python scripts/record_scripted_pick.py --name "$name" --encode
