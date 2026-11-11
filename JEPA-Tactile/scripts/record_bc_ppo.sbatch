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
name=bc-warmstart-ppo-10k-validation-rollout
bash scripts/sim_python.sh scripts/record_ppo_rollout.py --name "$name" --checkpoint runs/bc-warmstart-ppo-v1/policy.pt --env-config configs/grasp-ppo-staged.json --pregrasp data/pregrasp-can-bc-v1/demonstrations/acfa0ad91c44-w02-t00000.npz --steps 60 --label "BC + PPO | 10000 steps | validation pregrasp 0"
.venv-jai/bin/python scripts/prepare_render_scene.py "assets/generated/$name-scene.usd" "assets/generated/$name-display.usd"
bash scripts/render_python.sh scripts/record_scripted_pick.py --name "$name"
.venv-jai/bin/python scripts/record_scripted_pick.py --name "$name" --encode
