#!/usr/bin/env bash
#SBATCH --job-name=grasp-ppo-staged
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/ppo-grasp-staged-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
run="runs/ppo-grasp-privileged-staged-1k-${SLURM_JOB_ID}"
# First exercise the simulator contact filters and reward integration.
bash scripts/sim_python.sh scripts/train_ppo.py --task grasp --critic privileged --env-config configs/grasp-ppo-staged.json --output "$run-smoke" --steps 16 --rollout 16 --epochs 1 --seed 123
# Fresh weights; 1000 total environment steps, four PPO passes per rollout.
bash scripts/sim_python.sh scripts/train_ppo.py --task grasp --critic privileged --env-config configs/grasp-ppo-staged.json --output "$run" --steps 1000 --rollout 256 --epochs 4 --seed 0
bash scripts/sim_python.sh scripts/train_ppo.py --task grasp --critic privileged --env-config configs/grasp-ppo-staged.json --evaluate --checkpoint "$run/policy.pt" --output "$run/evaluation" --episodes 10 --seed 10000
