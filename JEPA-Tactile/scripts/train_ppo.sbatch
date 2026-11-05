#!/usr/bin/env bash
#SBATCH --job-name=tactile-ppo
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/ppo-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from JEPA-Tactile}"
tasks=(grasp door valve)
critics=(observation privileged)
task=${tasks[$((SLURM_ARRAY_TASK_ID % 3))]}
critic=${critics[$((SLURM_ARRAY_TASK_ID / 3))]}
run="runs/ppo-${task}-${critic}-${SLURM_ARRAY_JOB_ID}"
bash scripts/sim_python.sh scripts/train_ppo.py --task "$task" --critic "$critic" --output "$run" --steps 100000 --seed 0
bash scripts/sim_python.sh scripts/train_ppo.py --task "$task" --critic "$critic" --evaluate --checkpoint "$run/policy.pt" --output "$run/evaluation" --episodes 10 --seed 10000
