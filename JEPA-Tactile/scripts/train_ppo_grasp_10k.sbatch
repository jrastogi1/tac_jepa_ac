#!/usr/bin/env bash
#SBATCH --job-name=grasp-ppo-10k
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/ppo-grasp-10k-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from JEPA-Tactile}"
critics=(observation privileged)
critic=${critics[$SLURM_ARRAY_TASK_ID]}
run="runs/ppo-grasp-${critic}-10k-${SLURM_ARRAY_JOB_ID}"
previous="runs/ppo-grasp-${critic}-8108318/policy.pt"
resume=()
if [ -f "$previous" ]; then resume=(--checkpoint "$previous"); fi
bash scripts/sim_python.sh scripts/train_ppo.py --task grasp --critic "$critic" --output "$run" --steps 10000 --seed 0 "${resume[@]}"
bash scripts/sim_python.sh scripts/train_ppo.py --task grasp --critic "$critic" --evaluate --checkpoint "$run/policy.pt" --output "$run/evaluation" --episodes 10 --seed 10000
