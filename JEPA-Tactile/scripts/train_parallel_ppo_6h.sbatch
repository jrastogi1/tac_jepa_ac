#!/usr/bin/env bash
#SBATCH --job-name=grasp-ppo-parallel-6h
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/ppo-parallel-6h-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
run="runs/ppo-grasp-privileged-staged-parallel-6h-${SLURM_ARRAY_JOB_ID}"
deadline=$(python -c 'import time; print(time.time()+6*3600-90)')
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Slurm GPU assignment required}"
bash scripts/sim_python.sh scripts/launch_parallel_worker.py --rank "$SLURM_ARRAY_TASK_ID" --world 2 --address "$SLURMD_NODENAME" --deadline "$deadline" --output "$run"
