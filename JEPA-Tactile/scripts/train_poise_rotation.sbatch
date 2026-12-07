#!/usr/bin/env bash
#SBATCH --job-name=poise-rotation
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/poise-rotation-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
work=".cache/poise-$SLURM_JOB_ID"
mkdir -p "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
bash scripts/sim_python.sh scripts/train_poise_rotation.py --output "runs/poise-$SLURM_JOB_ID" "$@"
