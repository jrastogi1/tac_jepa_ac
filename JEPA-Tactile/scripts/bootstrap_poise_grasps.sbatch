#!/usr/bin/env bash
#SBATCH --job-name=poise-grasps
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=logs/poise-grasps-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
work=".cache/poise-$SLURM_JOB_ID"
mkdir -p "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
bash scripts/sim_python.sh scripts/bootstrap_poise_grasps.py \
    --output "runs/poise-grasps-$SLURM_JOB_ID" \
    --manifest runs/lewm-train-8505508/expert-manifest.json "$@"
