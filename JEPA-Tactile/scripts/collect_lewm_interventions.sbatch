#!/usr/bin/env bash
#SBATCH --job-name=lewm-intervene
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=logs/lewm-intervene-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
mkdir -p ".cache/lewm-$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR="/workspace/.cache/lewm-$SLURM_JOB_ID"
bash scripts/sim_python.sh scripts/collect_lewm_interventions.py \
    --output "runs/lewm-interventions-$SLURM_JOB_ID" \
    --manifest runs/lewm-train-8489968/expert-manifest.json \
    --extra-grasps runs/mpc-scaffold-grasps-8485189/stable-grasps.pt "$@"
