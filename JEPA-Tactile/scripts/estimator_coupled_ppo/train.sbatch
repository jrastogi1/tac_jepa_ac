#!/usr/bin/env bash
#SBATCH --job-name=estimator-coupled
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:20:00
#SBATCH --output=logs/estimator-coupled-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
work=".cache/estimator-coupled-$SLURM_JOB_ID"
mkdir -p "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
export APPTAINERENV_SLURM_ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
bash scripts/tactile_control_diagnostics/sim_isolated.sh scripts/estimator_coupled_ppo/train.py "$@"
