#!/usr/bin/env bash
#SBATCH --job-name=tactile-diagnostics
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:20:00
#SBATCH --output=logs/tactile-diagnostics-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
work=".cache/tactile-diagnostics-$SLURM_JOB_ID"
mkdir -p "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
export APPTAINERENV_SLURM_ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
bash scripts/tactile_control_diagnostics/sim_isolated.sh scripts/tactile_control_diagnostics/evaluate.py "$@"
