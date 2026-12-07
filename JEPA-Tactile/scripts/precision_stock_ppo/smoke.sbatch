#!/usr/bin/env bash
#SBATCH --job-name=precision-audit
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:20:00
#SBATCH --output=logs/precision-audit-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
work=".cache/precision-audit-$SLURM_JOB_ID"
mkdir -p "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
bash scripts/sim_python.sh scripts/precision_stock_ppo/smoke.py "$@"
