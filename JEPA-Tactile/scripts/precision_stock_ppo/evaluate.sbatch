#!/usr/bin/env bash
#SBATCH --job-name=precision-eval
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=06:00:00
#SBATCH --output=logs/precision-eval-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
work=".cache/precision-eval-$SLURM_JOB_ID"
mkdir -p "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
if [[ "${1:-}" == --plot-root ]]; then
  plot_root="$2"
  shift 2
fi
bash scripts/sim_python.sh scripts/precision_stock_ppo/evaluate.py "$@"
if [[ -n "${plot_root:-}" ]]; then
  MPLCONFIGDIR="/tmp/precision-plot-$SLURM_JOB_ID" .venv/bin/python scripts/precision_stock_ppo/plot.py "$plot_root"
fi
