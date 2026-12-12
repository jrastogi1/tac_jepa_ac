#!/usr/bin/env bash
#SBATCH --job-name=precision-stock
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=06:00:00
#SBATCH --output=logs/precision-stock-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
work=".cache/precision-stock-$SLURM_JOB_ID"
mkdir -p "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
printf -v invocation '%q ' sbatch "$0" "$@"
if [[ "${1:-}" == --watch ]]; then
  watch_output="$2"
  shift 2
  bash scripts/precision_stock_ppo/watch_checkpoints.sh "$watch_output" &
  watcher=$!
  trap 'kill "$watcher" 2>/dev/null || true' EXIT
fi
bash scripts/sim_python.sh scripts/precision_stock_ppo/train.py \
  --revision "$(git rev-parse HEAD)" --launch-command "$invocation" --resources "tron nexus rtxa4000:1 cpus=$SLURM_CPUS_PER_TASK mem=28G" "$@"
