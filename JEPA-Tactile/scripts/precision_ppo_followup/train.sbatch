#!/usr/bin/env bash
#SBATCH --job-name=precision-followup
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=22:00:00
#SBATCH --output=logs/precision-followup-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
work=".cache/precision-followup-$SLURM_JOB_ID"
mkdir -p "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
mode=$1
root=$2
shift 2
mkdir -p "$root"
output="$root/training"
printf -v invocation '%q ' sbatch "$0" "$mode" "$root" "$@"
bash scripts/precision_ppo_followup/watch.sh "$mode" "$root" &
watcher=$!
trap 'kill "$watcher" 2>/dev/null || true' EXIT
bash scripts/sim_python.sh scripts/precision_ppo_followup/train.py --output "$output" \
  --revision "$(git rev-parse HEAD)" --launch-command "$invocation" \
  --resources "tron nexus rtxa4000:1 4cpu 28G" "$@"
# Publish any checkpoint that arrived between the last polling tick and completion.
kill "$watcher" 2>/dev/null || true
wait "$watcher" 2>/dev/null || true
bash scripts/precision_ppo_followup/watch.sh "$mode" "$root" --once
