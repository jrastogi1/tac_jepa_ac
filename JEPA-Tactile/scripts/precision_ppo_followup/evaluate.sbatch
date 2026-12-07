#!/usr/bin/env bash
#SBATCH --job-name=precision-qualification
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:35:00
#SBATCH --output=logs/precision-qualification-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root=$1
checkpoint=$2
update=$3
panel=$4
shift 4
name=$panel
if [[ "${1:-}" == --label ]]; then name=$2; shift 2; fi
index=${SLURM_ARRAY_TASK_ID:-0}
work=".cache/precision-eval-$SLURM_JOB_ID"
mkdir -p "$work" "$root/$name"
export APPTAINERENV_TMPDIR="/workspace/$work"
export APPTAINERENV_SLURM_ARRAY_TASK_ID="$index"
out="$root/$name/shard-$index"
exec 9>"$root/$name/shard-$index.lock"
flock 9
if [[ ! -s "$out/complete.json" ]]; then
  if [[ -d "$out" ]]; then
    mv "$out" "$out.incomplete-$SLURM_JOB_ID"
  fi
  bash scripts/sim_python.sh scripts/precision_ppo_followup/evaluate.py \
    --checkpoint "$checkpoint" --update "$update" --panel "$panel" --output "$out" "$@"
fi
MPLCONFIGDIR="/tmp/precision-followup-mpl-$SLURM_JOB_ID" .venv/bin/python \
  scripts/precision_ppo_followup/analysis.py "$root/$name"
