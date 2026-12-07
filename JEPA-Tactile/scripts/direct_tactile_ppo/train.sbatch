#!/usr/bin/env bash
#SBATCH --job-name=tactile-recurrent
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:20:00
#SBATCH --output=logs/tactile-recurrent-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
work=".cache/tactile-recurrent-$SLURM_JOB_ID"
mkdir -p "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
export APPTAINERENV_SLURM_ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
args=("$@")
output=
for ((i=0;i<${#args[@]}-1;i++)); do
  if [[ "${args[i]}" == --output ]]; then output="${args[i+1]}"; fi
done
if [[ "$output" == */direct/* ]]; then
  registry=$(dirname "$(dirname "$output")")
  (
    until [[ -s "$output/complete.json" ]]; do
      if [[ -s "$output/manifest.json" ]]; then
        .venv/bin/python scripts/tactile_control_diagnostics/program.py "$registry" watch "$output" || true
      fi
      sleep 90
    done
  ) &
  watcher=$!
  trap 'kill "$watcher" 2>/dev/null || true' EXIT
fi
bash scripts/tactile_control_diagnostics/sim_isolated.sh scripts/direct_tactile_ppo/train.py "$@"
if [[ "${registry:-}" != "" ]]; then
  .venv/bin/python scripts/tactile_control_diagnostics/program.py "$registry" watch "$output"
fi
