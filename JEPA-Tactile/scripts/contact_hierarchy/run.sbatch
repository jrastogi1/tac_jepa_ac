#!/usr/bin/env bash
#SBATCH --job-name=contact-hierarchy
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=02:00:00
#SBATCH --output=logs/contact-hierarchy-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
work=".cache/contact-hierarchy-$SLURM_JOB_ID"
mkdir -p "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  export APPTAINERENV_SLURM_ARRAY_TASK_ID="$SLURM_ARRAY_TASK_ID"
fi
mode=${1:?mode required}
shift
if [[ "$mode" == continuation_bc ]]; then
  collection_id=${1:?pass the demonstration array ID}
  shift
  mapfile -t shards < <(sacct -n -X -P -j "$collection_id" --format=JobID,JobIDRaw,State |
    awk -F'|' '$1 ~ /_[0-9]+$/ && $3 == "COMPLETED" {print $2}')
  [[ ${#shards[@]} -eq 8 ]]
  set -- --jobs "${shards[@]}" "$@"
fi
bash scripts/sim_python.sh "scripts/contact_hierarchy/$mode.py" --output "runs/contact-hierarchy-$SLURM_JOB_ID" "$@"
