#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
stream=$1
shift
revision=$(git rev-parse HEAD)
nvidia-smi --query-gpu=name,memory.total --format=csv
deadline_epoch=${SLURM_JOB_END_TIME:-$(date -d "+21 hours 55 minutes" +%s)}
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_ALLEGRO_MEASURED_SCALE=1
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
exec bash scripts/spatial_tactile/container.sh scripts/four_workstreams/run.py \
  --workstream "$stream" --root "runs/four-workstreams/$stream" \
  --revision "$revision" --deadline "$deadline_epoch" "$@"
