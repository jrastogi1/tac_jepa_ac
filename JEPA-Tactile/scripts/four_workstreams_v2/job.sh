#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_ALLEGRO_MEASURED_SCALE=1
deadline=${SLURM_JOB_END_TIME:-$(date -d '+21 hours 55 minutes' +%s)}
exec bash scripts/spatial_tactile/container.sh scripts/four_workstreams_v2/run_stream.py \
  --stream "$1" --root runs/four-workstreams-v2 --resume --deadline "$deadline"
