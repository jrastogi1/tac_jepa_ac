#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
deadline=${SLURM_JOB_END_TIME:-$(date -d '+21 hours 55 minutes' +%s)}
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
nvidia-smi --query-gpu=name,memory.total --format=csv
exec bash scripts/spatial_tactile/container.sh scripts/tactile_goal_control/run_stream.py \
  --stream "$1" --root runs/tactile-goal-control-followup --deadline "$deadline"
