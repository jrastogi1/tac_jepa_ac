#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-}"
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
set +e
bash scripts/spatial_tactile/container.sh "scripts/active_exploration_e3/$1.py" "${@:2}"
status=$?
set -e
if [[ "$status" == 75 ]]; then
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
fi
exit "$status"
