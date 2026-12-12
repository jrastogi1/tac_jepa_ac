#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
exec bash scripts/spatial_tactile/container.sh "scripts/active_tactile_stage1/$1.py" "${@:2}"
