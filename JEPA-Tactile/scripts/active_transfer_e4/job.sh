#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
exec bash scripts/spatial_tactile/container.sh scripts/active_transfer_e4/run.py "$@"
