#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
nvidia-smi --query-gpu=name,memory.total --format=csv
seed=$((84201 + SLURM_ARRAY_TASK_ID))
exec bash scripts/spatial_tactile/container.sh scripts/tactile_gawm/m0_closed_loop.py --seed "$seed"
