#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
exec bash scripts/active_tactile_stage1/job.sh collect --output runs/active-tactile-distillation/stage1/dataset --episodes 2048 --seed 820001 --raster --workers 3 --worker "${SLURM_ARRAY_TASK_ID:?}"
