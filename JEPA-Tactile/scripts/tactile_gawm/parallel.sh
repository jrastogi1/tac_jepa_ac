#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
if [[ -n "${SLURM_JOB_END_TIME:-}" ]]; then
  deadline=$SLURM_JOB_END_TIME
else
  end=$(squeue --noheader --jobs="$SLURM_JOB_ID" --format="%e")
  deadline=$(date -d "$end" +%s)
fi
nvidia-smi --query-gpu=name,memory.total --format=csv
set +e
bash scripts/spatial_tactile/container.sh scripts/tactile_gawm/parallel.py --deadline "$deadline"
status=$?
set -e
if [[ "$status" == 75 ]]; then
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
fi
exit "$status"
