#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
out=${1:-runs/tactile-gawm/m2-rollout-video}
bash scripts/spatial_tactile/container.sh scripts/tactile_gawm/evaluate.py \
  --world runs/tactile-gawm/G3/M2-84201/checkpoint.pt \
  --proposal runs/tactile-gawm/G4/M2/checkpoint.pt \
  --output "$out" --cohort mixed --trials 256 --lanes 128 --seed 369100 --video-lane "${2:-61}"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/tactile_gawm/rollout_video.py "$out/video-poses.npz" "$out/gawm-m2-rollout.mp4"
