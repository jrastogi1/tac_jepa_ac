#!/bin/bash
set -euo pipefail
root="${1:?}"
arm="${2:?}"
shift 2
source=/fs/nexus-scratch/shane10j/multimodal-representation-qualification
rotation=/fs/nexus-scratch/shane10j/rotation-supervised-lewm
ap=/fs/nexus-scratch/shane10j/ap-teacher-qualification
export APPTAINER_BINDPATH="$root:$root,$source:$source,$rotation:$rotation,$ap:$ap"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_OMP_NUM_THREADS=1 APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_PYTHONPYCACHEPREFIX="/tmp/dactyl-bytecode-$SLURM_JOB_ID" APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
bash scripts/spatial_tactile/container.sh -m scripts.e2e_dactyl.run "$arm" "$root/$arm" "$@"
