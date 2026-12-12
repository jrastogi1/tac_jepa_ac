#!/bin/bash
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=26G
#SBATCH --time=1-00:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source_dir="${1:?}"
out="${2:?}"
ap=/fs/nexus-scratch/shane10j/ap-teacher-qualification
diag=/fs/nexus-scratch/shane10j/r-lewm-diagnostics
rotation=/fs/nexus-scratch/shane10j/rotation-supervised-lewm
export APPTAINER_BINDPATH="$source_dir:$source_dir,$ap:$ap,$diag:$diag,$rotation:$rotation"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_OMP_NUM_THREADS=2
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
role="${SLURM_ARRAY_TASK_ID:?}"
bash scripts/spatial_tactile/container.sh -m scripts.representation_qualification.continue_campaign "$source_dir" "$out" "$role"
test -s "$out/role-$role-complete.json"
