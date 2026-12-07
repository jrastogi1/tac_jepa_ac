#!/bin/bash
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=26G
#SBATCH --time=2-00:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
out="${1:?}"
phase="${2:?}"
arms=(S0 J0 J1)
arm="${arms[${SLURM_ARRAY_TASK_ID:?}]}"
ap=/fs/nexus-scratch/shane10j/ap-teacher-qualification
diag=/fs/nexus-scratch/shane10j/r-lewm-diagnostics
rotation=/fs/nexus-scratch/shane10j/rotation-supervised-lewm
export APPTAINER_BINDPATH="$out:$out,$ap:$ap,$diag:$diag,$rotation:$rotation"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_OMP_NUM_THREADS=2
if [[ "$phase" == integration ]]; then
    bash scripts/spatial_tactile/container.sh -m scripts.representation_qualification.run "$arm" --output "$out/integration" --updates 100 --integration
    test -s "$out/integration/$arm/complete.json"
else
    bash scripts/spatial_tactile/container.sh -m scripts.representation_qualification.run "$arm" --output "$out"
    test -s "$out/$arm/complete.json"
fi
