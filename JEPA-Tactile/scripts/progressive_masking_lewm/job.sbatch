#!/bin/bash
#SBATCH --job-name=pm-lewm
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
output="${1:?Missing run directory}"
shift
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-}"
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
export APPTAINERENV_OMP_NUM_THREADS=2
export APPTAINERENV_PM_LEWM_GPU_COUNT="${PM_LEWM_GPU_COUNT:-1}"
export APPTAINER_BINDPATH="$output:$output${APPTAINER_BINDPATH:+,$APPTAINER_BINDPATH}"
nvidia-smi --query-gpu=name,memory.total --format=csv
for stage in offline-pilot online-pilot offline online; do
    if [[ -s "$output/complete.json" ]]; then
        break
    fi
    if [[ -s "$output/$stage-complete.json" ]]; then
        continue
    fi
    status=0
    bash scripts/spatial_tactile/container.sh -m scripts.progressive_masking_lewm.campaign "$stage" --output "$output" "$@" || status=$?
    if [[ "$status" = 75 ]]; then
        scontrol requeue "$SLURM_JOB_ID"
        exit 0
    fi
    if [[ "$status" != 0 ]]; then
        exit "$status"
    fi
done
