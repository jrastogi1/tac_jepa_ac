#!/bin/bash
#SBATCH --job-name=pm-lewm-eval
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
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-}"
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
export APPTAINERENV_OMP_NUM_THREADS=2
export APPTAINER_BINDPATH="$output:$output${APPTAINER_BINDPATH:+,$APPTAINER_BINDPATH}"
for stage in worker-offline worker-online; do
    if [[ -s "$output/complete.json" ]]; then
        exit 0
    fi
    status=0
    bash scripts/spatial_tactile/container.sh -m scripts.progressive_masking_lewm.campaign "$stage" --output "$output" || status=$?
    if [[ "$status" = 75 ]]; then
        scontrol requeue "$SLURM_JOB_ID"
        exit 0
    fi
    if [[ "$status" != 0 ]]; then
        printf '{"job":"%s","stage":"%s","exit":%s}\n' "$SLURM_JOB_ID" "$stage" "$status" > "$output/evaluation-error.pending"
        mv "$output/evaluation-error.pending" "$output/evaluation-error.json"
        exit "$status"
    fi
done
