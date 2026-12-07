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
out="${1:?}"
stage="${2:?}"
if [[ "$stage" == first ]]; then
    tasks=(position confidence audit)
    stage="${tasks[${SLURM_ARRAY_TASK_ID:?}]}"
    shard=0
else
    shard="${SLURM_ARRAY_TASK_ID:-0}"
fi
diag=/fs/nexus-scratch/shane10j/r-lewm-diagnostics
rotation=/fs/nexus-scratch/shane10j/rotation-supervised-lewm
export APPTAINER_BINDPATH="$out:$out,$diag:$diag,$rotation:$rotation"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
export APPTAINERENV_OMP_NUM_THREADS=2
run_stage() {
    bash scripts/spatial_tactile/container.sh -m scripts.ap_teacher.campaign "$1" --output "$out" --shard "$shard"
}
if [[ "$stage" == final ]]; then
    run_stage offline
    test -s "$out/offline/shard-$shard-complete.json"
    run_stage live
    test -s "$out/live/shard-$shard-complete.json"
else
    run_stage "$stage"
    case "$stage" in
        position|confidence) test -s "$out/$stage-complete.json" ;;
        audit) test -s "$out/audit/shard-0-complete.json" ;;
        integrate) test -s "$out/numerical-verification.json" ;;
    esac
fi
