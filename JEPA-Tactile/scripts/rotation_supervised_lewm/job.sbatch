#!/bin/bash
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa4000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
out="${1:?}"
stage="${2:?}"
export APPTAINER_BINDPATH="$out:$out"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-}"
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
export APPTAINERENV_OMP_NUM_THREADS=2
runner=scripts/spatial_tactile/container.sh
if [[ "$stage" == collect ]]; then
    IFS=, read -r first second <<< "${CUDA_VISIBLE_DEVICES:?}"
    if [[ -z "$second" ]]; then echo "Two GPU IDs are required"; exit 1; fi
    APPTAINERENV_CUDA_VISIBLE_DEVICES="$first" bash "$runner" -m scripts.rotation_supervised_lewm.collect --output "$out" --shard 0 > "$out/collect-0-$SLURM_JOB_ID.log" 2>&1 &
    p0=$!
    APPTAINERENV_CUDA_VISIBLE_DEVICES="$second" bash "$runner" -m scripts.rotation_supervised_lewm.collect --output "$out" --shard 1 > "$out/collect-1-$SLURM_JOB_ID.log" 2>&1 &
    p1=$!
    status=0
    wait "$p0" || status=$?
    wait "$p1" || status=$?
    exit "$status"
fi
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
for stage in offline planning; do
    if [[ -s "$out/complete.json" ]]; then exit 0; fi
    if [[ "$stage" == offline && -s "$out/offline-complete.json" ]]; then continue; fi
    status=0
    bash "$runner" -m scripts.rotation_supervised_lewm.campaign "$stage" --output "$out" || status=$?
    if [[ "$status" == 75 ]]; then scontrol requeue "$SLURM_JOB_ID"; exit 0; fi
    if [[ "$status" != 0 ]]; then exit "$status"; fi
done
