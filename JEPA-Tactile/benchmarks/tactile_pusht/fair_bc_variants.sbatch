#!/bin/bash
#SBATCH --job-name=pusht-fair-bc
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa4000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=2-00:00:00
set -euo pipefail
export PUSHT_RUNTIME="${PUSHT_RUNTIME:-${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht}"
export PUSHT_DATA="${PUSHT_DATA:-${SLURM_SUBMIT_DIR:-$PWD}/data}"
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?Run root}"
out="$root/fair-bc-variants"
mkdir -p "$out"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy MPLCONFIGDIR="$out/.matplotlib"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$out/gpu-$SLURM_JOB_ID.csv"
nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used --format=csv -l 10 > "$out/utilization-$SLURM_JOB_ID.csv" &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true; date -Is > "$out/job-$SLURM_JOB_ID-end.txt"' EXIT
printf '%s\n' "$SLURM_JOB_ID" >> "$out/slurm-jobs.txt"
date -Is > "$out/job-$SLURM_JOB_ID-start.txt"
launch=("${PUSHT_RUNTIME:?}/.venv/bin/python" -m torch.distributed.run --standalone --nproc-per-node=2
        --module benchmarks.tactile_pusht.fair_bc_variants --runtime "$PUSHT_RUNTIME"
        --source "${PUSHT_DATA:?}/pusht_expert_train.h5" --root "$root")
if [[ ! -f "$out/smoke-passed" ]]; then
    "${launch[@]}" --output "$out/smoke" --smoke
    date -Is > "$out/smoke-passed"
fi
"${launch[@]}" --output "$out"
