#!/bin/bash
#SBATCH --job-name=pusht-fair-baselines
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
root="${1:?Provide the benchmark run root}"
output="${2:?Provide the baseline comparison output directory}"
mkdir -p "$output"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy MPLCONFIGDIR="$output/.matplotlib"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$output/gpu-$SLURM_JOB_ID.csv"
nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used --format=csv -l 30 > "$output/utilization-$SLURM_JOB_ID.csv" &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true' EXIT
printf '%s\n' "$SLURM_JOB_ID" >> "$output/slurm-jobs.txt"
python="$PUSHT_RUNTIME/.venv/bin/python"
args=(--runtime "$PUSHT_RUNTIME" --source "$PUSHT_DATA/pusht_expert_train.h5" --root "$root")
launch=("$python" -m torch.distributed.run --standalone --nproc-per-node=2 --module benchmarks.tactile_pusht.fair_baselines)
if [[ ! -f "$output/smoke-passed" ]]; then
    "${launch[@]}" "${args[@]}" --output "$output/smoke" --smoke
    date -Is > "$output/smoke-passed"
fi
"${launch[@]}" "${args[@]}" --output "$output"
