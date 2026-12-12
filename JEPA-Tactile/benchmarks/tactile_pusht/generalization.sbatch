#!/bin/bash
#SBATCH --job-name=pusht-generalization
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa4000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
set -euo pipefail
export PUSHT_RUNTIME="${PUSHT_RUNTIME:-${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht}"
export PUSHT_DATA="${PUSHT_DATA:-${SLURM_SUBMIT_DIR:-$PWD}/data}"
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?Provide the benchmark run root}"
out="${2:?Provide the generalization output directory}"
mode="${3:-primary}"
mkdir -p "$out"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy MPLCONFIGDIR="$out/.matplotlib"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$out/gpu-$SLURM_JOB_ID.csv"
printf '%s\n' "$SLURM_JOB_ID" >> "$out/slurm-jobs.txt"
date -Is > "$out/job-$SLURM_JOB_ID-start.txt"
trap 'date -Is > "$out/job-$SLURM_JOB_ID-end.txt"' EXIT
python="${PUSHT_RUNTIME:?}/.venv/bin/python"
args=(--runtime "$PUSHT_RUNTIME" --source "${PUSHT_DATA:?}/pusht_expert_train.h5" --root "$root" --manifests "$out/manifests")
launch=("$python" -m torch.distributed.run --standalone --nproc-per-node=2 --module benchmarks.tactile_pusht.generalization)
if [[ ! -f "$out/smoke-passed" ]]; then
    "${launch[@]}" "${args[@]}" --output "$out/smoke" --smoke
    date -Is > "$out/smoke-passed"
fi
if [[ "$mode" == extended ]]; then
    "${launch[@]}" "${args[@]}" --output "$out" --extended-only
else
    "${launch[@]}" "${args[@]}" --output "$out"
fi
