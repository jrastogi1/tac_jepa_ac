#!/bin/bash
#SBATCH --job-name=pusht-extended-4gpu
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa4000:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/cmlscratch/shane10j/WorldModels/JEPA-Tactile/runs/tactile-pusht/pusht-extended-training-dagger/logs/slurm-%j.out

set -euo pipefail
cd /cmlscratch/shane10j/WorldModels/JEPA-Tactile
export PYTHONPATH=/cmlscratch/shane10j/WorldModels/JEPA-Tactile
root="$PWD/runs/tactile-pusht"
out="$root/pusht-extended-training-dagger"
mkdir -p "$out"/{configs,checkpoints,dagger_data,logs,evaluations}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy MPLCONFIGDIR="$out/.matplotlib"
mkdir -p "$MPLCONFIGDIR"

IFS=, read -r g0 g1 g2 g3 <<< "${CUDA_VISIBLE_DEVICES:?}"
printf '%s\n' "$SLURM_JOB_ID" > "$out/job-id.txt"
printf '%s\n' "${CUDA_VISIBLE_DEVICES:?}" > "$out/configs/gpu-assignment.txt"

LEWAM_PY=/cmlscratch/shane10j/data/tactile-pusht-lewam/transfer/bin/python
FAST_PY=/cmlscratch/shane10j/data/tactile-pusht/.venv/bin/python

CUDA_VISIBLE_DEVICES="$g0" "$LEWAM_PY" -u -m benchmarks.tactile_lewam.extended_continuations \
    "$root" "$out" --task lewam-21k >"$out/logs/gpu0-lewam21k-$SLURM_JOB_ID.log" 2>&1 &
p0=$!

CUDA_VISIBLE_DEVICES="$g1" "$LEWAM_PY" -u -m benchmarks.tactile_lewam.extended_continuations \
    "$root" "$out" --task dagger-flow-26k >"$out/logs/gpu1-dagger-flow-$SLURM_JOB_ID.log" 2>&1 &
p1=$!

(
    CUDA_VISIBLE_DEVICES="$g2" "$FAST_PY" -u -m benchmarks.tactile_pusht.bc_26k \
        "$root" "$out"
    CUDA_VISIBLE_DEVICES="$g2" "$LEWAM_PY" -u -m benchmarks.tactile_pusht.deterministic_dagger \
        "$root" "$out"
) >"$out/logs/gpu2-bc26k-then-detdagger-$SLURM_JOB_ID.log" 2>&1 &
p2=$!

CUDA_VISIBLE_DEVICES="$g3" "$LEWAM_PY" -u -m benchmarks.tactile_lewam.extended_continuations \
    "$root" "$out" --task bc-flow-26k >"$out/logs/gpu3-bcflow26k-$SLURM_JOB_ID.log" 2>&1 &
p3=$!

status=0
wait "$p0" || status=$?
wait "$p1" || status=$?
wait "$p2" || status=$?
wait "$p3" || status=$?
exit "$status"
