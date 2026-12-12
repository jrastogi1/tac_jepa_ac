#!/bin/bash
#SBATCH --job-name=lewam-cdagger-17k
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa4000:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?}"
out="$root/lewam-curriculum-dagger-17k"
original="$root/lewam-curriculum-dagger-12k"
python=${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht-lewam/transfer/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy MPLCONFIGDIR="$out/.matplotlib"
mkdir -p "$out"/{logs,.matplotlib}
if [[ ! -L "$out/dataset" ]]; then
    ln -sr "$original/dataset" "$out/dataset"
fi
printf '%s\n' "$SLURM_JOB_ID" >> "$out/logs/slurm-jobs.txt"
"$python" -u -m torch.distributed.run --standalone --nproc_per_node 4 \
    --module benchmarks.tactile_lewam.curriculum_dagger train "$root" "$out" --stage 5 \
    --resume-from "$original/checkpoints/step-12000.pt" --stop-step 17000
test -f "$out/checkpoints/step-17000.pt"
