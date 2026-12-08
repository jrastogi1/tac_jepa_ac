#!/bin/bash
#SBATCH --job-name=thesis-contact-ood
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa4000:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -euo pipefail
cd /cmlscratch/shane10j/WorldModels/JEPA-Tactile
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy
out=/cmlscratch/shane10j/WorldModels/JEPA-Tactile/runs/tactile-pusht/thesis-contact-ood-2026-12-07
mkdir -p "$out/logs"
python=/cmlscratch/shane10j/data/tactile-pusht-lewam/transfer/bin/python
IFS=, read -r -a gpu <<< "${CUDA_VISIBLE_DEVICES:?}"
[[ ${#gpu[@]} == 4 ]]
pids=()
for i in 0 1 2 3; do
 CUDA_VISIBLE_DEVICES="${gpu[$i]}" "$python" -u /cmlscratch/shane10j/thesis-figures/scripts/evaluate_contact_ood.py --worker "$i" > "$out/logs/worker-$i-$SLURM_JOB_ID.log" 2>&1 &
 pids+=("$!")
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit "$status"
