#!/bin/bash
#SBATCH --job-name=lewam-cdagger-27k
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
prior="$root/lewam-curriculum-dagger-17k"
out="$root/lewam-curriculum-dagger-27k"
python=/cmlscratch/shane10j/data/tactile-pusht-lewam/transfer/bin/python
module=benchmarks.tactile_lewam.curriculum_dagger
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy MPLCONFIGDIR="$out/.matplotlib"
mkdir -p "$out"/{logs,.matplotlib,source}
cp benchmarks/tactile_lewam/{curriculum_dagger.py,curriculum_dagger_report.py,curriculum_dagger_27k.sbatch} "$out/source/"
dataset="$root/lewam-curriculum-dagger-12k/dataset"
if [[ ! -L "$out/dataset" ]]; then ln -s "$dataset" "$out/dataset"; fi
[[ "$(readlink "$out/dataset")" == "$dataset" ]]
printf '%s\n' "$SLURM_JOB_ID" >> "$out/logs/slurm-jobs.txt"
IFS=, read -r -a gpu <<< "${CUDA_VISIBLE_DEVICES:?}"
[[ ${#gpu[@]} == 4 ]]
if [[ ! -f "$out/checkpoints/step-27000.pt" ]]; then
    "$python" -u -m torch.distributed.run --standalone --nproc_per_node 4 \
        --module "$module" train "$root" "$out" --stage 5 \
        --resume-from "$prior/checkpoints/step-17000.pt" --stop-step 27000
fi
evaluate() {
    local bank="$1" mode="$2" device="$3"
    CUDA_VISIBLE_DEVICES="$device" "$python" -u -m "$module" evaluate "$root" "$out" \
        --bank "$bank" --mode "$mode" --eval-step 27000 \
        > "$out/logs/eval-$bank-$mode-$SLURM_JOB_ID.log" 2>&1
}
evaluate expert grad "${gpu[0]}" & a=$!
evaluate ood grad "${gpu[1]}" & b=$!
( evaluate expert best_of_k "${gpu[2]}" && evaluate expert direct "${gpu[2]}" ) & c=$!
( evaluate ood best_of_k "${gpu[3]}" && evaluate ood direct "${gpu[3]}" ) & d=$!
status=0
for pid in "$a" "$b" "$c" "$d"; do wait "$pid" || status=$?; done
if [[ "$status" != 0 ]]; then exit "$status"; fi
"$python" -u -m benchmarks.tactile_lewam.curriculum_dagger_report "$root" "$out" --compare-continuation "$prior"
