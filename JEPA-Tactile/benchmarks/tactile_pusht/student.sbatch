#!/bin/bash
#SBATCH --job-name=pusht-student
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=3-00:00:00
set -euo pipefail
export PUSHT_RUNTIME="${PUSHT_RUNTIME:-${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht}"
export PUSHT_DATA="${PUSHT_DATA:-${SLURM_SUBMIT_DIR:-$PWD}/data}"
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?Pass the absolute experiment directory}"
runtime="${PUSHT_RUNTIME:?Set PUSHT_RUNTIME}"
data="${PUSHT_DATA:?Set PUSHT_DATA}/pusht_expert_train.h5"
shift
variants=("$@")
variant="${variants[${SLURM_ARRAY_TASK_ID:-0}]:?Pass at least one student variant}"
python="$runtime/.venv/bin/python"
teacher="$root/teacher-joint/best.pt"
seed="${PUSHT_TRAIN_SEED:-42}"
export SDL_VIDEODRIVER=dummy OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MPLCONFIGDIR="$root/.matplotlib"
args=()
goal=()
mode=blind
case "$variant" in
    scratch) goal=(--goal self);;
    blind-self) args=(--initialize "$teacher"); goal=(--goal self);;
    proprio) mode=proprio; args=(--initialize "$teacher" --teacher "$teacher");;
    tactile) mode=tactile; args=(--initialize "$teacher" --teacher "$teacher");;
    *) args=(--initialize "$teacher" --teacher "$teacher");;
esac
where="$root/$variant-$seed"
"$python" -u -m benchmarks.tactile_pusht.train "$variant" --runtime "$runtime" \
    --replay "$root/replay" --gate "$root/student-gate.json" --seed "$seed" \
    --output "$where" "${args[@]}"
evaluation=(--runtime "$runtime" --source "$data" --replay "$root/replay" --split "$root/splits.json")
for split in validation test; do
    ref=(--teacher "$teacher")
    if [[ "${#goal[@]}" != 0 ]]; then ref=(); fi
    "$python" -u -m benchmarks.tactile_pusht.evaluate "$mode" "${evaluation[@]}" \
        --protocol "$split" --checkpoint "$where/best.pt" "${ref[@]}" "${goal[@]}" --output "$where/$split"
done
"$python" -u -m benchmarks.tactile_pusht.diagnose "${evaluation[@]}" \
    --checkpoint "$where/best.pt" --teacher "$teacher" --output "$where/diagnostics.json"
