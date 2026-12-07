#!/usr/bin/env bash
#SBATCH --job-name=tactile-clip
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:30:00
#SBATCH --array=1-3%2
#SBATCH --output=logs/tactile-clip-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
seed=${SLURM_ARRAY_TASK_ID:?}
root="runs/contact-clip-${SLURM_ARRAY_JOB_ID:?}/seed-$seed"
work=".cache/contact-clip-${SLURM_JOB_ID:?}"
mkdir -p "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
updates=750
iterations=100
data_args=()
bc_data=runs/autoresearch-v1/rotation-paths/train/counterfactuals.npz
if [[ $# == 2 ]]; then
    data_args=(--data "$1/data/transitions.npz" --index "$1/index/index.npz"
               --train-demonstrations "$2/merged/counterfactuals.npz")
    bc_data="$2/merged/counterfactuals.npz"
    updates=1500
    iterations=200
fi
arms=(clip endpoint_long endpoint_short reconstruct random)
for arm in "${arms[@]}"; do
    prior="$root/pretrain/$arm"
    bash scripts/sim_python.sh scripts/autoresearch_contact_jepa.py \
        --clip-study --arm "$arm" --seed "$seed" --output "$prior" \
        --updates "$updates" --bc-updates "$updates" "${data_args[@]}"
    bash scripts/sim_python.sh scripts/autoresearch_contact_jepa_ppo.py \
        --output "$root/online/$arm" --pretrained-actor "$prior/actor.pt" \
        --encoder "$prior/encoder.pt" --seed "$seed" --iterations "$iterations" --num-envs 128 \
        --jepa-weight 0 --decision-interval 5 --bc-anchor 1.0 --warm-log-std -1.8 \
        --bc-data "$bc_data"
done
bash scripts/sim_python.sh scripts/evaluate_contact_jepa_online.py \
    --run "$root/online" --output "$root/sensors" --seed "$seed" --arms "${arms[@]}" --iterations "$iterations"
for friction in .6 1.4; do
    bash scripts/sim_python.sh scripts/evaluate_contact_jepa_friction.py \
        --run "$root/online" --output "$root/friction-$friction" --seed "$seed" \
        --friction "$friction" --arms "${arms[@]}" --iterations "$iterations"
done
