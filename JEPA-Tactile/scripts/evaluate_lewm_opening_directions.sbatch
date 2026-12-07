#!/usr/bin/env bash
#SBATCH --job-name=lewm-opening-direction
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=logs/lewm-opening-direction-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
checkpoint=${1:?Pass the frozen selected checkpoint}
root="runs/lewm-opening-direction-$SLURM_JOB_ID"
work=".cache/lewm-$SLURM_JOB_ID"
mkdir -p "$root" "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
for variant in canonical antipodal; do
    args=()
    if [[ $variant == antipodal ]]; then
        args+=(--lewm-antipodal-seeds)
    fi
    bash scripts/sim_python.sh scripts/train_mpc_scaffold.py --output "$root/$variant" \
        --evaluate-lewm "$checkpoint" --eval-split validation \
        --eval-angles 165 -165 170 -170 175 -175 180 --repeats 2 --envs 96 --seed 55119 "${args[@]}"
done
