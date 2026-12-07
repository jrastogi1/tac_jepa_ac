#!/usr/bin/env bash
#SBATCH --job-name=lewm-recovery-fit
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/lewm-recovery-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
task=${SLURM_ARRAY_TASK_ID:?}
prior=runs/lewm-train-8505508
train=(--lewm-warm-start "$prior/best-lewm.pt"
       --lewm-recovery-training --lewm-predict-drop --lewm-plan-proposals
       --lewm-updates 600 --lewm-offline-rounds 24 --lewm-population 72 --lewm-iterations 3
       --lewm-interventions runs/lewm-interventions-8493045 runs/lewm-interventions-8498122
                            runs/lewm-interventions-8503755)
if (( task > 0 )); then
    train+=(--lewm-extra-experts "${1:?Pass the regrasp collection}" "${2:?Pass the settling collection}")
fi
if (( task >= 2 )); then
    train+=(--lewm-recovery-planning --lewm-controller servo)
fi
if (( task == 3 )); then
    train+=(--lewm-opening-horizon 10 --lewm-predict-steps 10)
fi
bash scripts/fit_lewm.sbatch "$prior/expert-manifest.json" runs/lewm-expert-8489952 "${train[@]}"
run="runs/lewm-train-${SLURM_JOB_ID:?}"
export APPTAINERENV_TMPDIR="/workspace/.cache/lewm-$SLURM_JOB_ID"
for mode in default no-drop-cost; do
    eval_args=()
    if [[ $mode == no-drop-cost ]]; then
        eval_args+=(--lewm-ignore-drop-risk)
    fi
    bash scripts/sim_python.sh scripts/train_mpc_scaffold.py \
        --output "$run/fresh-$mode" --evaluate-lewm "$run/best-lewm.pt" \
        --eval-split validation --eval-angles 15 -15 30 -30 45 -45 60 -60 90 -90 120 -120 150 -150 180 \
        --envs 96 --repeats 2 --seed 24117 "${eval_args[@]}"
done
