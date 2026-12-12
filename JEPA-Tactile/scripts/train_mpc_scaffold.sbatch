#!/usr/bin/env bash
#SBATCH --job-name=allegro-mpc-sac
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/mpc-scaffold-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
mkdir -p ".cache/mpc-scaffold-$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR="/workspace/.cache/mpc-scaffold-$SLURM_JOB_ID"
if [[ ${1:-} == --expanded ]]; then
    shift
    bank="runs/mpc-scaffold-grasps-$SLURM_JOB_ID"
    bash scripts/sim_python.sh scripts/reorientation_physics.py bootstrap \
        --output "$bank" --num-envs 4096 --seed 61120
    set -- --rich --extra-grasps "$bank/stable-grasps.pt" --envs 192 \
        --planner-width 32 --population 32 --demo-batches 8 --bc 4000 --sarsa 5000 \
        --anneal 18000 --online-batches 1200 --updates 160 --eval-interval 25 "$@"
fi
bash scripts/sim_python.sh scripts/train_mpc_scaffold.py --output "runs/mpc-scaffold-${SLURM_JOB_ID:?}" "$@"
