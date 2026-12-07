#!/usr/bin/env bash
#SBATCH --job-name=rotation-skill
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=high
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=05:30:00
#SBATCH --output=logs/rotation-skill-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
hosts=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR="${hosts%%$'\n'*}"
export MASTER_PORT=$((18000+SLURM_JOB_ID%20000))
srun --kill-on-bad-exit=1 --label bash -c '
    set -euo pipefail
    work=".cache/rotation-skill-$SLURM_JOB_ID-$SLURM_PROCID"
    mkdir -p "$work"
    export APPTAINERENV_TMPDIR="/workspace/$work"
    export APPTAINERENV_RANK="$SLURM_PROCID"
    export APPTAINERENV_WORLD_SIZE="$SLURM_NTASKS"
    export APPTAINERENV_MASTER_ADDR="$MASTER_ADDR"
    export APPTAINERENV_MASTER_PORT="$MASTER_PORT"
    export APPTAINERENV_NCCL_IB_DISABLE=1
    bash scripts/sim_python.sh scripts/train_rotation_skill.py --output "runs/rotation-skill-$SLURM_JOB_ID" "$@"
' skill "$@"
