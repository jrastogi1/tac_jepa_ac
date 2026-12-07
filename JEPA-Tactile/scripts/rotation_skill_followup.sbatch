#!/usr/bin/env bash
#SBATCH --job-name=rotation-followup
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=05:00:00
#SBATCH --output=logs/rotation-followup-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
work=".cache/rotation-followup-$SLURM_JOB_ID"
mkdir -p "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
mode=${1:?pass a follow-up mode}
shift
if [[ $mode == train ]]; then
    bash scripts/sim_python.sh scripts/train_rotation_skill.py --output "runs/rotation-followup-$SLURM_JOB_ID" "$@"
else
    bash scripts/sim_python.sh scripts/rotation_skill_diagnostics.py "$mode" --output "runs/rotation-followup-$SLURM_JOB_ID" "$@"
fi
