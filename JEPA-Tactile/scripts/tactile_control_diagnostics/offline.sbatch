#!/usr/bin/env bash
#SBATCH --job-name=tactile-state-offline
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=06:00:00
#SBATCH --output=logs/tactile-state-offline-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
program=$1
shift
work=".cache/tactile-state-offline-$SLURM_JOB_ID"
mkdir -p "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
export APPTAINERENV_SLURM_ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
case "$program" in
 matrix) file=scripts/tactile_control_diagnostics/offline_matrix.py ;;
 clone) file=scripts/tactile_control_diagnostics/clone.py ;;
 estimator) file=scripts/tactile_state_estimation/estimator.py ;;
 jepa) file=scripts/tactile_jepa_estimation/pretrain.py ;;
 *) exit 2 ;;
esac
exec bash scripts/tactile_control_diagnostics/sim_isolated.sh "$file" "$@"
