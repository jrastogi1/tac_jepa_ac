#!/usr/bin/env bash
#SBATCH --job-name=tactile-precision
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=04:00:00
#SBATCH --output=logs/tactile-precision-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
mode=$1
shift
work=".cache/tactile-precision-$SLURM_JOB_ID"
mkdir -p "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
case "$mode" in
  pretrain|fit) bash scripts/sim_python.sh scripts/tactile_precision_distillation/student.py "$mode" "$@" ;;
  asymmetric) bash scripts/sim_python.sh scripts/tactile_precision_distillation/asymmetric_ppo.py "$@" ;;
  probes) bash scripts/sim_python.sh scripts/tactile_precision_distillation/probes.py "$@" ;;
  *) echo "Unknown tactile mode $mode" >&2; exit 2 ;;
esac
