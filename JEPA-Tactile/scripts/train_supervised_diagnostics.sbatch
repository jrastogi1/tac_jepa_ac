#!/usr/bin/env bash
#SBATCH --job-name=supervised-diagnostic
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/supervised-diagnostic-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
diagnostic_mode=${1:?}
for diagnostic_seed in 1 2 3; do
 bash scripts/sim_python.sh scripts/train_supervised_diagnostics.py "$diagnostic_mode" --seed "$diagnostic_seed" --updates 3000
done
