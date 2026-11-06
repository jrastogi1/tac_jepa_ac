#!/usr/bin/env bash
#SBATCH --job-name=measured-contact-head
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=logs/measured-contact-head-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
for contact_seed in 1 2 3; do
 bash scripts/sim_python.sh scripts/train_supervised_diagnostics.py event --contact-data --seed "$contact_seed" --updates 3000
done
