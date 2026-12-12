#!/bin/bash
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=05:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?}"
arm="${2:?}"
test -s "$root/cleanup.json"
bash scripts/e2e_dactyl/worker.sh "$root" "$arm" train --end 10
test -s "$root/$arm/gradient-check.json"
test -s "$root/$arm/trained-10.json"
