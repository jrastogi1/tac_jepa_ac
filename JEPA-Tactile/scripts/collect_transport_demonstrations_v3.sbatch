#!/usr/bin/env bash
#SBATCH --job-name=bc-transport-teacher
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/bc-transport-teacher-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/sim_python.sh scripts/collect_transport_demonstrations.py --output data/bc-transport-v3 --attempts 2 --carry-drop .08 --follow-azimuth --publish-successes data/bc-transport-v2/accepted
