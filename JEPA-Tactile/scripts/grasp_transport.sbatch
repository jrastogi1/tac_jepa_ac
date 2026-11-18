#!/usr/bin/env bash
#SBATCH --job-name=jepa-grasp-check
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=logs/grasp-check-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the JEPA-Tactile project root}"
.venv-jai/bin/python scripts/validate_manipulation_contract.py
timeout 240 bash scripts/sim_python.sh scripts/validate_grasp_transport.py
timeout 240 bash scripts/sim_python.sh scripts/run_grasp_transport.py --steps 30
