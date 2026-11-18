#!/usr/bin/env bash
#SBATCH --job-name=tactile-data-audit
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/data-finalize-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from JEPA-Tactile}"
.venv-jai/bin/python scripts/prepare_training_dataset.py audit
.venv-jai/bin/python scripts/prepare_training_dataset.py fusion-view
.venv-jai/bin/python scripts/validate_training_data.py
