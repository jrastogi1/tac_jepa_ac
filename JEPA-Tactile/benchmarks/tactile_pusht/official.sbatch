#!/bin/bash
#SBATCH --job-name=pusht-official
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
bash benchmarks/tactile_pusht/official.sh "$@"
