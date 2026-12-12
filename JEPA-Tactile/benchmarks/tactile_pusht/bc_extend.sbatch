#!/bin/bash
#SBATCH --job-name=pusht-bc17k
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy
python=${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht/.venv/bin/python
"$python" -u -m benchmarks.tactile_pusht.bc_extend train
"$python" -u -m benchmarks.tactile_pusht.bc_extend evaluate
"$python" -u -m benchmarks.tactile_pusht.bc_extend report
