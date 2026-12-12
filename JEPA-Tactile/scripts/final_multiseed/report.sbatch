#!/bin/bash
#SBATCH --job-name=pusht-multiseed-report
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=high
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:35:00
set -euo pipefail
export JEPA_TACTILE_ROOT="${JEPA_TACTILE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "${2:?}/source"
export MPLCONFIGDIR="$2/.matplotlib" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
"${JEPA_TACTILE_ROOT}/data/tactile-pusht-lewam/transfer/bin/python" -u -m scripts.final_multiseed.report "$1" "$2"
