#!/bin/bash
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
MPLCONFIGDIR=$(mktemp -d /tmp/ap-teacher-matplotlib-XXXXXX)
export MPLCONFIGDIR
trap 'rm -rf -- "$MPLCONFIGDIR"' EXIT
.venv/bin/python -m scripts.ap_teacher.campaign report --output "${1:?}"
test -s "$1/campaign-complete.json"
