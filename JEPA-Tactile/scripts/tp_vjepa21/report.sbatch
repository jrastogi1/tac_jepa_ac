#!/bin/bash
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:35:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl-tpvjepa-${SLURM_JOB_ID:?}"
.venv/bin/python -m scripts.tp_vjepa21.report "${1:?}"
test -s "$1/complete.json"
