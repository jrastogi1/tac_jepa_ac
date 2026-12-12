#!/usr/bin/env bash
#SBATCH --job-name=lewm-diagnose
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/lewm-diagnose-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
array=${1:?Pass the completed training array ID}
mapfile -t ids < <(sacct -j "$array" -nX -P --format=JobID,JobIDRaw,State |
    awk -F'|' -v array="$array" '$1 ~ ("^"array"_[0-9]+$") && $3 == "COMPLETED" {print $2}')
[[ ${#ids[@]} == 4 ]]
for id in "${ids[@]}"; do
    run="runs/lewm-train-$id"
    .venv/bin/python scripts/diagnose_lewm.py "$run/best-lewm.pt" runs/lewm-expert-8489952 \
        --horizons 5 10 --output "$run/opening-candidates.json"
done
