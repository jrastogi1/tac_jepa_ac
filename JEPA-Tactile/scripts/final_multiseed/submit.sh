#!/bin/bash
set -euo pipefail
root="${1:?historical runs root}"
out="${2:?campaign directory}"
gates="${3:-}"
mkdir -p "$out/logs"
if [[ ! -s "$out/provenance.json" || ! -s "$out/graph.json" || ! -d "$out/source" ]]; then
    echo "The campaign snapshot, provenance lock, or graph is missing" >&2
    exit 1
fi
source="$out/source/scripts/final_multiseed"
dependencies=()
if [[ -n "$gates" ]]; then dependencies=(--dependency="afterok:$gates"); fi
worker="$(sbatch --parsable "${dependencies[@]}" --kill-on-invalid-dep=yes --output="$out/logs/worker-%j.log" "$source/worker.sbatch" "$root" "$out")"
worker="${worker%%;*}"
printf '%s\n' "worker=$worker" | tee -a "$out/slurm-jobs.txt"
report="$(sbatch --parsable --dependency="afterany:$worker" --output="$out/logs/report-%j.log" "$source/report.sbatch" "$root" "$out")"
printf '%s\n' "report=${report%%;*}" | tee -a "$out/slurm-jobs.txt"
