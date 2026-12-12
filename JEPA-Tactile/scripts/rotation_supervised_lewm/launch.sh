#!/bin/bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
out="${1:-/fs/nexus-scratch/shane10j/rotation-supervised-lewm}"
mkdir -p "$out" runs/rotation_supervised_lewm
out=$(realpath "$out")
submit=scripts/rotation_supervised_lewm/job.sbatch
(
    flock -n 9
    if [[ -s "$out/complete.json" ]]; then cat "$out/complete.json"; exit 0; fi
    active() { squeue -h -j "$1" -o %i 2>/dev/null | rg -qx "$1"; }
    queue() {
        local key=$1 job
        shift
        job=$(sbatch --parsable -J "r-lewm-$key" -o "$out/slurm-$key-%j.log" "$@" "$submit" "$out" "$key")
        job=${job%%;*}
        printf '%s\n' "$job" > "$out/$key-job-id.pending"
        mv "$out/$key-job-id.pending" "$out/$key-job-id"
        printf '%s\t%s\n' "$key" "$job" >> runs/rotation_supervised_lewm/jobs.tsv
        echo "$job"
    }
    dependency=()
    if [[ ! -s "$out/diverse/shard-0-complete.json" || ! -s "$out/diverse/shard-1-complete.json" ]]; then
        if [[ -s "$out/collection-job-id" ]] && active "$(<"$out/collection-job-id")"; then
            collector=$(<"$out/collection-job-id")
        elif [[ -s "$out/collect-job-id" ]] && active "$(<"$out/collect-job-id")"; then
            collector=$(<"$out/collect-job-id")
        else
            collector=$(queue collect)
        fi
        dependency=(--kill-on-invalid-dep=yes --dependency="afterok:$collector")
        echo "Collection $collector"
    fi
    if [[ -s "$out/train-job-id" ]] && active "$(<"$out/train-job-id")"; then
        echo "Training $(<"$out/train-job-id") already scheduled"
    else
        job=$(queue train "${dependency[@]}")
        echo "Training $job"
    fi
) 9>"$out/launch.lock"
