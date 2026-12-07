#!/bin/bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
output=${1:-/fs/nexus-scratch/shane10j/progressive-masking-lewm}
if [[ $# -gt 0 ]]; then
    shift
fi
mkdir -p "$output"
output="$(realpath "$output")"
mkdir -p runs/progressive-masking-lewm
(
    flock -n 9
    if [[ -s "$output/job-id" ]]; then
        prior=$(<"$output/job-id")
        live=$(squeue --me --jobs="$prior" --noheader --format=%i 2>/dev/null || true)
        if [[ -n "$live" ]]; then
            printf 'Already scheduled as %s\n' "$prior"
            exit 0
        fi
    fi
    if [[ -s "$output/complete.json" ]]; then
        cat "$output/complete.json"
        exit 0
    fi
    resources=()
    if [[ "${PM_LEWM_GPU_COUNT:-1}" = 2 ]]; then
        resources=(--qos=medium --gres=gpu:rtxa4000:2 --cpus-per-task=8 --mem=56G --time=2-00:00:00)
    fi
    job=$(sbatch --parsable "${resources[@]}" --output="$output/slurm-%j.log" scripts/progressive_masking_lewm/job.sbatch "$output" "$@")
    printf '%s\n' "${job%%;*}" > "$output/job-id.pending"
    mv "$output/job-id.pending" "$output/job-id"
    printf '%s\t%s\n' "${job%%;*}" "$output" >> runs/progressive-masking-lewm/jobs.tsv
    printf 'Submitted %s. Artifacts at %s\n' "$job" "$output"
) 9>"$output/submit.lock"
