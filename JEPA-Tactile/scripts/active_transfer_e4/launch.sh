#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=runs/active-tactile-distillation/e4-explore-then-manipulate
mkdir -p "$out/logs"
(
    flock -n 9
    if [[ -s "$out/complete.json" ]]; then
        cat "$out/complete.json"
        exit 0
    fi
    if [[ -s "$out/jobs.txt" ]]; then
        prior=$(tail -n 1 "$out/jobs.txt")
        if [[ -n "$(squeue -j "$prior" -h -o '%i')" ]]; then
            printf 'Already scheduled as %s\n' "$prior"
            exit 0
        fi
    fi
    job=$(sbatch --parsable --partition=tron --account=nexus --qos=default --gres=gpu:rtxa4000:1 \
        --cpus-per-task=4 --mem=28G --time=150 --job-name=e4-transfer --output="$out/logs/slurm-%j.log" \
        scripts/active_transfer_e4/job.sh)
    printf '%s\n' "${job%%;*}" | tee -a "$out/jobs.txt"
) 9>"$out/submit.lock"
