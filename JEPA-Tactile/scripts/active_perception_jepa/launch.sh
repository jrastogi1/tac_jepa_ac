#!/bin/bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
out="${1:-/fs/nexus-scratch/shane10j/active-perception-jepa}"
mkdir -p "$out" runs/active_perception_jepa
(
    flock -n 9
    if [[ -s "$out/audit-complete.json" ]]; then cat "$out/audit-complete.json"; exit; fi
    if [[ -s "$out/teacher-job-id" ]]; then
        prior=$(<"$out/teacher-job-id")
        if squeue -h -j "$prior" -o %i 2>/dev/null | rg -q '[0-9]'; then
            echo "Teacher audit $prior already scheduled"; exit
        fi
    fi
    job=$(sbatch --parsable -J ap-jepa-teacher --array=0-2%3 --output="$out/slurm-teacher-%A_%a.log" scripts/active_perception_jepa/job.sbatch "$out")
    job=${job%%;*}
    printf '%s\n' "$job" > "$out/teacher-job-id"
    summary=$(sbatch --parsable -J ap-jepa-gate -p tron -A nexus --qos=default -c 2 --mem=8G -t 00:05:00 --dependency="afterok:$job" --kill-on-invalid-dep=yes --output="$out/slurm-gate-%j.log" --wrap=".venv/bin/python -m scripts.active_perception_jepa.teacher finalize --output '$out'")
    printf 'teacher\t%s\t%s\ngate\t%s\t%s\n' "$job" "$out" "${summary%%;*}" "$out" >> runs/active_perception_jepa/jobs.tsv
    echo "Teacher $job; gate $summary"
) 9>"$out/launch.lock"
