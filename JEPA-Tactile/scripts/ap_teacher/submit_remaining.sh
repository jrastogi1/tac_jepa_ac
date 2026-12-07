#!/bin/bash
set -euo pipefail
out="${1:?}"
first="${2:?}"
job=scripts/ap_teacher/job.sbatch
res=$(sbatch --parsable --dependency="afterok:$first" --job-name=ap-teacher-integrate --time=03:00:00 \
    --output="$out/logs/%x-%j.out" --error="$out/logs/%x-%j.err" "$job" "$out" integrate)
integrate="${res%%;*}"
echo "Integration $integrate" | tee -a "$out/submission-ledger.txt"
res=$(sbatch --parsable --dependency="afterok:$integrate" --array=0-2 --job-name=ap-teacher-final \
    --output="$out/logs/%x-%A_%a.out" --error="$out/logs/%x-%A_%a.err" "$job" "$out" final)
final="${res%%;*}"
echo "Final offline and live evaluation $final" | tee -a "$out/submission-ledger.txt"
res=$(sbatch --parsable --dependency="afterok:$final" --job-name=ap-teacher-report \
    --output="$out/logs/%x-%j.out" --error="$out/logs/%x-%j.err" scripts/ap_teacher/report.sbatch "$out")
echo "Report ${res%%;*}" | tee -a "$out/submission-ledger.txt"
