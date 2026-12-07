#!/bin/bash
set -euo pipefail
root="${1:?}"
submit() {
 local tag="$1" id
 shift
 id=$(sbatch --parsable -J "dactyl-$tag" -o "$root/logs/%x-%j.out" -e "$root/logs/%x-%j.err" "$@")
 id="${id%%;*}"
 echo "$tag $id" >> "$root/jobs.txt"
 echo "$id"
}
s=$(submit smoke-S0 scripts/e2e_dactyl/smoke.sbatch "$root" S0)
j=$(submit smoke-J1 scripts/e2e_dactyl/smoke.sbatch "$root" J1)
a=$(submit production-S0 --dependency="afterok:$s:$j" scripts/e2e_dactyl/production.sbatch "$root" S0)
b=$(submit production-J1 --dependency="afterok:$s:$j" scripts/e2e_dactyl/production.sbatch "$root" J1)
r=$(submit report --dependency="afterok:$a:$b" scripts/e2e_dactyl/report.sbatch "$root")
echo "Smoke $s/$j production $a/$b report $r"
