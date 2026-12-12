#!/usr/bin/env bash
# Invoked by the production batch shell while the simulator trains.
set -euo pipefail
output=$1
root=$(dirname "$output")
while [[ ! -e "$output/complete.json" ]]; do
  for updates in 500 1000 1250 2500 3750 5000 6250 7500 8750 10000 11250 12500 13750 15000 16250 17500 18750; do
    printf -v checkpoint '%s/checkpoints/update-%05d.pt' "$output" "$updates"
    [[ -s "$checkpoint" ]] || continue
    protocol=fixed
    repeats=16
    case "$updates" in 1250|3750|6250|8750|11250|13750|16250|18750) repeats=8 ;; esac
    for protocol in fixed native; do
      [[ "$repeats" == 16 || "$protocol" == fixed ]] || continue
      marker="$root/submitted-$protocol-$updates.txt"
      [[ ! -e "$marker" ]] || continue
      args=(--checkpoint "$checkpoint" --protocol "$protocol" --repeats "$repeats"
            --output "$root/eval-$protocol-$updates")
      if job=$(sbatch --parsable --time=00:25:00 scripts/precision_stock_ppo/evaluate.sbatch --plot-root "$root" "${args[@]}"); then
        printf '%s\n' "$job" > "$marker"
      fi
    done
  done
  sleep 90
done
