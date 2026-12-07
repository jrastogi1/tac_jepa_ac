#!/usr/bin/env bash
set -euo pipefail
mode=$1
root=$2
if [[ "$mode" == continuation ]]; then
  milestones=(21000 22500 24000 25000)
  expanded=(22500 25000)
  final=25000
elif [[ "$mode" == cuboid ]]; then
  milestones=(800 2000 3800)
  expanded=()
  final=3800
elif [[ "$mode" == generalist ]]; then
  milestones=(1000 2500 5000 10000)
  expanded=()
  final=10000
else
  milestones=(2500 5000 7500 10000 12500 15000 17500 20000)
  expanded=(20000)
  final=20000
fi
while true; do
  for update in "${milestones[@]}"; do
    printf -v file '%s/training/checkpoints/update-%05d.pt' "$root" "$update"
    [[ -s "$file" ]] || continue
    dest="$root/update-$update"
    mkdir -p "$dest"
    if [[ "$mode" == cuboid || "$mode" == generalist ]]; then
      geometries=(target)
      if [[ "$mode" == generalist ]]; then
        geometries=(stock target target-volume-cube near-target small-cube large-cube wide long heldout-interpolation heldout-extrapolation)
      fi
      condition=()
      [[ "$root" != */conditioned ]] || condition+=(--condition)
      for geometry in "${geometries[@]}"; do
        marker="$dest/$geometry.job"
        [[ ! -s "$marker" ]] || continue
        flags=(--geometry "$geometry" --trace metrics --bank geometry "${condition[@]}")
        if id=$(sbatch --parsable --array=0-3%2 scripts/precision_ppo_followup/evaluate.sbatch             "$dest" "$file" "$update" D4 --label "$geometry" --repeats 4 "${flags[@]}"); then
          printf '%s\n' "$id" > "$marker"
        fi
        if [[ "$update" == "$final" ]] && id=$(sbatch --parsable --array=0-19%2             scripts/precision_ppo_followup/evaluate.sbatch "$dest" "$file" "$update" so3-geometry             --label "$geometry-so3" "${flags[@]}"); then
          printf '%s\n' "$id" > "$dest/$geometry-so3.job"
        fi
      done
      continue
    fi
    if [[ ! -s "$dest/fixed.job" ]]; then
      if id=$(sbatch --parsable --time=00:25:00 scripts/precision_stock_ppo/evaluate.sbatch \
          --checkpoint "$file" --output "$dest/fixed" --protocol fixed --repeats 16); then
        printf '%s\n' "$id" > "$dest/fixed.job"
      fi
    fi
    if [[ " ${expanded[*]} " == *" $update "* && ! -s "$dest/dense.job" ]]; then
      if id=$(sbatch --parsable --array=0-9%2 scripts/precision_ppo_followup/evaluate.sbatch \
          "$dest" "$file" "$update" D4); then
        printf '%s\n' "$id" > "$dest/dense.job"
      fi
    fi
    if [[ "$mode" == continuation && " ${expanded[*]} " == *" $update "* ]]; then
      for panel in D1 D2 D3; do
        marker="$dest/$panel.job"
        [[ ! -s "$marker" ]] || continue
        if id=$(sbatch --parsable --array=0-9%2 scripts/precision_ppo_followup/evaluate.sbatch             "$dest" "$file" "$update" "$panel" --trace metrics); then
          printf '%s\n' "$id" > "$marker"
        fi
      done
    fi
    if [[ "$update" == "$final" && ! -s "$dest/so3.job" ]]; then
      if id=$(sbatch --parsable --array=0-19%2 scripts/precision_ppo_followup/evaluate.sbatch \
          "$dest" "$file" "$update" so3 --trace metrics); then
        printf '%s\n' "$id" > "$dest/so3.job"
      fi
    fi
  done
  [[ "${3:-}" == --once || -s "$root/training/complete.json" ]] && break
  sleep 90
done
