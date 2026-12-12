#!/bin/bash
set -euo pipefail
root="${1:?}"
j="${2:?}"
s="${3:?}"
submit() {
  local name="$1" id
  shift
  id=$(sbatch --parsable -J "$name" -o "$root/logs/%x-%j.out" -e "$root/logs/%x-%j.err" "$@")
  id="${id%%;*}"
  echo "$name $id" >> "$root/jobs.txt"
  echo "$id"
}
gpu() {
  local name="$1" dep="$2" arm="$3" mode="$4" end="$5"
  local count=1 cpus=4 qos=default
  if [[ "$arm" = J1 && "$mode" = train ]]; then count=2; cpus=2; qos=medium; fi
  submit "$name" --dependency="afterok:$dep" --qos="$qos" --gres=gpu:rtxa4000:"$count" --ntasks="$count" --cpus-per-task="$cpus" scripts/full_vision_control/job.sbatch "$root" "$arm" "$mode" "$end"
}
cpu() {
  local name="$1" dep="$2"
  shift 2
  submit "$name" --dependency="afterok:$dep" scripts/full_vision_control/report.sbatch "$root" "$@"
}
for stage in 160 320 640; do
  if [[ "$stage" != 160 ]]; then
    j=$(gpu "fv-j1-train-$stage" "$g" J1 train "$stage")
    s=$(gpu "fv-s0-train-$stage" "$g" S0 train "$stage")
  fi
  a=$(gpu "fv-j1-dev-$stage" "$j" J1 development "$stage")
  b=$(gpu "fv-s0-dev-$stage" "$s" S0 development "$stage")
  if [[ "$stage" != 640 ]]; then
    g=$(cpu "fv-gate-$stage" "$a:$b" gate --end "$stage")
  fi
done
select_id=$(cpu fv-select "$a:$b" select)
a=$(gpu fv-j1-locked "$select_id" J1 locked 640)
b=$(gpu fv-s0-locked "$select_id" S0 locked 640)
c=$(gpu fv-privileged-locked "$select_id" S0 privileged 640)
cpu fv-report "$a:$b:$c" report
