#!/bin/bash
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --mem=28G
#SBATCH --time=1-00:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?}"
arm="${2:?}"
mode="${3:?}"
end="${4:?}"
rep=/fs/nexus-scratch/shane10j/multimodal-representation-qualification
export APPTAINER_BINDPATH="$root:$root,$rep:$rep"
case "$arm" in
    S0) out="$root/S0_PPO_SINGLE" ;;
    J1) out="$root/J1_PPO_DDP2" ;;
esac
if [[ "$mode" = train && "$end" != 160 ]]; then
  if [[ ! -e "$root/continue-$end" ]]; then exit 0; fi
fi
if [[ "$mode" = development && "$end" != 160 && ! -e "$root/continue-$end" ]]; then exit 0; fi
if [[ "$mode" = train && "$arm" = J1 ]]; then
  export CONTROL_WORLD=2
  srun --ntasks=2 --cpus-per-task=2 --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 bash scripts/full_vision_control/worker.sh "$arm" "$out" "$mode" --end "$end"
else
  export CONTROL_WORLD=1
  bash scripts/full_vision_control/worker.sh "$arm" "$out" "$mode" --end "$end"
fi
case "$mode" in
 train) test -s "$out/stage-$end-trained.json" ;;
 development) test -s "$out/stage-$end-evaluated.json" ;;
 locked) test -s "$out/locked/selected.json" ;;
 privileged) test -s "$out/locked/privileged.json" ;;
esac
