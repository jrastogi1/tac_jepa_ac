#!/usr/bin/env bash
#SBATCH --job-name=lewm-verified-recovery
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/lewm-mpc-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?run directory}"
if [[ -f "$root/train/completion.json" ]]; then
    echo "The primary LeWM run has completed evaluation."
    exit 0
fi
checkpoint=()
if [[ -f "$root/train/latest.pt" ]]; then
    checkpoint=(--bootstrap-init "$root/train/latest.pt")
elif [[ -f "$root/train/expert-bootstrap.pt" ]]; then
    checkpoint=(--bootstrap-init "$root/train/expert-bootstrap.pt")
fi
bash scripts/jai_gpu_python.sh scripts/train_visual_lewm_mpc.py --mode vision-tactile \
    --replay runs/lewm-visual-mpc-v1/replay --expert-replay "$root/replay" \
    --init runs/lewm-vision-v1/vision-tactile/world-best.pt --out "$root/train-recovery" "${checkpoint[@]}"
