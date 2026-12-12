#!/usr/bin/env bash
#SBATCH --job-name=jepa-terminal-replicate
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:30:00
#SBATCH --array=1-3%2
#SBATCH --output=logs/autoresearch-terminal-replication-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
reorient_seed="${SLURM_ARRAY_TASK_ID:?}"
for reorient_arm in window window-residual terminal terminal-residual terminal-residual-shuffled; do
  reorient_options=(--target window)
  case "$reorient_arm" in
    window-residual) reorient_options+=(--residual) ;;
    terminal) reorient_options=(--target terminal) ;;
    terminal-residual) reorient_options=(--target terminal --residual) ;;
    terminal-residual-shuffled) reorient_options=(--target terminal --residual --shuffle) ;;
  esac
  bash scripts/sim_python.sh scripts/autoresearch_terminal_jepa.py \
    --output "runs/autoresearch-v1/replication/seed-$reorient_seed/$reorient_arm" \
    --seed "$reorient_seed" --device cuda:0 "${reorient_options[@]}"
done
