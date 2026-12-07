#!/bin/bash
#SBATCH --job-name=rl-sensor-rollout
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?}"
shift
export APPTAINER_BINDPATH="$root:$root"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
export APPTAINERENV_OMP_NUM_THREADS=2
if [[ $# = 0 ]]; then
    set -- --output "$root/sensor-rollout" --prior "$root/absolute/best.pt"
fi
destination=""
for ((i=1;i<$#;i++)); do
    if [[ "${!i}" == --output ]]; then
        j=$((i+1))
        destination="${!j}"
        break
    fi
done
test -n "$destination"
bash scripts/spatial_tactile/container.sh -m scripts.reorientation_diagnostics.sensor_rollout "$@"
test -s "$destination/complete.json"
