#!/bin/bash
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=2-00:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?}"
arm="${2:?}"
test -s "$root/S0/trained-10.json"
test -s "$root/J1/trained-10.json"
bash scripts/e2e_dactyl/worker.sh "$root" "$arm" train --end 20
bash scripts/e2e_dactyl/worker.sh "$root" "$arm" dev --end 0
for update in $(seq 20 20 640); do
    if [[ "$update" = 180 || "$update" = 340 ]]; then
        prev=$((update - 20))
        while [[ ! -e "$root/S0/development/update-$(printf '%04d' "$prev").json" || ! -e "$root/J1/development/update-$(printf '%04d' "$prev").json" ]]; do sleep 30; done
        if [[ "$arm" = S0 ]]; then
            .venv/bin/python -m scripts.e2e_dactyl.report "$root" gate --end "$prev"
        fi
        while [[ ! -e "$root/gate-$prev.json" ]]; do sleep 5; done
        if ! .venv/bin/python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["advance"])' "$root/gate-$prev.json"; then break; fi
    fi
    if [[ "$update" != 20 ]]; then
        bash scripts/e2e_dactyl/worker.sh "$root" "$arm" train --end "$update"
    fi
    bash scripts/e2e_dactyl/worker.sh "$root" "$arm" dev --end "$update"
done
bash scripts/e2e_dactyl/worker.sh "$root" "$arm" locked --end 1
if [[ "$arm" = S0 ]]; then
    bash scripts/e2e_dactyl/worker.sh "$root" "$arm" privileged --end 0
fi
