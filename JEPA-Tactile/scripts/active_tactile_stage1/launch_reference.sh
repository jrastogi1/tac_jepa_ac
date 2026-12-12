#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
dataset=runs/active-tactile-distillation/stage1/dataset
output=runs/active-tactile-distillation/stage1-t2
python_bin=${T2_PYTHON:-.venv/bin/python}
if [[ ! -s "$output/dataset-manifest.json" ]]; then
  "$python_bin" scripts/active_tactile_stage1/reference_check.py verify --dataset "$dataset" --output "$output/dataset-manifest.json"
fi
if [[ ! -s "$output/numerical-tests.json" ]]; then
  "$python_bin" scripts/active_tactile_stage1/reference_check.py check --dataset "$dataset" --output "$output/numerical-tests.json"
fi
exec "$python_bin" scripts/active_tactile_stage1/reference_workflow.py --submit
