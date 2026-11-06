#!/usr/bin/env bash
# Run inside an allocated GPU node, from the project root.
set -euo pipefail
for object_id in 002_master_chef_can 004_sugar_box 005_tomato_soup_can 006_mustard_bottle \
  007_tuna_fish_can 008_pudding_box 010_potted_meat_can 019_pitcher_base \
  021_bleach_cleanser 025_mug 036_wood_block 061_foam_brick; do
  echo "Checking $object_id"
  timeout 180 bash scripts/sim_python.sh scripts/run_grasp_transport.py \
    --config "/workspace/configs/grasp-$object_id.json" --steps 5 \
    --output "/workspace/logs/object-smoke-$object_id.npz" > "logs/object-smoke-$object_id.log" 2>&1
done
