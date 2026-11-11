#!/usr/bin/env bash
# Shared simulator entry point: Jai's Isaac Gym TacSL runtime only.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$ROOT/scripts/jai_gpu_python.sh" "$@"
