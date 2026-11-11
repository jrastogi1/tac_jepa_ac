#!/usr/bin/env bash
# Simulation and rendering use the same pinned TacSL package.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${JEPA_PYTHON:-$ROOT/.venv-jai/bin/python}" "$ROOT/scripts/fetch_jai_simulator.py"
