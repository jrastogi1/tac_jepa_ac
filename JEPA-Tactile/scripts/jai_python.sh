#!/usr/bin/env bash
# Use Jai's isolated interpreter and its shared libpython for native Gym bindings.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
JEPA_PYTHON="${JEPA_PYTHON:-$ROOT/.venv-jai/bin/python}"
if [[ ! -x "$JEPA_PYTHON" ]]; then
  echo "Create the Python 3.8 .venv-jai environment first; see docs/jai-runtime.md." >&2
  exit 1
fi
JEPA_PYTHON_LIBDIR="$("$JEPA_PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
export PATH="$(dirname -- "$JEPA_PYTHON"):$PATH"
export LD_LIBRARY_PATH="$JEPA_PYTHON_LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT${JEPA_NATIVE_MODULE_PATH:+:$JEPA_NATIVE_MODULE_PATH}"
"$JEPA_PYTHON" "$ROOT/scripts/jai_runtime.py" --check-env --check-sources >/dev/null
exec "$JEPA_PYTHON" "$@"
