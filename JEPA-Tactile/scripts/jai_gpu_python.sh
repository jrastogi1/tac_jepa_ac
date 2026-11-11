#!/usr/bin/env bash
# Carb's legacy plugin scanner cannot load bindings from this cluster's NFS
# mount (directory entries report DT_UNKNOWN). Stage the pinned bytes locally.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ARCHIVE="$ROOT/../IsaacGym_Preview_TacSL_Package.tar.gz"
if [[ ! -f "$ARCHIVE" ]]; then
  echo "Download the pinned TacSL archive as described in docs/jai-runtime.md." >&2
  exit 1
fi
EXPECTED_SHA256=532517b65aaa98141f8fed501c703990120b2f4c85315e092ace1c92dd2e7edf
printf '%s  %s\n' "$EXPECTED_SHA256" "$ARCHIVE" | sha256sum --check --status
JEPA_NODE_RUNTIME="$(mktemp -d /tmp/jepa-jai-runtime.XXXXXXXX)"
trap 'rm -rf -- "$JEPA_NODE_RUNTIME"' EXIT
tar -xzf "$ARCHIVE" -C "$JEPA_NODE_RUNTIME"
export JEPA_NATIVE_MODULE_PATH="$JEPA_NODE_RUNTIME/IsaacGym_Preview_TacSL_Package/isaacgym/python"
export TORCH_EXTENSIONS_DIR="$JEPA_NODE_RUNTIME/torch-extensions"
"$ROOT/scripts/jai_python.sh" "$@"
