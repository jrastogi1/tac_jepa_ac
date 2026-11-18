#!/bin/bash
# Download + extract the TacSL build of Isaac Gym Preview 4 (Google Drive link
# from manifeel/README.md and manifeel/install.sh) into $TACJEPA_WORK.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
mkdir -p "$TACJEPA_WORK/downloads" "$TACJEPA_WORK/cache/pip"
TOOLS=$TACJEPA_WORK/tools-env
[ -x "$TOOLS/bin/pip" ] || python3 -m venv "$TOOLS"
"$TOOLS/bin/pip" install -q --upgrade pip gdown
cd "$TACJEPA_WORK/downloads"
TARBALL=IsaacGym_Preview_TacSL_Package.tar.gz
if [ ! -s "$TARBALL" ]; then
    for id in 13dFRF9EXpzIWaJF2Z6f7BsuPUGQkPE8v 1FHs1tf3QajvYb11UkLaLcDD9THL-C0G5; do
        echo "[download] trying Google Drive id $id"
        if "$TOOLS/bin/gdown" "https://drive.google.com/uc?id=$id" -O "$TARBALL"; then
            break
        fi
        rm -f "$TARBALL"
    done
fi
ls -la "$TARBALL"
file "$TARBALL"
rm -rf extract && mkdir extract
tar -xzf "$TARBALL" -C extract
ls extract
SRC=$(find extract -maxdepth 2 -type d -name isaacgym | head -1)
[ -n "$SRC" ] || { echo "isaacgym dir not found in archive"; exit 1; }
PKG=$(dirname "$SRC")
rm -rf "$ISAACGYM_ROOT"
mv "$PKG" "$ISAACGYM_ROOT"
ls "$ISAACGYM_ROOT" "$ISAACGYM_ROOT/isaacgym"
echo "[download] Isaac Gym TacSL package ready at $ISAACGYM_ROOT"
