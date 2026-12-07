#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runtime="${PUSHT_RUNTIME:?Set PUSHT_RUNTIME to the absolute environment and checkpoint directory}"
data="${PUSHT_DATA:?Set PUSHT_DATA to an absolute directory with room for the archive and HDF5}"
python="${PUSHT_PYTHON:-python3.10}"
[[ "$runtime" = /* && "$data" = /* ]]
get() { "$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$here/sources.json" "$1"; }
download() {
    local url="$1" checksum="$2" path="$3"
    if [[ ! -f "$path" ]]; then
        curl --fail --location --retry 3 --continue-at - --output "$path.part" "$url"
        printf '%s  %s\n' "$checksum" "$path.part" | sha256sum --check
        mv "$path.part" "$path"
    else
        printf '%s  %s\n' "$checksum" "$path" | sha256sum --check
    fi
}
mkdir -p "$runtime" "$data"
if [[ ! -d "$runtime/Fast-LeWorldModel/.git" ]]; then
    git clone "$(get source_url)" "$runtime/Fast-LeWorldModel"
fi
git -C "$runtime/Fast-LeWorldModel" checkout --detach "$(get source_commit)"
"$python" -m venv "$runtime/.venv"
"$runtime/.venv/bin/python" -m pip install --no-cache-dir --no-compile -r "$runtime/Fast-LeWorldModel/requirements.txt" -c "$here/environment.lock.txt"
"$runtime/.venv/bin/python" -m pip check
"$runtime/.venv/bin/python" -m pip freeze > "$runtime/environment.lock.txt"
download "$(get checkpoint_url)" "$(get checkpoint_sha256)" "$runtime/Fast-lewm_pusht_object.ckpt"
archive="$data/pusht_expert_train.h5.zst"
needed=0
if [[ ! -f "$data/pusht_expert_train.h5" ]]; then
    needed="$(get dataset_hdf5_bytes)"
fi
if [[ ! -f "$archive" ]]; then
    needed=$((needed + $(get dataset_archive_bytes)))
fi
available="$(df -B1 --output=avail "$data" | tail -1)"
if (( available < needed )); then
    echo "Push-T data installation needs $needed available bytes in $data" >&2
    exit 1
fi
download "$(get dataset_url)" "$(get dataset_archive_sha256)" "$archive"
if [[ ! -f "$data/pusht_expert_train.h5" ]]; then
    zstd -d --memory=2048MiB --force "$archive" -o "$data/pusht_expert_train.h5.part"
    mv "$data/pusht_expert_train.h5.part" "$data/pusht_expert_train.h5"
    chmod a-w "$data/pusht_expert_train.h5"
fi
