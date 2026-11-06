#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/logs"
{
  date -u +%FT%TZ
  hostname
  cat /etc/os-release
  ldd --version
  df -h "$ROOT" /tmp
  apptainer --version
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  else
    echo 'No nvidia-smi: run again on an allocated GPU node.'
  fi
  if command -v vulkaninfo >/dev/null && command -v nvidia-smi >/dev/null; then
    vulkaninfo --summary
  fi
} 2>&1 | tee "$ROOT/logs/preflight-$(hostname -s).txt"
