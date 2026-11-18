#!/bin/bash
# Mod: qwen4-thor-ple-cache — CLOCK slot-pool cache for the PLE disk table.
# Active only when VLLM_PLE_DISK_CACHE_GB (or _SLOTS) is set.  Idempotent,
# fails loudly on anchor drift.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "${1:-help}" in
container-init)
    python3 "$DIR/patch.py"
    ;;
*)
    echo "usage: run.sh container-init"
    exit 2
    ;;
esac
