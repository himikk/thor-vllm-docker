#!/bin/bash
# Mod: qwen4-thor-revert-1205 — selectively revert three qwen4_exp commits
# from 1-5 Dec (QSA ring, MTP lm_head quant_config, HC combine kernel).
# Each is gated by its own THOR_REVERT_* env flag; guarded by sha256.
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
