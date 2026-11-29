#!/bin/bash
# Mod: qwen4-thor-mxfp8-tactic — pin CUTLASS MXFP8 tactic 8 on SM110.
# Only active when THOR_MXFP8_TACTIC is set (e.g. 256:8).  Idempotent,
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
