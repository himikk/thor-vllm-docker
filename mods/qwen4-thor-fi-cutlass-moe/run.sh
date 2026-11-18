#!/bin/bash
# Mod: qwen4-thor-fi-cutlass-moe — let the FlashInfer CUTLASS fused-MoE path run
# on SM110 (alternative to qwen4-thor-cutedsl; install one, not both).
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
