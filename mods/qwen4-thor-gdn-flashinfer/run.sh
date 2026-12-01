#!/bin/bash
# Mod: qwen4-thor-gdn-flashinfer — let SM110 select the FlashInfer GDN prefill
# kernel (PR #70995) when THOR_GDN_ALLOW_FLASHINFER=1.  Idempotent, fails
# loudly on anchor drift.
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
