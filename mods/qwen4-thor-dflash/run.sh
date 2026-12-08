#!/bin/bash
# Mod: qwen4-thor-dflash — let a DFlash2 drafter through Qwen4Exp's spec
# allowlist.  Only acts when THOR_ALLOW_QWEN4EXP_DFLASH=1.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-help}" in
container-init) python3 "$DIR/patch.py" ;;
*) echo "usage: run.sh container-init"; exit 2 ;;
esac
