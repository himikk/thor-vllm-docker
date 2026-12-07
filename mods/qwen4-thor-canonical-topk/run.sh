#!/bin/bash
# Mod: qwen4-thor-canonical-topk — PR #67044's deterministic sparse-indexer
# top-k (QSA).  Enabled by THOR_DETERMINISTIC_SPARSE_TOPK=1; off by default.
# Idempotent, fails loudly on anchor drift.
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
