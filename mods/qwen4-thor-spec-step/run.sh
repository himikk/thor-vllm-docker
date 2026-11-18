#!/bin/bash
# Mod: qwen4-thor-spec-step — capture MTP draft decode steps as FULL CUDA
# graphs even when the target model stays PIECEWISE (VLLM_SPEC_STEP_DRAFT_FULL_CG=1).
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
