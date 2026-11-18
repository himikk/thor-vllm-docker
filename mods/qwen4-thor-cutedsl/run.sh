#!/bin/bash
# Mod: qwen4-thor-cutedsl — enable FlashInfer CuTe DSL NVFP4 MoE on SM110.
#
# The kernels are already in the flashinfer 0.7.4 jit-cache sm110a provider;
# only the Python family gates (major != 10 / capability family 100) need
# widening.  Idempotent, fails loudly on anchor drift.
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
