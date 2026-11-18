#!/bin/bash
# Mod: qwen4-thor-draft-head — port of NemoClaw's qwen4exp-draft-head overlay
# (0.33) to our vLLM 0.34: reduced MTP draft vocab, FP8 draft head, FP8 dense
# MTP parts, screened target lm_head, FP8 hyperconnections.  Every feature is
# env-gated and off by default.  Fails loudly when the image's files moved.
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
