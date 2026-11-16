#!/bin/bash
# Mod: qwen38next — everything model-specific for Qwen3.8-Flash-Next serving.
#
# Phases (invoked by run-recipe.py / docker-entrypoint.sh):
#   host-download    download NVFP4 base checkpoint + FP8-hybrid delta (~139 GiB)
#   container-init   patch the installed vLLM for the W4A16 GPTQ-Marlin profile
#                    (may_have_bias=False + VLLM_MOE_WNA16_FORCE_BACKEND hook)
#   verify <url>     determinism stand (E1 x8 short + E2 x6 long)
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MOD_NAME="qwen38next"

case "${1:-help}" in
host-download)
    bash "$DIR/download_nvfp4.sh"
    ;;
container-init)
    # W4A16 profile: force the Marlin experts path and drop the may_have_bias
    # autoselection. Only touches the GPTQ quantizer, so it is harmless for
    # the NVFP4 checkpoints (modelopt is used there instead).
    P="/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/auto_gptq.py"
    if [ ! -f "$P" ]; then
        echo "[qwen38next] installed auto_gptq.py not found - skipping"
        exit 0
    fi
    if grep -q 'VLLM_MOE_WNA16_FORCE_BACKEND' "$P"; then
        echo "[qwen38next] auto_gptq already patched - skipping"
        exit 0
    fi
    if ! grep -q '            allow_tile_padding=True,' "$P"; then
        echo "[qwen38next] auto_gptq anchor drift - skipping (vintage mismatch)"
        exit 0
    fi
    cp "$DIR/auto_gptq_patched.py" "$P"
    python3 -m py_compile "$P"
    echo "[qwen38next] auto_gptq patched OK"
    ;;
verify)
    shift
    python3 "$DIR/verify_v3.py" "$@"
    ;;
*)
    echo "usage: run.sh {host-download|container-init|verify [url]}"
    exit 2
    ;;
esac
