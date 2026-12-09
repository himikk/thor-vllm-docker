#!/bin/bash
# Mod: qwen4-thor-moe-config — tuned Triton fused-MoE configs for the
# 35B A3B shape (E=256, N=512), which upstream ships for other GPUs but not
# for NVIDIA_Thor.
#
# Nothing is patched at start: vLLM reads the folder named by
# VLLM_TUNED_CONFIG_FOLDER before its own configs/ directory, so the recipe
# points at one of the variants below and the file is picked up by name:
#   E=256,N=512,device_name=NVIDIA_Thor[,dtype=...,block_shape=...].json
#
# Variants:
#   bf16-h200       upstream BF16 tuning (Blackwell/Hopper-style blocks)
#   bf16-blackwell  GB10's tuning applied to the unquantized MoE (experiment)
#   fp8-gb10        upstream GB10 tuning for fp8_w8a8 + block_shape [128,128]
#                   (the FP8 35B recipe's main experts)
set -euo pipefail

case "${1:-help}" in
container-init)
    folder="${VLLM_TUNED_CONFIG_FOLDER:-}"
    if [ -z "$folder" ]; then
        echo "[moe-config] VLLM_TUNED_CONFIG_FOLDER unset; upstream defaults stay"
    elif [ -f "$folder"/E=256,N=512,device_name=NVIDIA_Thor*.json ]; then
        echo "[moe-config] tuned MoE configs from $folder"
        ls -1 "$folder" | sed 's/^/[moe-config]   /'
    else
        echo "[moe-config] no matching config in $folder; upstream defaults stay"
    fi
    ;;
*)
    echo "usage: run.sh container-init"
    exit 2
    ;;
esac
