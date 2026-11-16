#!/usr/bin/env bash
# Download the NVFP4 fast-profile checkpoints into $HF_CACHE:
#   base:  RadixArk/Qwen3.8-Flash-Next-NVFP4       @ 7b719225...  (~126 GiB)
#   delta: pastoriomarco/...-FP8-Hybrid-Delta      @ 358162ff...  (~13 GiB)
# Resumable: re-run continues where it stopped. Needs >=145 GB free.
#
#   HF_CACHE=~/.cache/huggingface ./download_nvfp4.sh
set -euo pipefail

BASE_REPO="RadixArk/Qwen3.8-Flash-Next-NVFP4"
BASE_REV="7b719225242aacd3dbd3f9407468c2ee9a9d2594"
DELTA_REPO="pastoriomarco/Qwen3.8-Flash-Next-NVFP4-FP8-Hybrid-Delta"
DELTA_REV="358162ffaaeb4372c79843d9cd1f67d3654593da"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
IMAGE="${IMAGE:-vllm-thor:latest}"

free_gb=$(df -BG --output=avail "$HF_CACHE" 2>/dev/null | tail -1 | tr -dc 0-9 || echo 0)
BASE_SNAP="$HF_CACHE/hub/models--${BASE_REPO//\//--}/snapshots/$BASE_REV"
if [ -d "$BASE_SNAP" ]; then
    echo ">> base snapshot already present: $BASE_SNAP (free ${free_gb}G)"
else
    echo ">> свободно в $HF_CACHE: ${free_gb}G (нужно >=145G)"
    if [ "${free_gb:-0}" -lt 145 ]; then
        echo "ERROR: not enough disk space" >&2
        exit 1
    fi
fi

mkdir -p "$HF_CACHE"
docker run --rm --pull never --user "$(id -u):$(id -g)" \
    -v "$HF_CACHE:/hf" -e HF_HOME=/hf \
    -e BASE_REV="$BASE_REV" -e DELTA_REV="$DELTA_REV" \
    --entrypoint python3 "$IMAGE" - <<'PY'
import os
from huggingface_hub import snapshot_download

print("== base checkpoint (~126 GiB, resumable)...")
snapshot_download("RadixArk/Qwen3.8-Flash-Next-NVFP4",
                  revision=os.environ["BASE_REV"])
print("== FP8-hybrid delta shards (~13 GiB)...")
snapshot_download("pastoriomarco/Qwen3.8-Flash-Next-NVFP4-FP8-Hybrid-Delta",
                  revision=os.environ["DELTA_REV"])
print("== done")
PY

echo ">> далее: python3 $(dirname "$0")/prepare_fp8_hybrid.py"
