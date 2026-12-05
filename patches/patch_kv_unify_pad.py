#!/usr/bin/env python3
"""Patch unify_kv_cache_spec_page_size for alignment-padded max_page_size.

Same intent as Entrpi/qwen3.5-122B-A10B-on-spark/runtime/patch_unify2.py,
targeting this container's installed vLLM path.

Upstream restructured the function into two branches:
  - if max_page_size % layer_page_size == 0: scale block_size (FAILS when
    max_page_size is alignment-padded — real_page_size_bytes lands short)
  - elif indexes_kv_by_block_stride: pad without scaling (works)

This patch adds a pad-when-needed fallback inside the first branch, keeping
the scaled block_size (so KV strides stay correct) and setting
page_size_padded=max_page_size to satisfy the assert.

Idempotent: re-runs are a no-op (sentinel-guarded).
"""
import pathlib
import sys
import sysconfig

# The function moved kv_cache_utils.py -> kv_cache_planning.py (Oct 2026).
CANDIDATES = [
    "vllm/v1/core/kv_cache_planning.py",
    "vllm/v1/core/kv_cache_utils.py",
]
SENTINEL = "# thor-kv-unify-pad:"

purelib = pathlib.Path(sysconfig.get_paths()["purelib"])
P = next((purelib / rel for rel in CANDIDATES if (purelib / rel).exists()), None)

if P is None:
    print(
        "[patch_kv_unify_pad] ERROR: none of "
        f"{', '.join(CANDIDATES)} found",
        flush=True,
    )
    sys.exit(1)

src = P.read_text()
if SENTINEL in src:
    print("[patch_kv_unify_pad] already patched", flush=True)
    sys.exit(0)

OLD = (
    "                ratio = max_page_size // layer_page_size\n"
    "                new_block_size = layer_spec.block_size * ratio\n"
    "                new_spec = replace(layer_spec, block_size=new_block_size)\n"
)
NEW = (
    "                ratio = max_page_size // layer_page_size\n"
    "                new_block_size = layer_spec.block_size * ratio\n"
    "                new_spec = replace(layer_spec, block_size=new_block_size)\n"
    f"                {SENTINEL} when max_page_size is alignment-padded,\n"
    "                # the scaled real_page_size_bytes lands strictly below\n"
    "                # it; pad the remainder while keeping block_size scaled\n"
    "                # so KV strides stay correct.\n"
    "                if new_spec.page_size_bytes != max_page_size:\n"
    "                    new_spec = replace(\n"
    "                        layer_spec,\n"
    "                        block_size=new_block_size,\n"
    "                        page_size_padded=max_page_size,\n"
    "                    )\n"
)

if OLD not in src:
    # 2026-12 upstream rewrite: unify_kv_cache_spec_page_size now re-evaluates
    # from unpadded_page_size_bytes and pads the remainder itself
    # (page_size_padded=max_page_size) for Mamba and non-MLA attention layers,
    # which is exactly what this patch added. Older pins still need it.
    if "unpadded_page_size_bytes" in src:
        print(
            "[patch_kv_unify_pad] upstream handles padded pages - not needed",
            flush=True,
        )
        sys.exit(0)
    print(
        "[patch_kv_unify_pad] ERROR: target block not found - vLLM source differs",
        flush=True,
    )
    sys.exit(1)

P.write_text(src.replace(OLD, NEW))
print(
    "[patch_kv_unify_pad] patched OK (scaled-block + pad-remainder)",
    flush=True,
)