#!/usr/bin/env python3
"""Narrow the sm_110 FA4 gate back to major == 10 in the installed vLLM.

patches/vllm_enable_fa4_sm110a.patch (applied at source level inside the
vllm-builder stage) makes get_flash_attn_version() return 4 on sm_110a.
The FA4 path goes through vllm/vllm_flash_attn/cute/interface.py, which
imports flash_attn.cute from the Dao-AILab flash-attn package — not
installed in this image — so every FA consumer dies at import time with
"ModuleNotFoundError: No module named 'flash_attn'". On the fork pin the
qwen3_vl ViT encoder and the FLASH_ATTN backend ran FA2 on sm_110a
(upstream gate is major == 10 only); restore exactly that.

Tolerant: no-op when the anchor is absent (wheel built without the source
patch, or a future pin changed the line) so this composes with a later
removal of the source-level patch.
"""
import pathlib
import sys
import sysconfig

P = (
    pathlib.Path(sysconfig.get_paths()["purelib"])
    / "vllm/v1/attention/backends/fa_utils.py"
)
SENTINEL = "# thor-fa2-gate:"

OLD = (
    "        elif device_capability.major in [10, 11] and is_fa_version_supported(4):\n"
)
NEW = (
    "        elif device_capability.major == 10 and is_fa_version_supported(4):\n"
    f"        {SENTINEL} sm_110 has no flash_attn.cute -> FA4 unusable, FA2\n"
)

src = P.read_text()

if OLD not in src:
    if "major == 10 and is_fa_version_supported(4)" in src:
        print("[patch_fa2_gate] gate already major == 10 — nothing to do", flush=True)
        sys.exit(0)
    print(
        "[patch_fa2_gate] ERROR: FA4 gate anchor not found - vLLM source differs",
        flush=True,
    )
    sys.exit(1)

src = src.replace(OLD, NEW, 1)
P.write_text(src)
print("[patch_fa2_gate] FA4 gate narrowed to major == 10 (sm_110 -> FA2)", flush=True)
