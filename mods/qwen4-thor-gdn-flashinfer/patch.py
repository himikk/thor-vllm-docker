#!/usr/bin/env python3
"""Allow the FlashInfer GDN prefill backend on SM110 (Jetson Thor).

vLLM's `_resolve_gdn_prefill_backend` gives SM110 CuteDSL only; the SM100
branch additionally sets `supports_flashinfer`.  FlashInfer 0.7.6 ships the
SM110 GDN prefill kernel, so the only missing piece is that gate — PR #70995
(open, 2026-12-01) folds the two branches together.  This mod applies the
same four lines at container start instead of another image rebuild.

Inert unless THOR_GDN_ALLOW_FLASHINFER=1, so the recipe can A/B
`--gdn-prefill-backend cutedsl` against `flashinfer` with a restart.
Idempotent (sentinel); fails loudly if the anchor drifts.
"""

from __future__ import annotations

import os
import pathlib
import py_compile
import sysconfig

PURELIB = pathlib.Path(sysconfig.get_paths()["purelib"])
TARGET = (
    PURELIB
    / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
)
SENTINEL = "THOR_GDN_FLASHINFER"

ANCHOR = """    elif (
        current_platform.is_device_capability_family(110)
        and head_k_dim == 128
        and current_platform.get_cuda_runtime_major() >= 13
    ):
        supports_cutedsl = True
"""

REPLACEMENT = """    elif (
        current_platform.is_device_capability_family(110)
        and head_k_dim == 128
        and current_platform.get_cuda_runtime_major() >= 13
    ):
        # THOR_GDN_FLASHINFER: PR #70995 -- FlashInfer 0.7.6 has the SM110
        # GDN prefill kernel; the SM100 branch already allowed it.
        supports_flashinfer = head_v_dim == 128
        supports_cutedsl = True
"""


def main() -> None:
    if os.environ.get("THOR_GDN_ALLOW_FLASHINFER", "0") in ("", "0"):
        print(
            "[gdn-flashinfer] inactive (set THOR_GDN_ALLOW_FLASHINFER=1)",
            flush=True,
        )
        return
    if not TARGET.exists():
        raise SystemExit(f"[gdn-flashinfer] missing file: {TARGET}")
    src = TARGET.read_text()
    if SENTINEL in src:
        print("[gdn-flashinfer] already patched", flush=True)
        return
    if src.count(ANCHOR) != 1:
        raise SystemExit(
            f"[gdn-flashinfer] anchor count {src.count(ANCHOR)} (expected 1)"
        )
    TARGET.write_text(src.replace(ANCHOR, REPLACEMENT, 1))
    py_compile.compile(str(TARGET), doraise=True)
    print(
        "[gdn-flashinfer] SM110 GDN prefill: flashinfer allowed (PR #70995)",
        flush=True,
    )


if __name__ == "__main__":
    main()
