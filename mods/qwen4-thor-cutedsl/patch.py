#!/usr/bin/env python3
"""Enable FlashInfer CuTe DSL NVFP4 MoE on SM110 (Jetson Thor).

Upstream FlashInfer 0.7.4 and vLLM d07b7db gate the CuTe DSL NVFP4 MoE path
to the SM100 family.  The kernels already ship sm_110a cubins in the jit-cache
provider; only the Python gates need widening.  Mjolnir's 0.34 patch set uses
the same three edits:

  * flashinfer/fused_moe/cute_dsl/blockscaled_contiguous_gather_grouped_gemm_act_fusion.py
  * flashinfer/fused_moe/cute_dsl/blockscaled_contiguous_grouped_gemm_finalize_fusion.py
  * vllm/model_executor/layers/fused_moe/experts/flashinfer_cutedsl_moe.py

Idempotent: a THOR_SM110_CUTEDSL_MOE sentinel marks patched files.  Fails loudly
if the anchors drift so we never silently fall back to Marlin and wonder why
decode is slow.
"""

from __future__ import annotations

import pathlib
import py_compile
import sys
import sysconfig

PURELIB = pathlib.Path(sysconfig.get_paths()["purelib"])
SENTINEL = "THOR_SM110_CUTEDSL_MOE"

FI_FILES = [
    PURELIB
    / "flashinfer/fused_moe/cute_dsl/blockscaled_contiguous_gather_grouped_gemm_act_fusion.py",
    PURELIB
    / "flashinfer/fused_moe/cute_dsl/blockscaled_contiguous_grouped_gemm_finalize_fusion.py",
]
VLLM_FILE = (
    PURELIB
    / "vllm/model_executor/layers/fused_moe/experts/flashinfer_cutedsl_moe.py"
)

FI_OLD = "if major != 10:"
FI_NEW = f"if major not in (10, 11):  # {SENTINEL}"
VLLM_OLD = "and p.is_device_capability_family(100)"
VLLM_NEW = (
    "and (p.is_device_capability_family(100) "
    f"or p.is_device_capability_family(110))  # {SENTINEL}"
)


def patch(path: pathlib.Path, old: str, new: str) -> None:
    if not path.exists():
        raise SystemExit(f"[cutedsl-mod] missing file: {path}")
    src = path.read_text()
    if SENTINEL in src:
        print(f"[cutedsl-mod] already patched: {path.name}", flush=True)
        return
    count = src.count(old)
    if count != 1:
        raise SystemExit(
            f"[cutedsl-mod] anchor drift in {path}: found {count} occurrences of "
            f"{old!r} (expected 1)"
        )
    path.write_text(src.replace(old, new, 1))
    py_compile.compile(str(path), doraise=True)
    print(f"[cutedsl-mod] patched: {path.name}", flush=True)


def main() -> None:
    for path in FI_FILES:
        patch(path, FI_OLD, FI_NEW)
    patch(VLLM_FILE, VLLM_OLD, VLLM_NEW)
    print("[cutedsl-mod] SM110 CuTe DSL NVFP4 MoE gates enabled", flush=True)


if __name__ == "__main__":
    main()
