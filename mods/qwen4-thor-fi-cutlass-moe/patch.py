#!/usr/bin/env python3
"""Enable FlashInfer CUTLASS MoE on SM110 (Jetson Thor).

vLLM 0.34 still excludes sm_110 from the FlashInfer CUTLASS fused-MoE path
(flashinfer-ai/flashinfer#3134):

    vllm/model_executor/layers/fused_moe/experts/flashinfer_cutlass_moe.py

        and (
            p.is_device_capability(90)
            or p.is_device_capability_family(100)
            # SM110 excluded: flashinfer-ai/flashinfer#3134
            or p.is_device_capability_family(120)
        )

NemoClaw's `flashinfer-cutlass-moe-sm110` overlay adds family(110) there, which
is what their FP4-Local recipe runs (auto selection then gives
FLASHINFER_CUTLASS to the NVFP4 target experts and MARLIN to the W4A16 MTP
experts).  Our `qwen4-thor-cutedsl` mod instead widens the CuTe DSL gates; the
two mods are alternatives — install at most one of them, auto selection picks
the first supported backend in its priority list.

Idempotent (THOR_FI_CUTLASS_MOE sentinel); fails loudly on anchor drift.
"""

from __future__ import annotations

import pathlib
import py_compile
import sysconfig

PURELIB = pathlib.Path(sysconfig.get_paths()["purelib"])
TARGET = (
    PURELIB / "vllm/model_executor/layers/fused_moe/experts/flashinfer_cutlass_moe.py"
)
SENTINEL = "THOR_FI_CUTLASS_MOE"

OLD = """            and (
                p.is_device_capability(90)
                or p.is_device_capability_family(100)
                # SM110 excluded: flashinfer-ai/flashinfer#3134
                or p.is_device_capability_family(120)
            )
"""

NEW = """            and (
                p.is_device_capability(90)
                or p.is_device_capability_family(100)
                # THOR_FI_CUTLASS_MOE: sm_110 runs the CUTLASS kernels too.
                or p.is_device_capability_family(110)
                or p.is_device_capability_family(120)
            )
"""


def main() -> None:
    if not TARGET.exists():
        raise SystemExit(f"[fi-cutlass-moe] missing file: {TARGET}")
    src = TARGET.read_text()
    if SENTINEL in src:
        print("[fi-cutlass-moe] already patched", flush=True)
        return
    count = src.count(OLD)
    if count != 1:
        raise SystemExit(
            f"[fi-cutlass-moe] anchor drift: found {count} occurrences (expected 1)"
        )
    TARGET.write_text(src.replace(OLD, NEW, 1))
    py_compile.compile(str(TARGET), doraise=True)
    print("[fi-cutlass-moe] SM110 FlashInfer CUTLASS MoE gate enabled", flush=True)


if __name__ == "__main__":
    main()
