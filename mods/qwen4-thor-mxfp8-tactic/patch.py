#!/usr/bin/env python3
"""Pin a CUTLASS MXFP8 GEMM tactic on SM110 (Jetson Thor).

Ported from NemoClaw-Thor's `flashinfer-mxfp8-tactic-sm110` overlay (vLLM 0.33
/ FlashInfer 0.7.2) to our vLLM 0.34 / FlashInfer 0.7.4 file.  The default
`mm_mxfp8(..., backend="cutlass")` call with autotune disabled runs tactic 0
(tile 128x128x256, cluster 4x2x1).  At decode M (1-16) that cluster leaves
Thor's DRAM bandwidth unused; tactic 8 (128x64x128, cluster 2x2x1) streams the
192 MXFP8 side matrices of FP4-Local at ~250 GB/s.

Enabled only when `THOR_MXFP8_TACTIC` is set, e.g. "256:8"; larger M keeps the
stock call.  Every tactic was bit-identical to tactic 0 in the overlay's tests.

Idempotent (THOR_MXFP8_TACTIC sentinel); fails loudly on anchor drift.
"""

from __future__ import annotations

import pathlib
import py_compile
import sys
import sysconfig

PURELIB = pathlib.Path(sysconfig.get_paths()["purelib"])
TARGET = (
    PURELIB
    / "vllm/model_executor/kernels/linear/mxfp8/flashinfer.py"
)
SENTINEL = "THOR_MXFP8_TACTIC"

ANCHOR_IMPORT = (
    "from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig\n"
)

BLOCK = '''
# [thor] begin: optional CUTLASS MXFP8 tactic pin by M bucket (default off).
# THOR_MXFP8_TACTIC="<max_m>:<tactic>[,<max_m>:<tactic>...]", e.g. "256:8".
# Kernel choice only: every tactic computes bit-identical output.
import functools
import os

from vllm.logger import init_logger

_thor_logger = init_logger(__name__)
_THOR_MXFP8_TACTICS = sorted(
    (int(m), int(t))
    for m, t in (
        b.split(":") for b in os.environ.get("THOR_MXFP8_TACTIC", "").split(",") if b
    )
)
if _THOR_MXFP8_TACTICS:
    _thor_logger.info(
        "[thor] MXFP8 CUTLASS tactic pins (THOR_MXFP8_TACTIC): %s; larger M stock",
        ", ".join(f"M<={m} -> tactic {t}" for m, t in _THOR_MXFP8_TACTICS),
    )

    @functools.cache
    def _thor_cutlass_runner(major: int):
        from flashinfer.gemm.gemm_base import get_cutlass_mxfp8_gemm_module

        return get_cutlass_mxfp8_gemm_module(major).cutlass_mxfp8_gemm_runner()

    @torch.library.custom_op(
        "vllm::thor_mm_mxfp8_tactic", mutates_args=[], device_types="cuda"
    )
    def _thor_mm_mxfp8_tactic(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scale: torch.Tensor,
        B_scale: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        m = A.shape[0]
        tactic = next((t for max_m, t in _THOR_MXFP8_TACTICS if m <= max_m), None)
        if tactic is None:
            from flashinfer import mm_mxfp8

            return mm_mxfp8(
                A, B, A_scale, B_scale, out_dtype=out_dtype, backend="cutlass"
            )
        from flashinfer.gemm.gemm_base import (
            DEFAULT_WORKSPACE_SIZE,
            _get_stream_cache_buf,
        )

        out = torch.empty((m, B.shape[1]), device=A.device, dtype=out_dtype)
        workspace = _get_stream_cache_buf(
            "mm_mxfp8_workspace", DEFAULT_WORKSPACE_SIZE, A.device
        )
        runner = _thor_cutlass_runner(torch.cuda.get_device_capability(A.device)[0])
        runner.forward(
            [A, B, A_scale, B_scale, out_dtype, out, workspace], tactic=tactic
        )
        return out

    @torch.library.register_fake("vllm::thor_mm_mxfp8_tactic")
    def _thor_mm_mxfp8_tactic_fake(A, B, A_scale, B_scale, out_dtype):
        return torch.empty(A.shape[0], B.shape[1], dtype=out_dtype, device=A.device)
# [thor] end
'''

OLD_CALL = """        output = vllm_flashinfer.mm_mxfp8(
            input_mxfp8,
            weight.t(),
            input_scale,
            weight_scale,
            out_dtype=out_dtype,
            backend="cutlass",
        )
"""

NEW_CALL = """        if _THOR_MXFP8_TACTICS:  # THOR_MXFP8_TACTIC
            output = torch.ops.vllm.thor_mm_mxfp8_tactic(
                input_mxfp8, weight.t(), input_scale, weight_scale, out_dtype
            )
        else:
            output = vllm_flashinfer.mm_mxfp8(
                input_mxfp8,
                weight.t(),
                input_scale,
                weight_scale,
                out_dtype=out_dtype,
                backend="cutlass",
            )
"""


def main() -> None:
    if not TARGET.exists():
        raise SystemExit(f"[mxfp8-tactic] missing file: {TARGET}")
    src = TARGET.read_text()
    if SENTINEL in src:
        print("[mxfp8-tactic] already patched", flush=True)
        return
    if src.count(ANCHOR_IMPORT) != 1:
        raise SystemExit("[mxfp8-tactic] import anchor drift")
    if src.count(OLD_CALL) != 1:
        raise SystemExit(
            f"[mxfp8-tactic] stock cutlass call count {src.count(OLD_CALL)} (expected 1)"
        )
    src = src.replace(ANCHOR_IMPORT, ANCHOR_IMPORT + BLOCK, 1)
    src = src.replace(OLD_CALL, NEW_CALL, 1)
    TARGET.write_text(src)
    py_compile.compile(str(TARGET), doraise=True)
    print("[mxfp8-tactic] patched FlashInferCutlassMxfp8LinearKernel", flush=True)


if __name__ == "__main__":
    main()
