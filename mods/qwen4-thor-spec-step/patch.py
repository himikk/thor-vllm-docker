#!/usr/bin/env python3
"""Capture the MTP draft decode steps as FULL CUDA graphs on Thor.

Stock vLLM 0.34 (like 0.33) runs the draft decode eagerly whenever the target
model does not use FULL cudagraphs:

    vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py

        decode_mode = (
            CUDAGraphMode.FULL_DECODE_ONLY
            if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            else CUDAGraphMode.NONE
        )

Our FP4-Local recipe runs the target in PIECEWISE (breakable) graphs because of
the GDN and QSA side-cache breaks, so draft positions 1..K-1 (K = 3) always run
eagerly: 3 host-bound draft passes per speculative step.  A draft decode is a
uniform one-token batch, so it can be captured as a FULL graph even while the
target stays PIECEWISE.  That is Mjolnir's draft-decode capture idea and item 1
of NemoClaw's `qwen4exp-spec-step` overlay (0.33, forum 389198).

Enabled by `THOR_SPEC_STEP_DRAFT_FULL_CG=1`, and only when the draft attention
backend reports at least UNIFORM_SINGLE_TOKEN_DECODE support; otherwise the
stock eager path stays.  Idempotent (THOR_SPEC_STEP sentinel); fails loudly if
the anchors drift.
"""

from __future__ import annotations

import pathlib
import py_compile
import sysconfig

PURELIB = pathlib.Path(sysconfig.get_paths()["purelib"])
TARGET = (
    PURELIB / "vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py"
)
SENTINEL = "THOR_SPEC_STEP"

ANCHOR_IMPORTS = """from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
"""

NEW_IMPORTS = """from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionCGSupport
"""

ANCHOR_LOGGER = 'logger = init_logger(__name__)\n'

NEW_LOGGER = '''logger = init_logger(__name__)

# [thor] THOR_SPEC_STEP: capture the draft decode steps (draft positions 1..K-1)
# as FULL CUDA graphs even while the target stays PIECEWISE.  Without it the
# draft passes run eagerly on every speculative step.
_THOR_DRAFT_FULL_CG = (
    os.environ.get("THOR_SPEC_STEP_DRAFT_FULL_CG", "0") == "1"
)
'''

ANCHOR_DECODE_MODE = """        decode_mode = (
            CUDAGraphMode.FULL_DECODE_ONLY
            if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            else CUDAGraphMode.NONE
        )
"""

NEW_DECODE_MODE = """        # [thor] THOR_SPEC_STEP: a draft decode is a uniform one-token batch,
        # so it can take a FULL graph even when the target is PIECEWISE.
        _thor_draft_full_cg = (
            _THOR_DRAFT_FULL_CG
            and cudagraph_mode != CUDAGraphMode.NONE
            and self.attn_cg_support.min_cg_support.value
            >= AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE.value
        )
        if _thor_draft_full_cg:
            logger.info(
                "[thor] draft decode: FULL CUDA graphs (target %s, draft attention %s)",
                cudagraph_mode.name,
                self.attn_cg_support.min_cg_support.name,
            )
        decode_mode = (
            CUDAGraphMode.FULL_DECODE_ONLY
            if (
                cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
                or _thor_draft_full_cg
            )
            else CUDAGraphMode.NONE
        )
"""

ANCHOR_ABC = "from abc import abstractmethod\n"
NEW_ABC = "import os\nfrom abc import abstractmethod\n"


def replace_once(src: str, old: str, new: str, what: str) -> str:
    count = src.count(old)
    if count != 1:
        raise SystemExit(
            f"[spec-step] anchor drift ({what}): found {count} occurrences, expected 1"
        )
    return src.replace(old, new, 1)


def main() -> None:
    if not TARGET.exists():
        raise SystemExit(f"[spec-step] missing file: {TARGET}")
    src = TARGET.read_text()
    if SENTINEL in src:
        print("[spec-step] already patched", flush=True)
        return
    src = replace_once(src, ANCHOR_ABC, NEW_ABC, "abc import")
    src = replace_once(src, ANCHOR_IMPORTS, NEW_IMPORTS, "imports")
    src = replace_once(src, ANCHOR_LOGGER, NEW_LOGGER, "logger")
    src = replace_once(src, ANCHOR_DECODE_MODE, NEW_DECODE_MODE, "decode_mode")
    TARGET.write_text(src)
    py_compile.compile(str(TARGET), doraise=True)
    print("[spec-step] draft decode FULL cudagraph gate installed", flush=True)


if __name__ == "__main__":
    main()
