#!/usr/bin/env python3
"""Allow the DFlash proposer for Qwen4Exp (experimental, Thor/SM110).

vLLM 0.35.0rc1 restricts Qwen4Exp speculative decoding to its native MTP
checkpoint and the n-gram proposers:

    if spec_config is not None and spec_config.method not in {
        "mtp",
        "ngram",
        "ngram_gpu",
    }:
        raise NotImplementedError(
            "Qwen4Exp speculative decoding supports only its native MTP "
            "checkpoint and linear n-gram proposers"
        )

That is a plain allowlist in `vllm/model_executor/models/config.py`; the
generic hidden-state capture used by `DFlashSpeculator` lives outside the
model, so widening the allowlist is the first thing to try with a DFlash2
drafter.  The mod only does anything when the recipe sets
THOR_ALLOW_QWEN4EXP_DFLASH=1, so a stock start is untouched.

Idempotent (sentinel); fails loudly on anchor drift.
"""

from __future__ import annotations

import os
import pathlib
import py_compile
import subprocess
import sysconfig

PURELIB = pathlib.Path(sysconfig.get_paths()["purelib"])
TARGET = PURELIB / "vllm/model_executor/models/config.py"
MODEL = PURELIB / "vllm/models/qwen4_exp/nvidia/model.py"
PATCH = pathlib.Path(__file__).resolve().parent / "payload/model_dflash.patch"
SENTINEL = "THOR_ALLOW_QWEN4EXP_DFLASH"

ANCHOR = """        if spec_config is not None and spec_config.method not in {
            "mtp",
            "ngram",
            "ngram_gpu",
        }:
"""

REPLACEMENT = """        if spec_config is not None and spec_config.method not in {
            "mtp",
            "ngram",
            "ngram_gpu",
            "dflash",  # THOR_ALLOW_QWEN4EXP_DFLASH
        }:
"""


def patch_model() -> None:
    """Apply PR #72364's `nvidia/model.py` hunks (aux hidden states + EagleModelMixin)."""
    if not MODEL.exists():
        raise SystemExit(f"[qwen4-dflash] missing file: {MODEL}")
    src = MODEL.read_text()
    if "EagleModelMixin" in src:
        print("[qwen4-dflash] model.py already patched", flush=True)
        return
    if not PATCH.exists():
        raise SystemExit(f"[qwen4-dflash] missing patch: {PATCH}")
    result = subprocess.run(
        ["git", "apply", "-p1", "--whitespace=nowarn", str(PATCH)],
        cwd=PURELIB,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit(
            "[qwen4-dflash] model.py patch failed: "
            + (result.stderr.strip() or result.stdout.strip())[:400]
        )
    py_compile.compile(str(MODEL), doraise=True)
    print("[qwen4-dflash] model.py: aux hidden states / EagleModelMixin applied", flush=True)


def main() -> None:
    if os.environ.get("THOR_ALLOW_QWEN4EXP_DFLASH", "0") in ("", "0"):
        print("[qwen4-dflash] THOR_ALLOW_QWEN4EXP_DFLASH unset - nothing to do", flush=True)
        return
    patch_model()
    if not TARGET.exists():
        raise SystemExit(f"[qwen4-dflash] missing file: {TARGET}")
    src = TARGET.read_text()
    if SENTINEL in src:
        print("[qwen4-dflash] already patched", flush=True)
        return
    count = src.count(ANCHOR)
    if count != 1:
        raise SystemExit(f"[qwen4-dflash] anchor count {count} (expected 1)")
    TARGET.write_text(src.replace(ANCHOR, REPLACEMENT, 1))
    py_compile.compile(str(TARGET), doraise=True)
    print("[qwen4-dflash] Qwen4Exp allowlist widened for dflash", flush=True)


if __name__ == "__main__":
    main()
