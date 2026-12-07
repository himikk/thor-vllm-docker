#!/usr/bin/env python3
"""Port of vLLM PR #67044: canonical (deterministic) sparse-indexer top-k.

The radix top-k kernels behind the QSA indexer (`persistent_topk`,
`cooperative_topk`) fill their output slots with `atomicAdd`, so the order of
the selected block indices depends on thread scheduling, and the set does too
whenever several candidates tie with the k-th score.  Sparse attention sums
over those indices, which is why greedy decoding above `indexer_budget` is not
reproducible (vLLM issue #54521), and why two batched runs of the same requests
differ (our 2026-12-02 measurements).

PR #67044 adds a Triton post-pass that rewrites each row as "scores above the
k-th, then the lowest-index ties, ascending index order" -- deterministic,
backend-agnostic, ~1% of decode.  This mod installs that module and hooks the
one `_topk` in `qsa_indexer.py`, which serves both prefill and decode.

Enabled by THOR_DETERMINISTIC_SPARSE_TOPK=1 (or VLLM_BATCH_INVARIANT); off by
default.  Idempotent (THOR_CANONICAL_TOPK sentinel); fails loudly on drift.
"""

from __future__ import annotations

import pathlib
import py_compile
import shutil
import sysconfig

PURELIB = pathlib.Path(sysconfig.get_paths()["purelib"])
LAYERS = PURELIB / "vllm/model_executor/layers"
TARGET = LAYERS / "canonical_topk.py"
QSA = PURELIB / "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py"
HERE = pathlib.Path(__file__).resolve().parent
SENTINEL = "THOR_CANONICAL_TOPK"

IMPORT_ANCHOR = "from vllm.utils.math_utils import round_up\n"
IMPORT_ADD = """from vllm.model_executor.layers.canonical_topk import (  # THOR_CANONICAL_TOPK
    canonicalize_topk_,
    deterministic_sparse_topk,
)
"""

HOOK_ANCHOR = """    if _QSA_TOPK_MODE == "1":
        _qsa_exact_topk(logits, visible_blocks, block_indices,
                        block_topk, logits.shape[1])
    else:
        topk_op(
            logits,
            visible_blocks,
            block_indices,
            topk_workspace,
            block_topk,
            logits.shape[1],
        )
"""

HOOK_ADD = """    # THOR_CANONICAL_TOPK: PR #67044's canonical post-pass.  `visible_blocks`
    # is the per-row end of the candidate range, exactly canonicalize_topk_'s
    # `row_ends`.
    if deterministic_sparse_topk():
        canonicalize_topk_(logits, block_indices, visible_blocks)
"""


def install_module() -> None:
    src = HERE / "payload/canonical_topk.py"
    if not src.exists():
        raise SystemExit(f"[canonical-topk] missing payload: {src}")
    if TARGET.exists() and TARGET.read_bytes() == src.read_bytes():
        print(f"[canonical-topk] already installed: {TARGET.name}", flush=True)
        return
    LAYERS.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, TARGET)
    py_compile.compile(str(TARGET), doraise=True)
    print(f"[canonical-topk] installed: {TARGET.name}", flush=True)


def patch_qsa() -> None:
    if not QSA.exists():
        raise SystemExit(f"[canonical-topk] missing file: {QSA}")
    src = QSA.read_text()
    if SENTINEL in src:
        print("[canonical-topk] qsa_indexer already patched", flush=True)
        return
    if src.count(IMPORT_ANCHOR) != 1:
        raise SystemExit(
            "[canonical-topk] import anchor count "
            f"{src.count(IMPORT_ANCHOR)} (expected 1)"
        )
    if src.count(HOOK_ANCHOR) != 1:
        raise SystemExit(
            f"[canonical-topk] top-k anchor count {src.count(HOOK_ANCHOR)} "
            "(expected 1)"
        )
    src = src.replace(IMPORT_ANCHOR, IMPORT_ANCHOR + IMPORT_ADD, 1)
    src = src.replace(HOOK_ANCHOR, HOOK_ANCHOR + HOOK_ADD, 1)
    QSA.write_text(src)
    py_compile.compile(str(QSA), doraise=True)
    print("[canonical-topk] qsa_indexer: canonical top-k hook installed", flush=True)


def main() -> None:
    install_module()
    patch_qsa()
    print("[canonical-topk] port ready (THOR_DETERMINISTIC_SPARSE_TOPK=1 to enable)", flush=True)


if __name__ == "__main__":
    main()
