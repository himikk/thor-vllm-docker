#!/usr/bin/env python3
"""Select the PLE slot-pool cache for the Qwen4Exp disk-offload embedding.

Installs `ple_slot_cache_host.py` (NumPy-only CLOCK index and read planner)
and `ple_slot_cache.py` (the embedding subclass) next to the 0.34
`nvidia/ngram_embedding.py`, and patches the embedding-class selection in
`Qwen4ExpNGramEmbedding.__init__` so that `Qwen4ExpPLESlotCacheEmbedding`
replaces `Qwen4ExpPLEDiskOffloadEmbedding` when `THOR_PLE_DISK_CACHE_GB` (or
`THOR_PLE_DISK_CACHE_SLOTS`) is set.

The insertion point is after `use_reduce_scatter` is decided, so the stock
disk-offload semantics (full rows per rank, no reduce-scatter) are kept.

Idempotent: a PLE_SLOT_CACHE sentinel marks the patched file.  Fails loudly
if the anchor drifts, so we never silently serve without the cache.
"""

from __future__ import annotations

import ast
import pathlib
import py_compile
import shutil
import sysconfig

PURELIB = pathlib.Path(sysconfig.get_paths()["purelib"])
MODULE_DIR = PURELIB / "vllm/models/qwen4_exp/nvidia"
TARGET = MODULE_DIR / "ngram_embedding.py"
PAYLOADS = ("ple_slot_cache_host.py", "ple_slot_cache.py")
SENTINEL = "PLE_SLOT_CACHE"

ANCHOR = "        self.ngram_embedding = embedding_cls(\n"
BLOCK = '''        if (
            embedding_cls is Qwen4ExpPLEDiskOffloadEmbedding
            and (
                os.environ.get("THOR_PLE_DISK_CACHE_GB")  # PLE_SLOT_CACHE
                or os.environ.get("THOR_PLE_DISK_CACHE_SLOTS")
            )
        ):
            from .ple_slot_cache import Qwen4ExpPLESlotCacheEmbedding

            embedding_cls = Qwen4ExpPLESlotCacheEmbedding
'''


def class_methods(path: pathlib.Path, name: str) -> set[str]:
    """Method names defined directly in `class name` of `path`."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return {
                child.name
                for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
    return set()


# Overriding anything else would shadow a parent method that the bypass path
# (`super().stage_rows`) still calls, with a different signature.
ALLOWED_OVERRIDES = {"__init__", "bind_file_shards", "stage_rows", "staged_rows"}


def main() -> None:
    if not TARGET.exists():
        raise SystemExit(f"[ple-cache] missing file: {TARGET}")
    source = pathlib.Path(__file__).resolve().parent / "payload"
    for name in PAYLOADS:
        if not (source / name).exists():
            raise SystemExit(f"[ple-cache] missing payload: {source / name}")
        shutil.copyfile(source / name, MODULE_DIR / name)
        py_compile.compile(str(MODULE_DIR / name), doraise=True)
    overlap = (
        class_methods(MODULE_DIR / "ple_slot_cache.py", "Qwen4ExpPLESlotCacheEmbedding")
        & class_methods(TARGET, "Qwen4ExpPLEDiskOffloadEmbedding")
    ) - ALLOWED_OVERRIDES
    if overlap:
        raise SystemExit(
            f"[ple-cache] payload shadows parent methods: {sorted(overlap)}"
        )
    src = TARGET.read_text()
    if SENTINEL in src:
        print("[ple-cache] already patched", flush=True)
        return
    count = src.count(ANCHOR)
    if count != 1:
        raise SystemExit(
            f"[ple-cache] anchor drift in {TARGET.name}: found {count} "
            f"occurrences of {ANCHOR!r} (expected 1)"
        )
    TARGET.write_text(src.replace(ANCHOR, BLOCK + ANCHOR, 1))
    py_compile.compile(str(TARGET), doraise=True)
    print("[ple-cache] patched embedding-class selection", flush=True)


if __name__ == "__main__":
    main()
