#!/usr/bin/env python3
"""Install the PLE mmap patch for Qwen3.8-Flash-Next (qwen4_exp) into installed vLLM.

Copies vllm_ple_mmap.py next to vllm and appends an activation hook to
vllm/models/qwen4_exp/nvidia/ple_layer.py. The hook is a no-op unless
VLLM_PLE_MMAP=1 at runtime.

Skipped (exit 0) when the qwen4_exp model is not present in the installed vLLM
(i.e. a main-line build without the release/qwen38next branch).
Idempotent: re-runs are a no-op (sentinel-guarded).
"""
import pathlib
import shutil
import sys
import sysconfig

purelib = pathlib.Path(sysconfig.get_paths()["purelib"])
PLE = purelib / "vllm/models/qwen4_exp/nvidia/ple_layer.py"
SENTINEL = "# thor-ple-mmap:"
HERE = pathlib.Path(__file__).resolve().parent

if not PLE.exists():
    print(
        "[patch_ple_mmap] qwen4_exp model not present — skipping (main-line vLLM build)",
        flush=True,
    )
    sys.exit(0)

src = PLE.read_text()
if SENTINEL in src:
    print("[patch_ple_mmap] already patched", flush=True)
    sys.exit(0)

shutil.copy(HERE / "vllm_ple_mmap.py", purelib / "vllm_ple_mmap.py")

hook = (
    "\n\n# --- thor-ple-mmap: serve the PLE n-gram table from disk (VLLM_PLE_MMAP=1) ---\n"
    "from vllm_ple_mmap import apply as _ple_mmap_apply\n"
    "_ple_mmap_apply(Qwen4ExpNGramEmbedding)\n"
)
PLE.write_text(src + hook)

try:
    import ast

    ast.parse(PLE.read_text())
except Exception as exc:  # restore on failure
    PLE.write_text(src)
    print(f"[patch_ple_mmap] ERROR: syntax check failed, restored: {exc}", flush=True)
    sys.exit(1)

print("[patch_ple_mmap] installed OK (hook on Qwen4ExpNGramEmbedding)", flush=True)
