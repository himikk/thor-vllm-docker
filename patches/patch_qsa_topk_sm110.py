#!/usr/bin/env python3
"""Force persistent_topk (not cooperative cluster topk) for the QSA indexer on sm_110.

The cooperative_topk C++ kernel (csrc/libtorch_stable/cooperative_topk.cu)
assumes any device with major>=10 supports non-portable CS=16 clusters
(`const bool supports_cluster16 = get_device_prop()->major >= 10;`), which
misconfigures the launch on Jetson Thor (sm_110a): "a kernel launch error has
occurred due to cluster misconfiguration".

The Python gate in qwen4_exp/nvidia/ops/qsa_indexer.py (_topk) only excludes
capability family 120, so sm_110 falls into the broken cooperative path.
Exclude family 110 as well -> persistent_topk, the exact path used on sm_120
(GB10), which is well-tested.

Idempotent: re-runs are a no-op (sentinel-guarded).
"""
import pathlib
import sys
import sysconfig

P = pathlib.Path(
    sysconfig.get_paths()["purelib"]
) / "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py"
SENTINEL = "# thor-qsa-topk:"

if not P.exists():
    print(
        "[patch_qsa_topk] qwen4_exp model not present — skipping (main-line vLLM build)",
        flush=True,
    )
    sys.exit(0)

src = P.read_text()
if SENTINEL in src:
    print("[patch_qsa_topk] already patched", flush=True)
    sys.exit(0)

# vLLM #56102 (merged 2026-11-03) adds the same SM110 exclusion upstream.
# Self-skip when it is already present so a pin bump does not duplicate it.
if "is_device_capability_family(110)" in src:
    print(
        "[patch_qsa_topk] upstream already excludes SM110 (#56102) — skipping",
        flush=True,
    )
    sys.exit(0)

OLD = (
    "        and current_platform.has_device_capability(90)\n"
    "        and not current_platform.is_device_capability_family(120)\n"
)
NEW = (
    "        and current_platform.has_device_capability(90)\n"
    "        and not current_platform.is_device_capability_family(120)\n"
    f"        {SENTINEL} cooperative_topk assumes non-portable CS=16\n"
    "        # clusters for major>=10, which misconfigures on sm_110a;\n"
    "        # fall back to persistent_topk (the sm_120 path).\n"
    "        and not current_platform.is_device_capability_family(110)\n"
)

if OLD not in src:
    print(
        "[patch_qsa_topk] ERROR: target block not found - vLLM source differs",
        flush=True,
    )
    sys.exit(1)

P.write_text(src.replace(OLD, NEW, 1))
print("[patch_qsa_topk] patched OK (sm_110 -> persistent_topk)", flush=True)
