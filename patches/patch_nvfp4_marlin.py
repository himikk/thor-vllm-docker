#!/usr/bin/env python3
"""Restrict NVFP4 MoE auto-selection to MARLIN on sm_110 (Jetson Thor).

The VLLM_CUTLASS NVFP4 path crashes on sm_110a (illegal memory access in
scaled_fp4_experts_quant), so auto-selection must not pick it. Restricting
AVAILABLE_BACKENDS to MARLIN for capability family 110 lets us keep the
global `--moe-backend auto`, which the MTP draft model needs (its MoE layers
are unquantized and reject an explicit `marlin` backend).

Idempotent: re-runs are a no-op (sentinel-guarded).
"""
import pathlib
import sys
import sysconfig

P = pathlib.Path(
    sysconfig.get_paths()["purelib"]
) / "vllm/model_executor/layers/fused_moe/oracle/nvfp4.py"
SENTINEL = "# thor-nvfp4-marlin:"

if not P.exists():
    print("[patch_nvfp4_marlin] nvfp4 oracle not present — skipping", flush=True)
    sys.exit(0)

src = P.read_text()
if SENTINEL in src:
    print("[patch_nvfp4_marlin] already patched", flush=True)
    sys.exit(0)

IMPORT_OLD = "from vllm.logger import init_logger\n"
IMPORT_NEW = (
    "from vllm.logger import init_logger\n"
    "from vllm.platforms import current_platform\n"
)

LIST_OLD = (
    "        NvFp4MoeBackend.MARLIN,\n"
    "        NvFp4MoeBackend.HUMMING,\n"
    "        NvFp4MoeBackend.EMULATION,\n"
    "    ]\n"
)
LIST_NEW = (
    "        NvFp4MoeBackend.MARLIN,\n"
    "        NvFp4MoeBackend.HUMMING,\n"
    "        NvFp4MoeBackend.EMULATION,\n"
    "    ]\n"
    f"    {SENTINEL} the VLLM_CUTLASS NVFP4 kernels crash on sm_110a\n"
    "    # (illegal memory access in scaled_fp4_experts_quant). With\n"
    "    # VLLM_THOR_NVFP4_MARLIN=1 restrict auto-selection to MARLIN; by\n"
    "    # default leave auto alone so FlashInfer backends (enabled by the\n"
    "    # sm_110 family remap) can be tried first.\n"
    "    import os\n"
    "    if os.environ.get(\"VLLM_THOR_NVFP4_MARLIN\", \"0\") == \"1\" and \\\n"
    "            current_platform.is_device_capability_family(110):\n"
    "        AVAILABLE_BACKENDS = [NvFp4MoeBackend.MARLIN]\n"
)

if IMPORT_OLD not in src:
    print("[patch_nvfp4_marlin] ERROR: import anchor not found", flush=True)
    sys.exit(1)
if LIST_OLD not in src:
    print("[patch_nvfp4_marlin] ERROR: AVAILABLE_BACKENDS anchor not found", flush=True)
    sys.exit(1)

src = src.replace(IMPORT_OLD, IMPORT_NEW, 1)
src = src.replace(LIST_OLD, LIST_NEW, 1)
P.write_text(src)

import ast

ast.parse(P.read_text())
print("[patch_nvfp4_marlin] patched OK (sm_110 -> NVFP4 MARLIN only)", flush=True)
