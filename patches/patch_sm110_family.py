#!/usr/bin/env python3
"""Remap device capability family 11 -> 10 (sm_110a -> Blackwell datacenter family).

sm_110 (Jetson Thor) has full tcgen05/TMEM (same class as SM100); upstream
vLLM gates SM100-family features (TRTLLM MoE kernels incl. NVFP4, DeepGEMM,
FlashInfer backends) on ``is_device_capability_family(100)``, which excludes
11.x. Remapping makes those backends selectable on Thor.

Idempotent: re-runs are a no-op (sentinel-guarded).
"""
import pathlib
import sys
import sysconfig

P = pathlib.Path(
    sysconfig.get_paths()["purelib"]
) / "vllm/platforms/interface.py"
SENTINEL = "# thor-sm110-family:"

if not P.exists():
    print("[patch_sm110_family] platforms/interface.py not found", flush=True)
    sys.exit(1)

src = P.read_text()
if SENTINEL in src:
    print("[patch_sm110_family] already patched", flush=True)
    sys.exit(0)

OLD = (
    "        current_capability = cls.get_device_capability(device_id=device_id)\n"
    "        if current_capability is None:\n"
    "            return False\n"
    "        return (current_capability.to_int() // 10) == (capability // 10)\n"
)
NEW = (
    "        current_capability = cls.get_device_capability(device_id=device_id)\n"
    "        if current_capability is None:\n"
    "            return False\n"
    f"        {SENTINEL} sm_110 (Jetson Thor) is architecturally a Blackwell\n"
    "        # datacenter derivative (tcgen05/TMEM); map it into family 10 so\n"
    "        # SM100-gated backends (TRTLLM NVFP4/FP8 MoE, FlashInfer, ...)\n"
    "        # are selectable. OFF by default: FlashInfer's JIT refuses major\n"
    "        # 11 for TRTLLM/GDN kernels, so the remap only routes into broken\n"
    "        # paths today. Enable with VLLM_THOR_SM110_FAMILY=1.\n"
    "        cc_int = current_capability.to_int()\n"
    "        if cc_int == 110:\n"
    "            import os\n"
    "            if os.environ.get(\"VLLM_THOR_SM110_FAMILY\", \"0\") == \"1\":\n"
    "                cc_int = 100\n"
    "        return (cc_int // 10) == (capability // 10)\n"
)

if OLD not in src:
    print(
        "[patch_sm110_family] ERROR: target block not found - vLLM source differs",
        flush=True,
    )
    sys.exit(1)

P.write_text(src.replace(OLD, NEW, 1))
print("[patch_sm110_family] patched OK (family 11 -> 10)", flush=True)
