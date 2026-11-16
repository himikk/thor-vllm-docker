#!/usr/bin/env python3
"""Re-add RoutedExpertsLists to vllm.v1.outputs for the pinned vllm-omni rev.

Upstream removed the routed-experts plumbing from v1 outputs after our vllm
pin base, while vllm-omni (651b0322, last sched-utils edit 2026-09-20) still
does `from vllm.v1.outputs import RoutedExpertsLists`. Type-only shim: with
the runtime plumbing gone omni receives None and treats AR->DiT expert
routing as disabled, so import compatibility is all we need here. Drop this
patcher once vllm-omni rebases past the refactor.

Idempotent: re-runs are a no-op (sentinel-guarded, upstream-restored check).
"""
import pathlib
import sys
import sysconfig

P = pathlib.Path(sysconfig.get_paths()["purelib"]) / "vllm/v1/outputs.py"
SENTINEL = "# thor-omni-compat:"

src = P.read_text()
if SENTINEL in src:
    print("[patch_omni_compat] already applied - skipping", flush=True)
    sys.exit(0)
if "RoutedExpertsLists" in src:
    print("[patch_omni_compat] upstream restored the class - skipping", flush=True)
    sys.exit(0)

SHIM = '''

# thor-omni-compat: vllm-omni (pinned rev) imports this; upstream removed it
# from v1 outputs during the routed-experts refactor. Type-only shim.
import numpy as np


class RoutedExpertsLists(NamedTuple):
    routing_data: np.ndarray
    slot_mapping: np.ndarray
'''
P.write_text(src + SHIM)
import py_compile

py_compile.compile(str(P), doraise=True)
print("[patch_omni_compat] RoutedExpertsLists shim installed", flush=True)
