#!/usr/bin/env python3
"""flashinfer autotune compat: tolerate missing set_autotune_process_group.

vLLM main (810bc3250) imports set_autotune_process_group from
flashinfer.autotuner in flashinfer_autotune(); our pinned flashinfer
0.6.15 does not have it (added upstream later). The function only points
the AutoTuner at a dedicated CPU group so tactic timings are averaged
across ranks; on TP=1 (group=None) the default behavior is already
correct, so guarding the import and both calls keeps autotune working
on single-GPU Thor and fixes the ImportError crash at warmup.

Idempotent: re-runs are a no-op (sentinel-guarded).
"""
import pathlib
import sys
import sysconfig

P = pathlib.Path(
    sysconfig.get_paths()["purelib"]
) / "vllm/model_executor/warmup/kernel_warmup.py"
SENTINEL = "thor-flashinfer-autotune-compat"

if not P.exists():
    print(f"[patch_flashinfer_autotune_compat] ERROR: {P} not found", flush=True)
    sys.exit(1)

src = P.read_text()
if SENTINEL in src:
    print("[patch_flashinfer_autotune_compat] already patched", flush=True)
    sys.exit(0)

OLD_IMPORT = (
    "    from flashinfer.autotuner import AutoTuner, set_autotune_process_group\n"
)
NEW_IMPORT = (
    "    from flashinfer.autotuner import AutoTuner\n"
    f"    # {SENTINEL}: present only in newer flashinfer; used to average\n"
    "    # tactic timings across ranks. Older flashinfer defaults to the\n"
    "    # world group, which is exact on TP=1, so guard import and calls.\n"
    "    try:\n"
    "        from flashinfer.autotuner import set_autotune_process_group\n"
    "    except ImportError:\n"
    "        set_autotune_process_group = None\n"
)

OLD_CALL = (
    "    group = tune_group.cpu_group if tune_group.world_size > 1 else None\n"
    "    set_autotune_process_group(group)\n"
)
OLD_FIN = "        set_autotune_process_group(None)\n"
NEW_CALL = (
    "    group = tune_group.cpu_group if tune_group.world_size > 1 else None\n"
    "    if set_autotune_process_group is not None:\n"
    "        set_autotune_process_group(group)\n"
)
NEW_FIN = (
    "        if set_autotune_process_group is not None:\n"
    "            set_autotune_process_group(None)\n"
)

failed = False
for label, old in (("import", OLD_IMPORT), ("call-site", OLD_CALL), ("finally", OLD_FIN)):
    if old not in src:
        print(
            f"[patch_flashinfer_autotune_compat] ERROR: {label} target block "
            "not found - vLLM source differs",
            flush=True,
        )
        failed = True

if failed:
    sys.exit(1)

src = src.replace(OLD_IMPORT, NEW_IMPORT, 1)
src = src.replace(OLD_CALL, NEW_CALL, 1)
src = src.replace(OLD_FIN, NEW_FIN, 1)
P.write_text(src)
print(
    "[patch_flashinfer_autotune_compat] patched OK "
    "(guarded set_autotune_process_group)",
    flush=True,
)
