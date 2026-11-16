#!/usr/bin/env python3
"""Align-aware hash_block_size back-off for hybrid GDN+mamba+MoE + DFlash.

Adapted from Entrpi/qwen3.5-122B-A10B-on-spark/runtime/patch_prefix_align.py
for this image's installed vLLM path (python3.13).

Root cause: page-size unification scales the target's mamba+attention block UP
(e.g. 2240 -> 4480) to match the larger DFlash drafter page, while the drafter
group stays at 2240. resolve_kv_cache_block_sizes then sees a MambaSpec whose
block_size != cache_config.block_size and takes its back-off branch, forcing
hash_block_size = LCM = 4480. The drafter group (2240) is not divisible by 4480,
so HybridKVCacheCoordinator.__init__ aborts with
"block_size must be divisible by hash_block_size".

The GCD (2240) divides every group and is the correct finest-common hash
granularity. The back-off only needs to fire for genuinely non-align mamba
(mamba_cache_mode != "align"); the bare block_size mismatch is a buggy proxy
that also trips for align-mode mamba scaled up by unification. This patch makes
the back-off align-aware.

Idempotent: re-runs are a no-op (sentinel-guarded).
"""
import pathlib
import sys
import sysconfig

P = pathlib.Path(
    sysconfig.get_paths()["purelib"]
) / "vllm/v1/core/kv_cache_utils.py"
SENTINEL = "# thor-prefix-align:"

if not P.exists():
    print(f"[patch_prefix_align] ERROR: {P} not found", flush=True)
    sys.exit(1)

src = P.read_text()
if SENTINEL in src:
    print("[patch_prefix_align] already patched", flush=True)
    sys.exit(0)

OLD = (
    "    # Mamba groups with block_size != cache_config.block_size\n"
    '    # (mamba_cache_mode != "align") break divisibility; back off to the\n'
    "    # scheduler block size.\n"
    "    if any(\n"
    "        isinstance(g.kv_cache_spec, MambaSpec)\n"
    "        and g.kv_cache_spec.block_size != cache_config.block_size\n"
    "        for g in groups\n"
    "    ):\n"
    "        return scheduler_block_size, scheduler_block_size\n"
)
NEW = (
    f"    {SENTINEL} back off ONLY when mamba is genuinely non-align. A mamba\n"
    "    # group whose block_size != cache_config.block_size while\n"
    '    # mamba_cache_mode == "align" just means page-size unification scaled\n'
    "    # the block up (e.g. to match a larger DFlash drafter page); the GCD\n"
    "    # below still divides every group, so fine hashing stays valid.\n"
    '    if getattr(cache_config, "mamba_cache_mode", "none") != "align" and any(\n'
    "        isinstance(g.kv_cache_spec, MambaSpec)\n"
    "        and g.kv_cache_spec.block_size != cache_config.block_size\n"
    "        for g in groups\n"
    "    ):\n"
    "        return scheduler_block_size, scheduler_block_size\n"
)

if OLD not in src:
    # Newer vLLM restructured this logic and is already align-aware: the
    # back-off fires only for a mamba group that is not an align group
    # (`is_mamba_group(group) and not is_mamba_align_group(group)`), which is
    # the fix this patch exists to apply. Check both the old mode comparison
    # and the new helper so variable renames don't break detection.
    if (
        'mamba_cache_mode != "align"' in src
        or "is_mamba_align_group" in src
        or "is_mamba_group" in src
    ):
        print(
            "[patch_prefix_align] upstream back-off is already align-aware "
            "- nothing to do",
            flush=True,
        )
        sys.exit(0)
    print(
        "[patch_prefix_align] ERROR: back-off anchor not found - vLLM source differs",
        flush=True,
    )
    sys.exit(1)

P.write_text(src.replace(OLD, NEW, 1))
print("[patch_prefix_align] patched OK (align-aware back-off)", flush=True)