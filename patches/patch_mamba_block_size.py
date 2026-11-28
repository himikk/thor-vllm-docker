#!/usr/bin/env python3
"""Fix prefix caching (mamba align mode) for hybrid models with a small-block
KV group (Qwen3.8-Flash-Next QSA raw-key ring, block 8/16).

EngineCore (v1/engine/core.py) overwrites cache_config.block_size with the MIN
block size across KV groups after kv-cache init. Two consumers then wrongly
use it as the *mamba* block size (1600 for this model):

1. mamba_hybrid.add_request seeds the running-state slot as
   (num_computed - 1) // cache_config.block_size  ->  e.g. (3200-1)//8 = 399
   instead of //1600 = 1; reads past the block-table row and restores an
   ALL-ZERO Mamba state on prefix hits -> silently wrong answers.
2. scheduler splits prefill on cache_config.block_size boundaries, so chunk
   edges never land on mamba boundaries and states are almost never cached.

Fix (ported from blazux/qwen3.8-Flash-DGX patch_mamba_block_size.py):
1. mamba_hybrid: use mamba_block_size (falls back to block_size when None).
2. scheduler: use self.block_size (the scheduler's LCM block size), which
   equals the mamba block size in align mode.

Idempotent: sentinel-guarded; no-op when mamba_hybrid is absent.
"""
import pathlib
import sys
import sysconfig

PURELIB = pathlib.Path(sysconfig.get_paths()["purelib"])
MH = PURELIB / "vllm/v1/worker/gpu/model_states/mamba_hybrid.py"
SC = PURELIB / "vllm/v1/core/sched/scheduler.py"
SENTINEL = "# thor-mamba-block-size:"

if not MH.exists():
    print(
        "[patch_mamba_block_size] mamba_hybrid.py not present — skipping",
        flush=True,
    )
    sys.exit(0)

# --- 1. mamba_hybrid: seed with the mamba block size, not the min one ---
s = MH.read_text()
if SENTINEL not in s:
    UPSTREAM_FIXED = "                (new_req_data.num_computed_tokens - 1) // mamba_block_size\n"
    a = "                (new_req_data.num_computed_tokens - 1) // self.cache_config.block_size\n"
    if UPSTREAM_FIXED in s:
        print(
            "[patch_mamba_block_size] upstream mamba seed fix present - not needed",
            flush=True,
        )
    elif s.count(a) != 1:
        print(
            "[patch_mamba_block_size] ERROR: mamba_hybrid seed anchor not found",
            flush=True,
        )
        sys.exit(1)
    else:
        s = s.replace(
            a,
            f"                {SENTINEL} cache_config.block_size is the MIN group\n"
            "                # block size (QSA ring: 8/16), not the mamba block size\n"
            "                (new_req_data.num_computed_tokens - 1)\n"
            "                // (self.cache_config.mamba_block_size or self.cache_config.block_size)\n",
            1,
        )
        MH.write_text(s)
        import ast

        ast.parse(s)
        print("[patch_mamba_block_size] mamba_hybrid seed fixed", flush=True)
else:
    print("[patch_mamba_block_size] mamba_hybrid already patched", flush=True)

# --- 2. scheduler: split prefill on the scheduler block size ---
t = SC.read_text()
B_SCHED = f"        block_size = self.block_size  {SENTINEL} scheduler block size (LCM of groups) == mamba block size\n"
if SENTINEL not in t:
    b = "        block_size = self.cache_config.block_size\n        # The last block-aligned position whose state can be cached. With\n"
    if t.count(b) == 1:
        t = t.replace(b, B_SCHED + "        # The last block-aligned position whose state can be cached. With\n", 1)
        SC.write_text(t)
        import ast

        ast.parse(t)
        print("[patch_mamba_block_size] scheduler split fixed", flush=True)
    elif "_mamba_block_aligned_split" in t:
        # 0.34.1rc0 rewrote the split into _mamba_block_aligned_split() and
        # derives cache_config.block_size from the prefix-cacheable groups only
        # (engine/core.py "Exclude groups that opt out of prefix caching"), so
        # the QSA ring's small block no longer drags it below the mamba block.
        # The split now aligns to the right size by itself.
        print(
            "[patch_mamba_block_size] upstream block-aligned split present - not needed",
            flush=True,
        )
    else:
        print(
            "[patch_mamba_block_size] ERROR: scheduler split anchor not found",
            flush=True,
        )
        sys.exit(1)
else:
    print("[patch_mamba_block_size] scheduler already patched", flush=True)

print("[patch_mamba_block_size] done", flush=True)
