#!/usr/bin/env python3
"""Exact (deterministic) top-k for the QSA indexer on qwen4_exp.

persistent_topk is non-deterministic and can silently drop top-k candidates
when many values share a coarse histogram bin (vllm#51782; confirmed on GB10
by blazux/qwen3.8-Flash-DGX#3 and independently on V100). The cooperative
kernel is unusable on sm_110a (see patch_qsa_topk_sm110), so this box always
runs the broken persistent kernel — including decode rows=1 shapes.

THOR_QSA_EXACT_TOPK=1 replaces the kernel call with an exact torch.topk over
the visible columns: deterministic, no dropped candidates. Prefill cost
~10-40% on long prompts (README-measured on GB10); decode unchanged.

Applies on top of patch_qsa_topk_sm110.py (which forces persistent_topk on
this box). Idempotent: sentinel-guarded.
"""
import pathlib
import sys
import sysconfig

P = (
    pathlib.Path(sysconfig.get_paths()["purelib"])
    / "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py"
)
SENTINEL = "# thor-qsa-exact-topk:"

if not P.exists():
    print(
        "[patch_qsa_exact_topk] qwen4_exp model not present — skipping",
        flush=True,
    )
    sys.exit(0)

src = P.read_text()
if SENTINEL in src:
    print("[patch_qsa_exact_topk] already patched", flush=True)
    sys.exit(0)

CALL = (
    "    topk_op(\n"
    "        logits,\n"
    "        visible_blocks,\n"
    "        block_indices,\n"
    "        topk_workspace,\n"
    "        block_topk,\n"
    "        logits.shape[1],\n"
    "    )\n"
)
if src.count(CALL) != 1:
    print(
        "[patch_qsa_exact_topk] ERROR: topk call site not found exactly once",
        flush=True,
    )
    sys.exit(1)

src = src.replace(
    CALL,
    "    if _QSA_TOPK_MODE == \"1\":\n"
    "        _qsa_exact_topk(logits, visible_blocks, block_indices,\n"
    "                        block_topk, logits.shape[1])\n"
    "    else:\n"
    "        topk_op(\n"
    "            logits,\n"
    "            visible_blocks,\n"
    "            block_indices,\n"
    "            topk_workspace,\n"
    "            block_topk,\n"
    "            logits.shape[1],\n"
    "        )\n",
    1,
)
src = src.replace("import torch\n", "import torch\nimport os\n", 1)

src += f'''

# {SENTINEL} exact top-k (THOR_QSA_EXACT_TOPK=1), see vllm#51782
_QSA_TOPK_MODE = os.environ.get("THOR_QSA_EXACT_TOPK", "0").strip().lower()
if _QSA_TOPK_MODE in ("true", "yes", "on"):
    _QSA_TOPK_MODE = "1"
_QSA_COLS_CACHE: dict = {{}}


def _qsa_cols(columns: int, device) -> torch.Tensor:
    key = (columns, device)
    t = _QSA_COLS_CACHE.get(key)
    if t is None:
        t = torch.arange(columns, device=device, dtype=torch.int32)
        _QSA_COLS_CACHE[key] = t
    return t


def _qsa_exact_topk(logits, visible_blocks, blocks, block_topk, columns):
    """Exact, deterministic block top-k via torch.topk.

    Columns >= visible_blocks[row] are never written by the scoring kernel
    (torch.empty workspace), so mask them before ranking. The expansion
    kernel reads only min(visible, block_topk) entries per row; slots past
    that are don't-care (-1 for hygiene).
    """
    cols = _qsa_cols(columns, logits.device)
    logits[:, :columns].masked_fill_(
        cols[None, :] >= visible_blocks[:, None], float("-inf")
    )
    k = min(block_topk, columns)
    idx = torch.topk(logits[:, :columns], k, dim=1, sorted=False).indices
    if k < block_topk:
        blocks[:, :k].copy_(idx)
        blocks[:, k:].fill_(-1)
    else:
        blocks.copy_(idx)
'''

import ast

ast.parse(src)
P.write_text(src)
print("[patch_qsa_exact_topk] patched OK (opt-in via THOR_QSA_EXACT_TOPK=1)", flush=True)
