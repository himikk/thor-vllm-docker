"""Env-gated switch of the QSA block selection to the deterministic kernel (patches/kernel-det),
from jschmied/qwen38-flash-next-gb10@20f64c4c (upstream vllm#55122) via
blazux/qwen3.8-Flash-DGX; no license at the pin — attribution: @jschmied.
built standalone as `_C_det` (see patches/kernel-det/build_det.py).
  THOR_QSA_DET_TOPK=1        use _C_det.persistent_topk instead of _C.persistent_topk
  THOR_QSA_DET_LIB=<path>    the .so (default /opt/llm/kernel-det/_C_det.so)
The kernel only instantiates k in {512, 1024, 2048} and asserts
chunk_size >= TopK, i.e. it needs at least k candidate columns. With fewer
columns than k (short prompts, cudagraph profile dummies) the wrapper
routes to _qsa_exact_topk from patch_qsa_exact_topk.py — same selection,
same -1 padding contract, deterministic; the stock kernel has no such
assert and the exact path mirrors its output.
Inert without THOR_QSA_DET_TOPK. Composes with patch_qsa_exact_topk.py
(THOR_QSA_EXACT_TOPK wins when set; this patch requires it to be applied).
`off` removes byte-exactly."""
import sys
import os
# Target: the vLLM package of the interpreter running this script. The _topk
# dispatcher lives in nvidia/ops/qsa_indexer.py (moved out of qsa.py when the
# Triton scoring kernels landed, ~#54873); the old qsa.py path is kept as a
# fallback for older pins. Override with VLLM_QSA_PY=<path to the target .py>.
def _find_target():
    if os.environ.get("VLLM_QSA_PY"): return os.environ["VLLM_QSA_PY"]
    import vllm
    root = os.path.dirname(vllm.__file__)
    for rel in ("models/qwen4_exp/nvidia/ops/qsa_indexer.py",
                "models/qwen4_exp/nvidia/ops/qsa.py"):
        if os.path.exists(os.path.join(root, rel)): return os.path.join(root, rel)
    raise SystemExit("qsa dispatcher not found under " + root + " (set VLLM_QSA_PY)")
TARGET = _find_target()
ANCHOR = '''    topk_op = (
        torch.ops._C.cooperative_topk
        if use_cooperative_topk
        else torch.ops._C.persistent_topk
    )
'''
NEW = '''    # ---- QSADET (jschmied 2026-09-03) ----
    import os as _os
    if _os.environ.get("THOR_QSA_DET_TOPK", "0") not in ("", "0"):
        if not getattr(_topk, "_qsadet_loaded", False):
            _lib = _os.environ.get("THOR_QSA_DET_LIB", "/opt/llm/kernel-det/_C_det.so")
            torch.ops.load_library(_lib)
            _topk._qsadet_loaded = True
            print(f"QSADET active: {_lib}", flush=True)
        topk_op = _qsa_det_topk
    else:
        topk_op = (
            torch.ops._C.cooperative_topk
            if use_cooperative_topk
            else torch.ops._C.persistent_topk
        )
    # ---- end QSADET ----
'''
WRAPPER = '''

# thor-qsa-det-topk-wrapper: deterministic dispatch (THOR_QSA_DET_TOPK=1)
_QSA_DET_K = (512, 1024, 2048)


def _qsa_det_topk(logits, visible_blocks, blocks, workspace, block_topk, columns):
    """Deterministic QSA top-k: kernel when possible, exact torch.topk otherwise.

    _C_det.persistent_topk instantiates only k in {512, 1024, 2048} and
    asserts chunk_size >= TopK (needs >= k candidate columns). With fewer
    columns than k the top-k degenerates to "all visible blocks" — route to
    _qsa_exact_topk (patch_qsa_exact_topk.py), which handles columns < k
    with the same -1 padding contract the expansion kernel masks on.
    """
    if columns < block_topk or block_topk not in _QSA_DET_K:
        _qsa_exact_topk(logits, visible_blocks, blocks, block_topk, columns)
        return
    torch.ops._C_det.persistent_topk(
        logits, visible_blocks, blocks, workspace, block_topk, columns
    )
'''
s = open(TARGET).read()
if sys.argv[1:] and sys.argv[1] == "off":
    ok = True
    if NEW in s:
        s = s.replace(NEW, ANCHOR)
    else:
        print("  qsadet inline block not found"); ok = False
    if WRAPPER in s:
        s = s.replace(WRAPPER, "")
    else:
        print("  qsadet wrapper not found"); ok = False
    if ok:
        open(TARGET, "w").write(s); print("  qsadet REMOVED")
else:
    if "QSADET" in s: print("  qsadet already installed"); raise SystemExit
    if "# thor-qsa-exact-topk:" not in s:
        print("  ERROR: patch_qsa_exact_topk.py not applied — the columns<k "
              "fallback needs _qsa_exact_topk"); raise SystemExit(1)
    assert s.count(ANCHOR) == 1, "anchor"
    s = s.replace(ANCHOR, NEW) + WRAPPER
    open(TARGET, "w").write(s)
    print("  qsadet INSTALLED (inert unless THOR_QSA_DET_TOPK=1; exact fallback "
          "for columns<k or k not in {512,1024,2048})")
