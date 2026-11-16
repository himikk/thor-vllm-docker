#!/usr/bin/env python3
"""Fix vllm-quant-kernels QuantizedLogitsProcessor for newer vLLM.

vLLM added a ``skip_gather`` parameter to ``LogitsProcessor._get_logits`` and
calls it positionally, which breaks the OOT plugin's 3-arg override with
``TypeError: _get_logits() takes 4 positional arguments but 5 were given``.

Add the parameter (default False) and forward it to the parent class.

Idempotent: sentinel-guarded; skipped if the plugin is absent or already
matches the new signature.
"""
import pathlib
import sys
import sysconfig

P = (
    pathlib.Path(sysconfig.get_paths()["purelib"])
    / "vllm_quant_kernels/_quant.py"
)
SENTINEL = "# thor-skip-gather:"

if not P.exists():
    print("[patch_quant_logits_sig] vllm_quant_kernels not found - skip", flush=True)
    sys.exit(0)

src = P.read_text()
if SENTINEL in src or "skip_gather: bool = False" in src:
    print("[patch_quant_logits_sig] already patched", flush=True)
    sys.exit(0)

OLD_SIG = (
    "    def _get_logits(\n"
    "        self,\n"
    "        hidden_states: torch.Tensor,\n"
    "        lm_head: VocabParallelEmbedding,\n"
    "        embedding_bias: Optional[torch.Tensor],\n"
    "    ) -> Optional[torch.Tensor]:\n"
)
NEW_SIG = (
    "    def _get_logits(\n"
    "        self,\n"
    "        hidden_states: torch.Tensor,\n"
    "        lm_head: VocabParallelEmbedding,\n"
    "        embedding_bias: Optional[torch.Tensor],\n"
    f"        skip_gather: bool = False,  {SENTINEL}\n"
    "    ) -> Optional[torch.Tensor]:\n"
)

OLD_SUPER = "return super()._get_logits(hidden_states, lm_head, embedding_bias)"
NEW_SUPER = (
    "return super()._get_logits("
    "hidden_states, lm_head, embedding_bias, skip_gather)"
)

if OLD_SIG not in src or OLD_SUPER not in src:
    print(
        "[patch_quant_logits_sig] ERROR: anchors not found - plugin source differs",
        flush=True,
    )
    sys.exit(1)

src = src.replace(OLD_SIG, NEW_SIG, 1)
src = src.replace(OLD_SUPER, NEW_SUPER, 1)
P.write_text(src)

import ast

ast.parse(P.read_text())
print("[patch_quant_logits_sig] patched OK (skip_gather forwarded)", flush=True)
