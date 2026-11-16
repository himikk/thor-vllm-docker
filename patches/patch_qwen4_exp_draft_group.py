#!/usr/bin/env python3
"""Annotate the qwen4_exp MTP draft group so prefix reuse survives MTP.

Without an annotated eagle group, consumers flag EVERY group as a draft
group; Mamba groups cannot satisfy the widened lookup window, so prefix
reuse drops to zero whenever MTP is enabled (warning at
_warn_if_unannotated_eagle_mamba).

The qwen4_exp MTP draft registers a full-attention layer last (its own
QSA spec, no `non_causal_multi_token_decode` marker, no PLE companion),
so the existing DeepseekV4 positional fallback (rule 2: flag the group
holding the last registered layer) is valid here too. This patch
generalizes the model-type gate to cover qwen4_exp and enables rule 2
on the generic (non-packed) grouping path as well, which partitions
filtered_spec and therefore locates the draft layer's group correctly.

Idempotent: re-runs are a no-op (sentinel-guarded).
"""
import pathlib
import sys
import sysconfig

# Grouping/annotation helpers moved kv_cache_utils.py -> kv_cache_planning.py
# (Oct 2026); keep both paths so the patch stays usable across pins.
CANDIDATES = [
    "vllm/v1/core/kv_cache_planning.py",
    "vllm/v1/core/kv_cache_utils.py",
]
SENTINEL = "thor-qwen4exp-draft-group"

purelib = pathlib.Path(sysconfig.get_paths()["purelib"])
P = next((purelib / rel for rel in CANDIDATES if (purelib / rel).exists()), None)

if P is None:
    print(
        f"[patch_qwen4_exp_draft_group] ERROR: none of {', '.join(CANDIDATES)} found",
        flush=True,
    )
    sys.exit(1)

src = P.read_text()
if SENTINEL in src:
    print("[patch_qwen4_exp_draft_group] already patched", flush=True)
    sys.exit(0)

if (
    "_uses_trailing_mtp_layers" in src
    and 'spec_config.method == "mtp"' in src
):
    print(
        "[patch_qwen4_exp_draft_group] upstream trailing-layer fallback covers "
        "method=mtp natively - patch not needed",
        flush=True,
    )
    sys.exit(0)

if "spec.is_draft" in src:
    print(
        "[patch_qwen4_exp_draft_group] upstream is_draft spec marker covers "
        "the draft group natively - patch not needed",
        flush=True,
    )
    sys.exit(0)

OLD_HELPER = (
    "def _is_deepseek_v4_eagle(vllm_config: VllmConfig) -> bool:\n"
    "    spec_config = vllm_config.speculative_config\n"
    "    if spec_config is None or not spec_config.use_eagle():\n"
    "        return False\n"
    "    model_config = vllm_config.model_config\n"
    "    return model_config is not None and model_config.hf_config.model_type in (\n"
    '        "deepseek_v4",\n'
    '        "deepseek_v41",\n'
    "    )\n"
)
NEW_HELPER = (
    "def _is_deepseek_v4_eagle(vllm_config: VllmConfig) -> bool:\n"
    f"    # {SENTINEL}: generalized positional-fallback gate. Besides\n"
    "    # deepseek_v4, qwen4_exp MTP qualifies: its draft registers a\n"
    "    # full-attention layer last with no spec marker (same QSA spec\n"
    "    # as the target's full-attention layers, no PLE companion).\n"
    "    spec_config = vllm_config.speculative_config\n"
    "    if spec_config is None or not spec_config.use_eagle():\n"
    "        return False\n"
    "    model_config = vllm_config.model_config\n"
    "    if model_config is None:\n"
    "        return False\n"
    "    return model_config.hf_config.model_type in (\n"
    '        "deepseek_v4",\n'
    '        "deepseek_v41",\n'
    '        "qwen4_exp",\n'
    "    )\n"
)

OLD_GENERIC = (
    "    _annotate_eagle_groups(vllm_config, kv_cache_spec, groups)\n"
    "    _warn_if_unannotated_eagle_mamba(vllm_config, groups)\n"
    "    return groups\n"
)
NEW_GENERIC = (
    f"    # {SENTINEL}: rule 2 is valid on this path too -- groups partition\n"
    "    # filtered_spec and the draft attention layer is the last entry of\n"
    "    # kv_cache_spec for the gated model types.\n"
    "    _annotate_eagle_groups(\n"
    "        vllm_config,\n"
    "        kv_cache_spec,\n"
    "        groups,\n"
    "        use_deepseek_v4_fallback=_is_deepseek_v4_eagle(vllm_config),\n"
    "    )\n"
    "    _warn_if_unannotated_eagle_mamba(vllm_config, groups)\n"
    "    return groups\n"
)

failed = False
for label, old, new in (
    ("helper", OLD_HELPER, NEW_HELPER),
    ("generic-path", OLD_GENERIC, NEW_GENERIC),
):
    if old not in src:
        if "can be located positionally" in src:
            # Upstream #55390 (merged 2026-09-22) annotates the draft group
            # positionally for method="mtp" and removed _is_deepseek_v4_eagle.
            # The positional rule covers qwen4_exp, so this patch is obsolete.
            print(
                "[patch_qwen4_exp_draft_group] upstream positional draft-group "
                "annotation present (#55390) - patch not needed",
                flush=True,
            )
            sys.exit(0)
        print(
            f"[patch_qwen4_exp_draft_group] ERROR: {label} target block "
            "not found - vLLM source differs",
            flush=True,
        )
        failed = True

if failed:
    sys.exit(1)

src = src.replace(OLD_HELPER, NEW_HELPER, 1)
src = src.replace(OLD_GENERIC, NEW_GENERIC, 1)
P.write_text(src)
print(
    "[patch_qwen4_exp_draft_group] patched OK "
    "(qwen4_exp positional fallback, packed + generic paths)",
    flush=True,
)
