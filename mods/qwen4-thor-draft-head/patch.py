#!/usr/bin/env python3
"""Cheaper logits and drafter for MTP speculative decoding (FP4-Local on Thor).

Port of NemoClaw's `qwen4exp-draft-head` overlay (vLLM 0.33, forum 389198) to
our vLLM 0.34 tree.  The overlay's files were rebased with a three-way merge
(base = v0.33.0, ours = 0.34, theirs = overlay); the five conflicts were
resolved by hand and are marked `[thor]` in the files.  Every feature is still
gated by its own env variable, so installing the files changes nothing until a
switch is set:

  QWEN4EXP_DRAFT_VOCAB=/path/ids.npy  reduced draft vocabulary (its own head)
  QWEN4EXP_DRAFT_HEAD_FP8=1           online 8-bit for the reduced draft head
  QWEN4EXP_MTP_DENSE_FP8=1            online 8-bit for the BF16 dense MTP parts
  QWEN4EXP_LM_HEAD_SCREENED=1         screened target lm_head (FP8 copy + top-k)
  QWEN4EXP_HC_FP8=1                   online 8-bit for the HC projections
  QWEN4EXP_FP8_FORMAT=<fmt>           fp8_per_block (default) | mxfp8 | ...
  QWEN4EXP_LM_HEAD_MXFP8=1            online MXFP8 target head (n3 recipe)

Because this mod replaces whole files, it pins the pristine 0.34 content by
SHA-256: on a vLLM bump the mod refuses to install instead of reverting upstream
fixes.  Idempotent: a second run sees the replacement hash and skips.
"""

from __future__ import annotations

import hashlib
import pathlib
import py_compile
import shutil
import sysconfig

PURELIB = pathlib.Path(sysconfig.get_paths()["purelib"])
PACKAGE = PURELIB / "vllm/models/qwen4_exp/nvidia"
FILES = pathlib.Path(__file__).resolve().parent / "files"
SENTINEL = "THOR_DRAFT_HEAD"

# pristine 0.34 content -> replacement, per target file.
REPLACED = {
    "model.py": "2260e898d1960a8f71bc30d0a810ac3bdedb23bab478d89a21fc5e9e2e61526a",
    "mtp.py": "d29879708c043ac9fbd57fbd2b339795082988cb60de52b36267705b6a32c53f",
    "hyperconnection.py": "7ec1ba499fc11eaceb630ea2edbf04fb0ba8ea9152c699b31355dd18d29b9ee7",
}
# new modules, installed next to the model files.
ADDED = ["draft_head.py", "screened_head.py", "hc_fp8.py"]
# The resolution kept 0.34 call sites; if one of these disappears the merge was
# redone wrongly (or upstream moved), so fail loudly.
KEPT_034 = {
    "model.py": ["topk_indices_buffer is None", "get_pp_group().is_last_rank"],
    "mtp.py": ["get_fused_shared_expert_layers(", "fused_pre_fc_norms_split"],
    "hyperconnection.py": ["hc_fp8_quant_config"],
}


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if not PACKAGE.is_dir():
        raise SystemExit(f"[draft-head] missing package dir: {PACKAGE}")
    for name, pristine in REPLACED.items():
        target = PACKAGE / name
        src = FILES / name
        if not target.exists():
            raise SystemExit(f"[draft-head] missing file: {target}")
        current = sha256(target)
        if current == sha256(src):
            print(f"[draft-head] already installed: {name}", flush=True)
            continue
        if current != pristine:
            raise SystemExit(
                f"[draft-head] {name} is neither the pinned 0.34 file nor our "
                f"port (sha256 {current[:12]}); the image moved — re-port the "
                "overlay before enabling this mod"
            )
        text = src.read_text()
        for needle in KEPT_034[name]:
            if needle not in text:
                raise SystemExit(
                    f"[draft-head] {name} lost a 0.34 call site ({needle!r}); "
                    "the hand-merged file is stale"
                )
        shutil.copyfile(src, target)
        py_compile.compile(str(target), doraise=True)
        print(f"[draft-head] installed: {name}", flush=True)
    for name in ADDED:
        target = PACKAGE / name
        src = FILES / name
        if target.exists():
            if sha256(target) != sha256(src):
                raise SystemExit(
                    f"[draft-head] {name} exists with different content; not "
                    "overwriting a file this mod did not write"
                )
            print(f"[draft-head] already installed: {name}", flush=True)
            continue
        shutil.copyfile(src, target)
        py_compile.compile(str(target), doraise=True)
        print(f"[draft-head] installed: {name}", flush=True)
    print("[draft-head] port ready", flush=True)


if __name__ == "__main__":
    main()
