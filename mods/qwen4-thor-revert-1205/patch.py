#!/usr/bin/env python3
"""Revert three qwen4_exp commits from the 1-5 Dec window, selectively.

Flash-Next Tool Eval went 93.3 (v0.34.1rc0, 29 Nov) -> 91.7 (203b1554d,
1 Dec) -> 88 (f5a4f7dd2, 5 Dec).  Between 1 and 5 December only three
qwen4_exp commits are Python code that can change numerics on SM110:

  * 44693d51 qsa_indexer.py   -- raw-key ring capacity aligned to a power of two
  * f10d8e4c nvidia/mtp.py    -- quant_config passed to the MTP lm_head (+1 line)
  * f2799125 nvidia/ops/hc.py -- HC combine kernel restructure

Each is reverted independently by an env flag, so the culprit can be found
without rebuilding the image.  Guarded by the sha256 of the installed
(post-commit) file: if the image moves, the mod refuses instead of reverting
the wrong text.
"""

from __future__ import annotations

import hashlib
import pathlib
import py_compile
import shutil
import sysconfig

PURELIB = pathlib.Path(sysconfig.get_paths()["purelib"])
Q4 = PURELIB / "vllm/models/qwen4_exp"
HERE = pathlib.Path(__file__).resolve().parent
PAYLOAD = HERE / "payload"

# env flag -> (installed file, expected sha256 of the installed file, payload)
TARGETS = {
    "THOR_REVERT_QSA_RING": (
        Q4 / "common/qsa_indexer.py",
        "24bbe175c54f74f71f11017d7cc945c000c5631888f8d1b07f9ff6cc34dabf66",
        PAYLOAD / "qsa_indexer.py",
    ),
    "THOR_REVERT_MTP_QUANT": (
        Q4 / "nvidia/mtp.py",
        "57e14866f5dbea00489054c4bd62b1c93b620f13d33bd74bb92b8299cc5b66c0",
        PAYLOAD / "mtp.py",
    ),
    "THOR_REVERT_HC": (
        Q4 / "nvidia/ops/hc.py",
        "9452a8c52ebd90df6b9d5d5287c6c8a0d95e85748493fbf86cdec481aec8c7c4",
        PAYLOAD / "hc.py",
    ),
}


def enabled(flag: str) -> bool:
    import os

    return os.environ.get(flag, "0") not in ("", "0")


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def revert(flag: str, target: pathlib.Path, expected: str, payload: pathlib.Path) -> None:
    if not target.exists():
        raise SystemExit(f"[revert-1205] missing file: {target}")
    current = sha256(target)
    if sha256(payload) == current:
        print(f"[revert-1205] {flag}: no-op (installed file already matches the pre-commit version; the commit is not in this pin, or was reverted earlier)", flush=True)
        return
    if current != expected:
        raise SystemExit(
            f"[revert-1205] {target.name}: installed file has sha256 {current[:16]}, "
            f"expected {expected[:16]} -- the image moved, refusing to revert"
        )
    shutil.copyfile(payload, target)
    py_compile.compile(str(target), doraise=True)
    print(f"[revert-1205] {flag}: reverted {target.name}", flush=True)


def main() -> None:
    active = [f for f in TARGETS if enabled(f)]
    if not active:
        print("[revert-1205] no flags set (THOR_REVERT_QSA_RING / "
              "THOR_REVERT_MTP_QUANT / THOR_REVERT_HC)", flush=True)
        return
    for flag in active:
        revert(flag, *TARGETS[flag])


if __name__ == "__main__":
    main()
