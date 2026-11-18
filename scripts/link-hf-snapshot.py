#!/usr/bin/env python3
"""Build a flat linked view of an HF snapshot whose shards live in tensors/.

Some NVIDIA Qwen3.8-Flash-Next checkpoints (FP4-Local) keep their 21
safetensors shards under tensors/ and their model.safetensors.index.json
references that prefix.  vLLM's loader expects the shards at the model root,
so this script:

  * symlinks every top-level file (config, tokenizer, chat template, ...),
  * symlinks each tensors/*.safetensors shard at the destination root,
  * rewrites the index weight_map values (tensors/foo.safetensors -> foo.safetensors).

No weight data is copied.  The original snapshot stays untouched.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys


def find_snapshot(repo: str, snapshot: str | None) -> pathlib.Path:
    hub = pathlib.Path(
        os.environ.get("HF_HOME", "~/.cache/huggingface")
    ).expanduser() / "hub" / ("models--" + repo.replace("/", "--"))
    if snapshot:
        snap = hub / "snapshots" / snapshot
        if not (snap / "model.safetensors.index.json").is_file():
            sys.exit(f"no model.safetensors.index.json in {snap}")
        return snap
    candidates = [
        p
        for p in sorted((hub / "snapshots").glob("*"))
        if (p / "model.safetensors.index.json").is_file()
    ]
    if not candidates:
        sys.exit(f"no snapshot with model.safetensors.index.json under {hub}")
    return candidates[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("repo", help="HF model id, e.g. nvidia/Qwen3.8-Flash-Next-FP4-Local")
    ap.add_argument("--snapshot", help="snapshot revision (default: newest with an index)")
    ap.add_argument("--dest", required=True, help="destination directory for the linked view")
    ap.add_argument("--shard-prefix", default="tensors/", help="index path prefix to strip")
    args = ap.parse_args()

    snap = find_snapshot(args.repo, args.snapshot)
    dest = pathlib.Path(args.dest).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)

    shard_dir = snap / args.shard_prefix.rstrip("/")
    shards = sorted(shard_dir.glob("*.safetensors")) if shard_dir.is_dir() else []
    if not shards:
        sys.exit(f"no shards under {shard_dir}")

    # Top-level files (skip the tensors/ directory and the index, rewritten below).
    linked = 0
    for p in snap.iterdir():
        if p.name == shard_dir.name or p.name == "model.safetensors.index.json":
            continue
        link = dest / p.name
        if link.is_symlink() or link.exists():
            link.unlink()
        # Relative target: the HF cache is bind-mounted at /hf in the container,
        # so absolute host paths would dangle there.
        link.symlink_to(os.path.relpath(p.resolve(), dest))
        linked += 1

    for p in shards:
        link = dest / p.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(os.path.relpath(p.resolve(), dest))

    index = json.loads((snap / "model.safetensors.index.json").read_text())
    prefix = args.shard_prefix
    weight_map = index.get("weight_map", {})
    rewritten = 0
    for name, path in weight_map.items():
        if path.startswith(prefix):
            weight_map[name] = path[len(prefix):]
            rewritten += 1
    (dest / "model.safetensors.index.json").write_text(json.dumps(index))

    print(f"snapshot: {snap}")
    print(f"linked:   {dest}")
    print(f"files: {linked}, shards: {len(shards)}, index paths rewritten: {rewritten}")
    print(f"total_size: {index.get('metadata', {}).get('total_size', '?')} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
