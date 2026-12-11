#!/usr/bin/env python3
"""Print the session-start context for any agent harness.

Reads the harness-independent memory layout and prints:
  1. the hot cache (.memory/MEMORY.md),
  2. the newest handoff (first 60 lines),
  3. hard rules from .memory/rules/,
  4. the active half of the project backlog.

Usage: python3 scripts/memory-context.py [--project vllm-thor] [--max-handoff-lines N]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def read(path: pathlib.Path, limit: int | None = None) -> str:
    if not path.exists():
        return f"(missing: {path.relative_to(ROOT)})"
    lines = path.read_text().splitlines()
    if limit is not None and len(lines) > limit:
        lines = lines[:limit] + ["... (truncated)"]
    return "\n".join(lines)


def newest_handoff() -> pathlib.Path | None:
    folder = ROOT / ".memory" / "handoffs"
    if not folder.exists():
        return None
    notes = [p for p in folder.glob("*.md") if p.name != "HANDOFF-TEMPLATE.md"]
    return max(notes, key=lambda p: p.stat().st_mtime) if notes else None


def active_backlog(path: pathlib.Path) -> str:
    if not path.exists():
        return f"(missing: {path.relative_to(ROOT)})"
    text = path.read_text()
    marker = "\n## Done"
    active = text.split(marker, 1)[0] if marker in text else text
    return active.rstrip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="vllm-thor")
    ap.add_argument("--max-handoff-lines", type=int, default=60)
    args = ap.parse_args()

    print("=== HOT CACHE (.memory/MEMORY.md) ===")
    print(read(ROOT / ".memory" / "MEMORY.md"))

    print("\n=== NEWEST HANDOFF ===")
    note = newest_handoff()
    if note is None:
        print("(none yet)")
    else:
        print(f"# {note.relative_to(ROOT)}")
        print(read(note, args.max_handoff_lines))

    rules = sorted((ROOT / ".memory" / "rules").glob("*.md"))
    print("\n=== HARD RULES ===")
    if not rules:
        print("(none promoted yet)")
    for rule in rules:
        print(f"\n--- {rule.relative_to(ROOT)} ---")
        print(read(rule))

    print(f"\n=== BACKLOG: {args.project} (active) ===")
    print(active_backlog(ROOT / "projects" / args.project / "BACKLOG.md"))

    decisions = ROOT / "projects" / args.project / "decisions-log.md"
    if decisions.exists():
        print(f"\n=== DECISIONS: {args.project} ===")
        print(read(decisions))
    return 0


if __name__ == "__main__":
    sys.exit(main())
