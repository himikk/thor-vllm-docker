#!/usr/bin/env python3
"""Print the Agent Memory Kit startup read set for any harness.

Order from .memory/PROTOCOL.md §1: STATE.md, PLAN.md, the ADR index, then the last
journal file (by name, descending).  The notes index is printed as a pointer only.

Usage: python3 scripts/memory-context.py [--max-journal-lines N]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MEM = ROOT / ".memory"


def read(path: pathlib.Path, limit: int | None = None) -> str:
    if not path.exists():
        return f"(missing: {path.relative_to(ROOT)})"
    lines = path.read_text().splitlines()
    if limit is not None and len(lines) > limit:
        lines = lines[:limit] + ["... (truncated)"]
    return "\n".join(lines)


def last_journal() -> pathlib.Path | None:
    folder = MEM / "journal"
    if not folder.exists():
        return None
    notes = sorted(folder.glob("*.md"), reverse=True)
    return notes[0] if notes else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-journal-lines", type=int, default=80)
    args = ap.parse_args()

    print("=== STATE (.memory/STATE.md) ===")
    print(read(MEM / "STATE.md"))

    print("\n=== PLAN (.memory/PLAN.md) ===")
    print(read(MEM / "PLAN.md"))

    print("\n=== ADR INDEX (.memory/adr/README.md) ===")
    print(read(MEM / "adr" / "README.md"))

    print("\n=== LAST JOURNAL ===")
    note = last_journal()
    if note is None:
        print("(none yet)")
    else:
        print(f"# {note.relative_to(ROOT)}")
        print(read(note, args.max_journal_lines))

    print("\n=== NOTES INDEX (on demand) ===")
    print(read(MEM / "notes" / "README.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
