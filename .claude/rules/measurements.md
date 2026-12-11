---
created: 2026-12-11
last-reviewed: 2026-12-11
---

# Tool Eval numbers carry their benchmark version

**Always:** a Tool Eval number may be recorded only together with the pinned tool tag, and any
comparison with historical numbers uses `--parallel 1`:
`uvx --from git+https://github.com/SeraphimSerapis/tool-eval-bench.git@v3.1.0 tool-eval-bench ... --parallel 1`.

**Why:** on 2026-12-11 a "93.3 -> 88 accuracy regression" turned out to be the stale local
tool 2.0.3 versus v3.1.0 — the same server scored 85 and 94 on the two versions.

**Check:** `rg -n "tool-eval-bench|Tool Eval" recipes/*notes.md docs 2>/dev/null` — every number
line names `v3.1.0` (or states the version it used) and the parallelism.
