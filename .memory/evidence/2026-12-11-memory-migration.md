# Evidence: memory migration to the canonical `.memory/` layout

**Date:** 2026-12-11
**Task:** `PLAN.md` → stage 0 setup (memory migration)
**Executor:** OpenCode

## What was checked

The repository must expose the Agent Memory Kit layout (STATE, PLAN, ADR index, journal,
notes, evidence, archive) with a single protocol, and `scripts/memory-context.py` must print
the protocol's startup read set from the new paths.

## Commands and result

```bash
$ find .memory -maxdepth 1 -mindepth 1
.memory/adr  .memory/archive  .memory/evidence  .memory/journal
.memory/notes  .memory/PLAN.md  .memory/PROTOCOL.md  .memory/README.md
.memory/STATE.md  .memory/templates

$ python3 scripts/memory-context.py >/dev/null; echo $?
0
```

- Old layouts moved to `.memory/archive/legacy-2026-12-11/` (`.claude/` kit adoption, root
  `memory/`, `knowledge/`, `context/handoffs/`, old handoffs).
- Content converted: `MEMORY.md` → `STATE.md` + `notes/project-facts.md`; `BACKLOG.md` →
  `PLAN.md`; `decisions-log.md` + `rules/` → ADR-0001…0006; `knowledge/` → `notes/`.

## Artifacts

- Commits: `<pending at the time of writing — filled by the migration commit>`
