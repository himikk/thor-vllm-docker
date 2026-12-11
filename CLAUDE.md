# CLAUDE.md — adapter for Claude Code

This repository keeps its documentation through a harness-independent protocol.
Read and follow `@.memory/PROTOCOL.md`. The ritual is not duplicated here.

Session start: run `python3 scripts/memory-context.py` (hot cache, newest handoff, rules,
active backlog). Session end: write `.memory/handoffs/<topic>-YYYY-MM-DD.md` from the template.

The kit's Claude Code plugin is optional; these files work without it.

`.claude/settings.json` disables Claude Code's built-in auto memory (`autoMemoryEnabled: false`):
memory lives in `.memory/` and must have one writer. The `.claude/` folder holds this adapter
config only — the memory-kit plugin layout is archived.
