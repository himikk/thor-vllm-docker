# CLAUDE.md — adapter for Claude Code

Read and follow `@.memory/PROTOCOL.md`. The ritual is not duplicated here.

Startup: `python3 scripts/memory-context.py` (STATE, PLAN, ADR index, last journal).
Session end: close the journal `.memory/journal/YYYY-MM-DD-<slug>.md` (Resume Point,
Outcome, Next Steps), update `PLAN.md` and `STATE.md`.

`.claude/settings.json` disables Claude Code's built-in auto memory: `.memory/` must have
one writer (ADR-0006). The `.claude/` folder holds this adapter config only.
