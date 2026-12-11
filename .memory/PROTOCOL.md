# Memory protocol (harness-independent)

This file is the **single source of truth** for how project documentation is kept in this
repository. It does not depend on any agent product: Claude Code, OpenCode, Codex, Gemini CLI,
Cursor or a human can all follow it. Harness-specific files (`AGENTS.md`, `CLAUDE.md`,
`GEMINI.md`, `.cursor/rules/`) only point here — the ritual is never duplicated there.

## Layout

| Layer | Path | Purpose |
|---|---|---|
| Hot cache | `.memory/MEMORY.md` | dated one-line facts, injected/read at session start |
| Hard rules | `.memory/rules/*.md` | constraints that always apply (promoted, never invented) |
| Session notes | `.memory/handoffs/<topic>-YYYY-MM-DD.md` | what one session did and left for the next |
| Deep memory | `.memory/knowledge/index.md` + `.memory/knowledge/concepts/*.md` | stable topic articles with rationale |
| Project documents | `projects/<name>/` | tasks, decisions, research, materials |
| Machine state | `.memory/state/` | hook/bookkeeping files, gitignored |
| Archive | `.memory/archive/` | retired knowledge systems, never loaded or cited |

One project today: `projects/vllm-thor/` — its `README.md` is the map of where every class of
document lives in THIS repository (existing paths are mapped, never moved).

## Session start (any harness)

Run `python3 scripts/memory-context.py` and read its output, or read the same three things
manually:

1. `.memory/MEMORY.md` — the hot cache.
2. The newest file in `.memory/handoffs/`.
3. `projects/vllm-thor/BACKLOG.md` (task state) and `projects/vllm-thor/decisions-log.md`
   (settled decisions), plus every file in `.memory/rules/`.

## While working

- Something worth keeping becomes **one dated line** in `.memory/MEMORY.md`
  (`- [YYYY-MM-DD] fact`) and the agent says it saved it. No narratives there.
- Session narratives go to `.memory/handoffs/`; stable topic rationale goes to
  `.memory/knowledge/concepts/` — and only after the user approves promotion.
- Project documents go to the paths mapped in `projects/vllm-thor/README.md`. Do not scaffold
  `research/`, `materials/` or other folders before something is written into them.
- A pattern seen on three or more distinct dates can be proposed as a rule
  (`.memory/rules/*.md`) or a knowledge article. Nothing becomes a rule without the user's yes.
- Facts change in one place and every place that cites them is fixed in the same change.

## Session end

Write `.memory/handoffs/<topic>-YYYY-MM-DD.md` from
`.memory/handoffs/HANDOFF-TEMPLATE.md`: what was done, where things stand, memory updates, next
steps, and an opening note for the next session.

## Precedence

`.memory/rules/` > this protocol > the kit's upstream defaults. A harness adapter that contradicts
the protocol is wrong; fix the adapter.
