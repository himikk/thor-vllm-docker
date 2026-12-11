# Archive — retired knowledge systems

Everything here is kept for history only. Nothing in this folder is loaded at session start,
cited as current, or maintained. Git keeps the provenance; this file explains what each item was
and why it was retired.

| Item | Was | Retired | Why |
|---|---|---|---|
| `.claude/memory/`, `.claude/rules/`, `.claude/state/` | The first adoption of the Claude Code memory-kit layout (commits `e5100bd`, `e3ac155`) | 2026-12-11 | Tied memory to one harness. Replaced by the harness-independent `.memory/` root with thin adapters (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.cursor/rules/`). |
| Root `memory/` | Second attempt: the kit layout with `.claude/` nesting removed | 2026-12-11 | Superseded when the user asked for a dot-directory: everything moved under `.memory/`. |
| Root `knowledge/` | Deep-memory index and concept articles | 2026-12-11 | Moved to `.memory/knowledge/` as part of the same consolidation. |
| Root `context/handoffs/` | Session handoffs and the handoff template | 2026-12-11 | Moved to `.memory/handoffs/`. |
| `HANDOFF-runner-size.md` | A November plan to shrink the runner image (ubuntu base + split LLM/omni runners); planning only, never implemented | 2026-12-11 | Superseded by the current image pipeline; kept as reference for the size work if it is ever revived. |
| `accuracy-and-memory-kit-2026-12-11.md` | The first handoff, written under the `.claude/`-era layout | 2026-12-11 | Its findings live in `.memory/MEMORY.md` and in the project notes; the note itself describes paths that no longer exist. |

Current layout: `.memory/PROTOCOL.md` is the only protocol; `projects/vllm-thor/` holds the
project's own documents (backlog, decisions, map).
