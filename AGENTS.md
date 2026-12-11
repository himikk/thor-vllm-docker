# Working agreement (memory kit, adapted for OpenCode)

This repository keeps a plain-text memory (the `agent-memory-kit` layout). OpenCode
does not run the kit's Claude Code hooks, so the agent follows the ritual explicitly.

## At session start

1. Read `.claude/memory/MEMORY.md` (the hot cache, dated facts).
2. Read the newest file in `context/handoffs/` (the previous session's note).
3. Read `projects/vllm-thor/BACKLOG.md` for the task state and `projects/vllm-thor/decisions-log.md` for settled decisions.
4. Read `.claude/rules/*.md` — the hard constraints.

## While working

- Something worth keeping becomes **one dated line** in `.claude/memory/MEMORY.md`
  (`- [YYYY-MM-DD] fact`), and the agent says it saved it. No narratives there.
- Session narratives, decisions and rationale go to `context/handoffs/` (session note)
  or `knowledge/concepts/` (stable topic article, only after the user approves promotion).
- Project documents go to the paths mapped in `projects/vllm-thor/README.md`. Do not
  create `research/`, `materials/` or `decisions-log.md` before something is written into them.
- A pattern seen on 3+ dates can be proposed as a rule (`.claude/rules/*.md`) or a
  knowledge article; nothing becomes a rule without the user's yes.

## At session end

Write `context/handoffs/<topic>-YYYY-MM-DD.md` from
`context/handoffs/HANDOFF-TEMPLATE.md`: what was done, where things stand, memory
updates, next steps, and an opening note for the next session.

## Project-specific rules (non-negotiable)

- **Builds**: the user runs `./build.sh`; the agent prepares the change, commits it and
  asks, unless the user explicitly says to build.
- **Benchmarks**: any Tool Eval number recorded must name the pinned tool
  (`uvx --from git+https://github.com/SeraphimSerapis/tool-eval-bench.git@v3.1.0 tool-eval-bench`)
  and use `--parallel 1` when compared with historical numbers.
- **Containers**: before starting a service, check that no container named exactly
  `vllm-thor` is running (`docker ps -a --filter 'name=^vllm-thor$'`).
- **Mods**: runtime fixes live in `mods/<name>/` (idempotent, sentinel-guarded, loud on
  anchor drift), applied at container start — not as edits inside the image.
