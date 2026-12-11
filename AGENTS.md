# AGENTS.md — adapter for OpenCode / Codex / generic AGENTS.md readers

This repository keeps its documentation through a harness-independent protocol.
**Read `.memory/PROTOCOL.md` and follow it.** Nothing about the ritual lives here except the
pointer, so every harness stays in sync.

At session start, run:

```bash
python3 scripts/memory-context.py
```

It prints the hot cache (`.memory/MEMORY.md`), the newest handoff, the hard rules and the active
backlog — the same context every other harness gets.

At session end, write `.memory/handoffs/<topic>-YYYY-MM-DD.md` from the template.

## Project rules (non-negotiable, mirrored in `.memory/rules/`)

- **Builds**: the user runs `./build.sh`; the agent prepares the change, commits it and asks,
  unless the user explicitly says to build.
- **Benchmarks**: any Tool Eval number recorded must name the pinned tool
  (`uvx --from git+https://github.com/SeraphimSerapis/tool-eval-bench.git@v3.1.0 tool-eval-bench`)
  and use `--parallel 1` when compared with historical numbers.
- **Containers**: before starting a service, check that no container named exactly `vllm-thor`
  is running (`docker ps -a --filter 'name=^vllm-thor$'`).
- **Mods**: runtime fixes live in `mods/<name>/` (idempotent, sentinel-guarded, loud on anchor
  drift), applied at container start — not as edits inside the image.
