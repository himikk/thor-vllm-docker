# AGENTS.md

Single instruction file for any AI agent (Claude Code, Codex, OpenCode, Cursor,
Gemini CLI, Copilot, etc.). Edit `AGENTS.md` only.

**Before any work: read `.memory/PROTOCOL.md`.** It defines initialization, progress
recording, session end and stage archiving. Layout and conventions: `.memory/README.md`.

## Invariants (never skip)

- One session = one journal file `.memory/journal/YYYY-MM-DD-<slug>.md`; when resuming
  an interrupted session, continue that file — do not create a new one.
- Overwrite the journal's "Resume Point" after every logical step.
- A `[x]` task needs evidence in `.memory/evidence/`; documentation edits need a
  journal entry.
- Startup shortcut for any harness: `python3 scripts/memory-context.py` prints the
  protocol's read set (STATE, PLAN, ADR index, last journal).

## Project

**Purpose:** Build and tune the vLLM stack for Jetson AGX Thor (sm_110a) and serve
Qwen3.8-Flash-Next and Qwen4-35B-A3B from reproducible recipes.
**Stack:** Python, Bash, Docker/BuildKit, vLLM `0.35.0rc1.dev302+gf5a4f7dd2`,
FlashInfer `0.7.6.post1`, torch 2.14.0, Jetson Linux R39.2 (CUDA 13.2.1).
**Commands:** build `./build.sh --rebuild-vllm` (the **user** runs builds) · serve
`./run-recipe.py recipes/<name>.yaml` · context `python3 scripts/memory-context.py` ·
benchmark `uvx --from git+https://github.com/SeraphimSerapis/tool-eval-bench.git@v3.1.0
tool-eval-bench … --parallel 1`.

## Project rules

- Never start a service while a container named exactly `vllm-thor` runs:
  `docker ps -a --filter 'name=^vllm-thor$'`.
- Runtime fixes live in `mods/<name>/` (idempotent, sentinel-guarded, loud on anchor drift),
  applied at container start — not as edits inside the image.
- Every recorded Tool Eval number names the pinned benchmark and `--parallel 1`
  (ADR-0002).
