# Handoff — harness-independent memory in `.memory/` (2026-12-11)

> Session note for the next agent. Current-state lines live in `.memory/MEMORY.md`; this file
> carries the narrative and the next steps.

## 1. What was done

- Re-checked the `agent-memory-kit` skill: it is Claude Code-specific (`.claude/memory`, plugin,
  hooks) and ships no harness-independent mode, so the adaptation is ours.
- Consolidated every memory layer under the hidden **`.memory/`** directory as the user asked:
  `PROTOCOL.md`, `MEMORY.md`, `rules/`, `state/`, `knowledge/`, `handoffs/`.
- Kept exactly one protocol (`PROTOCOL.md`); `AGENTS.md`, `CLAUDE.md`, `GEMINI.md` and
  `.cursor/rules/memory.mdc` are thin adapters that only point at it and at
  `scripts/memory-context.py`.
- `scripts/memory-context.py` prints the same session-start dump for any harness: hot cache,
  newest handoff, hard rules, active backlog and the decisions ledger.
- Preserved the other agent's commit `e3ac155` (two rules + decisions ledger): the rules moved
  into `.memory/rules/`, the ledger stays in `projects/vllm-thor/`, and the project map links both.
- Archived all previous knowledge systems in `.memory/archive/` with an index explaining what each
  item was and why it was retired.

## 2. Where things stand

- Memory root: `.memory/` (protocol, cache, rules, knowledge, handoffs, state, archive).
- Project docs: `projects/vllm-thor/{README.md,BACKLOG.md,decisions-log.md}` — the README is the
  map of every documentation path in the repo.
- Serving untouched during the migration: 35B FP8 in `vllm-thor`, port 8001, health 200,
  canonical QSA top-k, prefix cache off, `qwen4` parsers, 12 slots, KV 666,721.

## 3. Memory updates

- Hot cache carries the current serving config, the benchmark pin rule (`@v3.1.0`,
  `--parallel 1`), the accuracy table, reproducibility boundaries and the CuTeDSL NVFP4 caveat.
- Hard rules: `documentation.md` (one home for the task order) and `measurements.md`
  (benchmark pinning), inherited from `e3ac155`.
- No concept article promoted yet.

## 4. Next steps

1. **T-001** re-run llama-benchy on the current FP8 knobs (canonical on, prefix off, 12 slots).
2. **T-002** port the draft-head mod to the 35B (rebuild the draft vocabulary first).
3. **T-003** watch upstream #73173 / #69488 for batch-invariant GDN.
4. **T-004** JetPack 7.2.2 / CUDA 13.2.2 once the CUDA base image exists.
5. **T-005** refresh README/WATCHLIST numbers to the v3.1.0 baseline.

## 5. Opening note for next session

Run `python3 scripts/memory-context.py` first — it replaces the kit's hook and prints everything
you need. Do not recreate `.claude/`, root `memory/`, `knowledge/` or `context/handoffs/`: those
layouts are archived. Any Tool Eval number must name `@v3.1.0` and `--parallel 1`.
