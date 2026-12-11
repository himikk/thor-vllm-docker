# Decisions log — vllm-thor

| id | decision | deep home | date |
|---|---|---|---|
| D-001 | 35B **FP8** is the default serving model (95 vs 93 vs 93 accuracy) | `recipes/qwen4-35b-notes.md` | 2026-12-11 |
| D-002 | Every Tool Eval number is pinned to benchmark `v3.1.0`, `--parallel 1` | `recipes/qwen38-flash-next-notes.md` ("Benchmark-version trap") | 2026-12-11 |
| D-003 | Canonical QSA top-k is on for both serving recipes | `recipes/qwen4-35b-notes.md`, `recipes/qwen38-flash-next-notes.md` | 2026-12-11 |
| D-004 | The `transformers` pin is removed; vLLM resolves `>=5.16.1,<5.26` | `recipes/qwen38-flash-next-notes.md` | 2026-12-11 |
| D-005 | One memory root: `.memory/`; harness adapters only point at `PROTOCOL.md` | `.memory/PROTOCOL.md` | 2026-12-11 |
| D-006 | Claude Code auto memory disabled; `.memory/` is the single writer | `.claude/settings.json`, `CLAUDE.md` | 2026-12-11 |

## D-001 — serve 35B FP8

Tool Eval v3.1.0 on the same image: FP8 95, NVFP4 93, Flash-Next 93. FP8 is also the only
checkpoint reproducible at batch 1. NVFP4 stays available for KV capacity / speed.

## D-002 — pin the benchmark

The 29 Nov baseline (93.3) used `uvx git+...` = v3.1.0; later runs used the local 2.0.3 and
scored 85 on the same rc0 image. Comparisons must name the version, `--parallel 1`.

## D-003 — canonical QSA top-k on

An 11,103-token greedy prompt was 2-of-3 distinct before and 3-of-3 identical after, on both
models. Cost ~3% decode on the 35B. Batch >= 4 stays nondeterministic regardless (upstream #73173).

## D-004 — drop the transformers pin

5.20.2 and 5.25.1 both score 93 on v3.1.0; the earlier 88-vs-83 was the benchmark version.
Keeping the pin would force a rebuild for no measured gain.

## D-005 — one memory root

Memory layers live under `.memory/` (protocol, cache, rules, knowledge, handoffs, archive).
`AGENTS.md`, `CLAUDE.md`, `GEMINI.md` and `.cursor/rules/` are thin adapters; the ritual is not
duplicated. Old layouts are archived in `.memory/archive/`.

## D-006 — one writer for memory

Claude Code's built-in auto memory would write a second, machine-local truth, so it is disabled
in `.claude/settings.json`. Any harness reads the same files via `scripts/memory-context.py`.
