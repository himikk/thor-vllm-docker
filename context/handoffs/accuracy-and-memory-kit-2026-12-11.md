# Handoff — accuracy investigation, determinism, memory kit (2026-12-11)

> Session note for the next agent. Current-state lines live in `.claude/memory/MEMORY.md`;
> this file carries the narrative and the next steps.

## 1. What was done

- Traced the reported "Tool Eval dropped from 93.3 to 88" and **disproved it**: the historic
  numbers were taken with `uvx git+...` (v3.1.0, released 19 Nov) while later runs used the
  locally installed 2.0.3 (May/June). Same server, same image: **85 on 2.0.3 vs 94 on v3.1.0**.
- Built the 29 Nov stack from a worktree (`vllm-thor:rc0`: vLLM `f2f9edca`, FlashInfer 0.7.4,
  transformers 5.20.2) and measured it: **94 on v3.1.0**. Production (vLLM `f5a4f7dd2`,
  FlashInfer 0.7.6.post1): **93**. No regression. The rc0 image and worktree were deleted
  afterwards to free ~27 GB.
- Re-baselined all three models with the same tool (`@v3.1.0`, `--parallel 1`):
  35B **FP8 95**, 35B NVFP4 93, Flash-Next 93.
- transformers A/B with the correct tool: 5.20.2 = 93, 5.25.1 = 93; the Dockerfile pin was
  removed (commit `06fbc6d`).
- Reproducibility map: single requests and batches 2-3 are byte-identical; batch >= 4 is not
  (three variants over six waves, even with identical prompts); the 11k single request becomes
  stable with the canonical QSA top-k mod (both 35B and Flash-Next).
- Found that the **CuTeDSL NVFP4 MoE mod breaks batch-1 determinism** (3/3 distinct); without
  it NVFP4 is stable at 44-45 vs 46-49 tok/s.
- Aligned the NVFP4 recipe with FP8 (canonical top-k on, prefix cache off) and committed the
  comparable numbers: `a30a037`.
- Adopted the agent-memory-kit layout (`e5100bd`): hot cache, handoffs, knowledge index and a
  `projects/vllm-thor/` map of the documentation this repo already had.

## 2. Where things stand

- Serving: **Qwen4-35B-A3B FP8** in container `vllm-thor`, port 8001, health 200, KV 666,721,
  canonical top-k on, prefix cache off, `qwen4`/`qwen4` parsers, `seqs: 12`, MTP-3.
- Working tree clean at `e5100bd`; no builds running; no rc0 artifacts left.
- Reproducibility: c1 and batches 2-3 stable, batch >= 4 not, long single context stable
  (canonical), chat tool calls stable.

## 3. Memory updates

- Nine dated lines written to `.claude/memory/MEMORY.md` (serving config, benchmark pin rule,
  accuracy table, reproducibility boundaries, CuTeDSL caveat, transformers equality, build
  ownership, Rust frontend caveat, repo purpose).
- `projects/vllm-thor/BACKLOG.md` holds T-001..T-005.
- No concept articles or rules promoted yet (nothing has 3+ dated observations except the
  benchmark-pin rule, which is now in `AGENTS.md` as a project rule).

## 4. Next steps

1. **T-001** re-run llama-benchy on the current FP8 knobs (canonical on, prefix off, 12 slots);
   the last numbers predate them.
2. **T-002** port the draft-head mod to the 35B (rebuild the draft vocab from the 35B tokenizer
   first, then re-merge the pinned files and A/B).
3. **T-003** watch upstream #73173 / #69488 for batch-invariant GDN; qwen4's QSA/indexer/PLE
   still need separate work.
4. **T-004** JetPack 7.2.2 / CUDA 13.2.2 once `nvidia/cuda:13.2.2-*` exists on Docker Hub.
5. **T-005** refresh README/WATCHLIST numbers to the v3.1.0 baseline.

## 5. Opening note for next session

Start with T-001 — it is cheap and the serving knobs changed since the last benchy. Do **not**
re-open the "accuracy regression" question: it was a benchmark-version artefact, proven on the
rebuilt 29 Nov stack. Any new Tool Eval number must use the pinned `@v3.1.0` and `--parallel 1`,
and must state which container image and transformers version produced it.
