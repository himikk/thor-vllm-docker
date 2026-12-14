# Plan: Stage 1 — Serving baseline and reproducibility

**Started:** 2026-12-11
**Goal:** Lock the current serving configuration as the measured baseline, and close the
remaining reproducibility and documentation gaps.
**Definition of done:** every serving recipe has current benchy and Tool Eval numbers taken
with the pinned benchmark, the backlog items that can be closed are closed with evidence, and
README/WATCHLIST cite the same numbers.

## Tasks

- [x] **T-001** Re-run llama-benchy on the current FP8 knobs
      (`--depth 0 --concurrency 8 12 16 --tg 256`) and append the numbers to
      `recipes/qwen4-35b-notes.md` naming the config. Evidence:
      `evidence/2026-12-11-benchy-fp8.md` (c8 168.7 / c12 200.8 / c16 173.3).
- [x] **T-002** Port the draft-head mod to Qwen4-35B: rebuild the draft vocabulary from
      the 35B tokenizer, re-merge the pinned files, and A/B with Tool Eval `v3.1.0` plus
      benchy. Evidence: `evidence/2026-12-12-draft-head-35b.md` (94/94 accuracy, c8 200.6,
      c1 61-64). Decision: ADR-0008.
- [x] **T-003** Track upstream batch invariance for hybrid GDN (`#73173`, `#69488`). #69488 merged
      2026-12-13; qwen4's PLE short conv, QSA attention and indexer are tracked in T-007.
      Assessment: `notes/batch-invariance-69488.md`, ADR-0007.
- [!] **T-004** JetPack 7.2.2 / CUDA 13.2.2 when `nvidia/cuda:13.2.2-*` exists on Docker Hub.
      Blocked by NVIDIA.
- [x] **T-005** Refresh `README.md` and `WATCHLIST.md` so their numbers cite tool-eval
      `v3.1.0` and the current recipes. Evidence: `evidence/2026-12-12-readme-refresh.md`.
- [!] **T-006** Evaluate `qwen4_mega_moe` (#72606) on Flash-Next when it merges: compare against
      the current `qwen4-thor-cutedsl` gate and decide whether the mod can be dropped.
      Blocked by the upstream merge.
- [!] **T-007** When #74025 merges, bump vLLM and test `VLLM_BATCH_INVARIANT=1` on the 35B:
      batch-4 probe (four identical prompts, six waves), Tool Eval and benchy against the current
      baseline. Blocked by PR #74025.

## Stage notes

- Evidence for closed tasks goes to `evidence/` and is linked from the task line.
- Tool Eval rule: `uvx --from git+https://github.com/SeraphimSerapis/tool-eval-bench.git@v3.1.0
  tool-eval-bench … --parallel 1`; see `adr/0002-pin-the-benchmark-version.md`.

- [ ] **T-008** Reproduce #74051 on our 35B: a literal-output prompt with `mtp: 0` vs `mtp: 3`,
      find the first divergent token; if confirmed, check whether any Tool Eval scenarios are
      affected. Opened from the 14 Dec sweep (the bug reproduces on GB300 with MTP-1 and MTP-3).
