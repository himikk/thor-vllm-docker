# Current state

> Project snapshot. Overwritten at the end of every session. Keep ≤ 80 lines.

**Updated:** 2026-12-11
**Stage:** 1 — Serving baseline and reproducibility (see `PLAN.md`)
**Last session:** `journal/2026-12-14-upstream-sweep.md`

## What exists

- Jetson AGX Thor vLLM image (`vllm-thor:latest`, vLLM `0.35.0rc1.dev302+gf5a4f7dd2`,
  FlashInfer `0.7.6.post1`, torch 2.14.0) with recipes, runtime mods and build patches.
- Serving: **Qwen4-35B-A3B FP8** in container `vllm-thor`, port 8001, health 200.
  Canonical QSA top-k on, prefix cache off, `qwen4`/`qwen4` parsers, `seqs: 8`, MTP-3,
  draft-head overlay on (FP8 heads/HC, 47,232-id draft vocab, screened lm_head),
  KV 666,721 tokens (15 GiB pin). c1 61-64 tok/s, c8 200.6 tok/s, Tool Eval 94.
- Accuracy on the pinned benchmark (tool-eval `v3.1.0`, `--parallel 1`): 35B FP8 **95**,
  35B NVFP4 93, Flash-Next 93; the 29 Nov stack rebuild scores 94 — no regression.
- Reproducibility: single requests and batches 2-3 are byte-identical; batch ≥ 4 is not.
  Long single contexts are stable only with the canonical top-k mod.

## In progress

- Nothing. The memory migration to the canonical `.memory/` layout closed this session.

## Blockers / risks

- Batch ≥ 4 determinism: #69488 merged (GDN), but qwen4 still needs PR #74025 (PLE short
  conv, QSA attention/indexer) before `VLLM_BATCH_INVARIANT=1` can run.
- The CuTeDSL NVFP4 MoE mod makes NVFP4 nondeterministic even at batch 1; FP8 is the
  reproducible serving choice.
- JetPack 7.2.2 / CUDA 13.2.2 cannot be adopted until NVIDIA publishes a matching
  `nvidia/cuda` base image.

## Next step

- T-008: reproduce the MTP greedy divergence (#74051) on our 35B (`mtp: 0` vs `mtp: 3`).
- Watch PR #74025 (qwen4 batch invariance): when it merges, do T-007. Also watch #73791 and #73784.
