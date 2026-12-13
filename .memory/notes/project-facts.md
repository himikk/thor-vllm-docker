# Project facts

**Updated:** 2026-12-11
**Related:** ADR-0002, ADR-0003, ADR-0004, ADR-0005

## Summary

Dated facts about the serving stack, measurements and reproducibility. One line per fact;
narratives live in `journal/`, rationale in `adr/`.

## Details

- [2026-11-16] Repository purpose: vLLM (Thor / sm_110a) image with recipes and runtime mods for
  Qwen3.8-Flash-Next and Qwen4-35B-A3B.
- [2026-12-10] Image builds are run by the user (`./build.sh --rebuild-vllm`); mods apply at
  container start and need no rebuild.
- [2026-12-10] `VLLM_USE_RUST_FRONTEND=1` works but is only +2-5% on Thor and mis-assigns
  `content`/`reasoning` with the `qwen3` reasoning parser; the Python frontend stays default.
- [2026-12-11] Serving: **Qwen4-35B-A3B FP8** (`recipes/qwen4-35b-fp8.yaml`), container
  `vllm-thor`, port 8001; canonical top-k on, prefix cache off, `qwen4`/`qwen4` parsers,
  `seqs: 12`, MTP-3, KV 666,721 tokens (15 GiB pin).
- [2026-12-11] Tool Eval numbers are comparable only on the pinned benchmark
  (`@v3.1.0`, `--parallel 1`); the local 2.0.3 scores ~9 points lower on the same server
  (85 vs 94). See ADR-0002.
- [2026-12-11] Accuracy on v3.1.0: 35B FP8 **95**, 35B NVFP4 93, Flash-Next 93, and the rebuilt
  29 Nov stack 94 — no regression; the earlier "93.3 → 88" was the benchmark version.
- [2026-12-11] Reproducibility: single requests and batches 2-3 are byte-identical; **batch ≥ 4
  is not** (GDN/GEMM batch-shape kernels, upstream #73173). Long single contexts are stable only
  with the canonical top-k mod.
- [2026-12-11] The **CuTeDSL NVFP4 MoE** mod makes NVFP4 nondeterministic even at batch 1;
  without it NVFP4 is stable at 44-45 vs 46-49 tok/s.
- [2026-12-11] `transformers` 5.20.2 and 5.25.1 are equal on v3.1.0 (93/93); the Dockerfile pin
  was removed. See ADR-0005.
- [2026-12-13] #69488 (GDN batch invariance) merged; qwen4 still needs #74025 (PLE short conv, QSA attention/indexer) before `VLLM_BATCH_INVARIANT=1` can run. #74051 reports MTP changing greedy output on a literal-output prompt.
- [2026-12-13] decided to wait for #74025 instead of bumping with a temporary patch: batch-invariant qwen4 needs `mtp: 0` (spec decode is rejected), ~40-50% throughput loss, so it will be a separate reproducible-mode recipe.
