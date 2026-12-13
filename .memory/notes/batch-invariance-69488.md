# PR #69488 — GDN batch invariance: methodology and fit for qwen4

**Updated:** 2026-12-11
**Related:** ADR-0007, PR #69488, issue #73173, note `project-facts.md`

## Summary

PR #69488 makes the Qwen GDN layer batch-invariant under `VLLM_BATCH_INVARIANT=1`
(Qwen3-Next / 3.5 / 3.6 / 3.8). Our models use the same layer file
(`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`), so the approach applies in
principle — but four constraints block a useful port today.

## How it works

- The layer returns `QwenGDNAttentionBackend`, a `GDN_ATTN` subclass that claims batch
  invariance on CUDA; **speculative decoding and ReplaySSM are rejected at layer init**.
- Prefill uses pinned Triton/FLA chunk kernels (FlashInfer is the Hopper default); chunks never
  straddle two requests and the autotune key excludes the token count.
- Chunked prefill: the layer declares `get_prefill_chunk_alignment() = 64`; the scheduler ends
  every non-final prefill chunk on a 64-token boundary and keeps at least two tokens for the
  last one (a one-token chunk would run as a decode).
- Decode always runs the fixed `causal_conv1d_update` + `fused_sigmoid_gating_delta_rule_update`;
  the packed decode fast path is off and mixed steps peel decodes onto the decode kernel.
- Pure-prefill steps skip the fused prefill conv kernel, so conv behavior does not depend on
  whether decodes share the step.
- Gated RMSNorm uses one row per block and a fixed warp count.

## Measured cost in the PR

- Output throughput: **1490 vs 2225 tok/s (−33%)** on Qwen3.6-35B-A3B-FP8; the GDN layers are
  ~7 points, 64-token alignment is free, the rest is batch invariance outside GDN.
- gsm8k unchanged (0.8886 vs 0.8908 ± 0.009). Prefill chunks up to 64 tokens shorter;
  `max_num_batched_tokens` must be ≥ 64 + `max_num_seqs`.

## Fit for our stack

| Constraint | Our state |
|---|---|
| Spec decoding | We serve **MTP-3**; the PR rejects speculation at layer init. Disabling it costs 12-21% on top. |
| qwen4 layer coverage | `VLLM_BATCH_INVARIANT` still fails for qwen4's QSA, indexer and PLE — out of scope of the PR. |
| Port size | 17 files incl. scheduler changes, against an older pin (`f5a4f7dd2`, 5 Dec) → conflicts. |
| Cost | ~33% throughput in the PR, ~40-50% with MTP off; we measured 200 tok/s at c12, so ≈110-120. |

Our own earlier alignment experiment agrees with the PR's analysis: chunk sizes 4096 / 4097 /
16384 (and both GDN backends) all gave 5-of-5 distinct answers on a long prompt — alignment
alone does not fix it, the kernel-level row-count invariance does.

## Recommendation

Do not port now. Revisit when #69488 merges **and** qwen4's QSA/indexer/PLE claim batch
invariance; then evaluate with `THOR_...` A/B and Tool Eval. Until then, quality-critical
traffic stays at concurrency ≤ 3.

## Update 2026-12-13

- PR #69488 **merged** (2026-12-13 04:27 UTC).
- Qwen4 still refuses `VLLM_BATCH_INVARIANT=1`: PLE short conv, QSA attention and the indexer do
  not claim it. PR **#74025** (open, 13 Dec) covers exactly those three paths and its body says
  Qwen4 then runs batch invariant with #69488 in place, with the determinism test passing for
  `Qwen/Qwen4-35B-A3B-FP8`.
- The defer decision (ADR-0007) still holds until #74025 merges; then the port is a vLLM bump.
- Related MTP bug: #74051 (MTP changes greedy output on a literal-output prompt).

## Decision 2026-12-13: wait for #74025, no bump now

- Batch-invariant mode on qwen4 needs #74025 **and** `mtp: 0`: #69488 rejects speculative
  decoding at layer init, and #74025's tests confirm the speculative engine refuses to start.
  With MTP off the estimated cost is ~40-50% throughput (c8 200.6 -> ~100-120 tok/s).
- Therefore: keep the pin `f5a4f7dd2` and the MTP-3 serving path. Do not bump with a temporary
  patch; when #74025 merges, bump and evaluate a separate `repro` recipe (`VLLM_BATCH_INVARIANT=1`,
  `mtp: 0`) against the default one. T-007 tracks it.
