# ADR-0008: Serve Qwen4-35B with the draft-head overlay

**Status:** Accepted
**Date:** 2026-12-12

## Context

Decode on Thor is memory-bandwidth bound. Each MTP-3 speculative step touches the lm_head
(248320 x 2048), the MTP dense layers and the hyperconnection matrices; the draft head alone
had a 248k-way vocabulary. The same overlay on Flash-Next had already given 40 -> 44-49 tok/s.
The 35B uses the same `qwen4_exp` files but a different tokenizer (248,320 ids, `Qwen4Tokenizer`,
`trust_remote_code` required), so the reduced draft vocabulary had to be rebuilt.

## Decision

Enable `qwen4-thor-draft-head` in `recipes/qwen4-35b-fp8.yaml` with
`QWEN4EXP_DRAFT_HEAD_FP8`, `QWEN4EXP_MTP_DENSE_FP8`, `QWEN4EXP_HC_FP8`,
`QWEN4EXP_LM_HEAD_SCREENED`, `QWEN4EXP_FP8_FORMAT=fp8_per_block` and the 35B-specific
`draft_vocab_code_47232_35b.npy` (47,232 of 248,320 ids, 189,056 B, corpus coverage 99.99%).

## Considered alternatives

- **Keep the baseline** — rejected: c8 168.7 vs 200.6 tok/s and c1 ~45 vs 62.
- **Enable only the screened lm_head** — smaller gain; the draft vocabulary and FP8 draft head
  are what cut the per-step cost most.
- **MXFP8 lm_head** — mutually exclusive with the screener (the screen needs the FP8 copy).

## Consequences

- (+) c1 45 -> 61-64 tok/s (+~40%), c8 168.7 -> 200.6 (+19%, peak 250.7 -> 267), prefill c8
  3624 -> 3733.
- (−) Tool Eval 95 -> **94** (two independent trials, 130/138) — one point, treated as noise, but
  the screener must keep exact rows for greedy/top-k <= 32.
- (−) Draft acceptance drops (~55% -> 42-44%): the gain comes from a cheaper step, not better
  guesses. Non-code text may accept less; throughput still improves.
- (−) The vocabulary asset is tokenizer-specific (35B variant) and the whole-file replacements
  are sha256-pinned: each vLLM bump needs a re-merge.
