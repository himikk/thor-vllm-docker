# ADR-0004: Canonical QSA top-k is on in both serving recipes

**Status:** Accepted
**Date:** 2026-12-11

## Context

Above the sparse-indexer budget the QSA top-k kernels fill their output slots with atomics: the
selected set and its order depend on thread scheduling, so a greedy long-context request is not
reproducible (upstream #54521). Our port of PR #67044 canonicalises each row (scores above the
k-th, then lowest-index ties, ascending).

## Decision

Enable `qwen4-thor-canonical-topk` (`THOR_DETERMINISTIC_SPARSE_TOPK=1`) in
`recipes/qwen4-35b-fp8.yaml` and `recipes/qwen38next-fp4-local.yaml`, and align the NVFP4 recipe
with it.

## Considered alternatives

- **Leave it off** — an 11,103-token greedy prompt gave 2 distinct answers out of 3 runs on both
  models.
- **The jschmied deterministic kernel (`THOR_QSA_DET_TOPK`)** — rejected earlier: costs 7-11%
  decode, 8% prefill, and did not fix the multi-request nondeterminism.

## Consequences

- (+) The 11k prompt is 3/3 identical on both models; ~3% decode cost measured on the 35B.
- (−) A third-party module is installed at container start and must be re-checked on each vLLM
  bump; batch ≥ 4 remains nondeterministic regardless (GDN/GEMM batch shape, #73173).
