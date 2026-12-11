# ADR-0003: 35B FP8 is the default serving model

**Status:** Accepted
**Date:** 2026-12-11

## Context

Three candidates were measured on the same image with tool-eval v3.1.0, `--parallel 1`:
Qwen4-35B FP8 **95**, Qwen4-35B NVFP4 93, Flash-Next 93 (the 29 Nov stack rebuild: 94).
Reproducibility also differs: FP8 with the cutlass fp8 MoE is byte-identical at batch 1,
while NVFP4 with the CuTeDSL MoE mod is not.

## Decision

Serve **Qwen4-35B-A3B FP8** (`recipes/qwen4-35b-fp8.yaml`) by default, with canonical QSA top-k,
prefix cache off, `qwen4`/`qwen4` parsers and 12 slots.

## Considered alternatives

- **NVFP4** — rejected as default: 2 accuracy points lower and its fastest MoE path breaks
  batch-1 determinism. Kept for KV capacity and speed experiments.
- **Flash-Next** — rejected as default: same accuracy as NVFP4, smaller model, but the 35B is
  the assistant-facing choice and has the larger context pool.

## Consequences

- (+) Best accuracy and the only checkpoint reproducible at batch 1.
- (−) The FP8 checkpoint is 56 GiB and reserves more memory than NVFP4; KV capacity is smaller
  (666k vs 1.4M tokens at the same share).
