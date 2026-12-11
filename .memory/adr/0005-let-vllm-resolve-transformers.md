# ADR-0005: Let vLLM resolve `transformers`; no pin

**Status:** Accepted
**Date:** 2026-12-11

## Context

A first A/B (with the stale local benchmark 2.0.3) suggested `transformers` 5.25.1 cost ~5 Tool
Eval points against 5.20.2, and a pin was added. Re-measured with the pinned v3.1.0 on the same
image, both versions score **93**: the gap was the benchmark, not `transformers`.

## Decision

Remove the `transformers==5.20.2` pin from the Dockerfile and let vLLM resolve its own
requirement (`>=5.16.1,<5.26`).

## Considered alternatives

- **Keep the pin** — rejected: it forces a rebuild for no measured gain and drifts from the
  vLLM requirement.

## Consequences

- (+) Fewer pins to maintain; a rebuild is not needed for this.
- (−) A future vLLM bump can move `transformers` again; accuracy A/B must be re-run with the
  pinned benchmark before blaming it.
