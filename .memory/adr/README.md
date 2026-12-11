# Architecture Decision Records

Template: `../templates/adr.md`. The number of a new ADR = max + 1.

| #    | Decision | Status | Date |
|------|----------|--------|------|
| [0001](0001-one-home-for-the-task-order.md) | One home for the task order; fix every copy of a changed fact | Accepted | 2026-12-11 |
| [0002](0002-pin-the-benchmark-version.md) | Tool Eval numbers carry their benchmark version and `--parallel 1` | Accepted | 2026-12-11 |
| [0003](0003-serve-35b-fp8.md) | 35B FP8 is the default serving model | Accepted | 2026-12-11 |
| [0004](0004-canonical-qsa-topk.md) | Canonical QSA top-k is on in both serving recipes | Accepted | 2026-12-11 |
| [0005](0005-let-vllm-resolve-transformers.md) | Let vLLM resolve `transformers`; no pin | Accepted | 2026-12-11 |
| [0006](0006-one-memory-root-one-writer.md) | One memory root (`.memory/`) and one writer | Accepted | 2026-12-11 |
| [0007](0007-defer-69488-port.md) | Do not port PR #69488's batch invariance now | Accepted | 2026-12-11 |
| [0008](0008-draft-head-on-35b.md) | Serve Qwen4-35B with the draft-head overlay | Accepted | 2026-12-12 |
