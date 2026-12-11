# Memory — Hot cache

**Current state:** 35B FP8 (`vllm-thor:latest`, port 8001) serves with canonical QSA top-k, prefix cache off, `qwen4` parsers, 12 slots; accuracy 95 on tool-eval v3.1.0. Next: re-bench the current knobs, then the draft-head port.

**Agent writes this file.** Dated lines only; session narratives go to `.memory/handoffs/`.
Protocol: `.memory/PROTOCOL.md` (same for every harness).

---

## Entries

- [2026-12-11] serve **Qwen4-35B-A3B FP8** (`recipes/qwen4-35b-fp8.yaml`) in container `vllm-thor`, port 8001; canonical top-k on, prefix cache off, `qwen4`/`qwen4` parsers, `seqs: 12`.
- [2026-12-11] Tool Eval numbers are only comparable on the **pinned benchmark**: `uvx --from git+https://github.com/SeraphimSerapis/tool-eval-bench.git@v3.1.0 tool-eval-bench --parallel 1`. The local install is 2.0.3 (June) and scores ~9 points lower on the same server.
- [2026-12-11] accuracy on v3.1.0: 35B FP8 **95**, 35B NVFP4 93, Flash-Next 93, Flash-Next rc0 (29 Nov stack) 94 — no regression, the earlier "93.3 -> 88" was the benchmark version.
- [2026-12-11] reproducibility: single requests and batches 2-3 are byte-identical; **batch >= 4 is not** (GDN/GEMM batch-shape kernels, upstream #73173). Long single contexts are stable only with the canonical top-k mod.
- [2026-12-11] the **CuTeDSL NVFP4 MoE** mod makes NVFP4 nondeterministic even at batch 1; without it NVFP4 is stable at 44-45 vs 46-49 tok/s.
- [2026-12-11] `transformers` 5.20.2 and 5.25.1 are equal on v3.1.0 (93/93); the Dockerfile pin was removed.
- [2026-12-10] image builds are run by the user (`./build.sh --rebuild-vllm`); mods apply at container start and need no rebuild.
- [2026-12-10] `VLLM_USE_RUST_FRONTEND=1` works but is only +2-5% on Thor and mis-assigns `content`/`reasoning` with the `qwen3` reasoning parser — Python frontend stays default.
- [2026-11-16] repo purpose: vLLM (Thor/sm_110a) image + recipes + mods for Qwen3.8-Flash-Next and Qwen4-35B-A3B.
- [2026-12-11] documentation is harness-independent: one protocol `.memory/PROTOCOL.md`, thin adapters (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.cursor/rules/`), and `scripts/memory-context.py` for the session-start dump.
- [2026-12-11] memory consolidated under `.memory/` (protocol, cache, rules, knowledge, handoffs, archive); old `.claude/`, root `memory/`, `knowledge/`, `context/handoffs/` archived in `.memory/archive/`.
- [2026-12-11] Claude Code auto memory is off (`.claude/settings.json`); `.memory/` is the only writer, every harness reads it through `scripts/memory-context.py`.
