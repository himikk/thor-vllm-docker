# thor-vllm-docker

Docker build system for vLLM on NVIDIA Jetson AGX Thor (SM110a / Blackwell GPU, ARM Neoverse-V3 CPU). Rebuilds the most critical inference packages — PyTorch, Triton, FlashInfer, vLLM — from source, targeting the Thor platform's unique ISA (SM110a + armv9.2-a).

The resulting image includes both **vLLM** (LLM serving) and **vLLM-Omni** (omni-modality: TTS, audio, image, diffusion models).

Builds PyTorch, Triton, CUTLASS, FlashInfer, vLLM, and vLLM-Omni from source with CUDA 13 and Thor-specific patches. Uses multi-stage Docker builds with pre-built wheel caching and optional GitHub release distribution.

## Quick Start

```bash
./build.sh
```

This builds all components (PyTorch → Triton → CUTLASS → FlashInfer → vLLM → vLLM-Omni) and produces a runner image tagged `vllm-thor:latest`.

### Common Options

| Flag | Description |
|------|-------------|
| `--tag <name>` | Image tag (default: `vllm-thor`) |
| `--gpu-arch <arch>` | GPU arch (default: `11.0a`) |
| `--rebuild-vllm` | Force rebuild vLLM component |
| `--rebuild-all` | Force rebuild all components |
| `--full-log` | Show verbose build output |
| `--upload` | Upload built wheels to GitHub releases |
| `--cleanup` | Remove cached wheels under `wheels/` |
| `--cleanup --deep` | Full clean: wheels + BuildKit cache + `himikk/vllm-thor:*` runner images + dangling images. Prompts for confirmation unless `-y`/`--yes` is given. |
| `-y`, `--yes` | Skip confirmation prompts (for `--cleanup --deep`) |

### Source Refs

Override component versions (`--pytorch-ref`, `--torchvision-ref`, `--torchaudio-ref`, `--triton-ref`, `--vllm-ref`, `--vllm-omni-ref`, `--flashinfer-ref`, `--quant-kernels-ref`):

```bash
./build.sh --pytorch-ref main --vllm-ref v0.24.0 --flashinfer-ref main
```

Each component's built commit is recorded in `wheels/<component>/.commit`. Wheel
filenames reflect the requested ref (e.g. `--vllm-omni-ref v0.24.0` →
`vllm_omni-0.24.0.dev0+g<sha>`).

## Architecture

```
cuda-libs-base → pytorch-builder  → pytorch-export
              → triton-builder    → triton-export
              → cutlass-builder   → cutlass-export, cutlass-source
              → flashinfer-builder → flashinfer-export
              → vllm-builder      → vllm-export
              → vllm-omni-builder  → vllm-omni-export

runner consumes all -export stages → vllm-thor:latest
```

Pre-built wheels are cached in `wheels/<component>/` and reused across builds. Use `--rebuild-*` flags to invalidate specific builder stages.

## Patches

Thor-specific patches in `patches/`:

- `cutlass_sm110_support.patch` — SM110a arch support
- `qutlass_sm110a.patch` — quantization kernels for Blackwell
- `pytorch_sm110_compat_fixes.patch` — PyTorch Blackwell fixes
- `pytorch_cutlass450_compat.patch` — CUTLASS 4.5.0 compatibility (upstream since torch v2.14; not applied)
- `vllm_runtime_fixes.patch` — vLLM runtime adjustments
- `flashinfer_cache.patch`, `flashinfer_sm110_dispatch.patch` — FlashInfer SM110 support for older pins (dormant; 0.7.x has native sm110a)
- `patch_int8_lmhead.py`, `patch_kv_unify_pad.py`, `patch_prefix_align.py` — runtime monkey-patches

## Runtime mods

Applied at container start by `run-recipe.py` (idempotent, sentinel-guarded, fail loudly on
anchor drift — no image rebuild needed):

| Mod | Purpose | Used by |
|---|---|---|
| `qwen4-thor-cutedsl` | widen the FlashInfer/vLLM SM110 gates for CuTe DSL NVFP4 MoE | Flash-Next, NVFP4 |
| `qwen4-thor-mxfp8-tactic` | pin CUTLASS MXFP8 tactic 8 for M ≤ 256 (`THOR_MXFP8_TACTIC`) | Flash-Next, NVFP4 |
| `qwen4-thor-ple-cache` | CLOCK slot-pool cache over PLE disk_offload | Flash-Next |
| `qwen4-thor-spec-step` | MTP draft decode inside FULL CUDA graphs | Flash-Next, 35B |
| `qwen4-thor-draft-head` | FP8 draft head, reduced draft vocab, FP8 MTP/HC, screened lm_head | Flash-Next, 35B |
| `qwen4-thor-gdn-flashinfer` | allow the FlashInfer GDN prefill kernel on SM110 | Flash-Next |
| `qwen4-thor-canonical-topk` | canonical QSA top-k (port of #67044) for long-context reproducibility | 35B, Flash-Next |
| `qwen4-thor-dflash` | Qwen4Exp allowlist + aux hidden states for DFlash2 drafters (experimental) | — |
| `qwen4-thor-revert-1205` | diagnostic selective revert of three Dec qwen4_exp commits | — |

## Upstream Tracking

PRs/issues in `vllm-project/vllm` that our local patches stand in for. Status as of 2026-12-12.
Our vLLM pin: `f5a4f7dd22` (2026-12-05). Main HEAD `566b244a` (2026-12-11). Stack: FlashInfer
0.7.6.post1, torch 2.14.0, transformers 5.25.1 (resolved by vLLM, no pin).
Per-model serving notes: [`recipes/qwen4-35b-notes.md`](recipes/qwen4-35b-notes.md) and
[`recipes/qwen38-flash-next-notes.md`](recipes/qwen38-flash-next-notes.md).
Tracked URLs (PRs, forum threads, checkpoints): [`WATCHLIST.md`](WATCHLIST.md).

Current measured results — Tool Eval on the **pinned benchmark**
(`tool-eval-bench@v3.1.0`, `--parallel 1`; never compare across benchmark versions):

| Model / config | Tool Eval | Decode |
|---|---:|---|
| Qwen4-35B FP8 + draft-head (**serving**) | **94** (130/138) | c1 61-64, c8 200.6 tok/s |
| Qwen4-35B FP8 baseline (no draft-head) | 95 (131/138) | c1 ~45, c8 168.7 tok/s |
| Qwen4-35B NVFP4 | 93 (129/138) | c8 ~225 tok/s (earlier config) |
| Qwen3.8-Flash-Next FP4-Local | 93 (128/138) | c1 39.0, c4 86.8 tok/s |

| Ref | What | Status | Local fallback |
|-----|------|--------|----------------|
| #53896 | Support Qwen3.8-Flash-Next | merged 2026-08-31 | — (base of pin `g810bc3250`) |
| #55375 | Fix state index strides in fused PLE conv | merged 2026-09-05 | — |
| #55309 | Fuse PLE residual + QSA output gate | merged 2026-09-14 | — |
| #55557 | FP8 e4m3 main KV cache on the QSA path | merged 2026-09-16 | — (already in pin) |
| #55390 | MTP draft KV cache group annotation | merged 2026-09-22 | `patch_qwen4_exp_draft_group.py` (self-disables via sentinel) |
| #59853 | Drop the 4x M-RoPE cache headroom (Qwen3.8 included) | merged 2026-10-10 | — |
| #56322 | Sequence Parallelism for Qwen3.8-Flash-Next | merged 2026-10-12 | — |
| #52532 | Canonicalize Marlin MoE token order | open | cherry-pick in Dockerfile + `vllm_52532_marlin_canonical_order.patch` |
| #55122 | persistent_topk: deterministic select | open, active 10-12 | `patches/kernel-det/` + `patch_qsa_det_topk.py`; measured 7-11% decode and no batch-4 fix, so off by default |
| #59645/#62936 | Top-k exact on candidate overflow (cooperative + persistent) | merged 2026-10-20 / 10-26 | #51782 closed 10-26 as completed; `THOR_QSA_EXACT_TOPK` no longer needed for correctness |
| #54521 | Bug: greedy nondeterminism near indexer_budget (sm121/GB10) | open | our port of #67044 (`qwen4-thor-canonical-topk`) fixes long single requests; batch >= 4 is #73173 |
| #56084/#56102 | Exclude SM110 (Thor) from cooperative_topk / fix dispatch | #56102 **merged 2026-11-03**; #56084 stale | `patch_qsa_topk_sm110.py` now self-skips on next bump |
| #55394 | RFC: Tile-union QSA sparse attention prefill (−4.7% TTFT GB10) | open RFC | — (waiting) |
| #58815 | Gather PLE rows on the host (`host_file_gather`) — predecessor of #59958 | open, active 10-15 | `patch_ple_mmap.py` / `vllm_ple_mmap.py`; native path is `--engram-config '{"disk_offload": true}'` |
| #59958 | PLE disk offload (`--engram-config '{"disk_offload": true}'`) | merged 2026-10-30 | recipes now default to it; the local mmap patcher is the fallback |
| #64110 | Qwen4Exp: remove FlashAttention dependency, standardize QSA naming | merged 2026-10-30 | — (anchors re-verified on bump) |
| #65050 | CuteDSL GDN prefill on SM110 (Thor) | merged 2026-11-03 | opt-in `--gdn-prefill-backend cutedsl` after bump |
| #64312 | CSF-compressed NVFP4 block scales (ModelOpt) | merged 2026-11-03 | needed for `nvidia/...FP4-Local` |
| #65930/#67042 | FlashInfer 0.7.3 → 0.7.4 | merged 2026-11-06 / 11-12 | both in pin |
| #60491 | fp8_e5m2 KV on QSA for SM80/SM86 | closed unmerged 10-08 | superseded by #55557 for modern archs |
| #61225 | Bug: NVFP4 KV cache silently corrupts under token-major (BLNHC) layout | open | avoid NVFP4 KV until fixed |
| #62275 | Disable CUTLASS FP4 MoE backend on sm_110 | merged 2026-11-03 | already in pin; NVFP4 MoE falls back to Marlin.  `mods/qwen4-thor-fi-cutlass-moe` re-enables it on purpose (flashinfer#3134), but CuTe DSL is 6-28% faster — see the notes |
| — | CuTe DSL NVFP4 MoE gates exclude sm_110 (`major != 10`, `is_device_capability_family(100)`) | gated in vLLM 0.34 + FlashInfer 0.7.4 | `mods/qwen4-thor-cutedsl` (the FP4-Local recipe uses it; +19 tok/s decode at the time) |
| #63432 | Nested-config/YaRN drafts stay within max_position | merged 2026-11-10 | in pin; fixes MTP/DFlash past 262K |
| #65077 | FP8 activations for Humming linear on SM100/SM110 | merged 2026-11-11 | in pin; Thor perf |
| #55366 | Include SM110 in FA4 auto-selection | open, updated 11-16 | local `patch_fa2_gate` / FA4 path; watch |
| #61018 | Qwen4Exp `compute_logits_local` for batch-sharded sampling | open | batch-sharded sampling |
| #66101/#67236 | NVFP4 draft LM-head beyond GB10 / default on SM121 | open | only if moving qwen3.8 MTP to NVFP4 draft |
| #67741 | QSA top-k default gvr_2 on SM100 | merged 2026-11-17 | SM100 only; SM110 still on the old path |
| #67044 | deterministic sparse-indexer top-k set/order (`VLLM_DETERMINISTIC_SPARSE_TOPK`) | open, blocked | **ported** as `mods/qwen4-thor-canonical-topk`; enabled in both serving recipes (`THOR_DETERMINISTIC_SPARSE_TOPK=1`) |
| #67347 | share the Qwen4Exp disk_offload row reader | open, blocked | no behavior change; relevant to our PLE disk path |
| #67097 | map safetensors read-only on integrated GPUs | open, dirty | could cut UMA load duplication on Thor |
| #67897 | Context Aware Sparse LM Head for MTP (BF16 rows) | open, stacked | upstream form of 389198's reduced draft head; our `qwen4-thor-draft-head` overlay covers it on both models (ADR-0008) |
| #64163 | Integrated/UMA GPU MoE naive-path threshold (8–52% decode regression) | open, blocked | applies to Thor via `is_integrated_gpu`; wait for merge |
| #58422 | Bug: TP=1 silent engine wedge (MTP4, NVFP4-KV, FlashInfer) | open | our serve config uses TP≥1 bf16 KV — low risk |
| #60234 | Pipeline parallelism for Qwen4Exp PLE + MTP drafter | merged 2026-10-27 | — (in pin) |

New upstream perf work touching the model (open, not load-bearing for us):
#59209 HiSparse for QSA, #58863 RecoverSSM, #62847 PLE host staging without UVA,
#63908 NVFP4 CSF decode fix, #64315 DeepGEMM MegaMoE
(GDN + PLE short conv), #61034 GDN eager prefill host-op cuts, #61192
shared-prefix prefill, #61331 CUTLASS small-M FP8 GEMMs SM12x; new 10-13…10-16:
#62063 PLE layerwise reload with CPU offload + TP, #61952/#61779 GDN in
breakable CUDA graphs (mixed batches), #61998 top-k full-vocab fallback perf
issue (our det-topk territory).

#59958 (PLE disk offload) merged 2026-10-30 — the W4A16 / NVFP4-trial recipes
now use `--engram-config '{"disk_offload": true}'`. Keep the local PLE mmap
patches as the fallback until the official path is A/B-benchmarked on Thor.
When #52532 merges, drop the Dockerfile cherry-pick.

## Requirements

- NVIDIA Jetson AGX Thor
- Docker with BuildKit (`docker buildx`)
- `gh` CLI (optional, for wheel upload/download)
