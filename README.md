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
| `--build-openblas` | Build OpenBLAS from source for NEOVERSEV2 |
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
- `pytorch_cutlass450_compat.patch` — CUTLASS 4.5.0 compatibility
- `vllm_runtime_fixes.patch` — vLLM runtime adjustments
- `flashinfer_cache.patch`, `flashinfer_sm110_dispatch.patch` — FlashInfer SM110 support
- `patch_int8_lmhead.py`, `patch_kv_unify_pad.py`, `patch_prefix_align.py` — runtime monkey-patches

## Requirements

- NVIDIA Jetson AGX Thor
- Docker with BuildKit (`docker buildx`)
- `gh` CLI (optional, for wheel upload/download)
