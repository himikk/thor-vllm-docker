# Handoff: Reduce runner image size

## Goal
Shrink the vLLM runner image by (1) switching its base from `nvidia/cuda:13.2.1-runtime-ubuntu24.04` (2.96 GB) to plain `ubuntu:24.04` (~80 MB) + a manually-added NVIDIA SBSA CUDA apt repo, and (2) splitting the current monolithic runner into a lean **LLM-only** runner and a separate **omni** runner. Expected saving on the default/LLM path: **~2–3 GB**.

Status when handed off: planning complete, **no implementation started**. All findings below are verified on the actual Jetson Thor host.

## Confirmed decisions (from user)
1. **Base image:** plain `ubuntu:24.04` + manual NVIDIA SBSA CUDA apt repo. NOT the CUDA base/runtime image.
2. **Structure:** separate `Dockerfile.runner` (LLM-only) + `Dockerfile.runner-omni`. Main `Dockerfile` stays unchanged as the wheel source of truth.
3. **Wheel handoff:** runner Dockerfiles read wheels from the local `wheels/<component>/` directory on disk (plain `COPY`), NOT `--build-context`.
4. **Portability:** images only ever run on this Jetson host with `nvidia-container-runtime` as the default runtime. Safe to rely on host driver injection.
5. **Omni split:** move the entire omni stack out of the default image into `Dockerfile.runner-omni`.

## Key verified findings (do not re-investigate)
- Host has `nvidia-container-runtime` set as Docker's **default runtime** (`/etc/docker/daemon.json`).
- At `docker run` time the runtime **bind-mounts** the driver components from the host (verified via `mount` showing `ro` binds from `/dev/nvme0n1p1`):
  - `libcuda.so.1`, `libcuda_instrumentation` → `/opt/nvidia/l4t-gpu-libs/{nvgpu,openrm}/`
  - `nvidia-smi`, `nvidia-cuda-mps-control`, `nvidia-cuda-mps-server`
  - Vulkan/GLX driver libs
  - Confirmed by running **plain `ubuntu:24.04` with `--gpus all`**: `libcuda.so.1` was present anyway (injected), even though the image does not contain it.
- **NOT injected** (must be in the image): `libcudart`, `libcublas`, cuDNN, and all CUDA toolkit libraries. These come from the CUDA base/runtime image or apt.
- The CUDA `base` image (984 MB) is the Jetson/SBSA variant: it bundles `l4t-gpu-libs` (redundant with runtime injection), `nvidia_entrypoint.sh`, `NVIDIA_*` env, the `cuda-ubuntu2404-sbsa.list` apt repo + keyring, and `libcudart.so.13`. On plain Ubuntu we only need to reproduce: the SBSA apt repo + keyring, `cuda-cudart`, ENV vars.
- Base image local sizes: `runtime` = 2.96 GB, `base` = 984 MB, `devel` = 6.94 GB.

### Measured CUDA library sizes (inside runtime image `/usr/local/cuda/lib64`)
The runtime base's single big layer is **1.98 GB** = `cuda-libraries-13-2`. Per-lib:

| Library | Size | Needed by | LLM-only runner? |
|---|---|---|---|
| libcublasLt + libcublas | 644 MB | torch/vLLM GEMMs | REQUIRED |
| libcusolver + libcusolverMg | 284 MB (161+123) | torch linalg | verify; drop Mg if possible |
| libcufft | 276 MB | FFT | OMIT (omni only) |
| libcusparse | 174 MB | torch (USE_CUSPARSELT) | REQUIRED |
| libnpp* (10 libs) | ~170 MB | image proc | OMIT (omni/torchvision only) |
| libcurand | 142 MB | torch RNG | REQUIRED |
| libnvrtc | 101 MB | Triton/torch JIT | REQUIRED |

Note `libnppif` alone is 64 MB. Torch was built with `USE_CUDSS=0` (see Dockerfile line 33), so `libcudss` can be omitted.

## Source of truth: current runner stage
`Dockerfile` lines **691-844** (stage `FROM nvidia/cuda:13.2.1-runtime-ubuntu24.04 AS runner`). Reference it when building the new files. Notable sub-sections:
- Lines 711-736: apt install (system deps + build tools + TensorRT/nvinfer + python + uv + libcudart symlink).
- Line 740: `COPY --from=ptxas-provider /usr/local/cuda/bin/ptxas ...` (ptxas-provider = `nvidia/cuda:13.2.1-devel` stage, line 685).
- (OpenBLAS install block REMOVED — PyTorch now uses bundled Eigen.)
- Lines 751-755: tiktoken encodings download.
- Lines 757-786: LLM wheel install (torch/triton/cutlass/flashinfer/vllm/quant_kernels) + runtime pip deps.
- Lines 788-816: **OMNI stack** (vllm_omni wheel + diffusers/accelerate/onnxruntime/whisper/imageio[ffmpeg]/av/torchsde/x-transformers/etc.). Multimedia system libs are on line 723 (`espeak-ng ffmpeg libsndfile1 libavcodec60 libavformat60 libavutil58 libswresample4`).
- Lines 818-831: runtime monkey-patches (`patch_int8_lmhead.py` gated on `OPT_INT8_LMHEAD`, `patch_kv_unify_pad.py`, `patch_prefix_align.py` — all idempotent, sentinel-guarded).
- Lines 833-843: final ENV + `COPY build-metadata.yaml`.

Wheels are written by builder stages to `wheels/<component>/` on disk (see README lines 40-42, 57). `build.sh` orchestrates the pipeline and the runner build.

## Implementation plan

### File 1: `Dockerfile.runner` (LLM-only) — `FROM ubuntu:24.04 AS runner`
Layers in order:
1. Add NVIDIA SBSA CUDA apt repo + `cuda-keyring` (replicate `cuda-ubuntu2404-sbsa.list`; fetch keyring .deb from the SBSA repo).
2. System runtime deps (subset of current 711-723, build tools removed): `curl ca-certificates python3 libomp5 libgfortran5 libjpeg8 libpng16-16t64 zlib1g libxcb1 libuv1 libunwind8 libdw1 libelf1`. Install `uv` binary (line 734 pattern).
   - DROP + smoke-test: `vim`, `software-properties-common`, `git`, `wget`, `gcc`, `g++`, `python3-dev`, all TensorRT/`libnvinfer*`/`python3-libnvinfer*`.
3. CUDA runtime subset via apt: `cuda-cudart-13-2 libcublas-13-2 libcusparse-13-2 libcusparselt0-cuda-13 libcusolver-13-2 libcurand-13-2 cuda-nvrtc-13-2 libcudnn9-cuda-13`. OMIT `libcufft`, `libnpp`, `libcudss`, TensorRT. Set `LD_LIBRARY_PATH`, `PATH`, `NVIDIA_DRIVER_CAPABILITIES=compute,utility`. Add the `libcudart.so.13 -> libcudart.so` symlink (line 736).
4. `COPY --from=nvidia/cuda:13.2.1-devel-ubuntu24.04 /usr/local/cuda/bin/ptxas /usr/local/cuda/bin/ptxas`.
5. ~~OpenBLAS~~ — REMOVED. Custom OpenBLAS building was deleted; PyTorch now builds against bundled Eigen. No OpenBLAS libs or `/opt/openblas` in any stage. Nothing to copy in the runner.
6. tiktoken encodings (copy 751-755 verbatim).
7. `COPY wheels/{pytorch,triton,cutlass,flashinfer,vllm,quant_kernels}/*.whl` then `uv pip install` + runtime pip deps (`apache-tvm-ffi<0.2`, `pandas`, and best-effort `nvidia-cutlass-dsl`, `quack-kernels>=0.3.11`, `fastokens>=0.2.0`). Preserve the `PRE_TRANSFORMERS` transformers>=5.0.0 override logic (lines 773-777).
8. site-packages hygiene: strip `**/tests`, `**/test`, `*.pyc`, `__pycache__`.
9. Runtime patches (copy 818-831 verbatim).
10. Final ENV + metadata (copy 833-843 verbatim; keep `TIKTOKEN_ENCODINGS_BASE`, `TRITON_PTXAS_PATH`, arch envs).

### File 2: `Dockerfile.runner-omni` — `FROM vllm-thor:latest` (the runner image above)
1. Extra CUDA libs: `libcufft-13-2`, `libnpp-13-2` (via the SBSA repo — already added in base runner layers).
2. Multimedia system deps: `ffmpeg espeak-ng libsndfile1 libavcodec60 libavformat60 libavutil58 libswresample4`.
3. Omni wheel + pip stack (copy lines 789-816 verbatim: `vllm_omni` wheel from `wheels/vllm-omni/`, diffusers==0.38.0, accelerate==1.12.0, cache-dit==1.3.0, onnxruntime, whisper, imageio[ffmpeg], av, torchsde, x-transformers, etc., plus best-effort `fa3-fwd==0.0.3`).
4. site-packages hygiene again.

### `build.sh` changes
- Keep the existing pipeline (builds `-export` wheels → `wheels/<component>/`).
- Add runner build reading from `wheels/`: `docker buildx build -f Dockerfile.runner .` → tag `vllm-thor:latest`.
- Add `--variant base|omni|both` flag, default `both` (preserve current behavior). `omni` builds `Dockerfile.runner-omni` FROM the base runner.
- Keep the in-`Dockerfile` `runner` stage initially for rollback; remove only after split runners validated.

## Verification gates (evidence required before any "done" claim)
1. Build `Dockerfile.runner` → `docker run --gpus all ...` → `python3 -c "import torch,triton,flashinfer,vllm"` + one real vLLM inference.
2. For each dropped item (TensorRT, git, wget, gcc/g++, python3-dev, cusolverMg): drop, rebuild, smoke-test; if it breaks, add back minimally and record which.
3. `docker history --no-trunc` size diff vs. current image; record per-layer attribution.
4. Build omni → `import vllm_omni` + one omni pipeline (TTS or diffusion).

## OPEN ITEMS (resolve during implementation)
1. ~~OpenBLAS on disk~~ — RESOLVED. Custom OpenBLAS building removed entirely; PyTorch builds against bundled Eigen. No OpenBLAS handoff needed.
2. **cuSOLVER / cuSOLVERMg necessity** — determine by smoke test (drop, see if import/inference breaks).
3. **TensorRT necessity** — same: drop, smoke test. Almost certainly unused at inference on Thor.
4. **git/wget/gcc necessity** — drop, smoke test model download (HF/curl path) + Triton runtime JIT.

## Constraints / notes
- Only ever runs on this Jetson + nvidia-container-runtime — do not add driver-stub fallbacks.
- Match existing Dockerfile style; keep patches idempotent.
- Arch flags in use: `TORCH_CUDA_ARCH_LIST=11.0a`, `CUTLASS_NVCC_ARCHS=110a`, `-march=armv9.2-a -mtune=neoverse-v2`.
- Repo is a git repo on branch `main`; latest commit `be77b23`.
