# syntax=docker/dockerfile:1.6

ARG BUILD_JOBS=8
ARG OPT_FLASHINFER="true"
ARG OPT_INT8_LMHEAD="false"
# Python version. Default 3.12 = the Ubuntu 24.04 system interpreter (no PPA).
# Any other value (e.g. 3.13) is installed from the deadsnakes PPA and made the
# default python3 via update-alternatives.
ARG PYTHON_VERSION=3.12

# ============================================================
#  Shared base: CUDA 13 + system libs + ccache
# ============================================================

FROM nvidia/cuda:13.2.1-devel-ubuntu24.04 AS cuda-libs-base

ARG BUILD_JOBS
ARG PYTHON_VERSION
ENV MAX_JOBS=${BUILD_JOBS} \
    CMAKE_BUILD_PARALLEL_LEVEL=${BUILD_JOBS} \
    MAKEFLAGS="-j${BUILD_JOBS}" \
    DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_CACHE_DIR=/root/.cache/pip \
    UV_CACHE_DIR=/root/.cache/uv \
    UV_SYSTEM_PYTHON=1 \
    UV_BREAK_SYSTEM_PACKAGES=1 \
    UV_LINK_MODE=copy \
    PYTHON_EXECUTABLE=python3 \
    CMAKE_BUILD_TYPE=Release \
    CXXFLAGS="-march=armv9.2-a -mtune=neoverse-v2" \
    CFLAGS="-march=armv9.2-a -mtune=neoverse-v2" \
    USE_CUDA=1 USE_CUDNN=1 \
    CUDA_HOME=/usr/local/cuda \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
        git cmake ninja-build ccache pkg-config curl wget vim \
        build-essential gfortran libomp-dev \
        libjpeg-dev libpng-dev zlib1g-dev libuv1-dev \
        libunwind-dev libdw-dev libelf-dev \
        libcudnn9-dev-cuda-13 \
        ca-certificates xz-utils libssl-dev \
    && if [ "${PYTHON_VERSION}" = "3.12" ]; then \
        apt-get install -y --no-install-recommends \
            python3 python3-dev python3-venv; \
    else \
        add-apt-repository -y ppa:deadsnakes/ppa && apt-get update \
        && apt-get install -y --no-install-recommends \
            python${PYTHON_VERSION} python${PYTHON_VERSION}-dev python${PYTHON_VERSION}-venv \
        && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python${PYTHON_VERSION} 100; \
    fi \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-unknown-linux-gnu.tar.gz \
       | tar xz -C /usr/local/bin --strip-components=1

ENV CCACHE_DIR=/root/.ccache CCACHE_MAXSIZE=50G CCACHE_COMPRESS=1 \
    CCACHE_SLOPPINESS=time_macros,include_file_mtime,include_file_ctime,pch_defines,locale \
    CCACHE_NOHASHDIR=1 CCACHE_BASEDIR=/workspace \
    CMAKE_C_COMPILER_LAUNCHER=ccache \
    CMAKE_CXX_COMPILER_LAUNCHER=ccache \
    CMAKE_CUDA_COMPILER_LAUNCHER=ccache \
    CMAKE_ASM_COMPILER=gcc

RUN printf '%s\n' \
        'max_size = 50G' 'compression = true' \
        'sloppiness = time_macros,include_file_mtime,include_file_ctime,pch_defines,locale' \
        'hash_dir = false' 'base_dir = /workspace' 'cache_dir = /root/.ccache' \
        > /etc/ccache.conf

ARG TORCH_CUDA_ARCH_LIST="11.0a"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    CUTLASS_NVCC_ARCHS="110a" CUDAARCHS="110a" \
    TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
    VLLM_BASE_DIR=/workspace/vllm

RUN cat > /usr/local/bin/git-cache-sync <<'SCRIPT' && chmod +x /usr/local/bin/git-cache-sync
#!/bin/bash
set -e
# Authenticate GitHub clones when the build was given the optional token
# secret (see build.sh). Authenticated clone limits are much higher; the
# unauthenticated 403s look like "could not read Username" in build logs.
if [ -r /run/secrets/github_token ]; then
    echo ">>> [${NAME}] github token: present"
    export GIT_ASKPASS=/usr/local/bin/git-askpass-github
    export GIT_TERMINAL_PROMPT=0
else
    echo ">>> [${NAME}] github token: absent"
fi
NAME="$1"; URL="$2"; REF="$3"; DEST="$4"
CACHE="/repo-cache/${NAME}"

reclone() {
    echo ">>> [${NAME}] fresh clone from ${URL}"
    rm -rf "${CACHE}"
    # Serialize submodule fetches: ~40 parallel clones from one IP trip
    # GitHub's secondary rate limit (403 -> "could not read Username").
    git -c submodule.fetchJobs=1 clone --recursive "${URL}" "${CACHE}"
    if [ "${REF}" != "main" ] && [ -n "${REF}" ]; then
        cd "${CACHE}"
        git checkout "${REF}"
        git submodule sync --recursive
        git -c submodule.fetchJobs=1 submodule update --init --recursive --force -j 1
    fi
}

update_cached() {
    cd "${CACHE}"
    CUR=$(git remote get-url origin 2>/dev/null || echo "")
    [ "${CUR}" = "${URL}" ] || { echo "origin mismatch (${CUR} != ${URL})"; return 1; }
    git submodule foreach --recursive 'git reset --hard 2>/dev/null; git clean -fdx 2>/dev/null' 2>/dev/null || true
    git reset --hard 2>/dev/null || true
    git clean -fdx 2>/dev/null || true
    git fetch origin --prune
    git fetch origin --tags --force
    # REFS are pinned to exact SHAs; explicit fetch makes a bare-SHA ref
    # resolvable even when unreachable from advertised heads (GitHub
    # allows fetch-by-SHA). Harmless no-op for tags/branches.
    git fetch --force origin "${REF}" 2>/dev/null || true
    git checkout --detach "origin/${REF}" 2>/dev/null || git checkout "${REF}" || return 1
    git submodule sync --recursive
    git -c submodule.fetchJobs=1 submodule update --init --recursive --force --depth=1 -j 1 || \
        git -c submodule.fetchJobs=1 submodule update --init --recursive --force -j 1 || return 1
    git gc --auto 2>/dev/null || true
}

mkdir -p /repo-cache
if [ -d "${CACHE}/.git" ]; then
    update_cached || { echo "[${NAME}] cached repo unusable, recloning"; reclone; }
else
    reclone
fi

mkdir -p "$(dirname "${DEST}")"
rm -rf "${DEST}"
cp -a "${CACHE}" "${DEST}"
echo ">>> [${NAME}] synced to ${DEST}"
SCRIPT

# Askpass helper for authenticated GitHub clones (reads the BuildKit token
# secret; the secret is only mounted into the git-cache-sync RUNs).
RUN cat > /usr/local/bin/git-askpass-github <<'SCRIPT' && chmod +x /usr/local/bin/git-askpass-github
#!/bin/sh
case "$1" in
  *Username*) echo "x-access-token" ;;
  *Password*) cat /run/secrets/github_token ;;
esac
SCRIPT

# Idempotent patch helper: skip if patch is already applied (reverse-applies cleanly)
RUN cat > /usr/local/bin/git-apply-once <<'SCRIPT' && chmod +x /usr/local/bin/git-apply-once
#!/bin/bash
set -e
PATCH="$1"
if git apply --check --reverse "$PATCH" 2>/dev/null; then
    echo ">>> patch already applied: $PATCH"
    exit 0
fi
git apply "$PATCH"
SCRIPT

WORKDIR /workspace

# ============================================================
#  PyTorch + TorchVision + TorchAudio
# ============================================================

FROM cuda-libs-base AS pytorch-builder

# BLAS backend: bundled Eigen (set in the build RUN step below).
ENV BUILD_NVFUSER=1 \
    CUDA_HOST_COMPILER=gcc CMAKE_C_COMPILER=gcc CMAKE_CXX_COMPILER=g++ \
    USE_ROCM=0 USE_VULKAN=0 USE_METAL=0 USE_OPENGL=0 USE_OPENCL=0 \
    USE_MPS=0 USE_XPU=0 USE_FBGEMM=0 USE_NNPACK=0 USE_QNNPACK=0 \
    USE_PYTORCH_QNNPACK=0 USE_MKL=0 USE_MKLDNN=0 USE_MKL_DNN=0 \
    USE_XNNPACK=0 USE_KINETO=0 USE_NVRTC=1 \
    USE_BLAS=1 \
    BUILD_TEST=0 BUILD_CAFFE2=0 BUILD_CAFFE2_OPS=0 \
    USE_DISTRIBUTED=1 USE_NCCL=1 USE_SYSTEM_NCCL=0 USE_MPI=0 \
    USE_GLOO=1 USE_LIBUV=0 USE_TENSORPIPE=0

WORKDIR /workspace/pytorch

ARG PYTORCH_REF
RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
    --mount=type=secret,id=github_token,required=false \
    git-cache-sync pytorch https://github.com/pytorch/pytorch.git "${PYTORCH_REF}" /workspace/pytorch/src

WORKDIR /workspace/pytorch/src

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv pip install -r requirements.txt pyyaml setuptools wheel

ARG CUTLASS_VERSION="v4.5.0"
RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
    rm -rf third_party/cutlass && mkdir -p third_party/cutlass && \
    if [ -d "/repo-cache/cutlass/.git" ]; then \
        cp -a /repo-cache/cutlass/. third_party/cutlass/; \
    else \
        git clone --branch ${CUTLASS_VERSION} --depth=1 \
            https://github.com/NVIDIA/cutlass.git /tmp/cutlass-upgrade && \
        cp -a /tmp/cutlass-upgrade/. third_party/cutlass/ && \
        rm -rf /tmp/cutlass-upgrade; \
    fi

COPY patches/cutlass_sm110_support.patch third_party/cutlass/
RUN cd third_party/cutlass && git-apply-once cutlass_sm110_support.patch

# CUTLASS v4.5.0 moved blackwell/ under cute/; PyTorch expects the old flat path.
RUN mkdir -p third_party/cutlass/examples/python/CuTeDSL/blackwell && \
    cp third_party/cutlass/examples/python/CuTeDSL/cute/blackwell/kernel/grouped_gemm/grouped_gemm.py \
       third_party/cutlass/examples/python/CuTeDSL/blackwell/grouped_gemm.py

COPY patches/pytorch_sm110_compat_fixes.patch ./
RUN git-apply-once pytorch_sm110_compat_fixes.patch

# cutlass450 compat (can_implement hw_info arg) is upstream since torch v2.14;
# patches/pytorch_cutlass450_compat.patch kept for older pin overrides only.

RUN --mount=type=cache,id=global-ccache,target=/root/.ccache \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    export BLAS=Eigen && \
    echo '>>> BLAS backend: Eigen' && \
    ccache -s -v | head -10 && \
    python3 -m build --wheel --no-isolation --outdir /workspace/wheels && \
    uv pip install /workspace/wheels/torch-*.whl && \
    ccache -s -v

# TorchVision
WORKDIR /workspace/vision
ARG TORCHVISION_REF
RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
    --mount=type=secret,id=github_token,required=false \
    git-cache-sync vision https://github.com/pytorch/vision.git "${TORCHVISION_REF}" /workspace/vision/src

WORKDIR /workspace/vision/src
RUN --mount=type=cache,id=global-ccache,target=/root/.ccache \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv pip install numpy pillow && \
    TORCH_VER="$(python3 -c 'import torch; print(torch.__version__.split("+")[0])')" && \
    PYTORCH_VERSION_GE="$TORCH_VER" PYTORCH_VERSION_LT="2.15" \
        python3 setup.py bdist_wheel -d /workspace/wheels && \
    python3 -c "import glob,zipfile; w=glob.glob('/workspace/wheels/torchvision-*.whl')[0]; z=zipfile.ZipFile(w); n=[x for x in z.namelist() if x.endswith('METADATA')][0]; print([l for l in z.read(n).decode().splitlines() if l.lower().startswith('requires-dist: torch')])"

# TorchAudio
WORKDIR /workspace/audio
ARG TORCHAUDIO_REF
RUN apt-get update && apt-get install -y --no-install-recommends sox libsox-dev && \
    rm -rf /var/lib/apt/lists/*

RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
    --mount=type=secret,id=github_token,required=false \
    git-cache-sync audio https://github.com/pytorch/audio.git "${TORCHAUDIO_REF}" /workspace/audio/src

WORKDIR /workspace/audio/src
RUN --mount=type=cache,id=global-ccache,target=/root/.ccache \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv pip install cmake ninja && \
    python3 setup.py bdist_wheel -d /workspace/wheels

RUN echo "$(git -C /workspace/pytorch/src rev-parse HEAD)" > /workspace/wheels/.commit

FROM scratch AS pytorch-export
COPY --from=pytorch-builder /workspace/wheels /

# ============================================================
#  Build base for downstream stages (Torch installed)
#  Consumes pytorch-export (overridable via --build-context).
# ============================================================

FROM cuda-libs-base AS base

RUN --mount=type=bind,from=pytorch-export,target=/w/pt \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv pip install /w/pt/torch-*.whl /w/pt/torchvision-*.whl /w/pt/torchaudio-*.whl && \
    python3 -c "import torch; print(f'PyTorch {torch.__version__} CUDA {torch.version.cuda}')"

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv pip install "apache-tvm-ffi<0.2" filelock pynvml requests tqdm

# ============================================================
#  Det top-k kernel (_C_det) — compiled here (devel + torch),
#  copied into the runtime-only runner stage.
# ============================================================

FROM base AS det-kernel-builder

COPY patches/kernel-det/ /work/
RUN DET_ARCH=110a DET_BUILD_DIR=/out python3 /work/build_det.py

# ============================================================
#  CUTLASS
# ============================================================

FROM cuda-libs-base AS cutlass-builder

ARG CUTLASS_VERSION="v4.5.0"
ENV CUTLASS_VERSION=${CUTLASS_VERSION}

RUN apt-get update && apt-get install -y --no-install-recommends \
        clang pkg-config libstdc++-12-dev && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
    if [ ! -d "/repo-cache/cutlass/.git" ] || \
       ! git -C /repo-cache/cutlass rev-parse --verify "origin/${CUTLASS_VERSION}" >/dev/null 2>&1; then \
        rm -rf /repo-cache/cutlass && \
        git clone --branch ${CUTLASS_VERSION} --recursive --depth=1 \
            https://github.com/NVIDIA/cutlass.git /repo-cache/cutlass; \
    fi && \
    rm -rf /workspace/cutlass && cp -a /repo-cache/cutlass /workspace/cutlass

COPY patches/cutlass_sm110_support.patch /workspace/cutlass/
RUN cd /workspace/cutlass && git-apply-once cutlass_sm110_support.patch

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    --mount=type=cache,id=global-ccache,target=/root/.ccache \
    cd /workspace/cutlass && \
    uv pip install setuptools wheel && \
    uv build --wheel . --out-dir /workspace/wheels && \
    cd python && \
    python3 setup_library.py bdist_wheel --dist-dir /workspace/wheels && \
    python3 setup_pycute.py bdist_wheel --dist-dir /workspace/wheels

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv pip install /workspace/wheels/nvidia_cutlass*.whl \
                   /workspace/wheels/pycute*.whl \
                   /workspace/wheels/cutlass_library*.whl 2>/dev/null || true

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv pip install nvidia-cutlass-dsl --prerelease=allow || true

RUN git -C /workspace/cutlass rev-parse HEAD > /workspace/wheels/.commit

# Source-only export so flashinfer/vllm can consume it as a stage (overridable too)
FROM scratch AS cutlass-source
COPY --from=cutlass-builder /workspace/cutlass /

FROM scratch AS cutlass-export
COPY --from=cutlass-builder /workspace/wheels /

# ============================================================
#  Triton
# ============================================================

FROM cuda-libs-base AS triton-builder

ENV TRITON_CUDA_ARCHS=110 TRITON_BUILD_BACKENDS="nvidia"

RUN apt-get update && apt-get install -y --no-install-recommends \
        clang-18 llvm-18 lld-18 libclang-18-dev && \
    ln -sf /usr/bin/clang-18 /usr/bin/clang && \
    ln -sf /usr/bin/lld-18 /usr/bin/lld && \
    rm -rf /var/lib/apt/lists/*

WORKDIR ${VLLM_BASE_DIR}
ARG TRITON_REF
RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
    --mount=type=secret,id=github_token,required=false \
    git-cache-sync triton https://github.com/triton-lang/triton.git "${TRITON_REF}" ${VLLM_BASE_DIR}/triton

WORKDIR ${VLLM_BASE_DIR}/triton
# nanobind-config.cmake requires both Python::Interpreter AND Python::Module
# targets. Triton calls find_package(Python3) and bridges Python::Module as an
# ALIAS — but (a) it never aliases Python::Interpreter, and (b) a later
# find_package(Python) can't set_property on the ALIAS. Insert a native
# find_package(Python) BEFORE Triton's find_package(Python3) so real targets
# exist first and Triton's "if(NOT TARGET Python::Module)" bridge is skipped.
RUN sed -i '/find_package(Python3 REQUIRED COMPONENTS Development.Module Interpreter)/i \  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)' CMakeLists.txt
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    --mount=type=cache,id=global-ccache,target=/root/.ccache \
    uv pip install ninja setuptools wheel cmake pybind11 nanobind && \
    if   [ -f pyproject.toml ];        then BUILD_DIR="."; \
    elif [ -f python/pyproject.toml ] || [ -f python/setup.py ]; then BUILD_DIR="./python"; \
    else echo "Cannot find Triton build entry"; exit 1; fi && \
    uv build --no-build-isolation --wheel "${BUILD_DIR}" --out-dir=/workspace/wheels -v && \
    git rev-parse HEAD > /workspace/wheels/.commit

FROM scratch AS triton-export
COPY --from=triton-builder /workspace/wheels /

# ============================================================
#  FlashInfer
# ============================================================

FROM base AS flashinfer-builder

# Install cutlass python wheels (overridable via --build-context cutlass-export=...)
RUN --mount=type=bind,from=cutlass-export,target=/w/cu \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv pip install /w/cu/nvidia_cutlass*.whl /w/cu/pycute*.whl /w/cu/cutlass_library*.whl

ARG FLASHINFER_CUDA_ARCH_LIST="11.0a"
ENV FLASHINFER_CUDA_ARCH_LIST=${FLASHINFER_CUDA_ARCH_LIST}

WORKDIR ${VLLM_BASE_DIR}
ARG FLASHINFER_REF
RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
    --mount=type=secret,id=github_token,required=false \
    git-cache-sync flashinfer https://github.com/flashinfer-ai/flashinfer.git "${FLASHINFER_REF}" /workspace/flashinfer

WORKDIR /workspace/flashinfer
# Patched cutlass source — overridable via --build-context cutlass-source=...
RUN rm -rf 3rdparty/cutlass
RUN --mount=type=bind,from=cutlass-source,target=/w/cu-src \
    cp -a /w/cu-src 3rdparty/cutlass

ARG FLASHINFER_PRS=""
RUN if [ -n "$FLASHINFER_PRS" ]; then \
        for pr in $FLASHINFER_PRS; do \
            curl -fL "https://github.com/flashinfer-ai/flashinfer/pull/${pr}.diff" | git apply -v; \
        done; \
    fi

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    --mount=type=cache,id=global-ccache,target=/root/.ccache \
    --mount=type=cache,id=cubins-cache,target=/workspace/flashinfer/flashinfer-cubin/flashinfer_cubin/cubins \
    sed -i -e 's/license = "Apache-2.0"/license = { text = "Apache-2.0" }/' \
           -e '/license-files/d' pyproject.toml && \
    sed -i -e 's/timeout: int = 10/timeout: int = 120/' \
           -e 's/retries: int = 3/retries: int = 5/' flashinfer/artifacts.py && \
    uv build --python /usr/bin/python3 --no-build-isolation --wheel . --out-dir=/workspace/wheels -v && \
    cd flashinfer-cubin && uv build --python /usr/bin/python3 --no-build-isolation --wheel . --out-dir=/workspace/wheels -v && \
    cd .. && git rev-parse HEAD > /workspace/wheels/.commit

# The 0.7.x flashinfer-jit-cache package is a metadata-only shim whose only
# dependency is a per-arch provider wheel (flashinfer-jit-cache-<tag>) that
# upstream publishes to their index. Building the real provider locally is a
# separate AOT pipeline, so we skip it here: flashinfer-python does not depend
# on it. The runner installs the prebuilt sm110a provider (see the RUN after
# the main install) so kernels are AOT instead of JIT-compiled at startup.

FROM scratch AS flashinfer-export
COPY --from=flashinfer-builder /workspace/wheels /

# ============================================================
#  vLLM Quant Kernels
# ============================================================

FROM base AS quant_kernels-builder

WORKDIR /workspace
ARG QUANT_KERNELS_REF
RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
    --mount=type=secret,id=github_token,required=false \
    git-cache-sync quant-kernels https://github.com/himikk/vllm-quant-kernels.git "${QUANT_KERNELS_REF}" /workspace/quant_kernels

WORKDIR /workspace/quant_kernels

ARG QUANT_KERNELS_PRS=""
RUN if [ -n "$QUANT_KERNELS_PRS" ]; then \
        for pr in $QUANT_KERNELS_PRS; do \
            curl -fL "https://github.com/himikk/vllm-quant-kernels/pull/${pr}.diff" | git apply -v; \
        done; \
    fi

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv build --wheel . --out-dir=/workspace/wheels && \
    git rev-parse HEAD > /workspace/wheels/.commit

FROM scratch AS quant_kernels-export
COPY --from=quant_kernels-builder /workspace/wheels /

# ============================================================
#  vLLM external projects — vendored sources.
#  On the 94e pin cmake/external_projects/ network-fetches 7
#  repos at wheel-build time; a single GitHub flake (submodule
#  clone inside FetchContent) aborts a 2-hour build. Each project
#  has a *_SRC_DIR escape hatch — pre-fetch every one of them as
#  codeload tarballs pinned to the exact SHAs from the .cmake
#  files (network determinism, no git history, cacheable layers).
#  Nested cutlass submodules are placed at their expected paths:
#    MSA  python/fmha_sm100/cutlass  -> cutlass @ 098de2a6
#    FA   csrc/cutlass               -> cutlass @ 62750a2b (unchanged)
#    DeepSelect csrc/3rdparty/cutlass -> cutlass @ ae6bccf3 (new ext project)
#  (FA's composable_kernel/aiter submodules are ROCm-only.)
#  All used by runtime JIT or wheel install rules; FlashKDA and
#  qutlass are arch-gated off on sm_110a but still fetched.
# ============================================================
FROM base AS vllm-ext-sources

ARG EXT=/opt/ext
RUN mkdir -p "${EXT}" /tmp/dl \
        "${EXT}/fmha_sm100" "${EXT}/fmha-sm100-cutlass" "${EXT}/flashmla" \
        "${EXT}/flashkda" "${EXT}/qutlass" "${EXT}/tml-fa4" \
        "${EXT}/flash-attention" "${EXT}/fa-cutlass" "${EXT}/triton-kernels" \
        "${EXT}/deepselect" "${EXT}/deepselect-cutlass" \
    && cd /tmp/dl && \
    curl -fsSL -o msa.tgz         https://codeload.github.com/vllm-project/MSA/tar.gz/14437868b453b3efc858878e24754cb5523e7d69 && \
    curl -fsSL -o cutlass-eb.tgz  https://codeload.github.com/NVIDIA/cutlass/tar.gz/098de2a652cf8f00fd70b2df54051c7eccbb855a && \
    curl -fsSL -o flashmla.tgz    https://codeload.github.com/vllm-project/FlashMLA/tar.gz/b18ed7442d7da2fdc38eac11436e28acc04cb1e6 && \
    curl -fsSL -o flashkda.tgz    https://codeload.github.com/vllm-project/FlashKDA/tar.gz/9d9e928edc42475a67a523dd37814540d105f51c && \
    curl -fsSL -o qutlass.tgz     https://codeload.github.com/IST-DASLab/qutlass/tar.gz/e74319e3405ce6d71965732880f5dc1f52371f64 && \
    curl -fsSL -o tmlfa4.tgz      https://codeload.github.com/vllm-project/tml-fa4/tar.gz/75765e76a9c2c012c1f6ecd64577eb646eb4d303 && \
    curl -fsSL -o fa.tgz          https://codeload.github.com/vllm-project/flash-attention/tar.gz/8dd9eaea16a6c71d2cff4d57c925a84d333e2de2 && \
    curl -fsSL -o fa-cutlass.tgz  https://codeload.github.com/NVIDIA/cutlass/tar.gz/62750a2b75c802660e4894434dc55e839f322277 && \
    curl -fsSL -o deepselect.tgz  https://codeload.github.com/vllm-project/DeepSelect/tar.gz/d96d33afe1fab0d6066da49cdc91e64c2bee65ea && \
    curl -fsSL -o ds-cutlass.tgz  https://codeload.github.com/NVIDIA/cutlass/tar.gz/ae6bccf341fb4410241f696ba06873023d5ce4ed && \
    curl -fsSL -o tk.tgz          https://codeload.github.com/triton-lang/triton/tar.gz/v3.5.1 && \
    tar xzf msa.tgz        --strip-components=1 -C "${EXT}/fmha_sm100" && \
    tar xzf cutlass-eb.tgz --strip-components=1 -C "${EXT}/fmha-sm100-cutlass" && \
    tar xzf flashmla.tgz   --strip-components=1 -C "${EXT}/flashmla" && \
    tar xzf flashkda.tgz   --strip-components=1 -C "${EXT}/flashkda" && \
    tar xzf qutlass.tgz    --strip-components=1 -C "${EXT}/qutlass" && \
    tar xzf tmlfa4.tgz     --strip-components=1 -C "${EXT}/tml-fa4" && \
    tar xzf fa.tgz         --strip-components=1 -C "${EXT}/flash-attention" && \
    tar xzf fa-cutlass.tgz --strip-components=1 -C "${EXT}/fa-cutlass" && \
    tar xzf deepselect.tgz --strip-components=1 -C "${EXT}/deepselect" && \
    tar xzf ds-cutlass.tgz --strip-components=1 -C "${EXT}/deepselect-cutlass" && \
    mkdir -p "${EXT}/fmha_sm100/python/fmha_sm100/cutlass" \
             "${EXT}/flash-attention/csrc/cutlass" \
             "${EXT}/deepselect/csrc/3rdparty/cutlass" && \
    cp -a "${EXT}/fmha-sm100-cutlass/." "${EXT}/fmha_sm100/python/fmha_sm100/cutlass/" && \
    cp -a "${EXT}/fa-cutlass/."         "${EXT}/flash-attention/csrc/cutlass/" && \
    cp -a "${EXT}/deepselect-cutlass/." "${EXT}/deepselect/csrc/3rdparty/cutlass/" && \
    mkdir -p "${EXT}/triton-kernels" && \
    tar xzf tk.tgz --strip-components=3 -C "${EXT}/triton-kernels" \
        triton-3.5.1/python/triton_kernels/triton_kernels && \
    test -f "${EXT}/fmha_sm100/python/fmha_sm100/cutlass/include/cutlass/cutlass.h" && \
    test -f "${EXT}/flash-attention/csrc/cutlass/include/cutlass/cutlass.h" && \
    test -f "${EXT}/deepselect/csrc/3rdparty/cutlass/include/cutlass/cutlass.h" && \
    test -f "${EXT}/deepselect/deep_select/__init__.py" && \
    test -f "${EXT}/flashmla/flash_mla/flash_mla_interface.py" && \
    test -f "${EXT}/fmha_sm100/python/fmha_sm100/api.py" && \
    test -f "${EXT}/triton-kernels/triton_kernels/__init__.py" && \
    echo "vllm-ext-sources: all vendored OK"

# ============================================================
# ============================================================
#  vLLM
# ============================================================

FROM cuda-libs-base AS vllm-builder

ENV VLLM_TARGET_DEVICE=cuda \
    VLLM_USE_PRECOMPILED_KERNELS=0 \
    USE_LIBUV=0

# Install all Python build deps from per-stage mounts → only invalidates
# when a specific upstream stage actually changes.
RUN --mount=type=bind,from=pytorch-export,target=/w/pt \
    --mount=type=bind,from=triton-export,target=/w/tr \
    --mount=type=bind,from=cutlass-export,target=/w/cu \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv pip install \
        /w/pt/torch-*.whl /w/pt/torchvision-*.whl /w/pt/torchaudio-*.whl \
        /w/tr/triton-*.whl \
        /w/cu/nvidia_cutlass-*.whl /w/cu/pycute-*.whl /w/cu/cutlass_library-*.whl && \
    uv pip install "apache-tvm-ffi<0.2" filelock pynvml requests tqdm && \
    python3 -c "import torch; print(f'PyTorch {torch.__version__} CUDA {torch.version.cuda}')" && \
    python3 -c "import triton; print(f'Triton {triton.__version__}')"

# Cutlass source for vLLM cmake — also overridable via --build-context
RUN --mount=type=bind,from=cutlass-source,target=/w/cu-src \
    cp -a /w/cu-src /opt/cutlass
ENV VLLM_CUTLASS_SRC_DIR=/opt/cutlass

# Vendored external-project sources (fmha_sm100/MSA + nested cutlass,
# FlashMLA, FlashKDA, qutlass, tml-fa4, triton_kernels, flash-attention
# + nested cutlass, DeepSelect + nested cutlass) — see the
# vllm-ext-sources stage below. Point every cmake FetchContent escape
# hatch at the local copies so the wheel build never clones from GitHub
# mid-build (network-determinism fix; the FetchContent submodule clone
# of NVIDIA/cutlass flakes under rate limits).
COPY --from=vllm-ext-sources /opt/ext /opt/ext
ENV FMHA_SM100_SRC_DIR=/opt/ext/fmha_sm100 \
    FLASH_MLA_SRC_DIR=/opt/ext/flashmla \
    FLASH_KDA_SRC_DIR=/opt/ext/flashkda \
    QUTLASS_SRC_DIR=/opt/ext/qutlass \
    TML_FA4_SRC_DIR=/opt/ext/tml-fa4 \
    TRITON_KERNELS_SRC_DIR=/opt/ext/triton-kernels/triton_kernels \
    VLLM_FLASH_ATTN_SRC_DIR=/opt/ext/flash-attention \
    DEEPSELECT_SRC_DIR=/opt/ext/deepselect


WORKDIR ${VLLM_BASE_DIR}

ARG VLLM_REPO=https://github.com/vllm-project/vllm
ENV VLLM_REPO=${VLLM_REPO}
ARG VLLM_REF

RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
    --mount=type=secret,id=github_token,required=false \
    git-cache-sync vllm "${VLLM_REPO}" "${VLLM_REF}" ${VLLM_BASE_DIR}/vllm

WORKDIR ${VLLM_BASE_DIR}/vllm

ARG VLLM_PRS=""
RUN if [ -n "$VLLM_PRS" ]; then \
        for pr in $VLLM_PRS; do \
            curl -LsSf "https://github.com/vllm-project/vllm/pull/${pr}.diff" | git apply -v; \
        done; \
    fi

# TODO(upstream): drop this cherry-pick once vllm PR #52532 merges into the
# pin ("Canonicalize Marlin MoE token order", fixes #52525 — Marlin MoE
# output depends on the legal-but-random within-expert token ordering
# produced by moe_align_block_size atomics; our root cause for greedy
# nondeterminism on Thor). Sentinel-guarded: auto-skips when the function
# already exists upstream; hard-fails if the file drifted and the patch
# no longer applies. Tests hunk of the PR is intentionally dropped.
COPY patches/vllm_52532_marlin_canonical_order.patch ./
RUN if grep -q "_canonicalize_marlin_moe_token_order" \
        vllm/model_executor/layers/fused_moe/experts/marlin_moe.py; then \
        echo ">>> vllm#52532 already upstream — skipping cherry-pick"; \
    elif git apply --check vllm_52532_marlin_canonical_order.patch; then \
        git apply vllm_52532_marlin_canonical_order.patch && \
        echo ">>> cherry-picked vllm#52532 (Marlin MoE canonical token order)"; \
    else \
        echo ">>> vllm#52532: sentinel absent AND patch does not apply — rebase the patch file" >&2; \
        exit 1; \
    fi

COPY patches/qutlass_sm110a.patch patches/qutlass_sm110a_qwen38next.patch ./
RUN if git apply --check --reverse qutlass_sm110a.patch 2>/dev/null || \
       git apply --check --reverse qutlass_sm110a_qwen38next.patch 2>/dev/null; then \
        echo ">>> qutlass patch already applied"; \
    elif git apply qutlass_sm110a.patch 2>/dev/null; then \
        echo ">>> applied qutlass_sm110a.patch"; \
    elif git apply qutlass_sm110a_qwen38next.patch 2>/dev/null; then \
        echo ">>> applied qutlass_sm110a_qwen38next.patch"; \
    else \
        echo ">>> qutlass patches do not apply on this base — skipping."; \
        echo ">>> Main-branch qutlass.cmake arch-gates ({12.0f,10.0f} for CUDA>=13)"; \
        echo ">>> exclude 11.0a, so the _qutlass_C extension is skipped anyway"; \
        echo ">>> (MXFP4 only; W4A16 models do not use qutlass)."; \
    fi

ARG VLLM_EXTERNAL_FLASH_ATTN_REPO=""
ARG VLLM_EXTERNAL_FLASH_ATTN_REF=""
ARG VLLM_EXTERNAL_TRITON_REPO=""
ARG VLLM_EXTERNAL_TRITON_REF=""
RUN set -e; \
    FA="cmake/external_projects/vllm_flash_attn.cmake"; \
    TR="cmake/external_projects/triton_kernels.cmake"; \
    apply_sed() { local f="$1" p="$2" r="$3"; \
        grep -qE "$p" "$f" || { echo "Pattern not in $f: $p"; exit 1; }; \
        sed -i -E "s|$p|$r|" "$f"; }; \
    [ -n "$VLLM_EXTERNAL_FLASH_ATTN_REPO" ] && apply_sed "$FA" \
        "GIT_REPOSITORY https://github.com/vllm-project/flash-attention\\.git" \
        "GIT_REPOSITORY $VLLM_EXTERNAL_FLASH_ATTN_REPO"; \
    [ -n "$VLLM_EXTERNAL_FLASH_ATTN_REF" ] && apply_sed "$FA" \
        "GIT_TAG [a-zA-Z0-9._/-]+" "GIT_TAG $VLLM_EXTERNAL_FLASH_ATTN_REF"; \
    [ -n "$VLLM_EXTERNAL_TRITON_REPO" ] && apply_sed "$TR" \
        "https://github.com/triton-lang/triton\\.git" "$VLLM_EXTERNAL_TRITON_REPO"; \
    [ -n "$VLLM_EXTERNAL_TRITON_REF" ] && apply_sed "$TR" \
        "set\\(DEFAULT_TRITON_KERNELS_TAG \"[^\"]*\"\\)" \
        "set(DEFAULT_TRITON_KERNELS_TAG \"$VLLM_EXTERNAL_TRITON_REF\")"; \
    true

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    python3 tools/use_existing_torch.py && \
    sed -i "/flashinfer/d" requirements/cuda.txt && \
    ([ -f requirements/test.txt ] && sed -i '/^triton\b/d' requirements/test.txt || true) && \
    uv pip install -r requirements/build/cuda.txt

RUN --mount=type=cache,id=global-ccache,target=/root/.ccache \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv build --no-build-isolation --wheel . --out-dir=/workspace/wheels -v && \
    git rev-parse HEAD > /workspace/wheels/.commit

# Rust API frontend (VLLM_USE_RUST_FRONTEND=1): the Python wheel does not ship
# the `vllm-rs` binary, so build the cargo workspace here and hand the binary
# to the runner stage.  The frontend is experimental upstream, but the Spark
# measurements (thread 391684) show +30% at c10 for the 35B class of workload.
ARG BUILD_RUST_FRONTEND=1
RUN if [ "$BUILD_RUST_FRONTEND" = "1" ]; then \
        apt-get update && \
        apt-get install -y --no-install-recommends protobuf-compiler pkg-config libssl-dev && \
        rm -rf /var/lib/apt/lists/* && \
        curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable && \
        . "$HOME/.cargo/env" && \
        cd rust && \
        cargo build --release --locked && \
        install -Dm755 target/release/vllm-rs /workspace/wheels/vllm-rs && \
        ls -l /workspace/wheels/vllm-rs; \
    else \
        : > /workspace/wheels/vllm-rs; \
    fi

# The qwen38next branch pulls in instanttensor (async-IO tensor loading);
# no aarch64 wheel on PyPI, so build it here (builder has make/gcc) and ship
# it alongside the vllm wheels. uv has neither `pip wheel` nor `pip download`
# (removed in 0.6), so fetch the sdist from PyPI and build with `uv build`.
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    SDIST_URL="$(curl -s https://pypi.org/pypi/instanttensor/json | python3 -c "import json,sys; print([u['url'] for u in json.load(sys.stdin)['urls'] if u['packagetype']=='sdist'][0])")" && \
    curl -LsSf "$SDIST_URL" -o /tmp/instanttensor.tar.gz && \
    tar xf /tmp/instanttensor.tar.gz -C /tmp && \
    uv build --wheel /tmp/instanttensor-* --out-dir /workspace/wheels && \
    rm -rf /tmp/instanttensor.tar.gz /tmp/instanttensor-*

FROM scratch AS vllm-export
COPY --from=vllm-builder /workspace/wheels /

# ============================================================
#  vLLM-Omni
# ============================================================

FROM cuda-libs-base AS vllm-omni-builder

# Install all build deps from per-stage mounts so we use the Thor-compiled
# torch/triton/cutlass/flashinfer/vllm wheels — never the PyPI ones.
RUN --mount=type=bind,from=pytorch-export,target=/w/pt \
    --mount=type=bind,from=triton-export,target=/w/tr \
    --mount=type=bind,from=cutlass-export,target=/w/cu \
    --mount=type=bind,from=flashinfer-export,target=/w/fi \
    --mount=type=bind,from=vllm-export,target=/w/vl \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv pip install \
        /w/pt/torch-*.whl /w/pt/torchvision-*.whl /w/pt/torchaudio-*.whl \
        /w/tr/triton-*.whl \
        /w/cu/nvidia_cutlass-*.whl /w/cu/pycute-*.whl /w/cu/cutlass_library-*.whl \
        /w/fi/flashinfer*.whl \
        /w/vl/vllm-*.whl /w/vl/instanttensor-*.whl && \
    uv pip install "apache-tvm-ffi<0.2" filelock pynvml requests tqdm \
        setuptools wheel setuptools-scm && \
    python3 -c "import torch, vllm; print(f'torch {torch.__version__} vllm {vllm.__version__}')"

WORKDIR /workspace

ARG VLLM_OMNI_REPO=https://github.com/vllm-project/vllm-omni
ENV VLLM_OMNI_REPO=${VLLM_OMNI_REPO}
ARG VLLM_OMNI_REF

RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
    --mount=type=secret,id=github_token,required=false \
    rm -rf /repo-cache/vllm-omni && \
    git-cache-sync vllm-omni "${VLLM_OMNI_REPO}" "${VLLM_OMNI_REF}" /workspace/vllm_omni/src

WORKDIR /workspace/vllm_omni/src

ARG VLLM_OMNI_PRS=""
RUN if [ -n "$VLLM_OMNI_PRS" ]; then \
        for pr in $VLLM_OMNI_PRS; do \
            curl -LsSf "https://github.com/vllm-project/vllm-omni/pull/${pr}.diff" | git apply -v; \
        done; \
    fi

# setup.py reads VLLM_OMNI_TARGET_DEVICE to pick requirements/{device}.txt.
# Thor = CUDA, no rebuild isolation (deps already installed above).
# setuptools_scm refuses branch names like "main"; synthesize a PEP-440 dev
# version from VLLM_OMNI_REF so the wheel version reflects what was actually
# requested (REF=v0.24.0 -> 0.24.0.dev0+g<sha>). Bare SHAs and branch names
# are not valid PEP-440 release segments, so fall back to 0.0.0 — the actual
# commit stays visible in the +g<sha> local part of the version.
ENV VLLM_OMNI_TARGET_DEVICE=cuda

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    case "${VLLM_OMNI_REF#v}" in \
        *[!0-9.]*|"") REF_NO_V="0.0.0" ;; \
        *) REF_NO_V="${VLLM_OMNI_REF#v}" ;; \
    esac && \
    export SETUPTOOLS_SCM_PRETEND_VERSION="${REF_NO_V}.dev0+g$(git rev-parse --short HEAD)" && \
    echo ">>> building vllm-omni wheel: ${SETUPTOOLS_SCM_PRETEND_VERSION}" && \
    uv build --wheel . --out-dir=/workspace/wheels && \
    git rev-parse HEAD > /workspace/wheels/.commit

FROM scratch AS vllm-omni-export
COPY --from=vllm-omni-builder /workspace/wheels /

# ============================================================
#  ptxas provider — Triton JIT-compiles kernels at runtime and
#  needs the `ptxas` binary from the devel image.
# ============================================================

FROM nvidia/cuda:13.2.1-devel-ubuntu24.04 AS ptxas-provider

# ============================================================
#  Runner image (minimal runtime)
# ============================================================

FROM nvidia/cuda:13.2.1-runtime-ubuntu24.04 AS runner

ARG BUILD_JOBS
ARG OPT_FLASHINFER
ARG OPT_INT8_LMHEAD
# 1 = cap transformers at <5.21 (the old vllm-omni guard).  Off by default:
# omni is disabled and vLLM itself allows transformers <5.26, so the newer
# versions (which carry the qwen4 chat-template/tool fixes) are used.
ARG PRE_TRANSFORMERS=0
ARG PYTHON_VERSION=3.12

ENV MAX_JOBS=${BUILD_JOBS} \
    CMAKE_BUILD_PARALLEL_LEVEL=${BUILD_JOBS} \
    MAKEFLAGS="-j${BUILD_JOBS}" \
    DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    UV_SYSTEM_PYTHON=1 UV_BREAK_SYSTEM_PACKAGES=1 UV_LINK_MODE=copy \
    VLLM_BASE_DIR=/workspace/vllm \
    CXXFLAGS="-march=armv9.2-a -mtune=neoverse-v2" \
    CFLAGS="-march=armv9.2-a -mtune=neoverse-v2" \
    OMP_NUM_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
        curl git wget vim \
        gcc g++ \
        libcudnn9-cuda-13 \
        libomp5 libgfortran5 libjpeg8 libpng16-16t64 zlib1g \
        libxcb1 libuv1 libunwind8 libdw1 libelf1 \
        espeak-ng ffmpeg libsndfile1 libavcodec60 libavformat60 libavutil58 libswresample4 \
    && if [ "${PYTHON_VERSION}" = "3.12" ]; then \
        apt-get install -y --no-install-recommends \
            python3 python3-dev; \
    else \
        add-apt-repository -y ppa:deadsnakes/ppa && apt-get update \
        && apt-get install -y --no-install-recommends \
            python${PYTHON_VERSION} python${PYTHON_VERSION}-dev \
        && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python${PYTHON_VERSION} 100; \
    fi \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-unknown-linux-gnu.tar.gz \
       | tar xz -C /usr/local/bin --strip-components=1 \
    && ln -s libcudart.so.13 /usr/local/cuda/lib64/libcudart.so

WORKDIR ${VLLM_BASE_DIR}

COPY --from=ptxas-provider /usr/local/cuda/bin/ptxas /usr/local/cuda/bin/ptxas

RUN mkdir -p tiktoken_encodings && \
    wget -q -O tiktoken_encodings/o200k_base.tiktoken \
        "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken" && \
    wget -q -O tiktoken_encodings/cl100k_base.tiktoken \
        "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    (uv pip install nvidia-cutlass-dsl --prerelease=allow || true) && \
    (uv pip install "quack-kernels>=0.3.11" || true) && \
    (uv pip install "fastokens>=0.2.0" || true) && \
    uv pip install "apache-tvm-ffi<0.2" pandas

# Install everything from per-stage mounts (overridable individually)
RUN --mount=type=bind,from=pytorch-export,target=/w/pt \
    --mount=type=bind,from=triton-export,target=/w/tr \
    --mount=type=bind,from=cutlass-export,target=/w/cu \
    --mount=type=bind,from=flashinfer-export,target=/w/fi \
    --mount=type=bind,from=vllm-export,target=/w/vl \
    --mount=type=bind,from=quant_kernels-export,target=/w/qk \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    set -e; \
    OVERRIDE=""; \
    if [ "$PRE_TRANSFORMERS" = "1" ]; then \
        echo "transformers>=5.16.1,<5.21.0" > /tmp/tf-override.txt; \
        OVERRIDE="--override /tmp/tf-override.txt"; \
    fi; \
    uv pip install $OVERRIDE \
        /w/pt/torch-*.whl /w/pt/torchvision-*.whl /w/pt/torchaudio-*.whl \
        /w/tr/triton-*.whl \
        /w/cu/nvidia_cutlass-*.whl /w/cu/pycute-*.whl /w/cu/cutlass_library-*.whl \
        /w/fi/flashinfer*.whl \
        /w/vl/vllm-*.whl /w/vl/instanttensor-*.whl \
        /w/qk/vllm_quant_kernels*.whl && \
    python3 -c "import torch; print(f'PyTorch {torch.__version__} CUDA {torch.version.cuda}')" && \
    python3 -c "import triton; print(f'Triton {triton.__version__}')" && \
    python3 -c "import flashinfer; print(f'FlashInfer {flashinfer.__version__}')"

# Rust frontend binary, built from rust/ in the vllm-builder stage; vLLM looks
# for it at <site-packages>/vllm/vllm-rs when VLLM_USE_RUST_FRONTEND=1.
COPY --from=vllm-export /vllm-rs /usr/local/lib/python3.12/dist-packages/vllm/vllm-rs

# flashinfer 0.7.0's python wheel no longer ships the JIT-built ops; without a
# jit-cache provider vLLM compiles them at startup, which needs nvcc — absent
# from this runtime image. Install the prebuilt sm110a provider (~120 MiB
# download) so sampling/MoE/etc. are AOT. Version must match REFS[flashinfer];
# build.sh passes it in, so a FlashInfer bump cannot leave a stale provider.
ARG FLASHINFER_VERSION=0.7.6
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv pip install --no-deps --index-url https://flashinfer.ai/whl/cu130 \
        "flashinfer-jit-cache==${FLASHINFER_VERSION}+cu130" && \
    uv pip install --no-deps --index-url https://flashinfer.ai/whl/cu130 \
        "flashinfer-jit-cache-sm110a==${FLASHINFER_VERSION}+cu130" && \
    python3 -c "from flashinfer.jit.env import has_flashinfer_jit_cache, FLASHINFER_AOT_PROVIDERS; \
        print('jit-cache:', has_flashinfer_jit_cache(), [p.provider_id for p in FLASHINFER_AOT_PROVIDERS])"

# vllm-omni (pinned rev) imports RoutedExpertsLists, which upstream removed
# from v1 outputs after our vllm pin base. Type-only shim; drop the step once
# vllm-omni rebases past the refactor.
COPY patches/patch_omni_compat.py /opt/patches/omni-compat/
RUN python3 /opt/patches/omni-compat/patch_omni_compat.py

COPY patches/patch_ple_inc.py /opt/patches/ple-inc/
RUN python3 /opt/patches/ple-inc/patch_ple_inc.py

# vLLM-Omni (omni-modality / diffusion / TTS serving)
# DISABLED (INSTALL_OMNI=0): the omni wheel pins transformers<5.15 and its
# install step downgrades the 5.20.x that qwen4_exp needs — uv --override did
# not hold. Re-enable by flipping the ARG default once omni accepts
# transformers>=5.16.1.
ARG INSTALL_OMNI=0
RUN --mount=type=bind,from=vllm-omni-export,target=/w/omni \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    if [ "$INSTALL_OMNI" != "1" ]; then \
        echo ">>> vllm-omni install disabled (INSTALL_OMNI=$INSTALL_OMNI)"; \
        exit 0; \
    fi; \
    echo "transformers>=5.16.1,<5.21.0" > /tmp/tf-override-omni.txt && \
    uv pip install --override /tmp/tf-override-omni.txt \
        /w/omni/vllm_omni-*.whl \
        diffusers==0.40.0 \
        accelerate==1.12.0 \
        cache-dit==1.5.0 \
        "onnxruntime>=1.23.2" \
        aenum==3.1.16 \
        "pyzmq>=25.0.0" \
        janus>=1.0.0 \
        "msgpack>=1.0.0" \
        "gguf>=0.10.0" \
        "torchsde>=0.2.6" \
        "omegaconf>=2.3.0" \
        "x-transformers>=2.12.2" \
        "einops>=0.8.1" \
        "openai-whisper>=20250625" \
        "imageio[ffmpeg]>=2.37.2" \
        "soundfile>=0.13.1" \
        "safetensors>=0.8.0rc0" \
        "pydantic>=2.1.0" \
        "pydantic-settings>=2.0.0" \
        "av>=14.0.0" \
        "tqdm>=4.66.0" \
        "prettytable>=3.8.0" && \
    (uv pip install "fa3-fwd==0.0.3" || echo ">>> fa3-fwd SM110 wheel not available, skipping") && \
    python3 -c "import vllm_omni; print(f'vllm-omni {vllm_omni.__version__}')"

COPY patches/patch_int8_lmhead.py /opt/patches/int8-lmhead/
RUN if [ "$OPT_INT8_LMHEAD" = "true" ]; then \
        python3 /opt/patches/int8-lmhead/patch_int8_lmhead.py; \
    fi

# Patch unify_kv_cache_spec_page_size to handle alignment-padded max_page_size.
# Idempotent (sentinel-guarded); dormant for non-hybrid models.
COPY patches/patch_kv_unify_pad.py /opt/patches/kv-unify-pad/
RUN python3 /opt/patches/kv-unify-pad/patch_kv_unify_pad.py

# Align-aware hash_block_size back-off: lets prefix caching coexist with a
# DFlash drafter on hybrid GDN+mamba models. Idempotent (sentinel-guarded).
COPY patches/patch_prefix_align.py /opt/patches/prefix-align/
RUN python3 /opt/patches/prefix-align/patch_prefix_align.py

# PLE mmap patch for Qwen3.8-Flash-Next (qwen4_exp): serve the 51B n-gram table
# from NVMe via mmap. No-op unless VLLM_PLE_MMAP=1; skipped when the model is
# absent (main-line builds). Idempotent (sentinel-guarded).
# TODO(upstream): drop once vllm PR #54129 (VLLM_PLE_MMAP, disk-backed PLE)
# merges — upstream main only has VLLM_PLE_CPU_OFFLOAD (pinned-RAM UVA),
# which cannot fit the table in 122GB unified memory alongside weights.
COPY patches/vllm_ple_mmap.py patches/patch_ple_mmap.py /opt/patches/ple-mmap/
RUN python3 /opt/patches/ple-mmap/patch_ple_mmap.py

# QSA indexer topk: cooperative cluster topk misconfigures CS=16 clusters on
# sm_110a; force persistent_topk (the sm_120 path). Idempotent (sentinel-guarded).
COPY patches/patch_qsa_topk_sm110.py /opt/patches/qsa-topk/
RUN python3 /opt/patches/qsa-topk/patch_qsa_topk_sm110.py

# vllm-quant-kernels QuantizedLogitsProcessor: newer vLLM passes skip_gather
# positionally to _get_logits; forward it or the OOT override TypeError-crashes
# the MTP draft at profile_run. Idempotent (sentinel-guarded).
COPY patches/patch_quant_logits_sig.py /opt/patches/quant-logits-sig/
RUN python3 /opt/patches/quant-logits-sig/patch_quant_logits_sig.py

# QSA indexer exact top-k: persistent_topk is non-deterministic and drops
# candidates (vllm#51782) — the flip we saw between identical greedy bench
# runs. Opt-in at runtime via VLLM_QSA_EXACT_TOPK=1. Idempotent.
COPY patches/patch_qsa_exact_topk.py /opt/patches/qsa-exact-topk/
RUN python3 /opt/patches/qsa-exact-topk/patch_qsa_exact_topk.py

# Deterministic persistent_topk for the QSA indexer (VLLM_QSA_DET_TOPK=1):
# kernel-side fix for vllm#51782 (non-deterministic top-k that drops
# candidates) — @jschmied's deterministic kernel, upstream as vllm#55122,
# vendored at commit 20f64c4c. The runner is a runtime image without nvcc,
# so the extension is compiled in the det-kernel-builder stage and copied
# in as _C_det.so — no vLLM rebuild. Same determinism as
# VLLM_QSA_EXACT_TOPK=1 but at kernel speed (no prefill penalty) while
# there are >= k candidate columns and k in {512, 1024, 2048}; otherwise
# (short prompts, cudagraph profile dummies) the dispatcher falls back to
# the exact torch.topk path — deterministic, same -1 padding contract.
# Requires patch_qsa_exact_topk.py to be applied (fallback dependency).
# Sources carry no license at the pin; attribution: @jschmied.
# Inert unless VLLM_QSA_DET_TOPK=1; VLLM_QSA_EXACT_TOPK=1 still wins.
# Det patch anchors on the `topk_op = (...)` assignment, exact-topk on the
# call site below it — the two compose either way.
COPY --from=det-kernel-builder /out/_C_det.so /opt/llm/kernel-det/_C_det.so
COPY patches/patch_qsa_det_topk.py /opt/patches/qsa-det-topk/
RUN python3 /opt/patches/qsa-det-topk/patch_qsa_det_topk.py \
    && python3 -c "import ast,sysconfig,pathlib; p=pathlib.Path(sysconfig.get_paths()['purelib'])/'vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py'; ast.parse(p.read_text()); print('qsadet wired OK')"

# sm_110 FA2 gate guard: the source-level FA4-enable patch was dropped from
# the vllm-builder stage (2026-09-15) — upstream gate is major == 10 and FA4
# needs the Dao-AILab flash-attn package that is not installed. This runtime
# patch stays as a tolerant no-op guard for wheels built while the source
# patch was still applied (they contain 'in [10, 11]').
COPY patches/patch_fa2_gate.py /opt/patches/fa2-gate/
RUN python3 /opt/patches/fa2-gate/patch_fa2_gate.py \
    && python3 -c "import ast,sysconfig,pathlib; p=pathlib.Path(sysconfig.get_paths()['purelib'])/'vllm/v1/attention/backends/fa_utils.py'; ast.parse(p.read_text()); assert 'in [10, 11]' not in p.read_text(); print('fa2 gate OK')"

# Prefix caching block_size fix (ported from blazux/qwen3.8-Flash-DGX):
# cache_config.block_size gets overwritten with the MIN group block size
# (QSA ring 8/16) while the mamba state lives in 1600-token blocks; both the
# state-slot seed and the prefill split used the former as the latter, so
# prefix hits restored an all-zero Mamba state. Idempotent.
COPY patches/patch_mamba_block_size.py /opt/patches/mamba-block-size/
RUN python3 /opt/patches/mamba-block-size/patch_mamba_block_size.py

# qwen4_exp MTP draft-group annotation: upstream #55390 (merged 2026-09-22)
# annotates the draft group positionally for method="mtp", covering qwen4_exp.
# Our local patcher (patches/patch_qwen4_exp_draft_group.py, kept for older
# pins) self-detects this and no-ops, so the step is dropped entirely.

# flashinfer autotune compat: vLLM main imports set_autotune_process_group,
# missing in pinned flashinfer 0.6.15 (added upstream later; present in
# 0.6.18). Only used to average tactic timings across ranks, exact default
# behavior on TP=1. Guards import and both calls. Idempotent.
COPY patches/patch_flashinfer_autotune_compat.py /opt/patches/fi-autotune-compat/
RUN python3 /opt/patches/fi-autotune-compat/patch_flashinfer_autotune_compat.py

ARG TORCH_CUDA_ARCH_LIST="11.0a"
ARG FLASHINFER_CUDA_ARCH_LIST="11.0a"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    FLASHINFER_CUDA_ARCH_LIST=${FLASHINFER_CUDA_ARCH_LIST} \
    CUTLASS_NVCC_ARCHS="110a" CUDAARCHS="110a" \
    TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
    TIKTOKEN_ENCODINGS_BASE=${VLLM_BASE_DIR}/tiktoken_encodings \
    PATH=${VLLM_BASE_DIR}:${PATH} \
    USE_LIBUV=0

COPY build-metadata.yaml /workspace/build-metadata.yaml

# eugr-style mod support: recipes mount mods/<name> at /opt/mods/<name> and
# pass the list via VLLM_APPLY_MODS; the entrypoint runs each mod's run.sh
# container-init phase, then execs vllm (CMD carries the full command, e.g.
# `serve <model>`). Without mods this is a plain vllm invocation.
COPY docker-entrypoint.sh /opt/docker-entrypoint.sh
RUN chmod +x /opt/docker-entrypoint.sh

