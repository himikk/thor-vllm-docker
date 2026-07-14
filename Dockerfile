# syntax=docker/dockerfile:1.6

ARG BUILD_JOBS=12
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
    USE_CUDA=1 USE_CUDNN=1 USE_CUSPARSELT=1 USE_CUDSS=0 \
    CUDA_HOME=/usr/local/cuda \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
        git cmake ninja-build ccache pkg-config curl wget vim \
        build-essential gfortran libomp-dev \
        libjpeg-dev libpng-dev zlib1g-dev libuv1-dev \
        libunwind-dev libdw-dev libelf-dev \
        libcudnn9-dev-cuda-13 libcudss0-dev-cuda-13 libcusparselt0-dev-cuda-13 \
        tensorrt tensorrt-libs \
        libnvinfer-dev libnvinfer-headers-dev libnvinfer-headers-plugin-dev \
        libnvinfer-plugin-dev libnvinfer-vc-plugin-dev \
        libnvinfer-lean-dev libnvinfer-dispatch-dev \
        libnvonnxparsers-dev \
        python3-libnvinfer python3-libnvinfer-dev \
        python3-libnvinfer-dispatch python3-libnvinfer-lean \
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

ENV CUSPARSELT_ROOT_DIR=/usr CUDSS_ROOT_DIR=/usr \
    CUSPARSELT_INCLUDE_DIR=/usr/include/libcusparseLt/13 CUDSS_INCLUDE_DIR=/usr/include/libcudss/13 \
    CUSPARSELT_LIBRARY=/usr/lib/aarch64-linux-gnu/libcusparseLt/13 CUDSS_LIBRARY=/usr/lib/aarch64-linux-gnu/libcudss/13 \
    CCACHE_DIR=/root/.ccache CCACHE_MAXSIZE=50G CCACHE_COMPRESS=1 \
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
NAME="$1"; URL="$2"; REF="$3"; DEST="$4"
CACHE="/repo-cache/${NAME}"

reclone() {
    echo ">>> [${NAME}] fresh clone from ${URL}"
    rm -rf "${CACHE}"
    git clone --recursive "${URL}" "${CACHE}"
    if [ "${REF}" != "main" ] && [ -n "${REF}" ]; then
        cd "${CACHE}"
        git checkout "${REF}"
        git submodule sync --recursive
        git submodule update --init --recursive --force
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
    git checkout --detach "origin/${REF}" 2>/dev/null || git checkout "${REF}" || return 1
    git submodule sync --recursive
    git submodule update --init --recursive --force --depth=1 || git submodule update --init --recursive --force || return 1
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
#  OpenBLAS 0.3.33 — NEOVERSEV2, bf16 (SBGEMM) + fp16 (SHGEMM)
# ============================================================

FROM cuda-libs-base AS openblas-builder
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

# Clear arch flags inherited from cuda-libs-base — they conflict with OpenBLAS's
# own -mcpu=neoverse-v2 injected by TARGET=NEOVERSEV2.
ENV CFLAGS="" CXXFLAGS=""

ARG OPENBLAS_VERSION=0.3.33
ARG OPENBLAS_INSTALL_PREFIX=/opt/openblas
ARG OPENBLAS_NUM_THREADS_MAX=14

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ gfortran make wget ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN WORKDIR="$(mktemp -d)"; \
    TARBALL="OpenBLAS-${OPENBLAS_VERSION}.tar.gz"; \
    URL="https://github.com/OpenMathLib/OpenBLAS/releases/download/v${OPENBLAS_VERSION}/${TARBALL}"; \
    echo ">>> Downloading OpenBLAS ${OPENBLAS_VERSION}..."; \
    wget -q --show-progress "${URL}" -O "${WORKDIR}/${TARBALL}"; \
    tar -xf "${WORKDIR}/${TARBALL}" -C "${WORKDIR}"; \
    cd "${WORKDIR}/OpenBLAS-${OPENBLAS_VERSION}"; \
    grep -qi 'NEOVERSEV2' TargetList.txt || { echo 'ERROR: NEOVERSEV2 not in TargetList.txt'; exit 1; }; \
    echo ">>> Building OpenBLAS (this takes a while)..."; \
    make -j"$(nproc)" libs netlib shared \
        TARGET=NEOVERSEV2 \
        USE_CUDA=0 \
        DYNAMIC_ARCH=0 \
        USE_OPENMP=1 \
        NUM_THREADS="${OPENBLAS_NUM_THREADS_MAX}" \
        BUILD_BFLOAT16=1 BUILD_HALF=1 \
        BUILD_SINGLE=1 BUILD_DOUBLE=1 BUILD_COMPLEX=1 BUILD_COMPLEX16=1 \
        NO_LAPACK=0 NO_LAPACKE=0 NO_CBLAS=0 \
        INTERFACE64=0 \
        CC=gcc FC=gfortran HOSTCC=gcc \
        COMMON_OPT="-O3" FCOMMON_OPT="-O3" \
        FEXTRALIB="-Wl,--no-as-needed -lgfortran -lm -lgomp" \
        EXTRALIB="-Wl,--no-as-needed -lgfortran -lgomp -lm"; \
    echo ">>> Installing to ${OPENBLAS_INSTALL_PREFIX}..."; \
    make PREFIX="${OPENBLAS_INSTALL_PREFIX}" install; \
    SO="$(find "${OPENBLAS_INSTALL_PREFIX}/lib" -name 'libopenblas*.so' | head -n1)"; \
    echo ">>> Built library: ${SO}"; \
    if nm -D "${SO}" | grep -qiE 'sbgemm_'; then echo '    [OK] SBGEMM (bf16) present'; \
    else echo '    [WARN] SBGEMM not found'; fi; \
    if nm -D "${SO}" | grep -qiE 'shgemm_'; then echo '    [OK] SHGEMM (fp16) present'; \
    else echo '    [WARN] SHGEMM not found'; fi; \
    if nm -D "${SO}" | grep -qiE 'cheev_'; then echo '    [OK] LAPACK (cheev_) present'; \
    else echo '    [WARN] LAPACK not found'; fi; \
    echo '>>> Checking that libgfortran is recorded as a runtime dependency...'; \
    if readelf -d "${SO}" | grep -qiE 'NEEDED.*libgfortran'; then \
        echo '    [OK] libgfortran in DT_NEEDED'; \
    else \
        echo '    [ERROR] libgfortran NOT in DT_NEEDED — link tests against this .so will fail'; \
        readelf -d "${SO}" | grep -i NEEDED; exit 1; \
    fi; \
    cd / && rm -rf "${WORKDIR}"

FROM scratch AS openblas-export
COPY --from=openblas-builder /opt/openblas /

# ============================================================
#  PyTorch + TorchVision + TorchAudio
# ============================================================

FROM cuda-libs-base AS pytorch-builder

# Install custom-built OpenBLAS (overridable via --build-context openblas-export=...)
# When BUILD_OPENBLAS=false, build.sh passes an empty dir as the openblas-export
# context, so /w/ob/lib won't exist and the copy is skipped gracefully.
RUN --mount=type=bind,from=openblas-export,target=/w/ob \
    if [ -d /w/ob/lib ]; then \
        cp -a /w/ob/. /opt/openblas; \
    else \
        mkdir -p /opt/openblas; \
        echo ">>> OpenBLAS not built (BUILD_OPENBLAS=false), skipping install"; \
    fi

# BLAS backend is set dynamically in the build RUN step below:
# OpenBLAS when /opt/openblas/lib is populated, Eigen (bundled) otherwise.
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

COPY patches/pytorch_cutlass450_compat.patch ./
RUN git-apply-once pytorch_cutlass450_compat.patch

RUN --mount=type=cache,id=global-ccache,target=/root/.ccache \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    if ls /opt/openblas/lib/libopenblas*.so* >/dev/null 2>&1; then \
        export BLAS=OpenBLAS \
               OpenBLAS_HOME=/opt/openblas \
               CMAKE_PREFIX_PATH=/opt/openblas \
               LD_LIBRARY_PATH=/opt/openblas/lib:${LD_LIBRARY_PATH:-}; \
        echo '>>> BLAS backend: OpenBLAS'; \
    else \
        export BLAS=Eigen; \
        echo '>>> BLAS backend: Eigen (OpenBLAS not built)'; \
    fi && \
    ccache -s -v | head -10 && \
    python3 setup.py bdist_wheel -d /workspace/wheels && \
    uv pip install /workspace/wheels/torch-*.whl && \
    ccache -s -v

# TorchVision
WORKDIR /workspace/vision
ARG TORCHVISION_REF
RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
    git-cache-sync vision https://github.com/pytorch/vision.git "${TORCHVISION_REF}" /workspace/vision/src

WORKDIR /workspace/vision/src
RUN --mount=type=cache,id=global-ccache,target=/root/.ccache \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv pip install numpy pillow && \
    python3 setup.py bdist_wheel -d /workspace/wheels

# TorchAudio
WORKDIR /workspace/audio
ARG TORCHAUDIO_REF
RUN apt-get update && apt-get install -y --no-install-recommends sox libsox-dev && \
    rm -rf /var/lib/apt/lists/*

RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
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

# Custom OpenBLAS that PyTorch was linked against (libopenblas.so.0 at runtime)
RUN --mount=type=bind,from=openblas-export,target=/w/ob \
    if [ -d /w/ob/lib ]; then \
        cp -a /w/ob/. /opt/openblas; \
    else \
        mkdir -p /opt/openblas; \
    fi
ENV LD_LIBRARY_PATH=/opt/openblas/lib:${LD_LIBRARY_PATH}

RUN --mount=type=bind,from=pytorch-export,target=/w/pt \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv pip install /w/pt/torch-*.whl /w/pt/torchvision-*.whl /w/pt/torchaudio-*.whl && \
    python3 -c "import torch; print(f'PyTorch {torch.__version__} CUDA {torch.version.cuda}')"

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv pip install "apache-tvm-ffi<0.2" filelock pynvml requests tqdm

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
    if [ ! -d "/repo-cache/cutlass/.git" ]; then \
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
    uv build --no-build-isolation --wheel . --out-dir=/workspace/wheels -v && \
    cd flashinfer-cubin && uv build --no-build-isolation --wheel . --out-dir=/workspace/wheels -v && \
    cd ../flashinfer-jit-cache && uv build --no-build-isolation --wheel . --out-dir=/workspace/wheels -v && \
    cd .. && git rev-parse HEAD > /workspace/wheels/.commit

FROM scratch AS flashinfer-export
COPY --from=flashinfer-builder /workspace/wheels /

# ============================================================
#  vLLM Quant Kernels
# ============================================================

FROM base AS quant_kernels-builder

WORKDIR /workspace
ARG QUANT_KERNELS_REF
RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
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
#  vLLM
# ============================================================

FROM cuda-libs-base AS vllm-builder

ENV VLLM_TARGET_DEVICE=cuda \
    VLLM_USE_PRECOMPILED_KERNELS=0 \
    USE_LIBUV=0

# Custom OpenBLAS that PyTorch was linked against (libopenblas.so.0 at runtime)
RUN --mount=type=bind,from=openblas-export,target=/w/ob \
    if [ -d /w/ob/lib ]; then \
        cp -a /w/ob/. /opt/openblas; \
    else \
        mkdir -p /opt/openblas; \
    fi
ENV LD_LIBRARY_PATH=/opt/openblas/lib:${LD_LIBRARY_PATH}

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

WORKDIR ${VLLM_BASE_DIR}

ARG VLLM_REPO=https://github.com/vllm-project/vllm
ENV VLLM_REPO=${VLLM_REPO}
ARG VLLM_REF

RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
    git-cache-sync vllm "${VLLM_REPO}" "${VLLM_REF}" ${VLLM_BASE_DIR}/vllm

WORKDIR ${VLLM_BASE_DIR}/vllm

ARG VLLM_PRS=""
RUN if [ -n "$VLLM_PRS" ]; then \
        for pr in $VLLM_PRS; do \
            curl -LsSf "https://github.com/vllm-project/vllm/pull/${pr}.diff" | git apply -v; \
        done; \
    fi

# COPY patches/vllm_enable_fa4_sm110a.patch ./
# RUN git-apply-once vllm_enable_fa4_sm110a.patch

COPY patches/qutlass_sm110a.patch ./
RUN git-apply-once qutlass_sm110a.patch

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
    python3 use_existing_torch.py && \
    sed -i "/flashinfer/d" requirements/cuda.txt && \
    ([ -f requirements/test.txt ] && sed -i '/^triton\b/d' requirements/test.txt || true) && \
    uv pip install -r requirements/build/cuda.txt

RUN --mount=type=cache,id=global-ccache,target=/root/.ccache \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv build --no-build-isolation --wheel . --out-dir=/workspace/wheels -v && \
    git rev-parse HEAD > /workspace/wheels/.commit

FROM scratch AS vllm-export
COPY --from=vllm-builder /workspace/wheels /

# ============================================================
#  vLLM-Omni
# ============================================================

FROM cuda-libs-base AS vllm-omni-builder

# Custom OpenBLAS that PyTorch was linked against (libopenblas.so.0 at runtime)
RUN --mount=type=bind,from=openblas-export,target=/w/ob \
    if [ -d /w/ob/lib ]; then \
        cp -a /w/ob/. /opt/openblas; \
    else \
        mkdir -p /opt/openblas; \
    fi
ENV LD_LIBRARY_PATH=/opt/openblas/lib:${LD_LIBRARY_PATH}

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
        /w/vl/vllm-*.whl && \
    uv pip install "apache-tvm-ffi<0.2" filelock pynvml requests tqdm \
        setuptools wheel setuptools-scm && \
    python3 -c "import torch, vllm; print(f'torch {torch.__version__} vllm {vllm.__version__}')"

WORKDIR /workspace

ARG VLLM_OMNI_REPO=https://github.com/vllm-project/vllm-omni
ENV VLLM_OMNI_REPO=${VLLM_OMNI_REPO}
ARG VLLM_OMNI_REF

RUN --mount=type=cache,id=repo-cache,target=/repo-cache \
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
# requested (REF=v0.24.0 -> 0.24.0.dev0+g<sha>; REF=main -> main.dev0+g<sha>).
ENV VLLM_OMNI_TARGET_DEVICE=cuda

RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    REF_NO_V="${VLLM_OMNI_REF#v}" && \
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
ARG PRE_TRANSFORMERS=1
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
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
    LD_LIBRARY_PATH=/opt/openblas/lib

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
        curl git wget vim \
        gcc g++ \
        libcudnn9-cuda-13 libcudss0-cuda-13 libcusparselt0-cuda-13 \
        tensorrt-libs \
        libnvinfer11 libnvinfer-plugin11 libnvinfer-vc-plugin11 \
        libnvinfer-lean11 libnvinfer-dispatch11 \
        libnvonnxparsers11 \
        python3-libnvinfer python3-libnvinfer-dispatch python3-libnvinfer-lean \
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

# Custom OpenBLAS that PyTorch was linked against (libopenblas.so.0 at runtime).
# Must be present before any `import torch` below.
RUN --mount=type=bind,from=openblas-export,target=/w/ob \
    if [ -d /w/ob/lib ]; then \
        cp -a /w/ob/. /opt/openblas; \
    else \
        mkdir -p /opt/openblas; \
    fi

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
        echo "transformers>=5.0.0" > /tmp/tf-override.txt; \
        OVERRIDE="--override /tmp/tf-override.txt"; \
    fi; \
    uv pip install $OVERRIDE \
        /w/pt/torch-*.whl /w/pt/torchvision-*.whl /w/pt/torchaudio-*.whl \
        /w/tr/triton-*.whl \
        /w/cu/nvidia_cutlass-*.whl /w/cu/pycute-*.whl /w/cu/cutlass_library-*.whl \
        /w/fi/flashinfer*.whl \
        /w/vl/vllm-*.whl \
        /w/qk/vllm_quant_kernels*.whl && \
    python3 -c "import torch; print(f'PyTorch {torch.__version__} CUDA {torch.version.cuda}')" && \
    python3 -c "import triton; print(f'Triton {triton.__version__}')" && \
    python3 -c "import flashinfer; print(f'FlashInfer {flashinfer.__version__}')"

# vLLM-Omni (omni-modality / diffusion / TTS serving)
RUN --mount=type=bind,from=vllm-omni-export,target=/w/omni \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    uv pip install \
        /w/omni/vllm_omni-*.whl \
        diffusers==0.38.0 \
        accelerate==1.12.0 \
        cache-dit==1.3.0 \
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

