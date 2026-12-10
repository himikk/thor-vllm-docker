#!/bin/bash
set -e

START_TIME=$(date +%s)

# ============================================================
#  Configuration
# ============================================================

IMAGE_TAG="vllm-thor"
IMAGE_TAG_SET=false

declare -A REFS=(
    [pytorch]="v2.14.0"
    [torchvision]="v0.29.2"
    [torchaudio]="v2.11.1"
    [triton]="v3.8.0"
    # vLLM main@f5a4f7dd2 (2026-12-05).  Do NOT move to the v0.35.0 release:
    # that tag forks from v0.35.0rc0 (2026-12-01) and is 302 commits behind
    # this pin, so it lacks #71659 "[Model] Add Qwen4 MoE" -- Qwen4-35B-A3B
    # then fails at startup with `model type qwen4_moe but Transformers does
    # not recognize this architecture` (vLLM has no registry entry for it and
    # HF Transformers never shipped a qwen4_moe config).  Wait for a release
    # cut from main after 2026-12-04.
    # Over the v0.34.1rc0 pin this carried
    # #58449 (fused draft metadata for the QSA side cache), the HC kernel
    # restructure (#70160/#70329/#70750), #62004 (ReplaySSM), #69244 and the
    # Qwen4 model registration (#71659) among the rest of main. It also pins
    # flashinfer-python==0.7.6.post1 (#70075 moved to 0.7.6 earlier) and keeps
    # torch==2.14.0, so no torch rebuild. Verified on this tree: every runtime
    # patch, the #52532 cherry-pick and all mod patch.py files; model.py,
    # mtp.py and hyperconnection.py moved and were re-merged into
    # qwen4-thor-draft-head; patch_kv_unify_pad is now a no-op because
    # upstream pads the page itself.
    [vllm]="f5a4f7dd22f8dffb19d42c4c47365b21b886e2b0"
    [vllm_omni]="651b03225b69fe825525e1cfa00300fe856fcea0"
    # flashinfer v0.7.6.post1: the pin in vLLM f5a4f7dd2's requirements (the
    # sed in Dockerfile strips it; we build from source). Native SM110 support
    # (sm_110a cubins, [10,11] MoE JIT whitelist) plus the SM110 GDN prefill
    # kernel; our cutedsl/mxfp8 mod anchors verified against this tag. The
    # Dockerfile's jit-cache provider takes the same version via
    # FLASHINFER_VERSION, so the AOT cubins match.
    [flashinfer]="v0.7.6.post1"
    [quant_kernels]="main"
)
declare -A REF_SET=()
declare -A PRS=()
declare -A REBUILD=()

declare -A TARGETS=(
    [pytorch]="pytorch-export"
    [triton]="triton-export"
    [cutlass]="cutlass-export"
    [flashinfer]="flashinfer-export"
    [quant_kernels]="quant_kernels-export"
    [vllm]="vllm-export"
    [vllm_omni]="vllm-omni-export"
)
# Wheel filename patterns (no path) — ALL must match for component to be "complete".
declare -A GLOBS=(
    [pytorch]="torch-*.whl torchvision-*.whl torchaudio-*.whl"
    [triton]="triton-*.whl"
    [cutlass]="nvidia_cutlass-*.whl pycute-*.whl cutlass_library-*.whl"
    [flashinfer]="flashinfer*.whl"
    [quant_kernels]="vllm_quant_kernels*.whl"
    [vllm]="vllm*.whl"
    [vllm_omni]="vllm_omni-*.whl"
)
declare -A RELEASE_TAGS=(
    [pytorch]="prebuilt-pytorch-current"
    [triton]="prebuilt-triton-current"
    [cutlass]="prebuilt-cutlass-current"
    [flashinfer]="prebuilt-flashinfer-current"
    [quant_kernels]="prebuilt-quant-kernels-current"
    [vllm]="prebuilt-vllm-current"
    [vllm_omni]="prebuilt-vllm-omni-current"
)
# Filename patterns to download from GitHub releases (multiple per component).
declare -A DL_PATTERNS=(
    [pytorch]="torch-*.whl torchvision-*.whl torchaudio-*.whl"
    [triton]="triton-*.whl"
    [cutlass]="nvidia_cutlass-*.whl pycute-*.whl cutlass_library-*.whl"
    [flashinfer]="flashinfer*.whl"
    [quant_kernels]="vllm_quant_kernels*.whl"
    [vllm]="vllm*.whl"
    [vllm_omni]="vllm_omni-*.whl"
)

declare -A BUILD_TIMES=()
REBUILT_PREFIXES=()
ALL_COMPONENTS=(pytorch triton cutlass flashinfer quant_kernels vllm vllm_omni)

VLLM_REPO="https://github.com/vllm-project/vllm"
VLLM_OMNI_REPO="https://github.com/vllm-project/vllm-omni"
WHEELS_REPO="himikk/vllm-thor"
WHEELS_DIR="./wheels"

UPLOAD_WHEELS=false
UPLOAD_ONLY=false
UPLOAD_REBUILT=false
# transformers cap is off: it only existed so vllm-omni (now
# INSTALL_OMNI=0) could not downgrade transformers below 5.15; vLLM itself
# allows <5.26, so let the pin resolve the newest supported version.
PRE_TRANSFORMERS=false
FULL_LOG=false
BUILD_JOBS="8"
GPU_ARCH_LIST="11.0a"
CUTLASS_VERSION="v4.6.1"
PYTHON_VERSION="3.12"
NETWORK_ARG=""
CLEANUP_MODE=false
DEEP_CLEAN=false
YES_FLAG=false
USE_LOCAL_WHEELS=true
NO_CACHE_FORCE=false

OPT_FLASHINFER=true
OPT_INT8_LMHEAD=false

VLLM_EXTERNAL_FLASH_ATTN_REPO=""
VLLM_EXTERNAL_FLASH_ATTN_REF=""
VLLM_EXTERNAL_TRITON_REPO=""
VLLM_EXTERNAL_TRITON_REF=""

PREBUILT_WHEELS_SUPPORTED_ARCHS="11.0a"

# ============================================================
#  BuildKit setup
# ============================================================

BUILDX_BUILDER="vllm-thor-builder"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILDKIT_STATE_DIR="${SCRIPT_DIR}/.buildkit-state"
BUILDKIT_STATE_VOLUME="buildx_buildkit_${BUILDX_BUILDER}0_state"
BUILDKIT_CONFIG="${SCRIPT_DIR}/buildkitd.toml"

cleanup() { :; }   # Don't delete build-metadata.yaml on failure (preserve forensics)
trap cleanup EXIT

deep_clean() {
    local yes="${1:-false}"

    cat <<'EOF'

This will remove:
  1. Cached wheels under ./wheels/<component>/
  2. BuildKit cache:
       - the 'vllm-thor-builder' buildx instance and its worker container
       - the buildx_buildkit_vllm-thor-builder0_state volume
       - ./.buildkit-state/ (recreated automatically by next build)
  3. Runner image(s) matching: himikk/vllm-thor:*
  4. Dangling (<none>:<none>) images

The buildx builder and BuildKit cache will be recreated on the next run.
Other builders (e.g. ekg-builder) are NOT touched.
build-metadata.yaml is preserved.

EOF

    if [ "$yes" != "true" ]; then
        read -rp "Proceed with full clean? [y/N] " ans
        [[ "$ans" =~ ^[Yy]([Ee][Ss])?$ ]] || { echo "Aborted."; return 1; }
    fi

    echo ""
    echo "=== Removing cached wheels ==="
    rm -rf "$WHEELS_DIR"/*/ 2>/dev/null || true
    rm -f  "$WHEELS_DIR"/*.whl 2>/dev/null || true
    rm -f  "$WHEELS_DIR"/.*-commit "$WHEELS_DIR"/.*-commits 2>/dev/null || true

    echo ""
    echo "=== Removing BuildKit cache ==="
    docker buildx stop "$BUILDX_BUILDER" 2>/dev/null || true
    docker buildx rm   "$BUILDX_BUILDER" 2>/dev/null || true
    docker volume rm  "$BUILDKIT_STATE_VOLUME" 2>/dev/null || true
    # Files under .buildkit-state/ are root-owned (written by the buildx
    # container). Fall back to a throwaway root container if the host user
    # can't remove them.
    rm -rf "$BUILDKIT_STATE_DIR" 2>/dev/null || \
        docker run --rm -v "$BUILDKIT_STATE_DIR:/mnt" alpine \
            sh -c "rm -rf /mnt/* /mnt/.* 2>/dev/null; rmdir /mnt 2>/dev/null; true"
    rm -rf "$BUILDKIT_STATE_DIR" 2>/dev/null || true

    echo ""
    echo "=== Removing runner image(s) (himikk/vllm-thor:*) ==="
    local ids
    ids=$(docker images --format '{{.Repository}}:{{.Tag}} {{.ID}}' \
            | awk '$1 ~ /^himikk\/vllm-thor(:.*)?$/ {print $2}' | sort -u)
    if [ -n "$ids" ]; then
        # -f: same image may carry multiple repos (e.g. himikk/vllm-thor + vllm-thor)
        echo "$ids" | xargs -r docker rmi -f
    else
        echo "(none found)"
    fi

    echo ""
    echo "=== Pruning dangling images ==="
    docker image prune -f

    echo ""
    echo "=== Cleanup complete ==="
    echo "Remaining state:"
    du -sh "$WHEELS_DIR" 2>/dev/null || echo "  wheels/: missing"
    [ -d "$BUILDKIT_STATE_DIR" ] && du -sh "$BUILDKIT_STATE_DIR" || echo "  .buildkit-state/: missing"
    docker buildx ls 2>/dev/null | grep -q "$BUILDX_BUILDER" \
        && echo "  $BUILDX_BUILDER: still present" \
        || echo "  $BUILDX_BUILDER: removed"
    docker images --format '  {{.Repository}}:{{.Tag}}  {{.Size}}' \
        | grep '^  himikk/vllm-thor' || echo "  himikk/vllm-thor:* images: none"
}

ensure_buildx_builder() {
    mkdir -p "$BUILDKIT_STATE_DIR"

    local need_recreate=false volume_device=""
    if docker volume inspect "$BUILDKIT_STATE_VOLUME" &>/dev/null; then
        volume_device=$(docker volume inspect "$BUILDKIT_STATE_VOLUME" \
            --format '{{ index .Options "device" }}' 2>/dev/null || echo "")
    fi

    if [ "$volume_device" != "$BUILDKIT_STATE_DIR" ]; then
        echo "BuildKit state volume not bound to $BUILDKIT_STATE_DIR — recreating."
        need_recreate=true
    fi

    if [ "$need_recreate" = true ]; then
        docker buildx rm "$BUILDX_BUILDER" 2>/dev/null || true
        docker volume rm "$BUILDKIT_STATE_VOLUME" 2>/dev/null || true
        docker volume create --driver local \
            --opt type=none --opt device="$BUILDKIT_STATE_DIR" --opt o=bind \
            "$BUILDKIT_STATE_VOLUME" >/dev/null
    fi

    if ! docker buildx inspect "$BUILDX_BUILDER" &>/dev/null; then
        local args=(create --name "$BUILDX_BUILDER" --driver docker-container --bootstrap)
        [ -f "$BUILDKIT_CONFIG" ] && args+=(--buildkitd-config "$BUILDKIT_CONFIG")
        docker buildx "${args[@]}"
    fi
}

# ============================================================
#  Wheel layout helpers
# ============================================================

component_dir() { echo "$WHEELS_DIR/$1"; }

# ALL globs must match for a component to be considered complete.
component_has_wheels() {
    local comp="$1"
    local dir; dir=$(component_dir "$comp")
    [ -d "$dir" ] || return 1
    local pat
    for pat in ${GLOBS[$comp]}; do
        compgen -G "$dir/$pat" >/dev/null 2>&1 || return 1
    done
    return 0
}

# Migrate from the old flat ./wheels/*.whl layout to per-component subdirs.
migrate_flat_wheels() {
    local has_flat=false f
    for f in "$WHEELS_DIR"/*.whl; do
        [ -f "$f" ] && has_flat=true && break
    done
    [ "$has_flat" = false ] && return 0

    echo "Migrating flat wheels in $WHEELS_DIR/ to per-component subdirectories..."
    local comp pat
    for comp in "${ALL_COMPONENTS[@]}"; do
        mkdir -p "$WHEELS_DIR/$comp"
        for pat in ${GLOBS[$comp]}; do
            for f in "$WHEELS_DIR"/$pat; do
                [ -f "$f" ] && mv "$f" "$WHEELS_DIR/$comp/"
            done
        done
        # Old commit file → new path
        if [ -f "$WHEELS_DIR/.${comp}-commit" ]; then
            mv "$WHEELS_DIR/.${comp}-commit" "$WHEELS_DIR/$comp/.commit"
        fi
    done
}

# Build-context overrides for *all* components that have wheels, except
# `exclude_self` (the component being built). This lets BuildKit skip
# rebuilding e.g. pytorch-builder if local pytorch wheels exist.
extra_contexts_for() {
    local exclude_self="${1:-}"
    local contexts=() comp
    for comp in "${ALL_COMPONENTS[@]}"; do
        [ "$comp" = "$exclude_self" ] && continue
        if component_has_wheels "$comp"; then
            contexts+=(--build-context "${TARGETS[$comp]}=$(component_dir "$comp")")
            # cutlass-source is consumed by flashinfer/vllm; only reuse it when
            # explicitly produced (we don't have raw source on disk normally),
            # so skip — cutlass-builder is fast anyway.
        fi
    done
    [ ${#contexts[@]} -gt 0 ] && printf '%s\n' "${contexts[@]}"
    return 0
}

# ============================================================
#  Wheel download/upload via gh
# ============================================================

try_download_wheels() {
    local comp="$1" tag="$2"
    local dir; dir=$(component_dir "$comp")

    [[ " $PREBUILT_WHEELS_SUPPORTED_ARCHS " == *" $GPU_ARCH_LIST "* ]] || {
        echo "Arch $GPU_ARCH_LIST not in prebuilt list — skip download."
        return 1
    }

    command -v gh >/dev/null || { echo "gh not installed — skip download."; return 1; }
    gh release view "$tag" --repo "$WHEELS_REPO" >/dev/null 2>&1 || {
        echo "Release $tag not found — skip download."
        return 1
    }

    local commit_file="$dir/.commit"
    local remote_commit
    remote_commit=$(gh release view "$tag" --repo "$WHEELS_REPO" --json name -q .name 2>/dev/null \
                    | grep -oE '[0-9a-f]{8,40}' | head -1 || true)

    if [ -f "$commit_file" ] && [ -n "$remote_commit" ] && \
       grep -q "^${remote_commit}" "$commit_file"; then
        echo "$comp wheels up to date (commit ${remote_commit:0:8})."
        return 0
    fi

    # Backup before downloading
    local backup="$WHEELS_DIR/.backup-dl-$comp"
    rm -rf "$backup"
    [ -d "$dir" ] && cp -a "$dir" "$backup" || mkdir -p "$backup"
    mkdir -p "$dir"

    # Build --pattern args from DL_PATTERNS
    local dl_args=() pat
    for pat in ${DL_PATTERNS[$comp]}; do
        dl_args+=(--pattern "$pat")
    done

    if gh release download "$tag" --repo "$WHEELS_REPO" \
            "${dl_args[@]}" --dir "$dir" --clobber 2>/dev/null; then
        [ -n "$remote_commit" ] && echo "$remote_commit" > "$commit_file"
        # Verify completeness
        if component_has_wheels "$comp"; then
            rm -rf "$backup"
            echo "Downloaded $comp wheels."
            return 0
        else
            echo "Downloaded $comp wheels are incomplete — restoring backup."
        fi
    fi

    # Restore on failure (also handles dotfiles)
    rm -rf "$dir"
    if [ -d "$backup" ]; then
        mv "$backup" "$dir"
    fi
    return 1
}

upload_wheels() {
    local comp="$1" tag="$2"
    local dir; dir=$(component_dir "$comp")

    command -v gh >/dev/null || { echo "Error: gh CLI not installed."; return 1; }
    gh auth status &>/dev/null || { echo "Error: gh not authenticated."; return 1; }

    local files=() pat f
    for pat in ${GLOBS[$comp]}; do
        for f in "$dir"/$pat; do
            [ -f "$f" ] && files+=("$f")
        done
    done
    [ ${#files[@]} -eq 0 ] && { echo "No $comp wheels — skip upload."; return 1; }

    local commit=""
    [ -f "$dir/.commit" ] && commit=$(head -c 8 "$dir/.commit")
    local title="Prebuilt ${comp} wheels ($(date +%Y%m%d)${commit:+ ${commit}}) - Jetson Thor"

    echo "Uploading ${comp} wheels (${#files[@]} files) to $tag..."
    gh release delete "$tag" --repo "$WHEELS_REPO" --yes --cleanup-tag 2>/dev/null || true
    sleep 1
    gh release create "$tag" --repo "$WHEELS_REPO" \
        --title "$title" \
        --notes "Built $(date -u +%Y-%m-%dT%H:%M:%SZ) by build.sh" \
        "${files[@]}"
}

upload_all() {
    local comps=("$@")
    [ ${#comps[@]} -eq 0 ] && comps=("${ALL_COMPONENTS[@]}")

    local failed=0 c
    for c in "${comps[@]}"; do
        upload_wheels "$c" "${RELEASE_TAGS[$c]}" || failed=$((failed+1))
    done
    [ $failed -gt 0 ] && echo "Warning: $failed upload(s) failed." && return 1
    echo "All uploads completed."
}

# ============================================================
#  Build pipeline
# ============================================================

needs_build() {
    local name="$1"

    [ "${REBUILD[$name]:-0}" = "1" ] && return 0
    [ "${REF_SET[$name]:-0}" = "1" ] && return 0
    [ -n "${PRS[$name]:-}" ] && return 0

    if [ "$USE_LOCAL_WHEELS" = true ] && component_has_wheels "$name"; then
        echo "$name: using local wheels."
        return 1
    fi

    if [ -n "${RELEASE_TAGS[$name]:-}" ]; then
        if try_download_wheels "$name" "${RELEASE_TAGS[$name]}"; then
            return 1
        fi
    fi

    if component_has_wheels "$name"; then
        echo "$name: download failed, using existing local wheels."
        return 1
    fi

    echo "$name: no wheels available, will build."
    return 0
}

build_component() {
    local name="$1"; shift
    local target="${TARGETS[$name]}"
    local dest; dest=$(component_dir "$name")
    local backup="$WHEELS_DIR/.backup-$name"

    rm -rf "$backup"
    if [ -d "$dest" ]; then
        mv "$dest" "$backup"
    fi
    mkdir -p "$dest"

    ensure_buildx_builder

    local cmd=(docker buildx build --builder "$BUILDX_BUILDER"
        --target "$target"
        --output "type=local,dest=$dest"
        "${COMMON_BUILD_FLAGS[@]}")

    # Force rebuild of the actual builder stage (not the trivial export).
    if [ "${REBUILD[$name]:-0}" = "1" ] || [ "$NO_CACHE_FORCE" = true ]; then
        cmd+=(--no-cache-filter "${name}-builder")
    fi

    # Skip pytorch-builder etc. by overriding upstream stages with local wheels.
    mapfile -t contexts < <(extra_contexts_for "$name")
    [ ${#contexts[@]} -gt 0 ] && cmd+=("${contexts[@]}")

    for arg in "$@"; do
        [ -n "$arg" ] && cmd+=("$arg")
    done
    cmd+=(".")

    echo ""
    echo "=== Building $name ==="
    echo "Command: ${cmd[*]}"
    local start; start=$(date +%s)

    if "${cmd[@]}"; then
        BUILD_TIMES[$name]=$(($(date +%s) - start))
        rm -rf "$backup"
        REBUILT_PREFIXES+=("$name")
        echo "$name build OK (${BUILD_TIMES[$name]}s)."
        return 0
    fi

    echo "$name build FAILED — restoring previous wheels..."
    rm -rf "$dest"
    [ -d "$backup" ] && mv "$backup" "$dest"
    return 1
}

build_args_for() {
    local name="$1"
    local args=()

    case "$name" in
        pytorch)
            args+=(--build-arg "PYTORCH_REF=${REFS[pytorch]}"
                   --build-arg "TORCHVISION_REF=${REFS[torchvision]}"
                   --build-arg "TORCHAUDIO_REF=${REFS[torchaudio]}")
            ;;
        triton)
            args+=(--build-arg "TRITON_REF=${REFS[triton]}")
            ;;
        flashinfer)
            args+=(--build-arg "FLASHINFER_REF=${REFS[flashinfer]}")
            [ -n "${PRS[flashinfer]:-}" ] && \
                args+=(--build-arg "FLASHINFER_PRS=${PRS[flashinfer]}")
            ;;
        quant_kernels)
            args+=(--build-arg "QUANT_KERNELS_REF=${REFS[quant_kernels]}")
            [ -n "${PRS[quant_kernels]:-}" ] && \
                args+=(--build-arg "QUANT_KERNELS_PRS=${PRS[quant_kernels]}")
            ;;
        vllm)
            args+=(--build-arg "VLLM_REF=${REFS[vllm]}"
                   --build-arg "VLLM_REPO=$VLLM_REPO"
                   --build-arg "VLLM_EXTERNAL_FLASH_ATTN_REPO=$VLLM_EXTERNAL_FLASH_ATTN_REPO"
                   --build-arg "VLLM_EXTERNAL_FLASH_ATTN_REF=$VLLM_EXTERNAL_FLASH_ATTN_REF"
                   --build-arg "VLLM_EXTERNAL_TRITON_REPO=$VLLM_EXTERNAL_TRITON_REPO"
                   --build-arg "VLLM_EXTERNAL_TRITON_REF=$VLLM_EXTERNAL_TRITON_REF"
                   --build-arg "OPT_INT8_LMHEAD=$OPT_INT8_LMHEAD")
            [ -n "${PRS[vllm]:-}" ] && \
                args+=(--build-arg "VLLM_PRS=${PRS[vllm]}")
            ;;
        vllm_omni)
            args+=(--build-arg "VLLM_OMNI_REF=${REFS[vllm_omni]}"
                   --build-arg "VLLM_OMNI_REPO=$VLLM_OMNI_REPO")
            [ -n "${PRS[vllm_omni]:-}" ] && \
                args+=(--build-arg "VLLM_OMNI_PRS=${PRS[vllm_omni]}")
            ;;
    esac

    [ ${#args[@]} -gt 0 ] && printf '%s\n' "${args[@]}"
    return 0
}

# ============================================================
#  Argument parsing
# ============================================================

usage() {
    cat <<EOF
Usage: $0 [OPTIONS]

  -t, --tag <tag>                Image tag (default: vllm-thor)
  --gpu-arch <arch>              GPU arch (default: 11.0a)
  --cutlass-version <ver>        CUTLASS version (default: v4.5.0)
  --python-version <ver>         Python version (default: 3.12 = system; e.g. 3.13 uses deadsnakes)
  -j, --build-jobs <n>           Build parallelism (default: $BUILD_JOBS)

  Source refs:
  --pytorch-ref <ref> / --torchvision-ref / --torchaudio-ref
  --triton-ref / --vllm-ref / --vllm-repo
  --vllm-omni-ref / --vllm-omni-repo
  --flashinfer-ref / --quant-kernels-ref

  Rebuild flags (invalidate the corresponding *-builder stage):
  --rebuild-all
  --rebuild-pytorch / --rebuild-triton / --rebuild-cutlass
  --rebuild-flashinfer / --rebuild-quant-kernels / --rebuild-vllm / --rebuild-vllm-omni
  --no-cache                     Force --no-cache-filter on every component built

  PR application (repeatable):
  --apply-vllm-pr <num> / --apply-vllm-omni-pr <num>
  --apply-flashinfer-pr / --apply-quant-kernels-pr

  vLLM external deps:
  --vllm-external-flash-attn-repo / -ref
  --vllm-external-triton-repo / -ref

  Optimizations:
  --opt-flashinfer <true|false>
  --opt-int8-lmhead <true|false>

  Upload:
  --upload / --upload-only / --upload-rebuilt

  Misc:
  --old-tf                       transformers<5
  --full-log                     --progress=plain
  --no-local-wheels              Don't prefer local wheels over downloads
  --network <net>
  --cleanup                      Remove cached wheels under wheels/
  --cleanup --deep               Full clean: also wipe BuildKit cache, runner
                                image (himikk/vllm-thor:*), and dangling images.
                                Prompts for confirmation unless --yes is given.
  -y, --yes                      Skip confirmation prompts
EOF
    exit 1
}

while [[ $# -gt 0 ]]; do
    case $1 in
        -t|--tag) IMAGE_TAG="$2"; IMAGE_TAG_SET=true; shift ;;
        --gpu-arch) GPU_ARCH_LIST="$2"; shift ;;
        --cutlass-version) CUTLASS_VERSION="$2"; shift ;;
        --python-version) PYTHON_VERSION="$2"; shift ;;
        -j|--build-jobs) BUILD_JOBS="$2"; shift ;;

        --pytorch-ref)     REFS[pytorch]="$2";     REF_SET[pytorch]=1;     shift ;;
        --torchvision-ref) REFS[torchvision]="$2"; REF_SET[pytorch]=1;     shift ;;
        --torchaudio-ref)  REFS[torchaudio]="$2";  REF_SET[pytorch]=1;     shift ;;
        --triton-ref)      REFS[triton]="$2";      REF_SET[triton]=1;      shift ;;
        --vllm-ref)        REFS[vllm]="$2";        REF_SET[vllm]=1;        shift ;;
        --vllm-repo)       VLLM_REPO="$2";         REF_SET[vllm]=1;        shift ;;
        --vllm-omni-ref)   REFS[vllm_omni]="$2";   REF_SET[vllm_omni]=1;   shift ;;
        --vllm-omni-repo)  VLLM_OMNI_REPO="$2";    REF_SET[vllm_omni]=1;   shift ;;
        --flashinfer-ref)  REFS[flashinfer]="$2";  REF_SET[flashinfer]=1;  shift ;;
        --quant-kernels-ref) REFS[quant_kernels]="$2"; REF_SET[quant_kernels]=1; shift ;;

        --rebuild-all)
            for c in "${ALL_COMPONENTS[@]}"; do REBUILD[$c]=1; done ;;
        --rebuild-pytorch)    REBUILD[pytorch]=1 ;;
        --rebuild-triton)     REBUILD[triton]=1 ;;
        --rebuild-cutlass)    REBUILD[cutlass]=1 ;;
        --rebuild-flashinfer) REBUILD[flashinfer]=1 ;;
        --rebuild-vllm)       REBUILD[vllm]=1 ;;
        --rebuild-vllm-omni)  REBUILD[vllm_omni]=1 ;;
        --rebuild-quant-kernels) REBUILD[quant_kernels]=1 ;;
        --no-cache)           NO_CACHE_FORCE=true ;;

        --apply-vllm-pr)
            [ -n "$2" ] && [[ "$2" != -* ]] || { echo "PR num required"; exit 1; }
            PRS[vllm]="${PRS[vllm]:+${PRS[vllm]} }$2"; shift ;;
        --apply-vllm-omni-pr)
            [ -n "$2" ] && [[ "$2" != -* ]] || { echo "PR num required"; exit 1; }
            PRS[vllm_omni]="${PRS[vllm_omni]:+${PRS[vllm_omni]} }$2"; shift ;;
        --apply-flashinfer-pr)
            [ -n "$2" ] && [[ "$2" != -* ]] || { echo "PR num required"; exit 1; }
            PRS[flashinfer]="${PRS[flashinfer]:+${PRS[flashinfer]} }$2"; shift ;;
        --apply-quant-kernels-pr)
            [ -n "$2" ] && [[ "$2" != -* ]] || { echo "PR num required"; exit 1; }
            PRS[quant_kernels]="${PRS[quant_kernels]:+${PRS[quant_kernels]} }$2"; shift ;;

        --vllm-external-flash-attn-repo) VLLM_EXTERNAL_FLASH_ATTN_REPO="$2"; shift ;;
        --vllm-external-flash-attn-ref)  VLLM_EXTERNAL_FLASH_ATTN_REF="$2"; shift ;;
        --vllm-external-triton-repo)     VLLM_EXTERNAL_TRITON_REPO="$2"; shift ;;
        --vllm-external-triton-ref)      VLLM_EXTERNAL_TRITON_REF="$2"; shift ;;

        --opt-flashinfer)  OPT_FLASHINFER="$2"; shift ;;
        --opt-int8-lmhead) OPT_INT8_LMHEAD="$2"; shift ;;

        --upload)         UPLOAD_WHEELS=true ;;
        --upload-only)    UPLOAD_ONLY=true; UPLOAD_WHEELS=true ;;
        --upload-rebuilt) UPLOAD_REBUILT=true ;;

        --old-tf)          PRE_TRANSFORMERS=false ;;
        --full-log)        FULL_LOG=true ;;
        --no-local-wheels) USE_LOCAL_WHEELS=false ;;
        --cleanup)         CLEANUP_MODE=true ;;
        --deep)            DEEP_CLEAN=true ;;
        --yes|-y)          YES_FLAG=true ;;
        --network)
            [ -n "$2" ] && [[ "$2" != -* ]] || { echo "Network required"; exit 1; }
            NETWORK_ARG="$2"; shift ;;

        -h|--help) usage ;;
        *) echo "Unknown: $1"; usage ;;
    esac
    shift
done

# ============================================================
#  Special modes
# ============================================================

if [ "$IMAGE_TAG_SET" = false ] && [ "$PRE_TRANSFORMERS" = false ]; then
    IMAGE_TAG="vllm-thor-old-tf"
fi

if [ "$CLEANUP_MODE" = true ]; then
    if [ "$DEEP_CLEAN" = true ]; then
        deep_clean "$YES_FLAG" || exit 1
    else
        echo "Cleaning $WHEELS_DIR..."
        rm -rf "$WHEELS_DIR"/*/ 2>/dev/null || true
        rm -f "$WHEELS_DIR"/*.whl 2>/dev/null || true
        rm -f "$WHEELS_DIR"/.*-commit "$WHEELS_DIR"/.*-commits 2>/dev/null || true
        echo "Done."
    fi
    exit 0
fi

mkdir -p "$WHEELS_DIR"
migrate_flat_wheels

if [ "$UPLOAD_ONLY" = true ]; then
    echo "=== Upload-only mode ==="
    upload_all
    exit $?
fi

# ============================================================
#  Common build flags
# ============================================================

COMMON_BUILD_FLAGS=()
[ "$FULL_LOG" = true ] && COMMON_BUILD_FLAGS+=(--progress=plain)
COMMON_BUILD_FLAGS+=(--build-arg "BUILD_JOBS=$BUILD_JOBS"
                     --build-arg "TORCH_CUDA_ARCH_LIST=$GPU_ARCH_LIST"
                     --build-arg "FLASHINFER_CUDA_ARCH_LIST=$GPU_ARCH_LIST"
                     --build-arg "CUTLASS_VERSION=$CUTLASS_VERSION"
                     --build-arg "PYTHON_VERSION=$PYTHON_VERSION")
[ -n "$NETWORK_ARG" ] && COMMON_BUILD_FLAGS+=(--network "$NETWORK_ARG")
# Authenticate GitHub clones (pytorch's ~40 submodules trip the unauthenticated
# rate limit: 403 surfaces as "could not read Username"). Optional — the
# Dockerfile mounts the secret with required=false.
if [ -n "${GITHUB_TOKEN:-}" ]; then
    COMMON_BUILD_FLAGS+=(--secret "id=github_token,env=GITHUB_TOKEN")
fi

# ============================================================
#  Banner
# ============================================================

cat <<EOF

==========================================
        BUILD CONFIGURATION
=========================================
PyTorch:     ${REFS[pytorch]}
TorchVision: ${REFS[torchvision]}
TorchAudio:  ${REFS[torchaudio]}
Triton:      ${REFS[triton]}
FlashInfer:  ${REFS[flashinfer]}
quant-kernels: ${REFS[quant_kernels]}
vLLM:        ${REFS[vllm]} (${VLLM_REPO})
vLLM-Omni:   ${REFS[vllm_omni]} (${VLLM_OMNI_REPO})
GPU Arch:    ${GPU_ARCH_LIST}
CUTLASS:     ${CUTLASS_VERSION}
Python:      ${PYTHON_VERSION}
Optimizations:
  flashinfer:  ${OPT_FLASHINFER}
  int8-lmhead: ${OPT_INT8_LMHEAD}
=========================================

EOF

# ============================================================
#  Build pipeline
# ============================================================

BUILD_ORDER=(pytorch triton cutlass flashinfer quant_kernels vllm vllm_omni)
declare -A FORCE_BUILD=([pytorch]=1 [triton]=1 [cutlass]=1)

for comp in "${BUILD_ORDER[@]}"; do
    if [ "${FORCE_BUILD[$comp]:-0}" = "1" ]; then
        if [ "${REBUILD[$comp]:-0}" = "1" ] || \
           [ "${REF_SET[$comp]:-0}" = "1" ] || \
           ! component_has_wheels "$comp"; then
            mapfile -t extra < <(build_args_for "$comp")
            build_component "$comp" "${extra[@]}" || exit 1
        else
            echo "$comp: wheels present, skipping."
        fi
    else
        if needs_build "$comp"; then
            mapfile -t extra < <(build_args_for "$comp")
            build_component "$comp" "${extra[@]}" || exit 1
        fi
    fi
done

# ============================================================
#  Uploads
# ============================================================

if [ "$UPLOAD_WHEELS" = true ]; then
    echo ""
    echo "=== Uploading all wheels ==="
    upload_all || echo "Warning: some uploads failed."
elif [ "$UPLOAD_REBUILT" = true ] && [ ${#REBUILT_PREFIXES[@]} -gt 0 ]; then
    echo ""
    echo "=== Uploading rebuilt: ${REBUILT_PREFIXES[*]} ==="
    upload_all "${REBUILT_PREFIXES[@]}" || echo "Warning: some uploads failed."
fi

# ============================================================
#  Runner image
# ============================================================

# Sanity-check: we need every component's wheels to build the runner.
missing=()
for comp in "${ALL_COMPONENTS[@]}"; do
    component_has_wheels "$comp" || missing+=("$comp")
done
if [ ${#missing[@]} -gt 0 ]; then
    echo "Error: missing wheels for: ${missing[*]} — cannot build runner."
    exit 1
fi

# Build metadata
VLLM_VERSION=$(ls "$WHEELS_DIR/vllm"/vllm-*.whl 2>/dev/null | head -1 | sed 's|.*/vllm-||;s|-.*||')
VLLM_COMMIT=""; [ -f "$WHEELS_DIR/vllm/.commit" ] && VLLM_COMMIT=$(cat "$WHEELS_DIR/vllm/.commit")
VLLM_OMNI_COMMIT=""; [ -f "$WHEELS_DIR/vllm_omni/.commit" ] && VLLM_OMNI_COMMIT=$(cat "$WHEELS_DIR/vllm_omni/.commit")
FI_COMMIT="";   [ -f "$WHEELS_DIR/flashinfer/.commit" ] && FI_COMMIT=$(cat "$WHEELS_DIR/flashinfer/.commit")

cat > ./build-metadata.yaml <<EOF
build_date: $(date -u +"%Y-%m-%dT%H:%M:%SZ")
build_script_commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)
vllm_version: ${VLLM_VERSION:-unknown}
vllm_commit: ${VLLM_COMMIT:-unknown}
vllm_omni_commit: ${VLLM_OMNI_COMMIT:-unknown}
flashinfer_commit: ${FI_COMMIT:-unknown}
gpu_arch: ${GPU_ARCH_LIST}
refs:
  pytorch: ${REFS[pytorch]}
  torchvision: ${REFS[torchvision]}
  torchaudio: ${REFS[torchaudio]}
  triton: ${REFS[triton]}
  flashinfer: ${REFS[flashinfer]}
  quant_kernels: ${REFS[quant_kernels]}
  vllm: ${REFS[vllm]}
  vllm_omni: ${REFS[vllm_omni]}
build_args:
  build_jobs: ${BUILD_JOBS}
  python_version: ${PYTHON_VERSION}
  pre_transformers: ${PRE_TRANSFORMERS}
  vllm_prs: "${PRS[vllm]:-}"
  vllm_omni_prs: "${PRS[vllm_omni]:-}"
  opt_flashinfer: ${OPT_FLASHINFER}
  opt_int8_lmhead: ${OPT_INT8_LMHEAD}
EOF

ensure_buildx_builder
RUNNER_CMD=(docker buildx build --builder "$BUILDX_BUILDER"
    --load -t "$IMAGE_TAG"
    "${COMMON_BUILD_FLAGS[@]}"
    --build-arg "OPT_FLASHINFER=$OPT_FLASHINFER"
    --build-arg "OPT_INT8_LMHEAD=$OPT_INT8_LMHEAD"
    --build-arg "FLASHINFER_VERSION=${REFS[flashinfer]#v}")

# Always pass an explicit value (fixes silent --old-tf bug).
if [ "$PRE_TRANSFORMERS" = true ]; then
    RUNNER_CMD+=(--build-arg "PRE_TRANSFORMERS=1")
else
    RUNNER_CMD+=(--build-arg "PRE_TRANSFORMERS=0")
fi

# Override every -export stage so the runner consumes local wheels directly.
mapfile -t runner_ctx < <(extra_contexts_for "")
[ ${#runner_ctx[@]} -gt 0 ] && RUNNER_CMD+=("${runner_ctx[@]}")

RUNNER_CMD+=(.)

echo ""
echo "=== Building runner image: $IMAGE_TAG ==="
echo "Command: ${RUNNER_CMD[*]}"
RUNNER_START=$(date +%s)
"${RUNNER_CMD[@]}"
BUILD_TIMES[runner]=$(($(date +%s) - RUNNER_START))

# ============================================================
#  Summary
# ============================================================

TOTAL=$(($(date +%s) - START_TIME))
fmt() { printf '%02d:%02d:%02d' $(($1/3600)) $(($1%3600/60)) $(($1%60)); }

echo ""
echo "=========================================="
echo "          TIMING STATISTICS"
echo "=========================================="
for c in pytorch triton cutlass flashinfer quant_kernels vllm vllm_omni runner; do
    [ -n "${BUILD_TIMES[$c]:-}" ] && \
        printf "  %-12s %s\n" "$c:" "$(fmt ${BUILD_TIMES[$c]})"
done
echo "------------------------------------------"
printf "  %-12s %s\n" "Total:" "$(fmt $TOTAL)"
echo "=========================================="
echo "Image: $IMAGE_TAG"
echo "Wheels persisted in $WHEELS_DIR/<component>/"

