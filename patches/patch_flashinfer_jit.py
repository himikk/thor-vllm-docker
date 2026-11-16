#!/usr/bin/env python3
"""Allow FlashInfer TRTLLM MoE JIT to target SM11x (Jetson Thor).

Three problems solved on the installed wheels:

1. Arch whitelist: FlashInfer's fused_moe JIT whitelists [10, 12] for the
   TRTLLM gen kernels (the hardware does have tcgen05.mxf4 on sm_110a).
   Widen to [10, 11, 12]; use FLASHINFER_CUDA_ARCH_LIST="11.0a" at runtime.

2. Missing CUDA toolkit in the runner (runtime image, no dev files): wire
   the full pip toolkit `nvidia_cu13` into /usr/local/cuda — every bin tool
   (nvcc resolves its TOP from the invocation dir, so cudafe++/nvcc.profile/
   crt must sit next to the nvcc symlink), the nvvm dir, and the include dir.

3. The cu13 meta wheel is version-mixed (nvcc 13.3.73 vs CUDART headers
   13.0.96), which trips CCCL's compiler/toolkit consistency check. Define
   CCCL_DISABLE_CTK_COMPATIBILITY_CHECK — cccl's own escape hatch.

Idempotent: every section is sentinel-guarded; re-runs are no-ops.
"""
import pathlib
import shutil
import sys
import sysconfig

PURELIB = pathlib.Path(sysconfig.get_paths()["purelib"])
SENTINEL = "# thor-sm110-jit:"
failed = False

# ---- 1) wire the pip CUDA toolkit into /usr/local/cuda -------------------
CUDA = pathlib.Path("/usr/local/cuda")
WHEEL_CUDA = PURELIB / "nvidia/cu13"
if WHEEL_CUDA.is_dir():
    bin_dir = CUDA / "bin"
    bin_dir.mkdir(exist_ok=True)
    wheel_bin = WHEEL_CUDA / "bin"
    if wheel_bin.is_dir():
        for entry in wheel_bin.iterdir():
            dst = bin_dir / entry.name
            if entry.name == "ptxas" and dst.exists() and not dst.is_symlink():
                # replace the devel-image ptxas with the wheel's own so it
                # matches the nvcc version
                dst.unlink()
            if not dst.exists() and not dst.is_symlink():
                dst.symlink_to(entry)
        print("[patch_flashinfer_jit] bin tools wired to nvidia/cu13", flush=True)
    # nvcc needs $TOP/nvvm (libdevice) — resolve TOP as /usr/local/cuda
    if (WHEEL_CUDA / "nvvm").is_dir() and not (CUDA / "nvvm").exists():
        (CUDA / "nvvm").symlink_to(WHEEL_CUDA / "nvvm")
        print("[patch_flashinfer_jit] nvvm wired to nvidia/cu13", flush=True)
    tgt_inc = CUDA / "targets/sbsa-linux/include"
    wheel_inc = WHEEL_CUDA / "include"
    if wheel_inc.is_dir() and not (tgt_inc / "cuda_fp16.h").exists():
        # keep nvtx3 from the L4T layout before replacing the dir
        if (tgt_inc / "nvtx3").is_dir() and not (wheel_inc / "nvtx3").exists():
            shutil.copytree(tgt_inc / "nvtx3", wheel_inc / "nvtx3", dirs_exist_ok=True)
        if tgt_inc.is_symlink():
            tgt_inc.unlink()
        elif tgt_inc.is_dir():
            shutil.rmtree(tgt_inc)
        tgt_inc.symlink_to(wheel_inc)
        print("[patch_flashinfer_jit] include dir wired to nvidia/cu13", flush=True)
else:
    print("[patch_flashinfer_jit] WARNING: nvidia/cu13 wheel not found", flush=True)

# ---- 2) relax CCCL compiler/toolkit version check -------------------------
CCCL_DEFINE = "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"
CP = PURELIB / "flashinfer/compilation_context.py"
if CP.exists():
    src = CP.read_text()
    if CCCL_DEFINE in src:
        print("[patch_flashinfer_jit] cccl check already disabled", flush=True)
    else:
        OLD = 'COMMON_NVCC_FLAGS = [\n        "-DFLASHINFER_ENABLE_FP8_E8M0",'
        NEW = f'COMMON_NVCC_FLAGS = [\n        "{CCCL_DEFINE}",\n        "-DFLASHINFER_ENABLE_FP8_E8M0",'
        if OLD in src:
            CP.write_text(src.replace(OLD, NEW, 1))
            print("[patch_flashinfer_jit] cccl check disabled", flush=True)
        else:
            print("[patch_flashinfer_jit] ERROR: COMMON_NVCC_FLAGS anchor not found", flush=True)
            failed = True
else:
    print("[patch_flashinfer_jit] WARNING: compilation_context.py not found", flush=True)

# ---- 3) widen TRTLLM JIT arch whitelist -----------------------------------
P = PURELIB / "flashinfer/jit/fused_moe.py"
if P.exists():
    src = P.read_text()
    if SENTINEL in src:
        print("[patch_flashinfer_jit] arch whitelist already patched", flush=True)
    else:
        OLD = "supported_major_versions=[10, 12]"
        NEW = f"supported_major_versions=[10, 11, 12]  {SENTINEL}"
        if OLD in src:
            P.write_text(src.replace(OLD, NEW))
            print(
                f"[patch_flashinfer_jit] arch whitelist patched ([10,12] -> [10,11,12], "
                f"{src.count(OLD)} sites)",
                flush=True,
            )
        else:
            print("[patch_flashinfer_jit] ERROR: arch whitelist anchor not found", flush=True)
            failed = True
else:
    print("[patch_flashinfer_jit] WARNING: fused_moe.py not found", flush=True)
    failed = True

sys.exit(1 if failed else 0)
