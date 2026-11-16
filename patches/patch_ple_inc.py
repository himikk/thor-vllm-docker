#!/usr/bin/env python3
"""Let INC-quantized checkpoints (Intel/AutoRound) serve qwen4_exp PLE layers.

Qwen4ExpPLEEmbeddingMethod.from_quant_config handles None, ModelOpt and Fp8
configs and raises NotImplementedError for everything else. Our W4A16
checkpoint ships an INCConfig (Intel Neural Compressor), so every engine
start dies before loading. The PLE table in that checkpoint is stored as
plain BF16 shards and carries no quant of its own, so the unquantized method
is the correct target; Fp8Config keeps its existing per-layer logic.

Idempotent: re-runs are a no-op (anchor disappears after rewrite).
"""
import pathlib
import sys
import sysconfig

P = pathlib.Path(
    sysconfig.get_paths()["purelib"]
) / "vllm/models/qwen4_exp/common/ngram_embedding.py"
SENTINEL = "# thor-ple-inc:"

src = P.read_text()
if SENTINEL in src:
    print("[patch_ple_inc] already applied - skipping", flush=True)
    sys.exit(0)

if "isinstance(quant_config, INCConfig)" in src:
    print(
        "[patch_ple_inc] upstream handles INC configs natively "
        "(from_quant_config resolves unquantized PLE) - patch not needed",
        flush=True,
    )
    sys.exit(0)

OLD = (
    "        if not isinstance(quant_config, Fp8Config):\n"
    "            raise NotImplementedError(\n"
    '                "Qwen4Exp PLE embedding does not support quantization config "\n'
    '                f"{type(quant_config).__name__}"\n'
    "            )\n"
)
NEW = (
    "        if not isinstance(quant_config, Fp8Config):\n"
    "            # thor-ple-inc: any non-FP8 quant config (e.g. INCConfig from\n"
    "            # Intel/AutoRound checkpoints) means the PLE table itself is\n"
    "            # unquantized BF16 - serve it as stored.\n"
    "            return Qwen4ExpPLEUnquantizedEmbeddingMethod()\n"
)
if src.count(OLD) != 1:
    print(f"[patch_ple_inc] anchor not found (count={src.count(OLD)}) - skipping",
          flush=True)
    sys.exit(1)

P.write_text(src.replace(OLD, NEW, 1))
import py_compile

py_compile.compile(str(P), doraise=True)
print("[patch_ple_inc] INCConfig -> unquantized PLE method installed", flush=True)
