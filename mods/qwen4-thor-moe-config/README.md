# qwen4-thor-moe-config

vLLM ships tuned Triton fused-MoE configs for many GPUs, keyed by
`E`, `N`, dtype, block shape **and device name**.  For `E=256,N=512` (the
Qwen4-35B-A3B expert shape) there is no `NVIDIA_Thor` file, so the engine
falls back to the default config and logs:

```
Using default MoE config. Performance might be sub-optimized!
Config file not found at .../configs/E=256,N=512,device_name=NVIDIA_Thor.json
```

`get_moe_configs()` checks `VLLM_TUNED_CONFIG_FOLDER` **before** its own
`configs/` directory and ignores the `triton_version` field, so pointing that
env at one of the folders here is enough -- no image change, no patch.

## Variants

| folder | file | what it is |
|---|---|---|
| `bf16-h200/` | `E=256,N=512,device_name=NVIDIA_Thor.json` | upstream H200 BF16 tuning, renamed to Thor |
| `bf16-blackwell/` | same | GB10's (fp8) tuning applied to the unquantized MoE -- experiment, Blackwell-shaped blocks |
| `fp8-gb10/` | `...dtype=fp8_w8a8,block_shape=[128,128].json` | upstream GB10 tuning for the FP8 recipe's main experts |

Use with:

```yaml
mods: [..., qwen4-thor-moe-config]
env:
  VLLM_TUNED_CONFIG_FOLDER: /opt/mods/qwen4-thor-moe-config/bf16-h200
```

The folder matters only at model start.  These are *candidates*: on Thor they
have not been profiled, so A/B them (and keep the variant only if it wins at
the concurrency we serve).
