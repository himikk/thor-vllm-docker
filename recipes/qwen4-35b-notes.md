# Qwen4-35B-A3B on Jetson AGX Thor — trial notes (2026-12-08)

First look at the new 35B family on our stack. Same `qwen4_exp` architecture
as Qwen3.8-Flash-Next, so the serving plumbing (MTP, PLE disk offload, QSA,
GDN, draft CUDA graphs) is shared.

## Checkpoints in the wild

| checkpoint | size | downloads | used by |
|---|---:|---:|---|
| `Qwen/Qwen4-35B-A3B` (BF16) | 105.9 GiB | 133k | official base |
| `Qwen/Qwen4-35B-A3B-FP8` | 56.1 GiB | 91k | official FP8; Spark threads, Mjolnir FP8 config |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | 43.7 GiB | 20.5k | Thor thread 391169, Mjolnir NVFP4 config |
| `kenwaylabs/Qwen4-35B-A3B-NVFP4-FP8-Attn` | 42.4 GiB | 131 | Spark thread 391368 |
| `RadixArk/Qwen4-35B-A3B-Dflash2` | 0.7 GiB | 42k | DFlash2 drafter only, pairs with a base model |
| `Pilcothink/Qwen4-35B-A3B-int4-AutoRound` | 21.9 GB | 207 | thread 391253 (W4A16 gs128) |
| `ChironCourseworks/Qwen4-35B-A3B-GB10Hybrid` | 61.4 GiB | 0 | thread 391329 (brand new) |

We compared the two that make sense on Thor: the official FP8 and the
community NVFP4.

## Recipes

`recipes/qwen4-35b-fp8.yaml` and `recipes/qwen4-35b-nvfp4.yaml` — same shape:

- container `vllm-thor-35b`, port 8002, ctx 262144, `--max-num-seqs 6`, MTP 3,
  BF16 KV and mamba caches, PIECEWISE target graphs, `--kv-cache-memory-bytes`
  pinned to 10 GiB (440,753 tokens = 1.68x of the request limit), PLE
  `--engram-config '{"disk_offload":true}'`, `--language-model-only`,
  `--trust-remote-code`, `--gdn-prefill-backend cutedsl`.
- **`--trust-remote-code` is required**: the RadixArk repack ships
  `encoding_qwen4.py`, and without it every `chat/completions` call fails with
  `400 The qwen4 tokenizer mode requires native chat encoding`. Raw
  `/v1/completions` works either way, which is why manual probes passed.
- **Parsers**: the 0.35 pin ships engine parsers under the name `qwen4`
  (`vllm/tool_parsers/qwen4_engine_tool_parser.py`,
  `vllm/reasoning/qwen4_engine_reasoning_parser.py`); #72149 uses them for this
  family. `run-recipe.py` now takes `tool_parser` / `reasoning_parser` from the
  recipe (defaults unchanged: `qwen3_xml` / `qwen3`), and both 35B recipes set
  `qwen4`.
- Mods: FP8 gets `qwen4-thor-spec-step`; NVFP4 adds `qwen4-thor-cutedsl` and
  `qwen4-thor-mxfp8-tactic`. The PLE slot cache does **not** apply: the 35B PLE
  table is FP8 in both checkpoints (`Qwen4ExpPLEFp8EmbeddingMethod`), not NVFP4.

## Results (temperature 0, `--no-think`, single run each)

| metric | NVFP4 | FP8 |
|---|---:|---:|
| GSM8K (200) | **97.5%** | 96.5% |
| IFEval prompt (100) | 83.8% | **84.8%** |
| IFEval instruction | 87.7% | **88.3%** |
| Tool Eval (/100) | 85 (54/9/6) | **91 (60/6/3)** |
| C1, 256 greedy tokens | **46.4** | 45.4 |
| prefill 7K, s | **2.31** | 2.31 |
| C4 aggregate | **119.9** | 115.7 |
| KV tokens at 10 GiB pin | 440,753 | 440,753 |

- The first NVFP4 run (cold page cache, `qwen3` parsers) measured C1 39.4,
  prefill 3.04 s, C4 95.7 — a large warm-up effect, not a backend difference.
  Warm, the two are within noise of each other.
- Tool Eval on NVFP4 was 88 (qwen3 parsers) and 85 (qwen4), so the parser change
  did not explain the gap; FP8 is consistently ahead by ~6 points. One
  hypothesis is the RadixArk tokenizer repack, which we have not isolated.
- MMLU could not run: the dataset download hits the current HF network
  problems, and nothing is cached locally.

## Where the speed goes next

The Thor reference (thread 391169) reports 74.9 c1 / 197.7 c4 for NVFP4 with
DFlash2 K=7 and adaptive verification, i.e. ~1.6x ours. Remaining levers:

- `--moe-backend flashinfer_cutedsl` fails on this checkpoint: RadixArk is
  `modelopt_mixed`, so the compressed-tensors gate our `qwen4-thor-cutedsl` mod
  widens does not apply, and the unquantized MTP experts hit the SM110 check in
  `fused_moe/oracle/unquantized.py`. Widening that gate is the obvious first
  step for the NVFP4 path.
- DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`, 0.7 GiB) + adaptive verification
  (#71326) is what the reference recipe uses; stock MTP-3 gives ~85 c1 there.
- `--max-num-seqs`, KV pin and `gpu_memory_utilization` are untouched: at 0.80
  the model starts with 104.5 GiB free and the 10 GiB pin is far below what the
  box can hold (~40 GiB would be ~1.7M tokens).

## DFlash2 on the FP8 35B (2026-12-08): works, not worth it at K=7

Ported PR #72364 (aux hidden states) plus the method allowlist as the
`qwen4-thor-dflash` mod; the drafter `RadixArk/Qwen4-35B-A3B-Dflash2`
(0.7 GiB, 5 layers, block 8) then runs with `method: dflash` (the engine
selects `DFlash2Speculator` from the draft architecture `DFlash2DraftModel`).

llama-benchy d0, same box and recipe otherwise:

| cell | MTP-3 | DFlash2 K=7 | DFlash2 K=4 |
|---|---:|---:|---:|
| pp2048 c1 / c2 / c4 | 2775 / 2562 / 3281 | 2829 / 2838 / 3379 | 2796 / 2739 / 3408 |
| tg256 c1 | 42.4 | 28.0 +/- 17.3 | **48.5** |
| tg256 c2 | 72.4 | 68.8 | 71.4 |
| tg256 c4 | 122.4 | 93.1 | 117.9 |

Acceptance is the problem: K=7 mean acceptance length 1.4-2.6, K=4 per-position
rates 0.53 / 0.25 / 0.12 / 0.07 (avg 24-29%). The 5-layer drafter costs more
than MTP-1 per step, so only a single stream at K=4 gains (+14% c1), while c4
loses 4% and the c1 spread is large.  `enable_adaptive_verification`
(`vllm/config/speculative.py`, DSpark-oriented) was not tried.

The FP8 recipe stays on MTP-3; `recipes/qwen4-35b-fp8-dflash2.yaml` is kept for
single-stream use and as the base for any acceptance work.

## Served as the main model (2026-12-08)

Per the Alibaba benchmark comparison the 35B is on par with Qwen3.8-Flash-Next,
so it replaces it: `recipes/qwen4-35b-fp8.yaml` now runs in container `vllm-thor`
on port **8001**, served name `qwen4-35b`, with the KV pool pinned at **15 GiB**
(661,130 BF16 tokens = 2.52x the 262,144-token request limit).  Weights are
56 GiB, so 0.80 leaves room for activations and the host page cache; a 32 GiB
pin was tested and fits too (1,410,741 tokens) if more context is needed.

MTP-3 sanity on the final config: C1 256 tokens 42.9 / 48.4 / 44.4 (mean 45.2).

## High concurrency: seqs 12, capture sizes to 64, bigger KV (2026-12-09)

llama-benchy d0, tg256, same box:

| conc | FP8, seqs 6, 15 GiB | FP8, seqs 12, 15 GiB | NVFP4, seqs 12, 32 GiB |
|---|---:|---:|---:|
| c4 | 131.8 | 122.4 (peak 157) | **149.5** (183) |
| c8 | 125.4 | 183.3 (252) | **225.3** (299) |
| c12 | - | 216.0 (339) | **259.0** (381) |
| c16 | 135.2 | 181.0 (337) | **204.7** (378) |

- The 6-slot cap was the first ceiling: c8/c16 queued behind it (TTFT 5-12 s).
  With `seqs: 12` and capture sizes up to 64, FP8 gains +46% at c8.
- NVFP4 wins the high-concurrency case by 22-25% and prefill by ~1.5x
  (pp2048 c12 4771 vs 4107): the 43.7 GiB of weights leave more bandwidth and
  the 32 GiB pin holds 1,410,741 BF16 tokens (5.38x of 262K).
- Cost: Tool Eval 85 vs 91 (see the comparison above).  Recommendation: NVFP4
  for a throughput-first server, FP8 when tool-calling accuracy matters.

Next levers (not yet measured): the missing tuned MoE config for
`E=256,N=512,fp8_w8a8,block_shape=[128,128]` (default config today), an A/B of
`--moe-backend`, and turning spec decode off at c12+ (verify compute grows with
K while the draft acceptance does not).

## High concurrency (2026-12-09): NVFP4 + 24 slots + 16K chunks

Same benchy (d0, tg256) across the tuning sequence.  Aggregate tok/s:

| config | c4 | c8 | c12 | c16 | c24 | c32 |
|---|---:|---:|---:|---:|---:|---:|
| FP8, 6 slots, 15 GiB, 8K chunks | 131.8 | 125.4 | - | 135.2 | - | - |
| FP8, 12 slots, 15 GiB | 122.4 | 183.3 | 216.0 | 181.0 | - | - |
| NVFP4, 12 slots, 32 GiB | 149.5 | 225.3 | 259.0 | 204.7 | - | - |
| NVFP4, 12 slots, no spec decode | 123.3 | 191.2 | 230.8 | 178.6 | - | - |
| NVFP4, 12 slots, 16K chunks | 149.4 | 234.1 | 271.9 | 213.9 | - | - |
| NVFP4, 16 slots, 16K chunks | - | 230.3 | 268.6 | **349.2** | 261.0 | - |
| NVFP4, 24 slots, 16K chunks | - | - | - | 330.2 | **339.4** | 286.9 |

Findings: the 6-slot cap, not bandwidth, was the first ceiling (c16 doubles
when slots are raised); spec decode helps at every concurrency (MTP-3 is
12-21% ahead of no-spec even at c16); 16K prefill chunks add ~4-5%; the knee
tracks the slot count (peak at c16 with 16 slots, at c24 with 24 slots) and
falls off one step later.  NVFP4 also carries 12.4 GiB more KV (32 GiB pin =
1,410,741 tokens at 12 slots, 6.07x with no drafter) and prefills ~16% faster
than FP8 at c12.

Final choice: `seqs: 16` (best c16 at 349 tok/s; 24 slots peak at c24 but
lose ~5% at c16), `chunked_tokens: 16384`, 32 GiB pin, MTP-3.  The FP8
recipe got the same slot/capture bump (12 slots, captures to 64).

## Tuned MoE config A/B (2026-12-09): no gain at our operating point

`mods/qwen4-thor-moe-config` via `VLLM_TUNED_CONFIG_FOLDER`, log confirms the
file is used for the unquantized (MTP) experts.  llama-benchy d0, tg256,
seqs 16, 16K chunks, 32 GiB pin:

| config | c8 | c12 | c16 |
|---|---:|---:|---:|
| stock (no file) | 230.3 | 268.6 | **349.2** |
| H200 BF16 tuning | 224.7 | 284.1 | 341.2 |
| GB10/Blackwell tuning | 230.8 | **287.7** | 334.9 |

The tuned configs move throughput to c12 (+6-7%) but lose 2-4% at c16 and are
neutral at c8.  Our real workload peaks at c8, so the stock config stays; the
mod remains in the repo for the FP8 path or if we ever run at c12.

## DFlash2 K=3 on NVFP4 (2026-12-09): still behind MTP-3

The Spark thread 391496 reports DFlash2 spec=3 at +23% on c8; on our box the
same shape does not repay.  Benchy d0, tg256, seqs 16, 16K chunks, 32 GiB pin:

| spec | c8 | c12 | c16 | acceptance (per draft) |
|---|---:|---:|---:|---:|
| MTP-3 | **230.3** | 268.6 | **349.2** | 55% |
| DFlash2 K=3 | 222.4 | 275.3 | 327.9 | 35% / 25% |

Mean acceptance length 1.75-2.04 against the thread's 2.31-2.48, so the
drafter agrees less often here and its 5 layers cost more per step than MTP's
single layer.  K=7 and K=4 measured earlier were worse still.  MTP-3 stays the
default; `recipes/qwen4-35b-nvfp4-dflash2.yaml` is kept for reference.

## Next lever: the Rust frontend (2026-12-10)

Spark thread 391684 (35B NVFP4, stock image + DFlash2) reports
`VLLM_USE_RUST_FRONTEND=1` moving c10 from 272 to 354 tok/s (+30%) and
prefill by 13-30% with no change to single-user speed.  Our image has the
flag (`vllm/envs.py`), so it is one env var plus a restart to test at c8/c16
on whichever pin we serve.  Their caveats: the Rust frontend rejects
`--generation-config <path>` (use `--override-generation-config`), takes the
stop token from the tokenizer and drops the checkpoint's second eos
(248044), so the app's stop behaviour must be re-checked.

## Generation consistency (2026-12-10)

Measured on the FP8 35B (12 slots, MTP-3, temperature 0, greedy):

| batch size | repeated runs identical? |
|---|---|
| 1 | yes |
| 2 | yes |
| 3 | yes |
| 4 | **no** |
| 8 | **no** |

- Batch 4 is unstable even with **four identical prompts** (2 of 3 runs matched, the
  third differed), so this is not data-dependent top-k tie-breaking in the QSA
  indexer: some kernel used from batch 4 up is nondeterministic run to run
  (atomics / split-K reduction).  Batches of 1-3 are byte-identical across runs.
- Batch 2 and 3 produce the same answer, batch 1 a different one: the result is a
  function of the batch shape, so an app can be reproducible by pinning the
  concurrency it uses (<= 3 works today).
- `VLLM_BATCH_INVARIANT=1` is not usable: the engine refuses to start with
  `VLLM batch_invariant mode is not supported for GDN_ATTN` (the model's GDN
  layers have no batch-invariant kernels).
- Single-stream chat with tools is stable: 3/3 identical `get_weather` calls.
- No looping in long generations (max 8-gram repeats 2 over 338 words).

Next diagnostic: find the kernel that switches at batch 4 (`--moe-backend` and
`--enforce-eager` A/B at batch 4, then GDN/linear split-K flags).

## Rust API frontend A/B (2026-12-10)

Image now ships the `vllm-rs` binary (built from `rust/` in the Dockerfile,
`BUILD_RUST_FRONTEND=1`, copied to `<site-packages>/vllm/vllm-rs`).

llama-benchy d0, tg256, FP8, 12 slots, 16K chunks, 15 GiB pin:

| conc | Python frontend | Rust frontend |
|---|---:|---:|
| c8 | 201.2 | 205.7 (+2.2%) |
| c12 | 256.0 | 267.0 (+4.3%) |
| c16 | 189.8 | 199.9 (+5.3%) |

Not the +30% reported on Spark (that setup also used DFlash2 K=7 and a different
traffic mix), but consistently positive.

**Blocker: the Rust frontend's chat path mis-assigns the answer.**  With the
same request, Python returns `content` = the answer and `reasoning` = the
thinking; Rust returns `content: null` and puts *everything*, including the
final answer, into `reasoning`.  Passing
`chat_template_kwargs: {"enable_thinking": false}` makes Rust return the answer
in `content`, but that changes the model's behaviour (no thinking) and is not
acceptable as a server-side default.  Tool calls are fine on both (3/3
identical `get_weather` args).

Decision: the Python frontend stays the default; `recipes/qwen4-35b-fp8-rust.yaml`
is kept for a retest when upstream fixes the reasoning parser split.

## Tool Eval stability and the transformers cap (2026-12-10)

Full Tool Eval (69 scenarios) and hardmode (15) on the FP8 35B, one trial unless
noted, benchmark client running `--parallel 4`:

| transformers | full | hardmode |
|---|---:|---:|
| 5.20.2 (our old `<5.21` cap) | 91, 89 | 70, 63 |
| 5.25.1 | 90 | 73 |

- The full set is stable at 89-91; hardmode swings by 7 points between identical
  runs.  The swing is the benchmark meeting our batch-composition
  nondeterminism (batch >= 4 is not reproducible), so hardmode needs
  `--parallel 1` or several trials before a difference means anything.
- Parser A/B on the full set: `qwen3_xml`/`qwen3` 91, `qwen4`/`qwen4` 89.
- The `<5.21.0` cap was a guard against vllm-omni's old `transformers<5.15` pin;
  omni is disabled (`INSTALL_OMNI=0`) and vLLM allows `<5.26`, so the cap and
  the whole `PRE_TRANSFORMERS` knob were removed (commits `faebe43`, `ae8a459`).
  The rebuilt image installs 5.25.1; it is no worse than 5.20.2 and possibly
  better on hardmode.

## Think token and the Rust frontend (2026-12-10)

The chat template is identical under transformers 5.20.2 and 5.25.1: a
"Reasoning effort is set to high." system header, tools as JSON inside
`<tools>`, and a trailing `<|im_start|>assistant\n<think>`.

On the **Python frontend** the split is correct: default returns
`content: " 391"` + `reasoning: " 17*23 = 391."` (16 tokens), and both
`chat_template_kwargs.enable_thinking=false` and `reasoning_effort=none`
return the answer directly in `content` (4 tokens).

On the **Rust frontend** the split depends on the parser name:
- `reasoning_parser: qwen3` puts everything, including the final answer, into
  `reasoning` with `content: null` ("17*23 = 391.391").
- `reasoning_parser: qwen4` splits exactly like Python.
So the frontend is fine; the qwen3 parser does not know this model's
thinking-close token.

Full Tool Eval (69 scenarios) and benchy d0 on the same image:

| frontend | tool parser | reasoning parser | Tool Eval | c8 | c12 | c16 |
|---|---|---|---:|---:|---:|---:|
| Python | qwen3_xml | qwen3 | **91** | 201.2 | **256.0** | 189.8 |
| Python | qwen4 | qwen4 | 89 | - | - | - |
| Rust | qwen4 | qwen4 | 88 | **208.9** | 256.4 | **195.4** |
| Rust | qwen3_xml | qwen4 | 88 | - | - | - |

Decision: the Python frontend with `qwen3_xml`/`qwen3` stays the default
(best accuracy); the Rust recipe now ships `qwen3_xml` + `qwen4` (correct
think split) and is documented as the speed option (+3-4% at c8/c16 for
about three Tool Eval points).

## Parser choice (2026-12-10)

Full Tool Eval on the Python frontend, 69 scenarios, 1 trial, parallel 4:

| tool parser | reasoning parser | score |
|---|---|---:|
| qwen3_xml | qwen3 | 91 |
| qwen3_xml | qwen4 | 91 |
| qwen4 | qwen4 | 91 (89 on an earlier run -- inside the +/-2 noise from the batch>=4 nondeterminism) |

No parser combination changes tool accuracy on the Python frontend.  The
native `qwen4` pair ships anyway: it is the only reasoning parser that
recognises this model's think-close token (with `qwen3` the Rust frontend puts
the entire answer into `reasoning`), and upstream keeps the engine parsers
while `qwen3_xml` is legacy.  Both 35B recipes now use `qwen4`/`qwen4`.

## What breaks determinism at batch >= 4 (2026-12-10)

Batches of 1-3 are reproducible; 4 and up are not, even with four identical
prompts in the batch, so the source is kernel-level (atomics / split-K), not
input data.  Probes run on the FP8 35B, greedy, four identical prompts:

| configuration | batch 4 | batch 8 | speed |
|---|---|---|---|
| baseline (`auto` MoE, MTP-3) | unstable (4 variants in 5 runs) | unstable | 247-256 tok/s c12 |
| `--moe-backend triton` | unstable (3 variants) | unstable | 246 |
| `mtp: 0` (no spec decode) | unstable (4 variants) | unstable | - |
| `--linear-backend triton` | unstable (2 variants, alternating) | - | - |
| `qwen4-thor-canonical-topk` | 4 of 5 identical | **stable** | - |
| `VLLM_GDN_DECODE_KERNEL=triton` | 4 of 5 identical | 2 of 3 | - |
| canonical + GDN triton | 6 of 8 identical | **stable** | **238 (-5%)** |

So the nondeterminism is spread over several kernels: the QSA radix top-k and
the GDN decode kernel are two of them, and switching both still leaves a ~25%
divergence at batch 4 while costing ~5% throughput.  `VLLM_BATCH_INVARIANT`
cannot help (GDN has no batch-invariant kernels).  Baseline stays; an app that
needs byte-identical answers should keep concurrency <= 3.

## Upstream: batch invariance for hybrid GDN models (issue #73173)

vLLM issue **#73173** (opened 2026-12-10, open) reports exactly the behaviour we
measure, on the same checkpoint (`Qwen/Qwen4-35B-A3B-FP8`) on GB10/sm_121:
a request's output depends on what else is in the batch, only the first request
of a wave matches the solo run bit for bit, and the first differences are at
bf16 rounding level (MoE top-k routing and the Qwen4 indexer top-k then amplify
them).  Their end-to-end numbers: c2/c3 -> 3/6 and 3/9 responses bit-identical,
KLD 0.077-0.126 per non-identical response; deviations repeat as two or three
fixed outcomes, which is exactly the "two alternating answers" we saw.

Three sources, traced with per-module forward hooks:

1. **GDN chunked prefill** (`fi_chunk_gated_delta_rule`, FlashInfer) is exact
   only when the first part's length is a multiple of **64** (the kernel chunk
   size); 3056/3088/3095/3096-token splits give 5-7e-3 relative error while
   3072 is exact.  The carried state is bit-identical, the causal conv is exact;
   in serving the split point depends on how the step's token budget is shared.
2. **Dense bf16 projections depend on the number of rows in the step** (the
   usual GEMM batch-shape dependence; rel 8.7e-4 between a 4096-row and a
   3203-row step).  This is what `VLLM_BATCH_INVARIANT` is meant to remove.
3. A **prefill that shares its step with a decode** takes a different causal-conv
   path: `gdn_prefill_conv` is fused only when `num_decodes == 0`, otherwise
   `causal_conv1d_fn` + `fused_post_conv_prep` run, and the GDN output already
   differs (rel 5.5e-3 at row 2000 of a 40k prompt).

`VLLM_BATCH_INVARIANT=1` cannot help: the engine refuses to start with
`VLLM batch_invariant mode is not supported for GDN_ATTN` (the GDN backend does
not report `supports_batch_invariance()`).

Fix path upstream: **PR #69488** (GDN batch invariance via Triton) covers all
three sources for qwen3-next/3.5 per its reviewer; two gaps stay open --
FlashInfer GDN (decode-vs-prefill and preemption) and **qwen4 itself: its qsa,
indexer and PLE backends still refuse batch-invariant mode**.  Also relevant:
#70917 (RFC, per-request `SamplingParams(reproducible=True)`, prototype, ~5%
throughput at 1% reproducible traffic) and #70043 (closed 2026-12-10, copies of
a prompt in one batch differing through a prefix-cache write/read race, fixed
by #70473).

For us this explains why the canonical top-k mod fixes batch 8 but not batch 4,
and why `mtp: 0`, the MoE backend and the linear backend changed nothing: the
remaining divergence is the GDN/GEMM batch-shape sensitivity, which needs
#69488 (or a later release that includes it) plus the qwen4 backend gaps closed.

## Long-context determinism: the QSA top-k is the source (2026-12-11)

An 11K-token prompt (real question, greedy, 5 runs) was non-deterministic in
every configuration tried -- no batch needed:

| config | distinct answers |
|---|---:|
| chunk 4096 (multiple of 64), cutedsl | 5/5 |
| chunk 4097, cutedsl | 5/5 |
| chunk 4097, flashinfer GDN | 5/5 |
| chunk 16384 / 32768 (single prefill step) | 5/5 and 4/5 |

So neither the chunk boundary nor the GDN backend is the cause: above the
indexer budget the QSA sparse indexer switches to the atomic radix top-k, and
ties in the block scores make the selected set depend on thread scheduling
(#54521).  Short prompts run the dense path and stay reproducible, which is
why c1 looked stable before.

**Fix**: our port of PR #67044 (`qwen4-thor-canonical-topk`,
`THOR_DETERMINISTIC_SPARSE_TOPK=1`) canonicalises that top-k.  With it the same
11K prompt gave **5/5 identical** answers.  Cost on the FP8 recipe:

| | c8 | c12 | c16 | Tool Eval |
|---|---:|---:|---:|---:|
| baseline | 201.2 | 256.0 | 189.8 | 91 |
| canonical top-k | 193.6 | 248.1 | 193.0 | 91 |

~3% at c8/c12, noise at c16, accuracy unchanged, so the mod is enabled by
default in `recipes/qwen4-35b-fp8.yaml`.  It does not fix batch >= 4 (the
GDN/GEMM batch-shape sources from #73173 remain), but it makes single-request
long-context output reproducible.

## Where the batch nondeterminism comes from (2026-12-11)

Probe: four identical short prompts, greedy, first-token top-3 logprobs, six
waves of four concurrent requests.

- **Within a wave there are always 2 distinct vectors out of 4**, in every
  configuration (with and without prefix caching, with and without MTP).  The
  four requests are split across different scheduler steps, so their prefill
  shapes differ -- this is batch composition, not a race inside one kernel.
- Across waves: baseline 3 distinct of 6; `prefix_cache: false` 3 of 6;
  `prefix_cache: false` + `mtp: 0` **1 of 6**.  So prefix caching (a hit takes
  a different compute path than a miss) and MTP each add wave-to-wave
  variation; with both off, repeated waves are identical.
- `VLLM_LOG_BATCHSIZE_INTERVAL=1` cannot be used to watch the split: it breaks
  CUDA graph capture (`cudaErrorStreamCaptureUnsupported`).
- Decision: `prefix_cache: false` in the FP8 recipe (measured hit rate on the
  real workload is 0.002%, and hits cost reproducibility); MTP stays for the
  ~15-20% throughput.  Strict reproducibility = concurrency 1 + no MTP.
- Benchy with the cache off: c8 180.0 / c12 209.2 / c16 170.9 tok/s.  That
  overstates the loss: benchy reuses one corpus prefix, while the app does not.

## DFlash instead of MTP? (2026-12-11, FP8)

DFlash2 K=4 on the current FP8 baseline (prefix cache off, canonical top-k,
12 slots, 15 GiB):

| | MTP-3 | DFlash2 K=4 |
|---|---:|---:|
| c8 | 180.0 | 148.7 |
| c12 | 209.2 | 174.1 |
| c16 | 170.9 | 144.0 |
| within-wave distinct (6 waves) | 2,2,2,2,2,2 | 1,1,1,1,2,2 |
| cross-wave distinct | 3/6 | 3/6 |
| KV tokens | 661,130 | 704,911 |

DFlash keeps the four concurrent requests in one step more often (1/4 in four
of six waves), but it is 18-20% slower and does not reduce the wave-to-wave
variation.  MTP-3 stays; the DFlash recipes remain for the K=7 reference.

## Comparability and reproducibility (2026-12-11)

Tool Eval numbers must be taken with the same benchmark version: the historic
Flash-Next numbers used `uvx git+...@v3.1.0` (HEAD on 29 Nov), while the local
installed 2.0.3 is from May.  Same server, rc0 image: **85 on 2.0.3 vs 94 on
v3.1.0**.  Use `uvx --from git+https://github.com/SeraphimSerapis/tool-eval-bench.git@v3.1.0`
and `--parallel 1` (the historic default) for anything compared with the past.

Same image, same tool, `--parallel 1`:

| model | Tool Eval v3.1.0 |
|---|---:|
| Qwen4-35B **FP8** | **95** (131/138) |
| Qwen4-35B NVFP4 | 93 (129/138) |
| Flash-Next production (tf 5.20.2 and 5.25.1 both) | 93 (128/138) |
| Flash-Next rc0 (29 Nov stack) | 94 (130/138) |

transformers 5.20.2 vs 5.25.1: 93 vs 93 on v3.1.0 (the earlier 88-vs-83 was
the old benchmark); the Dockerfile pin was removed.

### Reproducibility

- **FP8 35B** (cutlass fp8 MoE, canonical QSA top-k, prefix cache off, MTP-3):
  c1 byte-identical, batches 2-3 identical, **batch >= 4 not**, long single
  request (11k) identical, chat tool calls identical.
- **NVFP4 35B with the CuTeDSL MoE mod**: not reproducible even at batch 1
  (three distinct answers over three runs; long context also varies).
- **NVFP4 without the CuTeDSL MoE mod**: c1 stable again (3/3 identical) at
  44-45 tok/s against 46-49 with the mod, so determinism costs only ~5-10%
  on this checkpoint (the mod is what made Flash-Next usable, 11 -> 31 tok/s).
  The NVFP4 recipe was aligned with FP8 anyway (canonical top-k on, prefix
  cache off) so the two differ only in the checkpoint.
- Batch >= 4 stays nondeterministic on every configuration (GDN/GEMM
  batch-shape kernels, upstream issue #73173).

## Benchy baseline on the current FP8 knobs (2026-12-11)

Config: 35B FP8, `seqs: 12`, canonical QSA top-k **on**, prefix cache **off**, 16K prefill
chunks, 15 GiB KV pin (666,721 tokens), MTP-3, `transformers` 5.25.1.

```
uvx llama-benchy --base-url http://127.0.0.1:8001/v1 --served-model-name qwen4-35b \
  --depth 0 --concurrency 8 12 16 --pp 2048 --tg 256 --latency-mode generation \
  --enable-prefix-caching
```

| conc | tg256 mean | tg256 peak | pp2048 mean |
|---|---:|---:|---:|
| c8 | 168.7 | 250.7 | 3624 |
| **c12** | **200.8** | **302.3** | 3922 |
| c16 | 173.3 | 318.0 | 1618 |

- c12 is the knee: c16 exceeds the 12-slot cap, so requests queue (prefill collapses to 1618
  tok/s and TTFT grows).
- Not directly comparable with the earlier c8 201 / c12 256 / c16 190: those were taken with
  the prefix cache **on** and before the canonical top-k. With the cache off the client's
  repeated prefix no longer hits, which is most of the difference; the canonical top-k itself
  costs ~3% (measured separately).

## Draft-head overlay on the 35B (2026-12-12)

Enabled `mods/qwen4-thor-draft-head` with the 35B-specific reduced draft vocabulary
(`assets/draft_vocab_code_47232_35b.npy`: 47,232 of 248,320 ids, 189,056 B, corpus coverage
99.99%, special and byte tokens kept) plus `QWEN4EXP_DRAFT_HEAD_FP8`, `QWEN4EXP_MTP_DENSE_FP8`,
`QWEN4EXP_HC_FP8`, `QWEN4EXP_LM_HEAD_SCREENED`, `QWEN4EXP_FP8_FORMAT=fp8_per_block`.

| metric | baseline | draft-head |
|---|---:|---:|
| Tool Eval v3.1.0 (parallel 1) | 95 (1 trial) | **94 / 94** (2 trials, 130/138) |
| c1, 256 greedy tokens | ~45 | **61-64** |
| benchy tg256 c1 | - | 67.3 (peak 77) |
| benchy tg256 c8 | 168.7 (peak 250.7) | **200.6 (peak 267)** |
| pp2048 c8 | 3624 | 3733 |

- Startup lines: `[screened-head] lm_head 248320 x 2048: FP8 screen ready`, `[draft-head] MTP
  draft vocabulary: 47232 of 248320 ids`, `[draft-head] draft_head: online fp8_per_block
  (47232 x 2048)`.
- Acceptance falls (~55% -> 42-44%, mean acceptance length ~2.3): the speedup comes from a
  cheaper step, not from better guesses.
- KV pool unchanged (666,721 tokens).
- The vocabulary is tokenizer-specific; rebuilding it needs the NemoClaw
  `build_draft_vocab.py` patched for `trust_remote_code=True` (Qwen4Tokenizer).

## Vision enabled (2026-12-15)

Removed `--language-model-only` from `recipes/qwen4-35b-fp8.yaml`. The checkpoint carries a
`Qwen3_VisionTransformer` (27 layers, hidden 1152, 333 tensors, 0.89 GB) plus
`preprocessor_config.json` / `processor_config.json`; vLLM's qwen4_exp model wires it in.

- Startup: `Encoder cache ... 16384 tokens ... (0.06 GiB, taken from the KV cache)`; warning
  `Draft model Qwen4ExpMTP does not support external multimodal embeddings ... text-only draft inputs`.
- KV pool unchanged (666,721 tokens).
- Sanity: 256x256 red circle with "42" -> "Shape: circle; Color: red; Number: 42."
- Before the change an image request returned HTTP 400 `At most 0 image(s) may be provided in one prompt`.
