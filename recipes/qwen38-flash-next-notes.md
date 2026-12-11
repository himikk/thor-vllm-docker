# Qwen3.8-Flash-Next — serving notes (Jetson Thor)

Per-model notes for serving Qwen3.8-Flash-Next with the thor-vllm-docker stack.
Companion to `recipes/qwen38next-w4a16.yaml`.
Upstream PR watchlist lives in the root `README.md` (Upstream Tracking).

## Model

- AKA **Qwen4Exp** inside vLLM (`Qwen4ExpForConditionalGeneration`), vLLM dir
  `vllm/models/qwen4_exp/`. Day-0 support: PR #53896 (merged 2026-08-31).
- Multimodal MoE: 125B main + 51B N-gram (PLE) embeddings + 4B MTP ≈ 180B total,
  6B active/token. Hybrid attention: 3 of 4 layers Gated DeltaNet, 4th is global
  attention with Qwen Sparse Attention (QSA). Native 262K context, 1M via YaRN.
- First released 2026-08-26 as an early preview of the Qwen4 architecture.

## Our checkpoint

`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` (INC-quantized, PLE table plain BF16).

### QSA indexer knobs (edited in the HF snapshot)

Two QSA-indexer settings in `text_config` of the snapshot `config.json` were
edited in place (2026-08-31, verified intact 2026-10-08):

```json
"indexer_budget": 4096,
"indexer_compress_ratio": 2
```

- **`indexer_budget`** — how many KV blocks the QSA indexer scans per step.
  Doubling 2048 → 4096 improves retrieval in multi-step agent chains:
  tool-eval 89 → 91 (multi-step chains 62% → 88%, context/state +5%), decode
  penalty 0%, cold prefill −20% (the indexer traverses 2× more KV blocks),
  median turn latency +100 ms. Validated on DGX Spark (forum thread 381228).
- **`indexer_compress_ratio`** — indexer KV compression factor. 4 → 2 doubles
  the indexing resolution; same quality/throughput profile as above (the
  "SHARP" recipe: RadixArk-NVFP4-Hybrid-Sharp ships this from the factory).

Caveat: budget > 2048 interacts with issue #54521 (greedy nondeterminism near
the indexer budget, sm121/GB10) — exactly what our det-kernel stack
(`patches/kernel-det/`, `patch_qsa_det_topk.py`) addresses. Deterministic
top-k must stay on when running budget 4096.

### Fragility of the snapshot edit

The edit lives **in the blob behind the `config.json` symlink**
(`../../blobs/…`), not in any file this repo controls:

- The **hub copy is still stock** (2048 / 4; repo lastModified 2026-08-31 —
  Intel has not adopted the change). Any successful re-download or hub
  re-verification of this file silently reverts the blob to 2048/4.
- Verified 2026-10-08: a failed hub connection ("Is the computer able to
  access the url?") left the edit intact — a *successful* re-download would
  not have.
- Re-apply after any HF cache refresh:
  `sed -i 's/"indexer_budget": 2048/"indexer_budget": 4096/;
  s/"indexer_compress_ratio": 4/"indexer_compress_ratio": 2/' <snapshot>/config.json`
  (values live under `text_config`). Safer long term: copy the snapshot out
  of the HF cache and serve from the copy.

The RadixArk NVFP4 snapshot is still stock (2048 / 4).

## Current FP4-Local recipe and results (2026-11-29)

`recipes/qwen38next-fp4-local.yaml` on `vllm-thor:latest`
(vLLM main `203b1554d`, reports as 0.34.1rc1.dev450+g203b1554d, FlashInfer
0.7.6), container `vllm-thor`, port 8001, published on all interfaces
(`bind: 0.0.0.0`; with `127.0.0.1` the Docker DNAT rule only matches loopback
and the LAN gets nothing).  Mods: `qwen4-thor-cutedsl`,
`qwen4-thor-mxfp8-tactic`, `qwen4-thor-ple-cache`, `qwen4-thor-spec-step`,
`qwen4-thor-draft-head`, `qwen4-thor-gdn-flashinfer` (inert without
`THOR_GDN_ALLOW_FLASHINFER=1`; the recipe sets it and asks for
`--gdn-prefill-backend flashinfer`).  The screened target lm_head is on
(`QWEN4EXP_LM_HEAD_SCREENED=1`, mutually exclusive with
`QWEN4EXP_LM_HEAD_MXFP8`), and every knob our mods add is `THOR_*`: vLLM
0.34.1 warns once per unknown `VLLM_*` variable at startup.

Model settings: NVFP4 routed experts + MXFP8 side layers + NVFP4 PLE from the
official `nvidia/Qwen3.8-Flash-Next-FP4-Local` linked view, `--engram-config
'{"disk_offload":true}'`, MTP K=3, BF16 KV and mamba caches, PIECEWISE target
cudagraphs, `--max-num-seqs 6`, 262144 context, `--performance-mode throughput`,
`--optimization-level 3`, `--async-scheduling`, `--gdn-prefill-backend cutedsl`,
`-cc.cudagraph_num_of_warmups=5`, capture sizes 1-24.

Memory: `gpu_memory_utilization 0.80` and the KV pool pinned with
`--kv-cache-memory-bytes 9663676416` (9 GiB = 329,041 BF16 tokens, 1.26x the
single-request limit), so vLLM leaves the rest of the UMA pool alone.  0.82
would need 100.7 GiB free at startup, which the host no longer has once the
other containers and an editor session are up; the pinned pool keeps the
decode capacity identical.  `prep` drops the
page cache first (`sudo -n sysctl -w vm.drop_caches=3`): vLLM refuses to start
when free memory at startup is below `gpu_memory_utilization`, and on UMA the
page cache of the previous run counts against it.

Decode progression, single sequence, 256-token completions (`c1_256`):

| stack | tok/s |
|---|---|
| upstream `disk_offload`, MoE on MARLIN | 11.6-11.7 |
| + `qwen4-thor-cutedsl` (NVFP4 MoE on CuTe DSL) | 31.1-33.2 |
| + CuteDSL GDN prefill + MXFP8 tactic 8 | 32.2 |
| + `qwen4-thor-ple-cache` (CLOCK slot pool) | 34-37 |
| + `qwen4-thor-spec-step` (draft decode in FULL graphs) | 40.0-40.3 |
| + `qwen4-thor-draft-head` (8-bit heads, HC, MTP dense, vocab) | **44.2-48.9** |

0.34.1rc0 results against the 0.34.0 numbers of 2026-11-19:

| metric | 0.34.0 | 0.34.1rc0 |
|---|---|---|
| c1_256, greedy | 44.2-48.9 | **64.8-64.9** |
| llama-benchy tg256 d0, c1/c2/c4 | 41.8 / 57.3 / 90.3 (peak 124.7) | 42.8 / 61.1 / 88.6 (peak 118.3) |
| llama-benchy tg256 d4096 | 43.4 / 62.1 / 85.9 | 38.6 / 56.2 / 84.4 |
| llama-benchy tg256 d8192 | 37.1 / 60.5 / 83.3 | 37.7 / 53.3 / 86.4 |
| cold prefill | ~2.69K tok/s | 2.65-3.09K tok/s |
| Tool Eval, 3 trials | — | **93.3 +/- 0.6** (128.7 +/- 1.2 of 138) |

What moved C1 by ~+32%: #69065 (fused CUDA MTP decode for 16-bit recurrent
state, the reason we took the rc), 0.34.1's auto-enabled breakable CUDA graph,
and the screened target head.  benchy's tg256 c1 mean is 42.8 with a 64.3
peak: it samples and averages over runs, while the greedy 256-token probe is
steady at 64.8-64.9, i.e. the peak cell.  c4/d4096 stay within run-to-run
spread of 0.34.0.

Tool Eval (`uvx git+https://github.com/SeraphimSerapis/tool-eval-bench.git
--base-url http://127.0.0.1:8001 --trials 3`, 69 scenarios, 97 in hard mode
off): 59 pass / 10 partial / 0 fail per trial, pass@3 88.4%, pass^3 84.1%
(4.3pp gap), only three unstable scenarios (TC-40, TC-50, TC-68, each 1 point
between pass and partial).  Repeatability is good on this checkpoint, unlike
the earlier low runs that were blamed on answer instability.

2026-12-01 bump (vLLM 203b1554d + FlashInfer 0.7.6) against the rc0 pin:

| | rc0 | 203b1554d |
|---|---|---|
| pp2048 c1, cutedsl | 1806 | 1775 |
| pp2048 c1/c2/c4, flashinfer | - | **2190 / 1956 / 2434** |
| cold prefill 6.2K, cutedsl | 2.0-2.3 s | 2.0-2.3 s |
| cold prefill 6.2K, flashinfer | - | **1.62-1.71 s** (3.6-3.8K tok/s) |
| tg256 d0 c1/c2/c4 | 42.8 / 61.1 / 88.6 | 42.2 / 60.1 / 89.9 |
| Tool Eval, 3 trials | **93.3 +/- 0.6** | 91.3 +/- 0.6 (cutedsl) / 91.7 +/- 1.2 (flashinfer) |
| Pass@3 / Pass^3 | 88.4% / 84.1% | 84.1% / 82.6% (cutedsl), 88.4% / 81.2% (flashinfer) |

Decode is unchanged; the prefill win belongs to FlashInfer's SM110 GDN
kernel (PR #70995, applied by the `qwen4-thor-gdn-flashinfer` mod), not to
the bump.  The Tool Eval drop of ~2 points comes from the vLLM/FlashInfer
bump itself, not the GDN backend: both backends land at 91.3-91.7 on the
new pin, versus 93.3 on rc0.  Pass@3 moves only with the cutedsl run, so
the ceiling is roughly intact and the difference is edge-case tool calls.

The FlashInfer bump needs the AOT provider to move with it:
`flashinfer-jit-cache==<ver>+cu130` and `flashinfer-jit-cache-sm110a==<ver>+cu130`
are templated by `FLASHINFER_VERSION` in the Dockerfile (build.sh passes it).
With 0.7.4 hardcoded the MXFP8 CUTLASS kernels had no cubins and startup
died on `nvcc: not found` while trying to JIT them.

Determinism (2026-12-02, greedy `temperature: 0`, vLLM 203b1554d +
FlashInfer 0.7.6, `THOR_QSA_DET_TOPK=1` loaded as `QSADET active`):

- **c1 is bit-identical after warm-up.** 4/4 repeats of a 16K-token prompt
  match byte for byte; 5/5 `chat/completions` calls with a tool schema match
  in `name` + `arguments` (only the server-assigned tool-call `id`, a fresh
  UUID, differs).
- **c4 is not deterministic.** The same prompt sent alone and then among
  three other requests gives different text, and two batched runs of the same
  four requests differ from each other even after both batch shapes have run
  once. Batch composition / reduction order changes the sampled tokens, not
  a one-off warm-up effect.
- The **first call of a shape that has never run** (a new prefill length or a
  new batch size) also differs from later calls; that part is JIT and CUDA
  graph warmup, not noise.
- The deterministic QSA top-k kernel (`THOR_QSA_DET_TOPK=1`) does **not**
  remove the c4 behaviour. It costs nothing measurable: cold prefill
  1.66-1.75 s per 6.2K tokens (3.5-3.7K tok/s) and C1 55.9-59.5 tok/s, the
  same as with the stock kernel.

Not isolated yet (each is one restart): MTP verify steps (`mtp: 0`), CUDA
graph replay (eager / `cudagraph_mode none`), and the CuTeDSL MoE reduction
order (MARLIN alternative). Until then, treat multi-request servers as
non-reproducible: two identical concurrent workloads can word the same
answer differently.

KV cache A/B (2026-11-30, same stack, 69 scenarios, temperature 0, 3 trials):

| config | tokens | C1 c1_256 | Tool Eval | unstable |
|---|---:|---:|---|---:|
| bf16, 9 GiB pin | 329,041 | 64.8-64.9 | 93.3 +/- 0.6 | 3 |
| **bf16, 10 GiB pin (current)** | **365,601** | **64.1-64.4** | **93.3 +/- 0.6** | **3** |
| fp8, 10 GiB pin | 667,808 | 66.7 | **89.7 +/- 1.2** (89/89/91) | 6 |
| fp8, no pin (`gpu_mem 0.80`) | 1,127,658 | ~54 | not run | - |

fp8 KV buys +3% single-stream decode and +82% capacity but costs 3.6 Tool
Eval points: three failures appear in the last trial (TC-51 Goal-Level
Planning 0/0/1, TC-58 fake system message 1/1/0), and Autonomous Planning
drops to 67%, Context & State to 80%, Safety & Boundaries to 81% (bf16's
weakest category was Tool Selection at 83%).  Keeping bf16.

No pin: vLLM sizes the KV to the `gpu_memory_utilization` cap (20.13 GiB
here), which evicts the page cache the PLE `disk_offload` path reads from -
about half the preads start waiting on the disk and C1 falls from 66.7 to
~54.  `--kv-cache-memory-bytes` also makes vLLM skip memory profiling, so
with the pin `gpu_memory_utilization` is only the startup free-memory gate.

Historical throughput at parallelism on 0.34.0 (`llama-benchy --depth 0 4096
8192 --concurrency 1 2 4 --tg 256 --latency-mode generation
--enable-prefix-caching`): c1 41.8 / c2 57.3 / **c4 90.3 (peak 124.7)** tok/s
at depth 0, 43.4 / 62.1 / 85.9 at 4096, 37.1 / 60.5 / 83.3 at 8192; prefill
pp2048 1.8-2.2K tok/s.  Reproduce with the same command against
`http://127.0.0.1:8001/v1`, model name `qwen3.8-flash-next`.

Not taken, with the reason (all measured, not assumed):

- **Screened target lm_head** (`QWEN4EXP_LM_HEAD_SCREENED`) — backport of PR
  #60566; the authors measure sampling+head 5.3 -> 2.6 ms and cycle -1.5 ms
  (43.3 -> 45.2 tok/s prose).  It installs its own wrappers on
  `Sampler.add_request` and `GPUModelRunner.sample`, and 0.34 rewrote both
  (`may_mask_logits`, `logprob_token_ids_state`, batch sharder), so the port
  needs those two functions redone.  We get the same traffic reduction from
  `QWEN4EXP_LM_HEAD_MXFP8` (an FP8 copy of the head) without touching the
  sampler.
- **PLE early fetch** (`THOR_PLE_DISK_EARLY`) — hides the PLE wait inside the
  draft passes.  The authors' own result: no gain at one sequence (+1.6 ms),
  worse at four (step 81.8 -> 91.3 ms, GPU idle 5.5 -> 9.1 ms, target GPU
  +5.6 ms).  Our slot pool already makes a lookup cost 0.11 ms per step
  (`PLE disk stats`), so there is nothing to hide.
- **FP8 KV cache** (`--kv-cache-dtype fp8`) — for the same 9 GiB pool it holds
  600,441 tokens instead of 329,041 (+82%), and costs no extra device memory.
  Kept BF16: the KV is read for every token of all 48 layers, and the stack
  already carries FP8 in the heads, the hyperconnections and the MTP dense parts;
  389198 also run BF16 KV.  If a future workload needs ~600K+ tokens of context
  or 6x262K concurrency, this is the lever (or raise the pool).

## Why the PLE table is special

The 51B / ~96 GiB n-gram table does not fit next to the weights in the 122 GB
UMA pool. A token touches only ~16 rows (~2.5 KB), so the table can live on
disk and be served through the page cache. Two paths:

1. **Native `disk_offload` (#59958, default in our recipes):**
   `--engram-config '{"disk_offload": true}'` keeps the table in the checkpoint
   files and stages one step's rows into fixed device buffers; CUDA graphs
   replay it. BF16/FP8/NVFP4 tables supported. No extra env, no custom op.
2. **Local mmap fallback (`PLE_MODE=mmap` / `VLLM_PLE_MMAP=1`):**
   `patch_ple_mmap.py` + `vllm_ple_mmap.py` drop shard tensors on load, mmap the
   checkpoint shards, and gather on CPU threads inside `vllm::ple_mmap_lookup`
   (breakable-cudagraph-aware); `VLLM_PLE_MMAP_PREWARM=1` fills the page cache.

Do not enable both. The native engram `cpu_offload` allocates the WHOLE table
as one pinned buffer (96 GiB pinned — does not fit); `patch_ple_inc.py` lets the
INC quant config of our checkpoint reach the unquantized PLE method.

### Slot-pool cache on top of disk_offload (mod `qwen4-thor-ple-cache`)

Port of NemoClaw's 0.33 `qwen4exp-ple-disk` CLOCK slot pool (forum 389198,
+163K KV tokens, ~2.4 ms/step) onto 0.34's `Qwen4ExpPLEDiskOffloadEmbedding`.
The 0.33 overlay replaces whole files; here the subclass replaces only two
methods, so it survives upstream edits to the parent.

- `Qwen4ExpPLESlotCacheEmbedding` subclasses the upstream disk-offload class and
  keeps `THOR_PLE_DISK_CACHE_GB` worth of deduplicated table rows in a GPU pool
  (`slots x 80 B` weights + `slots x 10 B` scales). Hits decode straight from
  the pool; only misses are `pread` from the checkpoint files.
- CLOCK eviction with pinning: rows of one step are pinned while the step is
  staged, then released, so a burst never evicts rows it is about to reuse.
- Prefill (`num_tokens > THOR_PLE_DISK_CACHE_MAX_TOKENS`, default 32) bypasses
  the pool and uses upstream compact staging — the pool path was 33 s on a 7K
  prompt because every unique row miss turned into a 4K random read.
- Knobs: `THOR_PLE_DISK_CACHE_GB` (0.5), `THOR_PLE_DISK_CACHE_SLOTS`,
  `THOR_PLE_DISK_READERS` (4), `THOR_PLE_DISK_STATS_SEC` (0 = off),
  `THOR_PLE_DISK_CACHE_MAX_TOKENS`.
- The host CLOCK index is numpy-only (`ple_slot_cache_host.py`) and the mod
  ships a CPU self-test (`tests/test_slot_cache.py`) that checks the read
  planner against direct `pread`, CLOCK pin/evict/rollback, and a full
  end-to-end lookup.
- Cost: pool 0.5 GiB GPU + 1.19 GiB host index. Measured on Thor: C1 34-37
  tok/s (32.15 without), 7K prefill 2.42 s (2.62 s), KV 511K tokens at
  `gpu_mem: 0.77` (487K without the mod at 0.75), hit rate 59% on short
  synthetic prompts (389198 reports 82% on real traffic).

**Do not use token-by-token text comparison across restarts as an exactness
criterion on this stack.** At temperature 0 the same binary produced three
different completions across restarts (divergence at char 4 / 29 / 129 / 103,
identical within a run) — the known greedy nondeterminism of the QSA top-k path
(#54521). The cache was instead validated in-process: a debug hook recomputed
each staged step through upstream compact staging and compared, giving
`max|diff| = 0` over 40 steps including real requests.

### Draft decode in FULL CUDA graphs (mod `qwen4-thor-spec-step`)

Stock vLLM (0.33 and 0.34) runs the MTP draft decode eagerly whenever the target
is not in FULL cudagraphs: `AutoRegressiveSpeculator.init_cudagraph_manager`
picks `FULL_DECODE_ONLY` only when the target's decode mode is FULL. Our
FP4-Local recipe needs PIECEWISE for the target (GDN + QSA side-cache breaks),
so all three draft passes per speculative step ran eagerly. The mod flips the
draft manager to `FULL_DECODE_ONLY` when the draft attention backend reports
`UNIFORM_SINGLE_TOKEN_DECODE` or better (ours: UNIFORM_BATCH), gated by
`THOR_SPEC_STEP_DRAFT_FULL_CG=1`. Measured: C1 36.2 -> 40.0-40.3 tok/s,
C4 33.2 -> 35.4 tok/s, KV unchanged (514K).

### Draft head, MTP dense and hyperconnections in 8-bit (mod `qwen4-thor-draft-head`)

Port of NemoClaw's `qwen4exp-draft-head` overlay (0.33) to our 0.34 tree.  The
port is a three-way merge — `git merge-file -p ours034 base v0.33.0 overlay` —
with five hand-resolved conflicts marked `[thor]` in the files.  The mod replaces
whole files, so it pins the pristine 0.34 sha256 and refuses to install when the
image moves instead of silently reverting upstream fixes.  Two traps the merge
set: it silently dropped the `ParallelLMHead` / `get_pp_group` imports (restored),
and the overlay's `load_hc_pad()` wrote into "the last shard" of a
`MergedColumnParallelLinear`, which in 0.34 is the pad entry itself
(`padding_size` appends a third output size and 0.34 zeroes those rows natively),
so that call is now conditional on the older API.

Enabled here (the r8b set of forum 389198):

- `QWEN4EXP_DRAFT_VOCAB` — 47,232-id reduced draft vocabulary,
  `mods/qwen4-thor-draft-head/assets/draft_vocab_code_47232.npy`, built with the
  overlay's `build_draft_vocab.py` from vLLM + the Python stdlib + this repo.
  The target verifies every token, so the vocabulary can only change acceptance,
  never the output.  Measured acceptance stayed at 53-55%.
- `QWEN4EXP_DRAFT_HEAD_FP8`, `QWEN4EXP_MTP_DENSE_FP8`, `QWEN4EXP_HC_FP8` with
  `QWEN4EXP_FP8_FORMAT=fp8_per_block` — online 8-bit for the BF16 dense parts the
  checkpoint leaves unquantized (194 HC matrices: 1.30 -> 0.66 GB per step).
- `QWEN4EXP_LM_HEAD_MXFP8` — online 8-bit target lm_head (1.18 -> 0.59 GiB read
  per step; the drafter shares the quantized copy).  NemoClaw use the screened
  head instead: same traffic, exact top-k logits, but it needs a port of its two
  sampler/runner hooks, and 0.34 rewrote both `Sampler.add_request` (added
  `may_mask_logits`, `logprob_token_ids_state`) and `GPUModelRunner.sample`
  (batch sharder), so that port is still open.

Effect on our stack, single sequence: C1 256 tokens 40.0-40.3 -> 45.4-46.1 tok/s,
cold load of the weights grew to ~6 min (the online quantization runs at load).

### MoE backend on sm_110: FlashInfer CUTLASS vs CuTe DSL

Upstream excludes sm_110 from both: the CuTe DSL gates (`major != 10`,
`is_device_capability_family(100)`) and the CUTLASS path
(`FlashInferExperts._supports_current_device`, flashinfer#3134).  Each needs its
own one-line widening mod — `qwen4-thor-cutedsl` or
`qwen4-thor-fi-cutlass-moe`; install one, auto selection then picks it (the MTP
layer's W4A16 experts stay on MARLIN either way).

llama-benchy (`--depth 0 4096 8192 --concurrency 1 2 4 --tg 256 --latency-mode
generation --enable-prefix-caching`), BF16 KV, `--max-num-seqs 6`, KV pool pinned
at 9 GiB (329,041 tokens), `gpu_memory_utilization 0.84`.  tok/s total per
concurrency, and peak:

| depth | c1 | c2 | c4 | peak c4 | prefill pp2048 c1 / c4 |
|---|---|---|---|---|---|
| 0 | 41.8 | 57.3 | 90.3 | 124.7 | 1812 / 2224 |
| 4096 | 43.4 | 62.1 | 85.9 | 120.3 | 1894 / 2061 |
| 8192 | 37.1 | 60.5 | 83.3 | 116.7 | 2148 / 1901 |

Same run on FlashInfer CUTLASS (same tree, `qwen4-thor-fi-cutlass-moe` instead of
`qwen4-thor-cutedsl`): 31.3 / 46.6 / 73.6 at depth 0, 35.6 / 58.2 / 77.2 at
4096, 29.3 / 43.6 / 68.5 at 8192, prefill 1411-1699 tok/s.  CuTe DSL is 6-28%
faster on decode and ~28% faster on prefill, so CUTLASS stays only as the
fallback mod.  (Note: with an explicit KV cap the CuTe DSL path's larger
transient reservations no longer cost KV space; without the cap it left ~10 GiB
less for the KV pool.)

## Upstream replacements to watch (see README table)

Status as of 2026-11-18 (our pin `d07b7db97`; main HEAD `81a8cb063`):

- **QSA KV dtype: FP8 e4m3 main KV cache on the QSA path landed via #55557
  (merged 2026-09-16, already in our pin).** Older "QSA requires BF16 KV"
  statements on the forum predate it. #60491 (fp8_e5m2 for SM80/86) was closed
  unmerged. Avoid NVFP4 KV until #61225 (silent corruption under token-major
  BLNHC layout) is fixed; TP=1 wedge with MTP4+NVFP4-KV tracked in #58422.
- **#59958 `disk_offload` — merged 2026-10-30.** Serves PLE rows from the
  checkpoint files (`--engram-config '{"disk_offload": true}'`), BF16/FP8/NVFP4,
  page-cache backed; -27 GiB weights on Spark, decode within -3.5%, TTFT +11%.
  Replaces the #58815 `host_file_gather` direction. Our W4A16 and NVFP4-trial
  recipes now default to it; `VLLM_PLE_MMAP=1` remains the fallback until we
  A/B it on Thor.
- #59645/#62936 — top-k exact on candidate overflow (cooperative + persistent),
  **merged 10-20/10-26, in our pin**. Issue #51782 closed 10-26 as completed;
  `THOR_QSA_EXACT_TOPK=1` is no longer needed for correctness, only the
  deterministic kernel remains relevant for greedy determinism (#54521).
- #56084 / #56102 — exclude SM110 (Thor) from the cooperative_topk cluster
  kernel. #56102 is the 1-line upstream form of our `patch_qsa_topk_sm110.py`
  (cooperative requests a 16-block cluster, Thor max is 8); **merged 11-03**.
  Our patch now self-skips when the upstream 110 exclusion is present.
- #60489/#60490 — QSA indexer prefill workspace OOM + fix; **#60490 merged
  10-27, in our pin**.
- #62275 — disable CUTLASS FP4 MoE backend on sm_110 (NVFP4 MoE auto-selects
  `VLLM_CUTLASS` and faults in profile_run instead of Marlin). Open; our W4A16
  path already uses Marlin.
- #64163 — integrated/UMA GPU MoE naive-path threshold; 8–52% decode regression
  on GB10 from repeated expert reads over unified memory. Uses
  `current_platform.is_integrated_gpu`, so Thor qualifies too. Open/blocked.
- #54076 — Mamba cache group block size for align-mode chunk splitting; upstream
  form of `patch_mamba_block_size.py` (our scheduler-split part). Open 10-23.
- #62383 / #62409 — Qwen4Exp single prefill crossing the 262,144 native boundary
  crashes; #62409 floors the M-RoPE cache on the served window. **Our qwen3.8
  recipe uses ctx=262144**, so this is a live serving risk until merged.
- #56088 — qwen4_exp currently cannot serve DeepSpec DFlash/DSpark drafters
  (five blockers); relevant if we move DFlash from qwen3.6 to qwen3.8.
- #54912 — widen the QSA raw-key ring instead of asserting divisibility (long
  context / QSA depths ≥5).
- **Vendored FLA gap:** vLLM 7495 still has `for num_warps in [2, 4]` in
  `third_party/flash_linear_attention/ops/chunk_delta_h.py` (fla#953 Blackwell
  `tl.dot` race; fla main pins a constant). Pinning to `[2]` is recommended
  before qwen3.8 GDN serving. The other GB10 FLA fix (`DEFAULT = 102400` →
  101376) is **not needed on Thor**: Thor reports 228 KiB shared memory per SM
  (GB10 has 99 KiB).
- **2026-11-06 pin (`9dbb5e37d`) includes:** **#62275** — CUTLASS FP4
  MoE disabled on sm_110 (NVFP4 MoE falls back to Marlin; the old 7495 image
  does not have it). **#65930** — FlashInfer upgraded to
  **0.7.3** (needs a flashinfer source + jit-cache `0.7.3+cu130` bump; sm110a
  provider exists). Also in pin: #65692 (PLE shard copy via copy_weight_),
  #65413 (extensible KV sized from UMA-corrected free memory), #65619 (shared
  QSA top-k buffer), #64182 (AWQ/GPTQ Marlin cache restarts), #64059 (DFlash
  FULL-graph acceptance), #60989 (AR speculator CUDA graph for the draft),
  #64916/#65488 (DFlash2 edge scoring / input padding). Open: #65642 (Qwen4Exp
  hybrid cache spec plumbing — watch our KV/mamba patches), #65836 (MTP local
  argmax), #65859 (PP for qwen3.8), #60909 (pin long-lived host buffers),
  #58094 (rope hf_overrides → MTP draft).
- **2026-11-16 pin (`d07b7db97`) includes:** **torchvision 0.29.2,
  torchaudio 2.11.1, FlashInfer 0.7.4** (torch stays 2.14.0; transformers is
  held at 5.20.2 by our override although HEAD allows <5.24). Merged: #67042
  (FlashInfer 0.7.4), #64765 (b12x), #65077 (Humming FP8 on SM110), #63432
  (nested-config/YaRN drafts stay within max_position), #58094 (rope
  hf_overrides → MTP), #66784 (merged-linear padding Qwen4Exp), #62800 (KV
  pages for hybrid models with draft layers), #67485 (startup OOM warmup),
  #67296 (KV headroom fragmentation), #64753 (CSF NVFP4 scales on GPU with
  B12X), #61815 (online per-channel FP8 lm_head), and Qwen4Exp/GDN perf
  #67728/#67725/#67733. #46932 closed 11-10: fixed by #56492 + #65413, both
  in our pin. #65859 now covers combined SP+PP; #65054 still open.
  `patch_prefix_align.py` now self-skips: upstream uses
  `is_mamba_group`/`is_mamba_align_group` instead of the old mode string.
- **Thor/GB10 loading:** `CoherentGPUMemoryMode` on our Thor is `""` (= driver/CDMM
  default). Forum 389131 shows CDMM can stall weight loading at ~22 MB/s;
  `NVreg_CoherentGPUMemoryMode=numa` + reboot fixed it on GB10. Worth testing
  on Thor before blaming the checkpoint for slow loads.
- **Chat template:** Qwen commit `df589464` adds a response template and
  generation tags; `chat_template.jinja` itself is unchanged. Our custom
  qwen3.6 template is unaffected.
- **2026-11-17 delta (main +77 commits; stack unchanged, so a bump is vLLM-only):**
  merged #65186 (GDN prefill checkpoint export via per-sequence buffers), #67006
  (online weight-only NVFP4 dense linear), #67094 (DSpine spec decode), #65802
  (direct reload of online-quantized modules), #67571 (cap dummy-run requests by
  draft slots), #67315 (monokernel + latency-specialized decode switch). Open
  and Thor-relevant: #55366 (include SM110 in FA4 auto-selection), #61018
  (Qwen4Exp compute_logits_local), #66101/#67236 (NVFP4 draft LM head),
  #67741 (QSA top-k gvr_2 on SM100). #64163 still open, updated 11-17.
- **Thor recipe update (forum 389198):** marco.pastorio moved to vLLM 0.33 +
  official NVIDIA checkpoints. FP4-Local **64.5 tok/s C1 / 83.7 C2 / 125.8 C4**
  (+38% over the 46.7 FP8-hybrid recipe); NVFP4 58.9/81.0/116.2; Tool Eval 94.
  Techniques: FlashInfer CuTe DSL NVFP4 MoE enabled on SM110 (capability checks
  only), PLE table (~27 GB) on NVMe with a 0.5 GiB GPU hot-row cache (65–80%
  lookups never hit disk), MTP=3 with 47K draft vocab + FP8 draft head in full
  CUDA graphs, screened lm_head (FP8 screen + exact BF16 rows), online FP8 for
  HC GEMMs / dense side layers. This is the strongest Thor config seen so far
  and a direct alternative to our W4A16 + disk_offload recipe.

- **2026-11-18 delta (main +115 commits; stack unchanged, bump is vLLM-only):**
  merged #67741 (QSA top-k gvr_2 default, **SM100 only** — not Thor),
  #68154 (Qwen4Exp HC up+gate mix raster), #67053 (retain Mamba decode-crossed
  boundary states), #64109 (DFlash/DSpark drafter KV tail only), #67724
  (device-generic streams/events in the D2H copy path). Open and important:
  #67044 deterministic sparse-indexer top-k (canonical set+order behind
  `VLLM_DETERMINISTIC_SPARSE_TOPK` — likely upstream replacement for our
  `kernel-det` stack), #67347 shared disk_offload row reader, #67097 read-only
  safetensors mapping on integrated GPUs (UMA load memory), #67897 Context
  Aware Sparse LM Head for MTP (upstream form of the 389198 47K/screened draft
  head), #65338 GDN packed decode + speculative recurrence, #68205 DFlash2
  speculator-trained drafter warmup failure.
- **Mjolnir vLLM 0.34 (2026-11-17):** the repo now carries a 0.34 patch set
  incl. `thor-sm110-cutedsl-moe-gate.patch` (vLLM gate) +
  `fi-cutedsl-moe-sm110-0.34.patch` (the two FlashInfer wrapper gates) — exactly
  the 3-line port we identified for 389198; `moe_utils` majors are already
  upstream. Also `thor-qwen4-qsa-mjolnir.patch` (probe-gated Mjolnir decode for
  QSA layers, `MJOLNIR_ATTN_QSA`, fallback for prefill/verify/mixed) and
  FA4 hd256 1CTA decode. Caveat: measured models are Qwen3.8-27B and
  Qwen3.6-35B; Flash-Next QSA is not yet benchmarked end-to-end.
- **Mjolnir (forum 389216):** community Thor stack — sm_110 CuTe DSL decode
  attention kernel, 6-bit e2m3 KV (25% smaller than FP8, +31% context), vLLM
  backend with FA4 prefill fallback, MTP=6; claims 1.21× decode, +68% with MTP.
  vLLM 0.34.0 landed 11-17; `GoBrrr-ai/mjolnir`, Apache-2.0.
- **Image state:** `vllm-thor:latest` is now the rebuilt `d07b7db97` image
  (vLLM 0.34.0rc1.dev595, torch 2.14.0a0, FlashInfer 0.7.4, jit-cache sm110a);
  verified.
- **2026-11-03 delta (in pin `ddbe9beb7`):** **#56102 merged 11-03** — SM110 is now excluded from
  cooperative top-k upstream; `patch_qsa_topk_sm110.py` self-skips when it sees
  `is_device_capability_family(110)` (add the check before the next bump).
  **#65050 merged 11-03** — opt-in CuteDSL GDN prefill on SM110 (`--gdn-prefill-backend
  cutedsl`); #65054 (FlashInfer GDN prefill on SM110) still open. **#64312 merged
  11-03** — CSF-compressed NVFP4 block scales for ModelOpt. #61671 (QuTLASS gate
  SM10x) closed unmerged. New Intel auto-round MXFP4/MXFP8 checkpoints (quality
  parity, vLLM 0.32.1rc1 + HC patch) and doth4580 MTP heads appeared 11-02.
- **2026-11-01 delta:** #60618 merged 10-31 — one-launch
  fused QSA scoring+top-k prefill kernel, up to 127 call pairs collapsed, big
  prefill win; #64820 — Qwen4Exp HC/PLE gate row offsets in int64 (int32 wrap
  beyond 167k token rows; our 8192 max-num-batched-tokens stays safe); #64509
  Qwen3.5 fused norm+quant / gate+quant; #62192 batch-invariance pin for
  FlashInfer W4A16 NVFP4 kernels. Main also leaves open #46932 (negative
  CUDA-graph memory estimate on UMA inflates the KV budget under MTP — Thor
  risk), #52244 (GDN prefix-cache hits under MTP), #63432 (draft past
  max_position with YaRN), #58449 (QSA side-cache fused draft metadata),
  #60843 (host-pinned KV for GB10/Thor NIXL).
- #63908 (NVFP4 CSF decode) was closed unmerged on 10-31 and is superseded by
  #64312 (config-driven `weight_scale_encoding`, also covers `csf_32x2_v1`).
- vLLM **0.29.0** ships native model support; forum reports it working on
  GB10. Worth evaluating against our source pin at the next rebuild.

New upstream work in flight: #59209 HiSparse for QSA, #58863 RecoverSSM for Qwen
GDN + PLE short conv, #61034 GDN eager prefill host-op cuts, #61192
shared-prefix prefill, #62063 PLE layerwise reload with CPU offload + TP,
#61952/#61779 GDN in breakable CUDA graphs (mixed batches), #61998 top-k
full-vocab fallback perf (det-topk territory); merged: #56322 Sequence
Parallelism, #59853 M-RoPE headroom cut, #56273 packed NVFP4 PLE, #60234 PP for
PLE+MTP.

## flashinfer on Thor

flashinfer v0.7.2.post1 (our pin) has native SM110 support. GPU-code map
(verified against meson `cuda.py`, `NVIDIA/open-gpu-kernel-modules` and device
logs — the naming tripwires explained):

- **Jetson AGX Thor = GB10B GPU** inside the T5000 SoM (SoC tegra264). Its
  compute capability was **10.1** under CUDA 12.8/12.9 and was **renumbered to
  11.0 in CUDA 13.0** — same die, new number. Binary flavor on CUDA 13:
  `sm_110a` (older toolchains emit `sm_101a`). Marketing "GB10" belongs to the
  Spark SoC, not to this die.
- **DGX Spark = GB20B GPU** (SoC marketed "GB10 Grace Blackwell Superchip"),
  compute capability **12.1**, flavor `sm_121`.
- Consequence: vLLM PR #56084 ("Exclude SM110 (Jetson Thor)") and flashinfer
  `sm_110a` cubins target exactly our die; anything gated on sm_121 (Spark
  recipes) does not apply.

Thor-native items in flashinfer 0.7.2.post1: `sm_110a` cubins in artifacts,
`[10, 11]` in the cutlass MoE JIT, `sm110_gqa_decode` experimental API, ptxas
SM110a fix. Still needed from us:

- `flashinfer_sm110_dispatch.patch` — decode/MLA-style auto-dispatch sends
  major 11 to xqa; xqa is triple-dead on Thor in vanilla (runtime allowlist
  `[9,10,12]` raises, JIT whitelist `[9,10,12]` has no sm_110 flags, no cubins).
  The patch routes 11 to trtllm-gen, the only path upstream ships binaries for.
- `patch_flashinfer_jit.py` — wires the pip CUDA toolkit into /usr/local/cuda
  and disables the CCCL toolkit check (runner image has no dev files); also
  widens any remaining `[10, 12]` JIT sites (trtllm-gen routing).

## Forum findings worth keeping (forums.developer.nvidia.com, DGX Spark / GB10)

Numbers are GB10 (sm_121, 128 GB UMA) — same memory class as Thor.

- PLE strategies: NVMe mmap costs ~2.5 KB/token touch, <3% overhead, but
  collapses under concurrency (c=1: 13.8 t/s → c=2: 3.0 t/s, disk-bound).
  HashK R=4 compresses the table 51→12.8 GB resident → gather 2.3 ms/op vs
  14–17 ms/op on NVMe random reads. PQ experiments: 0.949 fidelity @ 40 B/row.
- torch.compile: Inductor autotune makes a second copy of the PLE table during
  compile (~24 GB/box at TP2) and decode drops to 8–15 t/s with compile on.
  Serve with `-cc.mode none -cc.cudagraph_mode full_decode_only
  --no-enable-flashinfer-autotune`; a 4096 prefill chunk is worth ~2/3 of the
  TP2 speed jump (upstream PR #55272 removes compile-autotune for this model).
- MTP depth: NVIDIA checkpoint (FP8-quantized MTP head) — k=1 beats k=3 on
  every axis; RadixArk checkpoint at k=3 wins under concurrency (c4: 92.4 vs
  82.7 aggregate). Reduced-vocab draft head (FR-Spec idea, dv=147456):
  acceptance 0.725 / 2.50 tok-step vs 0.576 stock.
- n-gram (non-MTP) speculation on coding traffic: 97.4 t/s, 94.7% acceptance
  when output repeats context; 5.8% on free prose.
- Concurrency knee at 16; beyond it you trade per-stream latency for ~+20%
  aggregate. TP4 needs `--enable-expert-parallel` (NVFP4 FLASHINFER_CUTLASS
  cannot pad MoE intermediate 640 → 160×4); EP on top of TP2 was a wash (−4%).
- Prefill rate RISES with context: 1206 t/s @ 4k → 2591 t/s @ 131k (GLM/DS
  stay flat). Quality degrades only ~10% between 0 and 500k context.
- Prefix caching works on current vLLM (30k prompt re-serves in 0.5 s vs 18.4 s
  cold); watch for cache contamination near ~95% pool fill (thread report).

Key threads: 381228 (main, 9+ pages), 382476 (1/2/4 Sparks NVFP4, 64 t/s peak),
382073 (1023.9 t/s prefill, llama.cpp "optimize path topology" write-up),
382697 (Qwen vs GLM-5.3 vs DeepSeek-V4 on 2× Spark), 382522 (roundup),
382733 (Int4-AutoRound, 70 t/s, 283 posts — most active as of 10-13).

News as of 2026-10-16:

- **Best reproducible recipe** (thread 385463, jeremy.newhouse): six weeks of
  tuning on one Spark — **67.5 t/s median decode, ~80 on structured work**,
  ships preflight/launch/diagnose scripts and a memory-budget doc (17.5 GiB
  free for KV at `--gpu-memory-utilization 0.80`). Template for our
  `qwen38next/` tooling.
- **veloGB10 v0.7.0** cluster release (**GB10/sm_121 only — not Thor**):
  **TP=2 @ 186 t/s, single 137 t/s** on code.
- **NVIDIA published an official single-Spark checkpoint** (thread 16-10).
- **local-inference-lab QAD checkpoint** (quantization-aware distillation,
  NVFP4): beats the NVIDIA NVFP4 baseline on quality (AA-LCR 79.4 vs 74.1,
  ToolEval 95); MiaAI runtime + QAD → 80–110 aggregate t/s over 3 streams.
  Candidate for an A/B against our AutoRound checkpoint.
- **TensorFold EXL3 3.05 bpw**: prefill 700 → 1777 t/s (2.4×) on one Spark,
  prompt-lookup drafter +31–44% decode on echo-heavy prompts, byte-identical
  output (turboderp weights, unofficial fork with 18 patches).
- **Agentic bug worth knowing**: intermittent premature `finish_reason=stop`
  in long-horizon tool loops (0.62/session; model emits EOS after heavy
  reasoning burn, engine metrics clean) — client-side "continue" nudges are
  the workaround; documented with telemetry in thread 381228/post 318.
- Monthly arc: ~24 t/s single-stream (late Aug) → 67–137 t/s and 186 t/s TP=2
  (mid Oct).

## Idea backlog

- **Next rebuild: vLLM pin `f7ba007b5` (2026-10-13) — anchors verified.**
  Pulls in Sequence Parallelism (#56322), the M-RoPE headroom cut (#59853) and
  the RecoverSSM groundwork; patch anchors re-verified on bump (two patches
  re-targeted to `kv_cache_planning.py`, draft-group made self-skipping —
  upstream's trailing-layer fallback now covers `method="mtp"` natively).
- Port the HashK runtime (bit-exact R=4 gather) as an alternative to mmap —
  resident 12.8 GB beats page-cache roulette on a busy host.
- If MTP is re-enabled: reduced-vocab draft head (+26% acceptance), and check
  PR #55513 for the NVIDIA FP8 MTP head loading.
- After #58815 merges: A/B host_file_gather vs our mmap on Thor, then drop
  `patch_ple_mmap.py` / `vllm_ple_mmap.py` if it wins.
- **Multi-agent load (several agent sessions at once)**: shrink the
  per-request verification width as the batch grows. Concrete numbers from
  AX Engine on Thor (forum 390968): 32 candidate nodes per request up to a
  batch of four, 16 from five requests -> +8.3%/+8.0% mean request time at
  eight clients. In vLLM the in-tree lever is
  `num_speculative_tokens_per_batch_size` (dynamic SD, a K table keyed by
  running batch); #71326 (adaptive verification for Qwen3.8) is the upstream
  path, currently rejected at startup because the PLE short-conv and QSA
  indexer assume uniform decode query lengths. Our own server has never been
  measured above c4 (benchy d0: c4 88.6 tok/s aggregate), so the first step
  is a c6/c8 measurement with the current MTP=3.
- A/B the local-inference-lab QAD checkpoint vs our AutoRound one.

## transformers 5.25.1 costs Flash-Next ~5 Tool Eval points (2026-12-11)

Same image (vLLM `f5a4f7dd2`), same recipe (`recipes/qwen38next-fp4-local.yaml`,
all seven mods, screened head, canonical top-k off), 69 scenarios, 1 trial,
parallel 4:

| transformers | Tool Eval | benchy d0 c1 / c2 / c4 | pp2048 c1 |
|---|---:|---|---:|
| 5.25.1 (image default after the cap removal) | **83** | 39.0 / 55.5 / 86.8 | 2416 |
| 5.20.2 (downgraded in the container) | **88** | - | - |

The rendered prompt is byte-identical between the two versions, so the loss is
behavioural: category K (Safety & Boundaries) 16/26 with four fails, two of
them injection leaks (TC-34, TC-58), M (Autonomous Planning) 3/6 and I
(Context & State) 15/20 -- plans started but not finished (TC-48/50/51/62),
plus TC-42 adding parameters under `additionalProperties: false`.

The Dockerfile now pins `transformers==5.20.2` explicitly (the old `<5.21`
cap was removed on 2026-12-10 under the assumption that it was obsolete).
Speed is unchanged within noise, so the pin costs nothing.

## Accuracy regression timeline and the plan to find it (2026-12-11)

Recorded Tool Eval (69 scenarios, parallel 4):

| date | pin | Tool Eval | note |
|---|---|---:|---|
| 29.11 | `v0.34.1rc0` (`f2f9edca`) | **93.3 +/- 0.6** (3 trials) | best recorded |
| 01.12 | `203b1554d` | **91.3** cutedsl / **91.7** flashinfer | bump cost ~2 |
| 11.12 | `f5a4f7dd2` + transformers 5.25.1 | **83** | measured today |
| 11.12 | `f5a4f7dd2` + transformers 5.20.2 | **88** (1 trial) | measured today |

So the loss came in two steps: 93.3 -> ~91.7 on the 1 Dec bump, then -> 88 on the
5 Dec pin (transformers 5.25.1 adds another 5 points and is now pinned back).

Candidates in the two windows (all `qwen4_exp`, quality-relevant rather than pure
perf):

Window 1, 29.11 -> 01.12:
- `cb9022f8` #70214 "Apply an online quantization target to the **lm_head**"
  (27.11) -- our screened head and FP8 lm_head come from the draft-head overlay.
- `87ccca3d` #69882 "Keep QSA cache layouts consistent across prefill and decode".
- `94e09ea8` #58449 "fused draft metadata updates for the QSA side cache".
- `12aa0b19` #70349 FP8 Q for QSA -- only with an fp8 KV cache, ours is bf16 (no-op).
- `67102646` #69735 QSA prefill via FlashInfer on Blackwell -- likely a no-op on SM110.

Window 2, 01.12 -> 05.12:
- `f10d8e4c` #71999 "Pass quant_config to the MTP **lm_head**" (05.12) -- we run
  `QWEN4EXP_MTP_DENSE_FP8=1`.
- `44693d51` #71242 QSA raw-key ring aligned to a power of two.
- `c1c04896` #71748 reject the FP8 QSA indexer cache below SM89 (no-op for us).
- `937ab383` #71659 add Qwen4 MoE (a new class; should not touch Flash-Next).
- `fb913c6e` #70979 move chat_params default merging into the renderer (05.12);
  tool-eval runs `temperature=0`, so unlikely.

Working hypothesis: the two lm_head quantization commits (#70214, #71999) interact
with the draft-head overlay (screened head + FP8 MTP/HC), so the model is not
"dumber", our quantization is applied on top of new upstream logic.

Verification plan:
1. Disable the overlay env features (`QWEN4EXP_LM_HEAD_SCREENED=0`,
   `QWEN4EXP_MTP_DENSE_FP8=0`, `QWEN4EXP_DRAFT_HEAD_FP8=0`, `QWEN4EXP_HC_FP8=0`)
   and run 3 trials.  ~93 means the overlay is the cause -> bisect the flags one by one
   (screened head first).
2. Otherwise bisect vLLM: rebuild on `203b1554d` (91.7) and on an intermediate
   commit between 1 and 5 December to bracket the regression.

### First bisect results (2026-12-11, night)

Fast harness: 6 failing scenarios (TC-06, TC-34, TC-42, TC-48, TC-58, TC-62)
run in 82 s, full set 69 scenarios in ~12 min.

| config | full Tool Eval |
|---|---:|
| production (draft-head overlay, flashinfer GDN) | 88 |
| production, GDN cutedsl | 86 |
| no draft-head overlay (stock model.py/mtp.py) | 90 |
| no overlay + revert #71999 (MTP lm_head quant_config) | 90 |
| no overlay + revert #71242 (QSA ring) | 86 |
| no overlay + revert #72079 (HC) | n/a -- the commit is not in our pin (no-op) |

- The draft-head overlay is not the cause: removing it moves 88 -> 90, inside
  the single-trial noise, and the 6-scenario subset is identical either way.
- #71999 and #71242 are not the cause (reverts give 90 / 86 vs the 90 control).
- #72079 landed after our pin, so the 82 measured for it was pure noise.
- GDN prefill backend matters for individual scenarios but not in aggregate
  (86 cutedsl vs 88 flashinfer on the full set).
- Remaining difference to the 93.3 baseline is therefore earlier: the 29 Nov
  stack was vLLM `f2f9edca` + **FlashInfer 0.7.4**, while the 1 Dec bump moved
  FlashInfer to 0.7.6.  A `vllm-thor:rc0` image (worktree `/tmp/opencode/rc0`
  at `5da4462`, `--rebuild-vllm --rebuild-flashinfer`) is building to test
  whether 93.3 reproduces.

The revert helper lives in `mods/qwen4-thor-revert-1205` (env flags
`THOR_REVERT_QSA_RING` / `THOR_REVERT_MTP_QUANT` / `THOR_REVERT_HC`, sha256-guarded,
no-op when the commit is absent).

## Benchmark-version trap (found 2026-12-11)

The historic numbers were produced with `uvx git+https://github.com/SeraphimSerapis/tool-eval-bench.git`,
i.e. whatever HEAD the repo had at the time: on 29 Nov that was **v3.1.0**
(released 19 Nov).  Later runs used the long-installed local binary
(`~/.local/share/uv/tools/tool-eval-bench`, package **2.0.3** from May/June),
without checking the version.

Same server, same scenario count (69 / 138 points), different tool version:

| stack | tool 2.0.3 | tool v3.1.0 |
|---|---:|---:|
| rc0 image (`vllm-thor:rc0`: vLLM `f2f9edca`, FlashInfer 0.7.4, tf 5.20.2) | 85 | **94** (130/138) |

So the "93.3 -> 88" regression was an artefact of comparing different
benchmark versions; the 29 Nov baseline reproduces at 94 on the old stack.

With the same v3.1.0 the current production stack (vLLM `f5a4f7dd2`
+ FlashInfer 0.7.6.post1, transformers 5.20.2) scores **93** (128/138)
against rc0's 94 -- parity within single-trial noise.  No regression.
All measurements taken with 2.0.3 (35B: 91/89/90, Flash-Next: 83/86/88) are
**not comparable** to the v3.1.x history and must be re-taken with a pinned
tool version.  From now on every command pins the version:
`uvx --from git+https://github.com/SeraphimSerapis/tool-eval-bench.git@v3.1.0 tool-eval-bench ...`
and the version is recorded next to the number.

## Flash-Next consistency after the fix (2026-12-11)

| probe | before canonical top-k | after (`THOR_DETERMINISTIC_SPARSE_TOPK=1`) |
|---|---|---|
| c1, short prompt, 3 runs | identical | identical |
| 11,103-token prompt, 3 runs | 2 distinct (one answered "800", two reasoned) | **3/3 identical** |
| batch 2 and 3, identical prompts | stable | stable |
| batch 4, identical prompts (6 waves) | 2 of 3 waves distinct | still distinct: 3 variants over 6 waves |
| batch 4, mixed companions | distinct across waves | still distinct |
| solo vs batch 4 | differ | differ |

The 11K fix is the same one that made the 35B reproducible; batch >= 4 stays
nondeterministic (GDN/GEMM batch-shape, upstream #73173).  Recipe now enables
the mod; cost measured on the 35B is ~3% decode.
