# Watchlist — tracked URLs (vLLM, forums, checkpoints)

Everything we keep an eye on for qwen3.8-flash-next on Jetson Thor, in one
place. Context and status commentary live in the root `README.md`
(Upstream Tracking) and `recipes/qwen38-flash-next-notes.md`. Update the
"as of" dates when you re-check.

Last full sweep: **2026-12-11 22:40 UTC** (main HEAD `566b244a`; release `v0.35.0` = `4cc0dd4cb`).

**Pin:** our image carries main@`f5a4f7dd2` (2026-12-05) with FlashInfer `v0.7.6.post1`.
The `v0.35.0` release tag (`4cc0dd4cb`) is cut from the 1 Dec line and does **not** contain
Qwen4 MoE (#71659, merged 4 Dec), so it cannot serve Qwen4-35B-A3B; our pin stays ahead of it.
`v0.34.1rc0` (`f2f9edca`, 24 Nov) was the previous baseline and is what the accuracy
comparison rebuilt.

## vLLM repo (vllm-project/vllm)

### Watchlist — open, load-bearing

| Ref | URL |
|-----|-----|
| #58815 host_file_gather (successor of #54129) | https://github.com/vllm-project/vllm/pull/58815 |
| #55122 persistent_topk deterministic select | https://github.com/vllm-project/vllm/pull/55122 |
| #54521 greedy nondeterminism near indexer_budget (**12-05**: reproduces on Qwen4-35B-A3B-FP8/SM90 too, onset at logprob index 2052 = the first row with >512 visible blocks; a canonical post-pass score-desc/block-id-asc is bit-identical to 131k at ~1% decode cost) | https://github.com/vllm-project/vllm/issues/54521 |
| #52532 Canonicalize Marlin MoE token order | https://github.com/vllm-project/vllm/pull/52532 |
| #56084 exclude SM110 from cooperative_topk | https://github.com/vllm-project/vllm/pull/56084 |
| #65054 GDN prefill on SM110: CuteDSL / FlashInfer kernels (**Thor**) | https://github.com/vllm-project/vllm/issues/65054 |
| #65642 Qwen4Exp hybrid cache spec plumbing (touches KV/mamba patches) | https://github.com/vllm-project/vllm/pull/65642 |
| #65836 Qwen4Exp MTP local argmax reduction | https://github.com/vllm-project/vllm/pull/65836 |
| #65859 pipeline parallelism for qwen3.8-flash-next | https://github.com/vllm-project/vllm/pull/65859 |
| #60909 pin long-lived host buffers at exact size (PLE/mmap) | https://github.com/vllm-project/vllm/pull/60909 |
| #55366 include SM110 in FA4 auto-selection (**Thor**) | https://github.com/vllm-project/vllm/pull/55366 |
| #61018 Qwen4Exp `compute_logits_local` for batch-sharded sampling | https://github.com/vllm-project/vllm/pull/61018 |
| #66101 NVFP4 draft LM-head validation beyond GB10 (Blackwell results) | https://github.com/vllm-project/vllm/pull/66101 |
| #67236 default NVFP4 draft lm_head for MTP on DGX Spark (SM121) | https://github.com/vllm-project/vllm/pull/67236 |
| #60967 size packed Mamba groups by the unpadded state (Qwen4Exp KV) | https://github.com/vllm-project/vllm/pull/60967 |
| #54948 `VLLM_FLASHINFER_MOE_FUSED_FINALIZE` for deterministic MoE finalize | https://github.com/vllm-project/vllm/pull/54948 |
| #61225 NVFP4 KV silent corruption (BLNHC) | https://github.com/vllm-project/vllm/issues/61225 |
| #64315 Qwen4Exp routed experts on DeepGEMM MegaMoE | https://github.com/vllm-project/vllm/pull/64315 |
| #54076 Mamba cache group block size for align-mode chunk splitting (our `patch_mamba_block_size.py`) | https://github.com/vllm-project/vllm/pull/54076 |
| #62383/#62409 Qwen4Exp prefill crossing 262,144 native boundary crashes; floor M-RoPE cache on served window | https://github.com/vllm-project/vllm/issues/62383 |
| #56088 qwen4_exp cannot serve DeepSpec DFlash/DSpark drafters (five blockers) | https://github.com/vllm-project/vllm/issues/56088 |
| #54912 widen the QSA raw-key ring instead of asserting divisibility | https://github.com/vllm-project/vllm/pull/54912 |
| #60843 host-pinned KV cache on integrated GPUs (**GB10/Thor**, NIXL/RDMA) | https://github.com/vllm-project/vllm/pull/60843 |
| #52244 hybrid GDN prefix-cache hits under MTP spec decoding | https://github.com/vllm-project/vllm/pull/52244 |
| #58449 fused draft metadata updates for the Qwen3.8 QSA side cache (MTP > 1) | https://github.com/vllm-project/vllm/pull/58449 |
| #55294 DFlash2 FP16 speculative decoding fast-fail | https://github.com/vllm-project/vllm/pull/55294 |
| #67044 deterministic sparse-indexer top-k set+order (`VLLM_DETERMINISTIC_SPARSE_TOPK`) | https://github.com/vllm-project/vllm/pull/67044 |
| #67347 share the Qwen4Exp disk_offload checkpoint row reader | https://github.com/vllm-project/vllm/pull/67347 |
| #67097 map safetensors read-only on integrated GPUs (UMA load memory, **Thor**) | https://github.com/vllm-project/vllm/pull/67097 |
| #67897 Context Aware Sparse LM Head for MTP (BF16 rows; upstream of the 389198 draft-head idea) | https://github.com/vllm-project/vllm/pull/67897 |
| #65338 align packed GDN decode with speculative recurrence | https://github.com/vllm-project/vllm/pull/65338 |
| #68205 DFlash2 drafter trained with speculators fails draft warmup (issue) | https://github.com/vllm-project/vllm/issues/68205 |
| #60566 screened lm_head (389198 item 4) | https://github.com/vllm-project/vllm/pull/60566 |
| #66464 PLE disk_offload batched O_DIRECT reader | https://github.com/vllm-project/vllm/pull/66464 |
| #66941 PLE disk_offload next-chunk prefetch | https://github.com/vllm-project/vllm/pull/66941 |
| #70457 SM100 skinny GEMM plan for the Qwen3.8 shared-expert gate (**closed unmerged** 11-28) | https://github.com/vllm-project/vllm/pull/70457 |
| #70215 online weight-only NVFP4 for the model's own lm_head (vs our FP8 head) | https://github.com/vllm-project/vllm/pull/70215 |
| #70255 tensor parallelism for the context-aware sparse draft head | https://github.com/vllm-project/vllm/pull/70255 |
| #70326 experimental Qwen4Exp prefill context parallelism | https://github.com/vllm-project/vllm/pull/70326 |
| #70183/#70182 hybrid block sized by the larger drafter page, not the lcm (our 832/848) | https://github.com/vllm-project/vllm/pull/70183 |
| #70303 D-Cut predecessor surprise in the online acceptance estimator | https://github.com/vllm-project/vllm/pull/70303 |
| #70439 barrier in the in-place MTP draft-input shift kernels (MTP correctness) | https://github.com/vllm-project/vllm/pull/70439 |
| #70995 FlashInfer GDN prefill on SM110 (`--gdn-prefill-backend flashinfer`; needs FlashInfer 0.7.6 via #70075) | https://github.com/vllm-project/vllm/pull/70995 |
| #70886 poll AsyncOutput's copy event on Jetson Thor (blocking event delivers each streamed token a decode step late; TTFT 179 -> 112 ms with torch 2.16) | https://github.com/vllm-project/vllm/pull/70886 |
| #71075 slice spec-prefix mixed GDN batches for the fused MTP decode (+11.7%/+4.1% mixed-batch throughput on Qwen3.8-Flash-Next-FP8 TP4 + MTP-3, GDN layers 1.23-1.25x) | https://github.com/vllm-project/vllm/pull/71075 |
| #72272 MRV2/PCP: multi-module MTP speculative decoding | https://github.com/vllm-project/vllm/pull/72272 |
| #72244 recipe: Qwen4-35B-A3B on RTX 5090 (NVFP4, 498K context, tool calls) | https://github.com/vllm-project/vllm/pull/72244 |
| #72239 `--moe-backend b12x` crashes at startup on NVFP4 models with unquantized MTP (watch if we ever try b12x) | https://github.com/vllm-project/vllm/issues/72239 |
| #73057 CuTe-DSL skinny GEMM on SM80 + Qwen4-35B-A3B plans (SM80 only, but the 35B GEMM path is being tuned upstream) | https://github.com/vllm-project/vllm/pull/73057 |
| #72846 [Spec Decode][Qwen4Exp] avoid temporary MTP vocab allocations (touches nvidia/model.py + mtp.py -- re-merge our draft-head files on the next bump) | https://github.com/vllm-project/vllm/pull/72846 |
| #72364 [Qwen4Exp] auxiliary hidden states for DSpark/DFlash (we already ported the model.py hunk into `qwen4-thor-dflash`; drop the mod once merged) | https://github.com/vllm-project/vllm/pull/72364 |
| #72364 `[Model][SpecDecode] Enable auxiliary hidden states and DSpark/DFlash speculative decoding for Qwen4` (the drafter behind Mjolnir's 35B records; the one lever that could move Flash-Next decode a lot) | https://github.com/vllm-project/vllm/pull/72364 |
| #71326 adaptive verification for Qwen3.8-Flash-Next (+29% throughput at c=64, +20% at c=128 with MTP K=4; AV is rejected today because the PLE short-conv and QSA indexer assume uniform decode query lengths) | https://github.com/vllm-project/vllm/pull/71326 |
| #71343 fix `top_k_per_row_decode` row ends for (B, 1) seq_lens under MTP | https://github.com/vllm-project/vllm/pull/71343 |
| #71026 Qwen3.8-27B (qwen3_5, hybrid GDN) greedy decode emits constant repeated garbage (other model, same family - watch for a hybrid-GDN determinism root cause) | https://github.com/vllm-project/vllm/issues/71026 |
| #70730 FP4-Local + MTP + 2 requests segfaults in cudaGraphLaunch (sm120, b12x MoE, 0.34.0; one request works, no-MTP works) | https://github.com/vllm-project/vllm/issues/70730 |
| #68711 RFC: top-level `--lm-head-config` for draft + verify lm_head | https://github.com/vllm-project/vllm/pull/68711 |
| #68440 fold the PLE short-conv state into a GDN KV cache group (>99% padded blocks) | https://github.com/vllm-project/vllm/pull/68440 |

### FlashInfer

v0.7.6 (2026-11-25) is what vLLM main pins and what we build; `v0.7.6.post1`
(2026-12-04), `v0.7.7rc1` (2026-12-03), `v0.7.7rc2` (2026-12-07),
`v0.7.8rc1` and `v0.7.8rc2` (2026-12-10) are out but vLLM has not moved.
Our flashinfer-side mod anchors (the two CuTe DSL MoE files) verified on the
0.7.6 tree, and the SM110 GDN prefill kernel from 0.7.6 is what the
`qwen4-thor-gdn-flashinfer` mod uses.  Keep the AOT provider in step:
`FLASHINFER_VERSION` in the Dockerfile must equal REFS[flashinfer].
flashinfer#4670 (SM110 MoE cluster shapes its dispatch rejects) is still open.

### Upstream perf work to pick up at the next pin bump

| Ref | URL |
|-----|-----|
| #60068 MTP confidence stop, max depth + fallback (**stalled**: no movement since 11-12, last commit 10-12, 0 reviews, still dirty on 11-28; it gates on SM121 and disables the stop at >1 request, so a port would need our own SM110 widening + measurements) | https://github.com/vllm-project/vllm/pull/60068 |
| #59740 context-aware sparse draft LM head | https://github.com/vllm-project/vllm/pull/59740 |
| #58863 RecoverSSM (GDN + PLE short conv) | https://github.com/vllm-project/vllm/pull/58863 |
| #64199 NVFP4 main KV for QSA via FlashInfer | https://github.com/vllm-project/vllm/pull/64199 |
| #64161 Mamba align sub-block advance | https://github.com/vllm-project/vllm/pull/64161 |
| #60234 pipeline parallelism for Qwen4Exp PLE + MTP | https://github.com/vllm-project/vllm/pull/60234 |
| #56273 packed NVFP4 PLE embeddings | https://github.com/vllm-project/vllm/pull/56273 |

### Merged — historical anchors (in our pins already)

| Ref | Merged | URL |
|-----|--------|-----|
| #53896 Support Qwen3.8-Flash-Next | 2026-08-31 | https://github.com/vllm-project/vllm/pull/53896 |
| #55375 fused PLE conv strides | 2026-09-05 | https://github.com/vllm-project/vllm/pull/55375 |
| #55309 PLE residual + QSA gate fuse | 2026-09-14 | https://github.com/vllm-project/vllm/pull/55309 |
| #55557 FP8 e4m3 main KV on QSA | 2026-09-16 | https://github.com/vllm-project/vllm/pull/55557 |
| #55390 MTP draft group annotation | 2026-09-22 | https://github.com/vllm-project/vllm/pull/55390 |
| #59973 quantized draft lm_head (65 536-row) | 2026-10-15 | https://github.com/vllm-project/vllm/pull/59973 |
| #59853 drop 4x M-RoPE headroom | 2026-10-10 | https://github.com/vllm-project/vllm/pull/59853 |
| #56322 Sequence Parallelism | 2026-10-12 | https://github.com/vllm-project/vllm/pull/56322 |
| #59958 PLE disk offload (`--engram-config disk_offload`) | 2026-10-30 | https://github.com/vllm-project/vllm/pull/59958 |
| #64110 Qwen4Exp: drop FlashAttention dep, QSA naming | 2026-10-30 | https://github.com/vllm-project/vllm/pull/64110 |
| #59645 cooperative TopK exact on candidate overflow | 2026-10-20 | https://github.com/vllm-project/vllm/pull/59645 |
| #62936 persistent TopK exact on candidate overflow | 2026-10-26 | https://github.com/vllm-project/vllm/pull/62936 |
| #60490 QSA indexer prefill workspace | 2026-10-27 | https://github.com/vllm-project/vllm/pull/60490 |
| #60234 pipeline parallelism for Qwen4Exp PLE + MTP | 2026-10-27 | https://github.com/vllm-project/vllm/pull/60234 |
| #56273 packed NVFP4 PLE embeddings | 2026-10-14 | https://github.com/vllm-project/vllm/pull/56273 |
| #60618 QSA fused scoring+top-k prefill kernel (no logits matrix) | 2026-10-31 | https://github.com/vllm-project/vllm/pull/60618 |
| #64820 Qwen4Exp HC/PLE gate row offsets in int64 | 2026-10-31 | https://github.com/vllm-project/vllm/pull/64820 |
| #56102 cooperative top-k dispatch on SM110 | 2026-11-03 | https://github.com/vllm-project/vllm/pull/56102 |
| #65050 CuteDSL GDN prefill on SM110 | 2026-11-03 | https://github.com/vllm-project/vllm/pull/65050 |
| #64312 CSF-compressed NVFP4 block scales (ModelOpt) | 2026-11-03 | https://github.com/vllm-project/vllm/pull/64312 |
| #62275 disable CUTLASS FP4 MoE on sm_110 | 2026-11-03 | https://github.com/vllm-project/vllm/pull/62275 |
| #65692 Qwen4Exp PLE shard copy via copy_weight_ | 2026-11-05 | https://github.com/vllm-project/vllm/pull/65692 |
| #65413 size extensible KV cache from UMA-corrected free memory | 2026-11-03 | https://github.com/vllm-project/vllm/pull/65413 |
| #65619 share QSA top-k buffer across layers | 2026-11-04 | https://github.com/vllm-project/vllm/pull/65619 |
| #64182 AWQ/GPTQ Marlin cache restarts | 2026-11-04 | https://github.com/vllm-project/vllm/pull/64182 |
| #64059 DFlash FULL-graph acceptance fix | 2026-11-04 | https://github.com/vllm-project/vllm/pull/64059 |
| #60989 MRV2 AR speculator CUDA graph for draft model | 2026-11-03 | https://github.com/vllm-project/vllm/pull/60989 |
| #65930 upgrade FlashInfer to 0.7.3 | 2026-11-06 | https://github.com/vllm-project/vllm/pull/65930 |
| #67042 upgrade FlashInfer to 0.7.4 | 2026-11-12 | https://github.com/vllm-project/vllm/pull/67042 |
| #64765 use b12x package shipped with flashinfer-python | 2026-11-12 | https://github.com/vllm-project/vllm/pull/64765 |
| #65077 FP8 activations for Humming linear on SM100/SM110 | 2026-11-11 | https://github.com/vllm-project/vllm/pull/65077 |
| #63432 nested-config/YaRN drafts stay within max_position | 2026-11-10 | https://github.com/vllm-project/vllm/pull/63432 |
| #58094 propagate rope hf_overrides to MTP draft | 2026-11-09 | https://github.com/vllm-project/vllm/pull/58094 |
| #67741 QSA top-k default to FlashInfer gvr_2 on SM100 | 2026-11-17 | https://github.com/vllm-project/vllm/pull/67741 |
| #64109 DFlash/DSpark SW drafter KV tail only | 2026-11-17 | https://github.com/vllm-project/vllm/pull/64109 |
| #67724 device-generic streams/events in D2H copy path | 2026-11-17 | https://github.com/vllm-project/vllm/pull/67724 |
| #68154 Qwen4Exp HC up+gate mix raster (N-fastest) | 2026-11-18 | https://github.com/vllm-project/vllm/pull/68154 |
| #67053 retain Mamba decode-crossed boundary states | 2026-11-18 | https://github.com/vllm-project/vllm/pull/67053 |
| #66784 merged-linear padding for Qwen4Exp / Kimi KDA | 2026-11-13 | https://github.com/vllm-project/vllm/pull/66784 |
| #62800 KV cache pages for hybrid models with draft layers | 2026-11-13 | https://github.com/vllm-project/vllm/pull/62800 |
| #67485 release warmup KV blocks (startup OOM) | 2026-11-13 | https://github.com/vllm-project/vllm/pull/67485 |
| #64753 keep NVFP4 expert scales CSF-compressed with B12X | 2026-11-14 | https://github.com/vllm-project/vllm/pull/64753 |
| #61815 online per-channel FP8 lm_head | 2026-11-13 | https://github.com/vllm-project/vllm/pull/61815 |
| #65186 GDN prefill checkpoint export via per-sequence buffers | 2026-11-17 | https://github.com/vllm-project/vllm/pull/65186 |
| #67006 online weight-only NVFP4 for dense linear | 2026-11-16 | https://github.com/vllm-project/vllm/pull/67006 |
| #67094 Spec Decode: DSpine support | 2026-11-16 | https://github.com/vllm-project/vllm/pull/67094 |
| #65802 direct reload of online-quantized modules | 2026-11-16 | https://github.com/vllm-project/vllm/pull/65802 |
| #67571 cap dummy-run requests by draft slots | 2026-11-16 | https://github.com/vllm-project/vllm/pull/67571 |
| #67315 monokernel + latency-specialized decode switch | 2026-11-16 | https://github.com/vllm-project/vllm/pull/67315 |
| #64509 Qwen3.5 fused norm+quant / gate+quant | 2026-10-30 | https://github.com/vllm-project/vllm/pull/64509 |
| #59209 HiSparse for QSA | 2026-11-19 | https://github.com/vllm-project/vllm/pull/59209 |
| #68684 share FP8 PLE tables over NVLink and RDMA | 2026-11-23 | https://github.com/vllm-project/vllm/pull/68684 |
| #70349 FP8 Q for QSA attention under an FP8 KV cache (only relevant if we ever go FP8 KV) | 2026-11-28 | https://github.com/vllm-project/vllm/pull/70349 |
| #71343 row ends of `top_k_per_row_decode` for (B, 1) seq_lens under MTP | 2026-12-02 | https://github.com/vllm-project/vllm/pull/71343 |
| #58449 fused draft metadata updates for the QSA side cache (removes the "rebuilding attention metadata eagerly" draft path; win only after a bump past f2f9edca) | 2026-11-30 | https://github.com/vllm-project/vllm/pull/58449 |
| #69065 GDN fused CUDA MTP decode for 16-bit state (up to +5.3% decode on Qwen3.8-Flash-Next) | 2026-11-21 | https://github.com/vllm-project/vllm/pull/69065 |
| #64163 sorted fused-MoE path on integrated GPUs (UMA; Triton path only, not our CuTeDSL MoE) | 2026-11-24 | https://github.com/vllm-project/vllm/pull/64163 |
| #62847 stage CPU-offloaded PLE rows when UVA is unavailable (cpu_offload, not our disk_offload) | 2026-11-25 | https://github.com/vllm-project/vllm/pull/62847 |
| #72087 NVFP4 KV cache for QSA on SM11x-12x (a third KV option next to bf16/fp8 for our SM110; measure accuracy like we did fp8) | 2026-12-06 | https://github.com/vllm-project/vllm/pull/72087 |
| #72187 SM90 TP=1 skinny GEMM plans (SM90 only, not Thor) | 2026-12-06 | https://github.com/vllm-project/vllm/pull/72187 |
| #71876/#71869 SM100/SM120 decode `hc_down_silu` and lm_head padding (SM110 not covered) | 2026-12-06 | https://github.com/vllm-project/vllm/pull/71876 |
| #70960 apply backend `customize_spec` to hybrid MLA page sizing (check page size on the next bump) | 2026-12-07 | https://github.com/vllm-project/vllm/pull/70960 |

Quick status check (one line per ref):

```bash
for n in 58815 55122 54521 52532 56084 54076 62383 56088 54912 60843 52244 58449 55294 64315 65054 60967 54948 65642 65836 65859 60909 60068 59740 58863 64199 67044 66464 66941 67347 67097 67897 65338 60566; do
  gh api repos/vllm-project/vllm/pulls/$n --jq '"\(.number) \(.state) merged=\(.merged) upd=\(.updated_at[0:10]) \(.title[0:60])"'
done
```

## NVIDIA developer forums (forums.developer.nvidia.com)

⚠️ Almost all qwen3.8-flash-next forum activity lives in the **DGX Spark / GB10
category (GB20B GPU, sm_121)** — a cousin of **Jetson Thor (GB10B GPU, T5000
SoM; compute capability 10.1 under CUDA 12.x, renumbered to 11.0 in CUDA 13;
binary flavor `sm_110a`)**: same 128 GB unified memory class, but a different
die, driver stack (DGX OS vs JetPack) and binaries. Techniques and configs
transfer conceptually; kernels and images do not. Thor-specific items are
marked. (Naming tripwire: marketing "GB10 Superchip" = the Spark SoC, whose
GPU die is GB20B; Thor's die is GB10B — see meson `cuda.py` history.)

| Thread | Topic | Scope |
|--------|-------|-------|
| [383269](https://forums.developer.nvidia.com/t/qwen3-8-flash-next-at-46-7-tok-s-on-jetson-agx-thor/383269) | **Jetson AGX Thor recipe (GB10B, sm_110a; 46.7 t/s, +34%): NVFP4 + dense-FP8 hybrid, BF16 KV, MTP=3; kv-cache-memory-bytes lesson** | **Thor** ✅ |
| [385694](https://forums.developer.nvidia.com/t/jetson-thor-shutdown-reboot-during-heavy-llm-workloads/385694) | **Jetson Thor shutdown/reboot during heavy prefill (3.3 V rail drop; 90 W mode mitigates; NVIDIA asks about official 19 V PSU)** | **Thor** ✅ |
| [387384](https://forums.developer.nvidia.com/t/nvidia-qwen3-8-flash-next-nvfp4-dflash2-on-a-single-dgx-spark-57-tok-s/387384) | NVIDIA NVFP4 + **DFlash2** on one Spark (~57 t/s), NVMe-backed PLE mmap; repo `roozich/Qwen3.8-Flash-Spark` | GB10 |
| [388057](https://forums.developer.nvidia.com/t/qwen3-8-on-one-dgx-spark-400-task-follow-up-on-low-thinking-parallel-reasoning-and-thinking-budgets/388057) | 400-task study: Flash-Next low-thinking 384/400 @1.72 min/correct; 32K budget 387 @2.99; deep 364 @4.00 (TensorFold 0.6.0) | GB10 |
| [388583](https://forums.developer.nvidia.com/t/qwen3-8-flash-next-chat-template-got-updated/388583) | Qwen commit `df589464`: response template + generation tags; `chat_template.jinja` unchanged, duplicate removed from tokenizer_config | both |
| [389131](https://forums.developer.nvidia.com/t/dgx-spark-gb10-cdmm-driver-mode-stalls-weight-loading-at-22-mb-s-nvreg-coherentgpumemorymode-numa-fixes-it/389131) | **CDMM `driver` mode stalls weight loading at ~22 MB/s**; `NVreg_CoherentGPUMemoryMode=numa` + reboot fixes it (21.9 GB in 50 s; startup 48 min → 6 min).  11-26 follow-up: the default safetensors loader is the naive part, not the drive (886 MB/s was a bad measurement); InstantTensor is the suggested loader | GB10/Thor (UMA) |
| [389198](https://forums.developer.nvidia.com/t/qwen3-8-flash-next-at-64-5-tok-s-on-jetson-agx-thor-with-nvidias-official-nvfp4-and-fp4-local-checkpoints/389198) | **Thor: official NVFP4 / FP4-Local + online FP8 side layers; FP4-Local 64.5 C1 / 83.7 C2 / 125.8 C4; +38% over 46.7 recipe**; PLE NVMe + 0.5 GiB GPU row cache, MTP=3, 47K draft vocab, FP8 draft head, screened lm_head | **Thor** ✅ |
| [389216](https://forums.developer.nvidia.com/t/mjolnir-a-community-open-project-for-llm-serving-on-jetson-thor-1-21x-decode-kernel-fp6-kv-mtp-6-68-decode/389216) | **Mjolnir**: sm_110 CuTe DSL decode kernel, 6-bit e2m3 KV, vLLM backend, MTP=6; vLLM 0.34.0 patch set landed 11-17 (CuTeDSL MoE gate, QSA `MJOLNIR_ATTN_QSA`, FA4 hd256 1CTA) | **Thor** ✅ |
| [390192](https://forums.developer.nvidia.com/t/mjolnir-2026-11-25-inkling-2-mini-on-jetson-thor-41-tok-s-decode-131k-ctx-26-vs-stock-vllm/390192) | Mjolnir release 2026.11.25: Inkling-2-Mini on Thor, ~41 tok/s @131K (+26% vs stock), built on a **vLLM 0.35.0rc0 nightly ported to sm_110** (22 vLLM + 2 FlashInfer patches) | **Thor** ✅ |
| [389783](https://forums.developer.nvidia.com/t/inkling-2-mini-on-jetson-agx-thor-with-vllm-50-53-tok-s-524k-context-recipe/389783) | Inkling-2-Mini on Thor with vLLM: 50-53 tok/s with DSpark, 3.6K tok/s prefill, 524k context; upstream #69167 (SM110 kernel build) + #69169 (Thor recipe) | **Thor** ✅ |
| [389731](https://forums.developer.nvidia.com/t/qwen3-8-flash-next-at-101-tok-s-on-one-dgx-spark-with-image-input-hibana-fast-docker-compose/389731) | **Hibana fast on one Spark: 101 tok/s prose / 133 code, 253 tok/s at 4 requests — 2.2x the NVFP4+MTP vLLM recipe**; Cornell's Hibana engine via docker compose, image input added; still the most active thread (48 posts, last 2026-12-04). Non-vLLM, binaries GB10-only | GB10 |
| [390968](https://forums.developer.nvidia.com/t/jetson-agx-thor-project-batch-size-aware-dflash2-verification-in-sglang/390968) | AX Engine (SGLang add-on) on Thor: **batch-size-aware DFlash2 verification** — 32 candidate nodes per request up to a batch of four, 16 from five requests; +8.3%/+8.0% mean request time at 8 clients on two Thor boxes. **Keep for our multi-agent case**: several concurrent agent sessions is exactly the batch regime where per-request verification must shrink; in-tree lever is `num_speculative_tokens_per_batch_size`, upstream path #71326 | **Thor** ✅ |
| [389832](https://forums.developer.nvidia.com/t/99-tok-s-native-windows-arm64-inference-on-rtx-spark-qwen3-8-flash-next-fp4-recipe/389832) | ~99 tok/s FP4 inference on Windows ARM64 (RTX Spark), native build — another non-vLLM datapoint for the same silicon class | GB10 |
| [389794](https://forums.developer.nvidia.com/t/first-successful-basalt-qwen3-8-flash-next-moe-run-on-dgx-spark-24-576-experts-fully/389794) | First Basalt + Qwen3.8-Flash-Next (MoE) run on one Spark, 24,576 experts; 11-24 second field report from a Gigabyte AI TOP ATOM (128 GB UMA) | GB10 |
| [390495](https://forums.developer.nvidia.com/t/some-help-with-qwen38-flash-next-infernix-ignoring-tools-skills-and-not-playing-ball-with-hermes/390495) | Qwen3.8-Flash-Next on Infernix ignores skills/tools and "yolo's it", while an OpenAI cloud model behaves; 12-01 follow-up: `qwen3.8 flash nvfp4` in TensorFold "doing similar things and overall feeling dumb" — quality warning for aggressively cut builds | GB10 |
| [390490](https://forums.developer.nvidia.com/t/introducing-flux-engine-v1-0-3-native-rust-blackwell-cuda-ptx-inference-engine-atlas/390490) | Flux Engine v1.0.3, native Rust + Blackwell CUDA/PTX (non-vLLM datapoint) | GB10 |
| [389643](https://forums.developer.nvidia.com/t/emerald-basalt-llm-engine-prebuilt-for-the-rtx-spark-n1x-windows-on-arm-compute-capability/389643) | Emerald/Basalt prebuilt for the RTX Spark N1X (Windows on Arm) | GB10 |
| [389745](https://forums.developer.nvidia.com/t/inkling-2-mini/389745) | Inkling 2 Mini on Spark/Thor, active 11-21..11-28 (parallel to 389783 / 390192) | GB10/Thor |
| [389555](https://forums.developer.nvidia.com/t/gb10-copying-a-private-mmap-to-the-gpu-doubles-host-memory/389555) | **Copying a `MAP_PRIVATE` safetensors mmap to the GPU doubles host memory** on UMA (every touched page becomes private anon and stays while the mapping is open); pairs with PR #67097 | GB10/Thor (UMA) |
| [388605](https://forums.developer.nvidia.com/t/dgx-spark-recurring-xid-13-fecs-ucode-fatal-error-system-freeze-correlates-with-electron-app/388605) | GB10: recurring Xid 13 freeze correlated with an Electron GPU app; 12 days stable after closing Abacus (Nov 5–18) | GB10 (operational) |
| [387486](https://forums.developer.nvidia.com/t/nvidia-spark-local-inference-serving-guides-for-single-and-dual-dgx-spark/387486) | flare-spark serving guides (NVIDIA `spark-local-inference`, single/dual Spark) | GB10 |
| [381228](https://forums.developer.nvidia.com/t/qwen3-8-flash-next/381228) | Main DGX Spark thread (300+ posts; indexer_budget, HashK, quant wars) | GB10 |
| [385463](https://forums.developer.nvidia.com/t/six-weeks-optimizing-qwen3-8-flash-next-on-one-dgx-spark-67-5-tok-s-median-decode-80-on-structured-work-reproducible-recipe-with-raw-data/385463) | Six-weeks recipe: 69.3 median / 91.9 @6 streams, 14-patch build — the reference stack | GB10 |
| [382733](https://forums.developer.nvidia.com/t/up-to-70tok-s-qwen3-8-flash-next-int4-autoround/382733) | Int4-AutoRound, ~70 t/s (300+ posts, very active) | GB10 |
| [384765](https://forums.developer.nvidia.com/t/velogb10-v0-7-0-release-qwen3-8-flash-next-tp-2-186-tok-sec-single-at-137-tok-sec-on-code/384765) | veloGB10 engine releases (TP=2 @ 186 t/s, single 137) — **GB10-only engine (sm_121); ideas portable, binaries not** | GB10 |
| [383781](https://forums.developer.nvidia.com/t/athenas-engine-deepseek-and-qwen3-8-next-1-126-tokens-s-prefill-32-tokens-s-decode-256k-ctx-on-1dgx-spark/383781) | Athena's Engine (1126 t/s prefill flat to 256k) | GB10 |
| [382476](https://forums.developer.nvidia.com/t/qwen3-8-flash-next-on-1-2-and-4-dgx-sparks-with-nvidias-official-nvfp4-quant-64-tok-s-peak-single-stream/382476) | 1/2/4 Sparks NVFP4 (tonyd2wild, staged-PLE/MTP/FP8-KV foundation) | GB10 |
| [382073](https://forums.developer.nvidia.com/t/qwen3-8-flash-next-reaches-1-023-9-tok-s-prefill-on-a-single-dgx-spark-gb10/382073) | 1023.9 t/s prefill write-up (llama.cpp, path-topology method) | GB10 |
| [382697](https://forums.developer.nvidia.com/t/qwen3-8-flash-next-glm-5-3-flash-deepseek-v4-flash-on-2x-dgx-spark-prefill-ttft-swe-bench-pro/382697) | Qwen vs GLM-5.3 vs DeepSeek-V4 comparison | GB10 |
| [382522](https://forums.developer.nvidia.com/t/which-single-spark-qwen3-8-flash-next-thread-is-the-best/382522) | Roundup of single-Spark recipes | GB10 |
| [381413](https://forums.developer.nvidia.com/t/qwen3-8-flash-next-176b-now-available/381413) | NVIDIA NIM launch announcement (day-0 stacks) | both |
| [381337](https://forums.developer.nvidia.com/t/qwen-3-8-flash-next/381337) | DGX Spark projects thread | GB10 |

Useful non-thread URLs:

- Jetson AI Lab official Thor tutorial: https://www.jetson-ai-lab.com/models/qwen3-8-flash-next/ — **Thor** ✅
- Forum search API for sweeps: `https://forums.developer.nvidia.com/search.json?q=<query>`

## Qwen4-35B-A3B (new model family, released 2026-12-04)

Different architecture from Flash-Next (`Qwen4MoeForConditionalGeneration`,
`model_type=qwen4_moe_text`): 40 layers, hidden 2048, **256 experts with 8
routed + 1 shared** (moe_intermediate 512), 1,048,576 native context, plus the
PLE n-gram table (~20B) and an MTP drafter (~2B); ~57B total / 3B active.

| Ref | What |
|---|---|
| https://huggingface.co/Qwen/Qwen4-35B-A3B | official BF16 (2026-12-04) |
| https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 | official FP8 (2026-12-04) |
| https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4 | NVFP4 checkpoint used by Mjolnir (`7d83fac`); 43.7 GiB, 11 shards at the repo root |
| https://huggingface.co/Pilcothink/Qwen4-35B-A3B-int4-AutoRound | Intel AutoRound W4A16 gs128: weights 72.69 -> **21.85 GB** (N-gram table excluded), prefill 1858 -> **3750 tok/s** on one Spark (thread 391253) |
| #71659 | `[Model] Add Qwen4 MoE` **merged 2026-12-04**: registers `Qwen4MoeForConditionalGeneration` in the `qwen4_exp` package. Our `203b1554d` pin predates it |
| https://github.com/GoBrrr-ai/mjolnir/pull/92 | Thor recipes `FP8_SFP8_DFLASH2_FG` / `NVFP4_SFP8_DFLASH2_FG` on a 0.35 base (DFlash2 K=7, adaptive verify, full decode graphs, PLE on GPU) + four qwen4_exp fixes |
| [391169](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-on-thor-75-tok-s-c1-200-tok-s-at-c4/391169) | **Thor numbers, FP8 / NVFP4: c1 65.2 / 74.9, c1@32K 69.5 / 83.7, c4 total 159.4 / 197.7 tok/s; prefill 2K 4.1K / 5.5K tok/s; KV at 0.80 2.2M / 3.0M tokens; Tool Eval 92.8 / 92.0, hard 82.1 / 80.4** |
| [391093](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-fp8-is-live/391093) | architecture summary + `docker pull vllm/vllm-openai:qwen4` |
| [391154](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-in-one-click-on-a-spark-136-7-tok-s-on-math-106-5-on-code-the-full-1m-con/391154) | Spark/SGLang route: math 136.7, code 106.5, prose 50.5 tok/s, c16 220 tok/s, 24 agents 107 tok/s total |
| [388002](https://forums.developer.nvidia.com/t/qwen4/388002) | running "Qwen4" thread (75 posts, active 12-07): RoPE-scaling debate -- a 1M vs 512K configured window changes quality at the same token count; mxfp4/mxfp8 safetensors quants reported better than GGUF |
| [391253](https://forums.developer.nvidia.com/t/lets-optimize-qwen4-35b-a3b-on-a-single-dgx-spark/391253) | INT4-AutoRound optimization on one Spark: 21.85 GB weights, prefill 3750 tok/s, repo `gpdev-Pilcothink/DGX_Spark_vllm_Dockerfile` (0.34/Qwen4-35B-A3B); active 12-07 (19 posts): **dflash=3 loops in a session, restoring the spec-token count to the trained 8 steadies the reasoning at some acceptance cost** -- read before any DFlash work on ours |
| [391684](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-on-one-dgx-spark-354-tok-s-at-c10-106-tok-s-100k-with-anti-loop-sampling-on-stock-vllm-image-dflash2-rust-frontend/391684) | 35B NVFP4 on Spark, 354 tok/s c10, 106 @100K, on the Rust frontend + DFlash2 K=7. **Measured on Thor: the Rust frontend is only +2-5% (FP8 c8 205.7 vs 201.2, c12 267 vs 256, c16 199.9 vs 189.8) and it puts the final answer into `reasoning` with `content: null`** (use `enable_thinking: false` to work around, or the Python frontend). Their extra settings: `--block-size 2304` for the QSA ring, anti-loop sampling via `--override-generation-config`. A reply links `jtoberling/qwen4recipes` (2026-12-09_Qwen4_RadixArk_fast) |
| [391396](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-at-149-tok-s-on-one-dgx-spark-new-fast-mode-hibana-3-bit-experts/391396) | Hibana v1.7.0 "fast mode": 3-bit GPTQ experts + DFlash2 -> 149 tok/s single request (code 204, prose 129), 234 at c4; their plain vLLM mode stays 103 single / 288 at c8 (non-vLLM engine) |
| [391709](https://forums.developer.nvidia.com/t/emerald-v0-5-0-on-rtx-spark-n1x-sm_121a-25-32-faster-qwen4-35b-a3b-nvfp4-decode-7-346-tok-s-prefill-with-zero-quality-loss/391709) | Emerald v0.5.0 (Windows-on-Arm, Basalt engine, sm_121a): +25-32% decode, 7,346 tok/s prefill (non-vLLM) |
| [391749](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-1-bit-vq-21-26-gib-4-87-103-tok-s-on-dgx-spark/391749) | 1-bit VQ checkpoint: 21.26 GiB (4.87x smaller), 103 tok/s on Spark; quality unverified |
| [391368](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-on-a-single-dgx-spark-100-2-tok-s-c1-284-2-c10-85-0-100k/391368) | 35B on one Spark, "3-patch Python recipe, zero custom CUDA": 100.2 tok/s c1, 284.2 c10, 85.0 @100K, prefill 5,842, 2.65M FP8 KV at 0.0247 KLD vs BF16; repo `Djordje-Stojanovic/dgx-spark-inferencetune` (also an eugr `spark-vllm-docker` recipe) -- the closest reference for the same UMA/Thor tricks |
| [391329](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-single-dgx-spark-nvfp4-fp8-hybrid-with-mtp-86-tok-s-single-stream-12-sequences-at-262k-context/391329) | 35B "GB10Hybrid" checkpoint `ChironCourseworks/Qwen4-35B-A3B-GB10Hybrid`: 61.4 GiB (vs 105.8 BF16), 86 tok/s single stream, 12 sequences x 262K, 0.60 gpu_mem, MTP-2, plain `docker run` on `vllm/vllm-openai:qwen4` |
| [391279](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-nvfp4-rust-engine-prefill-128k-261k-4-015-3-814-tok-s/391279) | Qwen4-35B-A3B-NVFP4 in a Rust engine: prefill 4,015 tok/s at 128k and 3,814 at 261k context (non-vLLM; the prefill ceiling on this silicon) |
| [391203](https://forums.developer.nvidia.com/t/howto-qwen4-35b-a3b-on-dgx-spark-with-nvfp4-kv-cache-1m-context-and-mtp-sm121a-workaround-for-vllm/391203) | HOWTO NVFP4 KV + 1M context + MTP on GB10: patched FlashInfer CAKE QSA NVFP4 arch registry for SM121a (0.7.6); the same registry trick would be needed for SM110 |
| [391223](https://forums.developer.nvidia.com/t/release-emerald-v0-4-0-qwen4-35b-a3b-at-213-tok-s-solo-386-tok-s-4-slot/391223) | Emerald v0.4.0: Qwen4-35B-A3B 213 tok/s solo / 386 tok/s at 4 slots (non-vLLM) |
| #72149 | `Qwen4-35B-A3B-FP8` drops `reasoning_tokens` to 0 and loops on tool calls with `reasoning_effort` low/high (clean with none); needs `qwen4` reasoning/tool parsers |

For our multi-agent case this is the interesting one: at the same 0.80 share
it holds **3.0M KV tokens** (NVFP4) against our 361K, and c4 is ~198 tok/s.

## Community repos (recipes and engines)

| Repo | What | Scope |
|------|------|-------|
| https://github.com/GoBrrr-ai/mjolnir | **Thor**: CuTe DSL decode kernel + patched vLLM; main now carries `configs/nvidia/Qwen3.8-Flash-Next` (NVFP4_SFP8 + `kv_scales`) and the `qwen4exp` modules (PLE slot pool, draft head, screened head, HC FP8).  PR #81 (the FP4-Local recipes) closed unmerged 11-22; the 0.35 nightly line landed via #85 | **Thor** ✅ |
| https://github.com/pastoriomarco/NemoClaw-Thor | Thor reference overlays and docs behind thread 389198; last commit 11-16 (`a3b9020`) | **Thor** ✅ |
| https://github.com/salient-data/qwen38-next-dgx-recipe | Best reproducible vLLM recipe (14 patches, 69.3 median) | GB10 |
| https://github.com/blazux/qwen3.8-Flash-DGX | Original single-Spark vLLM + PLE mmap skeleton (our patch lineage) | GB10 |
| https://github.com/tonyd2wild/Qwen3.8-Flash-Next-NVFP4-DGX-Spark | staged-PLE / reduced-vocab MTP / FP8-KV foundation | GB10 |
| https://github.com/mouwp2026/qwen3.8-flash-next-gx10-mtp-hashk | HashK R=4 in-RAM PLE runtime port (2.3 ms/op gather) | GB10 (GX10) |
| https://github.com/Yuepixel/tensorfold-qwen38-exl3-lookup | TensorFold EXL3, 2.4x prefill + prompt-lookup drafter | GB10 |
| https://github.com/xangel82/Athena-Engine | Athena engine (1126 t/s prefill) | GB10 |
| https://github.com/roozich/Qwen3.8-Flash-Spark | NVIDIA NVFP4 + DFlash2 recipe, NVMe PLE mmap (~57 t/s single Spark) | GB10 |
| https://github.com/NautilusWu/qwen3.8_study | 7-part 400-task study: thinking budgets, parallel branches, reasoning loops | GB10 |

The Spark/GB10 repos above still target sm_121, and their engines (veloGB10,
Athena, Hibana) do not run on Thor.  Thor ports do exist now — Mjolnir,
NemoClaw-Thor and this repo — and the techniques (PLE slot pool, screened
head, draft FULL graphs, MXFP8 tactic pin) are what we ported from them.

## HF checkpoints tracked

| Checkpoint | Note |
|------------|------|
| https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound | **Our serving checkpoint** — indexer knobs edited in snapshot (see notes); hub copy is stock |
| https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4 | NVFP4 base of the Thor recipe (383269); stock config |
| https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4 | NVIDIA official NVFP4 (used by salient-data recipe) |
| https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local | NVIDIA official FP4-Local (DGX Spark recipe default; best-quality FP4 reports; CSF scales need #64312) |
| https://huggingface.co/RedHatAI/Qwen3.8-Flash-Next-NVFP4 | Red Hat NVFP4 variant (see #64770 for more) |
| https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4 | QAD distilled — quality above NVIDIA baseline (A/B candidate) |
| https://huggingface.co/Qwen/Qwen3.8-Flash-Next | Official BF16 (+ FP8 variants under Qwen/) |
| https://huggingface.co/pastoriomarco/Qwen3.8-Flash-Next-NVFP4-FP8-Hybrid-Delta | **Thor hybrid reference** — RadixArk NVFP4 + 300 dense FP8 side layers; 46.7 tok/s C1 on SM110a (+34%) |
| https://huggingface.co/Saren/Qwen3.8-Flash-Next-W4A16-AutoRound-hybrid-MTP_int4RTN | Intel W4A16 + int8 head + FP8 side layers + int4 MTP; fastest standalone hybrid (~50–62 tok/s on GB10) |
| https://huggingface.co/intel-ai/Qwen3.8-Flash-Next-MXFP4-BF16Attn-BF16MTP-PLEMXFP8-MXFP8HC-CT-AutoRound | Intel MXFP4 experts + MXFP8 PLE/HC, BF16 attn/MTP; quality parity, vLLM 0.32.1rc1 + HC patch |
| https://huggingface.co/doth4580/Qwen3.8-Flash-Next-DotH-MTP-MXFP8 | Better MTP head for NVIDIA FP4-Local (also BF16 variant) |
| https://huggingface.co/JMNI-Labs/Qwen3.8-Flash-Next-CSF-QAD-FLARE | CSF-QAD + Flare TP2 + DFlash2 packages for 2× Spark |
| https://huggingface.co/halt95/Qwen3.8-Flash-Next-PLE-INT6-Merlin | PLE INT6 pack: 38.74 GiB vs 47.68 GiB FP8; 98.4% greedy agreement (Merlin runtime) |

## Sweep 2026-12-11 (evening)

### vLLM — new and relevant

| Ref | State | Why it matters |
|-----|-------|----------------|
| #72606 qwen4_mega_moe | open, 8 Dec | Fused CuTeDSL MoE backend for Qwen3.8-Flash-Next NVFP4, **on by default**; could replace our `qwen4-thor-cutedsl` gate once merged |
| #73349 Qwen4 parser: literal `</function>` | open, 10 Dec | tool-call arguments containing the literal close tag; possible Tool Eval effect |
| #73109 Qwen4 parser: tool calls from argument text | open, 9 Dec | stops the Qwen3 `<function=` fallback inside arguments |
| #72851 native Qwen4 tokenizer | open, 8 Dec | would remove the `--trust-remote-code` requirement |
| #73173 batch invariance for hybrid GDN | open, updated 10 Dec | batch ≥ 4 nondeterminism; no fix yet |
| #69488 GDN batch invariance (qwen3-next/3.5) | open, updated 11 Dec | covers qwen3-next/3.5, leaves qwen4 QSA/indexer/PLE |

FlashInfer: `v0.7.7` released 2026-12-10, `v0.7.8rc1` 9 Dec and `v0.7.8rc2` 11 Dec. Our pin
is `v0.7.6.post1`; a bump is a separate decision (AOT jit-cache version must match).

### Forums

| Thread | Last activity | Note |
|--------|---------------|------|
| [389198](https://forums.developer.nvidia.com/t/389198) | 17 Nov | static; the 0.33-based 64.5 tok/s recipe |
| [389731](https://forums.developer.nvidia.com/t/389731) Hibana | 8 Dec | QAD FP4 tool-eval numbers, loader/kernels in Hibana PR #44; a Qwen4 multilingual LoRA targets `lm_head` only (r=37) and can be merged offline |
| [391169](https://forums.developer.nvidia.com/t/391169) 35B on Thor | 8 Dec | a poster claims 288 tok/s C1 with a custom harness — no artifacts, treat as unverified |
| [391253](https://forums.developer.nvidia.com/t/391253) 35B on Spark | 9 Dec | NVFP4 serving guide; Q8 via llama.cpp 97 tok/s single stream |
| [391709](https://forums.developer.nvidia.com/t/391709) Emerald v0.5.0 | 11 Dec | +25-32% NVFP4 decode on RTX Spark (sm_121a), not Thor |
| [391749](https://forums.developer.nvidia.com/t/391749) 1-bit VQ | 11 Dec | 21.26 GiB, 103 tok/s on Spark via llama.cpp |
| [391814](https://forums.developer.nvidia.com/t/391814) "we finally in" | 10 Dec | Qwen4-35B-A3B thread, no numbers yet |

## Sweep 2026-12-13

### vLLM

- Main `ebf0f0c0` (13 Dec; `cd6fd0b5` on 12 Dec). No release newer than `v0.35.0` (8 Dec).
  FlashInfer `v0.7.8rc3` (12 Dec); our pin stays `v0.7.6.post1`.
- `#67376` (generic Hopper matmul fallback for batch invariance) **merged 12 Dec** — Hopper-only,
  not Thor; the batch-invariance track is moving.
- **`#69488` merged 2026-12-13** — GDN batch invariance (Qwen3-Next / 3.5 / 3.6 / 3.8). Qwen4 still
  refuses `VLLM_BATCH_INVARIANT=1`: the PLE short conv, QSA attention and the indexer do not claim it.
- **`#74025`** (PR, open, 13 Dec) — batch invariance for Qwen4's PLE short conv + QSA attention and
  indexer. Its body says that with #69488 Qwen4 then runs batch invariant, and
  `tests/v1/determinism/test_batch_invariance.py` passes for `Qwen/Qwen4-35B-A3B-FP8`.
- **`#74051`** (bug, open, 13 Dec) — Qwen4-35B-A3B FP8: **MTP changes greedy output** on a
  literal-output prompt (speculation on -> the model refuses, treating "token" as a credential
  request). Separate from the false-completion reports in QwenLM/Qwen4#29.
- New and relevant:
  - **`#73791` [Bugfix][Qwen4Exp] Compute QSA indexer rotary products in FP32** — numerics of the
    QSA indexer; watch for quality/reproducibility effect.
  - **`#73784` [Recipe] Qwen4-35B-A3B: draft with an NVFP4 lm_head copy on RTX PRO 6000** — close
    to our screened-head idea; compare when merged.
  - `#73762` read the draft temperature scale from the drafter config — spec-decode quality knob.
  - `#73825`/`#73826` DeepGEMM for block-FP8 MoE on SM120 and the `VLLM_USE_DEEP_GEMM` env bug.
  - `#73914` structured decisions on Qwen4: lettered choices land on the wrong answer.
- Still open: `#72606` qwen4_mega_moe (updated 13 Dec), `#73173`, `#73349`/`#73109` Qwen4 parsers.

### Forums

- 391253 (35B on Spark) — post 27 (13 Dec): a `local-inference-lab/Qwen4-35B-A3B-NVFP4` plus a
  Hyperflare runtime on one Spark with llama-benchy numbers; post 26 was an FP8-weights / BF16-KV
  memory data point from a Dell GB10.
- **392099** "Qwen4-35B-A3B NVFP4 + converter, on eugr's image" — RadixArk NVFP4 with DFlash2 on
  one Spark: 1 request ~120-135 tok/s, 4/8/16 requests ~265/390/540 tok/s total, prefill
  6.1-6.5k tok/s, tool calling 93-95/100 hardmode, 1M context 20/20 needles; also converts BF16
  fine-tunes into RadixArk's NVFP4 layout.
- 391709 — a 500k-context app run. 392112 veloGB10 v0.8.6 — 2.5-3x prefill on sm_121a (not Thor).
  392127 — Qwen4-35B-A3B on a 16 GB Orin NX. 392080 — Spanish industrial tool calling; the
  grader's scoring contract changes how failures read.
- 389198/389731 unchanged since 17 Nov / 8 Dec.

## Sweep 2026-12-14

### vLLM

- Main `42dfe1d2` (14 Dec); no release newer than `v0.35.0`. Our pin stays `f5a4f7dd2`.
- **#74025 still open** (updated 13 Dec, now **8 files**, `mergeable=true`, not merged); the extra
  file is a test. Waiting is still the plan (ADR-0007 note, decision 2026-12-13).
- `#72606` qwen4_mega_moe, `#73173`, `#74051` (MTP greedy output), `#73791` (QSA rotary FP32),
  `#73784` (NVFP4 draft head copy) — all unchanged since 13 Dec.

### Forums

- **391368** "Qwen4-35B-A3B on a Single DGX Spark: 100.2 tok/s c1, 284.2 c10" — a public 3-patch
  Python recipe on eugr's image: claims +62% decode, prefill 5842 tok/s, 2.65M FP8 KV at KLD
  0.0247 vs BF16, zero custom CUDA kernels. Worth reading the patches for ideas (their FP8 KV is
  the trade we rejected on accuracy, but the rest may transfer).
- **391526** agentic quality vs speed for vLLM NVFP4 / veloGB10 / Infernix — the kind of paired
  quality measurement we keep missing.
- **392215** (new) Qwen4-35B-A3B on Athena Engine 1.3.0 (not vLLM): 241k prefill 70.55 s,
  decode 65.9 tok/s after 241k, 63.8 after 7.7k.
- 391253/392099/392112/392127 unchanged since 13 Dec; 389198/389731/391169 static.

### Update, later on 14 Dec

- Main `c4c965a4` (07:51 UTC). `#74025` still open (updated 13 Dec 22:53, 8 files); GitHub currently
  reports `mergeable=null` while it recomputes.
- New commit `6a7917ef` — recipe note on the NVFP4 draft lm_head for RTX PRO 6000 (feeds `#73784`).
- `#74051` gained reproductions: **NVIDIA GB300 (sm_103a), MTP-1 and MTP-3, identical on all-HBM and
  CPU-offloaded PLE** — the MTP greedy divergence is not device-specific, so it can affect us.
- Forums: `391253` post 28 (14 Dec) — PILCOTHINK's updated Docker image and serving guide for one
  and two Sparks; `391368` post 9 — the author notices **thinking loops on long runs** (worse than
  Flash-Next) and points at sampling params; `391526` post 6 — 80-90 tok/s "without big quality
  loss", no benchmark yet. New `392070` (four agents on one Orin, 100 tok/s aggregate) and
  `391581` ("1818 tok/s swarm on one Spark" — treat as unverified).

### Update 2, 14 Dec afternoon

- Main `b57554f3` (12:19 UTC).
- `#74025` open and now `mergeable=true`, `mergeable_state=blocked` (waiting CI/review); updated
  14 Dec 08:22. Still 8 files. Watch for the merge, then T-007.
- **`#73784` merged 14 Dec 07:23** (recipe note: draft with an NVFP4 lm_head copy on RTX PRO 6000);
  its code counterpart is commit `6a7917ef`. Our screened lm_head covers the same idea for BF16
  heads — compare only if we move the 35B lm_head to NVFP4.
- Forums: no new posts on 391253/391368/391526/392099 since the morning; 392070 (Orin) got a
  reply. New **392259** — an independent benchmark of `skipauthenticate/torch` on a Jetson AGX
  **Orin 64 GB** (not Thor): the project's 60-70 tok/s claim did not reproduce (38.2 plain, 47.2
  with MTP draft for code review).

### Update 3, 14 Dec evening

- Main `39bd8d56` (17:55 UTC); no new release. FlashInfer `v0.7.8rc3` still the latest.
- `#74025` still open, `mergeable=true`, state `blocked` (updated 12:43). `#72606`, `#74051`,
  `#73791` unchanged.
- Forums: **389216 (Mjolnir)** post 10 (14 Dec) — a Thor user runs Mjolnir with Qwen4-35B-A3B
  (FP8 and NVFP4, DFlash2) and points at Mjolnir PR #92 (pastoriomarco: Qwen4 support + four
  qwen4_exp fixes on the 0.35 base). **388002 (Qwen4)** at 114 posts — 95/100 is named as the
  CUDA tool-eval goal and a ~120B Qwen4-air/flash is said to be coming. 391253/391368/391526/
  392070/392259 had no new posts since the morning.

## Sweep 2026-12-15

- Main `b1b7ed4b` (03:41 UTC); no release newer than `v0.35.0`. FlashInfer still `v0.7.8rc3`.
- **`#74025`** open (updated 14 Dec 18:15): the review fixes landed — under batch invariance the
  QSA builder now refuses an NVFP4 KV cache at startup (`--kv-cache-dtype nvfp4`), and
  `test_qsa_batch_invariance.py` is in CI. GB10 coverage (MXFP4 experts + FP8 KV): all 108 replies
  matched the per-prompt solo reference on token IDs and top-5 logprobs. Still waiting to merge.
- `#72606` updated 15 Dec 02:16 (new push; comments still from 8 Dec). `#74051`, `#73791` unchanged.
- Forums: quiet since yesterday — 388002 at 115 posts (a reply), veloGB10 392112 touched on 15 Dec
  (sm_121a only); 389216/391253/391368/391526/392259 unchanged.
