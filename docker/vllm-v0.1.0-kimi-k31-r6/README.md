# vLLM Kimi-K3.1 for expert-pruned checkpoints with Multi-LoRA, confidential computing, and DEP8

Stock `vllm/vllm-openai:kimi-k31` (`0.1.dev24216+g266e88c05`), pinned by digest, with per-layer
non-uniform routed expert counts, Multi-LoRA support on Kimi K3 and K3.1, confidential-compute
environment switches, specialized decode kernels, DEP8 MegaMoE and prefill/decode runtime fusions,
opt-in KDA bf16 prewarm and FlashInfer decode autotune preload, bounded request handling, and
pinned OpenSSL and glibc versions. Upstream numbers are vllm-project/vllm pull requests.

| patch | what it does | origin |
|---|---|---|
| 01-kimi-k31-nonuniform-experts | `KimiMoE` reads per-layer routed expert counts from `text_config.num_experts_per_layer` (rejecting EPLB and `latency_specialized` decode for pruned checkpoints); inert when the field is absent | upstream / NEAR |
| 02-kimi-k31-supports-lora | implements `SupportsLoRA` on `KimiLinearForCausalLM` and `KimiK3ForConditionalGeneration` (also registered as `KimiK31ForConditionalGeneration`), keeps `KimiRoutedOutputTransform.up_proj` live-synced with `KimiMoE.routed_expert_up_proj`, and falls back from raw-weight fused paths (`gemm_rs_ar`, KDA overlap, MLA/DSA packing, `LatentMoERunner` tail fusion, `specialized_decode`) when LoRA wraps or targets those modules; zero overhead when `--enable-lora` is off | NEAR |
| 03-moe-lora-only-when-targeted | builds MoE LoRA wrappers only when MoE modules are targeted | NEAR |
| 04-kimi-cc-switches | adds opt-in switches for confidential computing: `VLLM_KIMI_K3_LATENT_MOE_TAIL_FUSION=0` turns off latent-MoE tail fusion; `cudaHostRegister` falls back to pageable CPU buffers and clears the CUDA error state when pinning is unsupported; fused all-reduce + Gemma RMSNorm honours `VLLM_ALLREDUCE_USE_FLASHINFER`; `VLLM_DIRECT_CP=0` disables direct context-parallel exchange; `VLLM_DISABLE_UVA=1` disables zero-copy UVA views | NEAR |
| 05-kimi-kda-prewarm-and-fi-autotune | adds opt-in serving knobs: `KIMI_PREWARM_KDA_BF16=1` pre-compiles FlashInfer CuTe-DSL KDA bf16 decode tiles on rank 0 before CUDA graph capture; `KIMI_AUTOTUNE_KDA_QKVG=1` runs KDA projection overlap autotuning even with `--disable-flashinfer-autotune`; `KIMI_FI_DECODE_AUTOTUNE=1` caps FlashInfer autotune dummy runs to decode buckets (`KIMI_FI_DECODE_MAX_M`, default 256, or `KIMI_FI_ONLY_BUCKETS`); `KIMI_FI_PRELOAD_DIR` preloads rank autotune cache JSON before loading; `KIMI_FI_PRELOAD_SKIP_QKVG=1` skips KDA overlap autotuning when preloading; `VLLM_DCP_Q_REPLICATE=1` replicates DSA `q_b_proj` across the DCP group | NEAR |
| 06-error-sanitizer-linear-time | the error-message path sanitizer runs in time linear in the message length | #60233 |
| 07-cached-tokens-from-engine-only | cached-token counts come from the engine; a client-sent count applies only with `VLLM_TRUST_REMOTE_PREFILL_CACHED_TOKENS=1` | #64918 |
| 08-stop-and-bad-words-bounds | caps `stop_token_ids`, `stop` and `bad_words`, including `stop_token_ids` on the Responses API, and updates `deepseek_v32_encoding.py` tool-message rendering | #54721 |
| 09-detok-bounded-holdback | flushes incremental detokenization after 16 tokens that never complete a UTF-8 character | #63668 |
| 10-engine-add-rollback | rolls back request state when the engine add fails and bounds `top_k`, `stream_interval`, and Cohere `k` | #56212 |
| 11-mm-uuid-length-cap | caps multimodal `uuid` values at 128 characters, including direct `multi_modal_uuids` and client-supplied feature hashes | #57221 |
| 12-media-fetch-public-ips-only | engine-side media fetches resolve to public unicast IPs only, pin the resolved IP, re-check after redirects, ignore proxy environment variables, and cap the per-IP pool cache at 64 entries | #57825 |
| 13-media-client-no-cookies | shared media HTTP clients keep no cookies | #56588 |
| 14-vllm-cc-explicit-copies | detects confidential compute and uses explicit host-to-device copies instead of UVA buffers | #59981 |
| 15-kimi-kda-spec-metadata | slices KDA decode rows to speculative decode counts in `kda_metadata.py` | #67808 |
| 16-custom-allgather-small | adds opt-in small-payload all-gather switch (`VLLM_CUSTOM_ALL_GATHER_SMALL`) | #59730 |
| 17-kimi-latent-moe-tail-unicast | adds opt-in unicast NVLink exchange path for `latent_moe_tail` (`VLLM_KIMI_K3_TAIL_UNICAST`) | NEAR |
| 18-kimi-specialized-decode-pruned-and-unicast | enables `latency_specialized` for pruned checkpoints (`num_experts_per_layer <= 896`) and BF16 KDA state, clamps persistent expert grids to device SM count, shares one compiled expert kernel across expert counts, adds unicast NVLink collectives, column-parallel DSpark projection, wide listed routing, and tail tile knobs | NEAR |
| 19-kimi-specialized-decode-comm-and-kda | adds opt-in FlashInfer/TRT-LLM all-reduce and MoE bucket selection knobs, native BF16 KDA CuTe-DSL kernels, DSpark Markov/GEMM paths, DSA partial reduction and overlap tuning, and collective CTA geometry knobs | NEAR |
| 20-kimi-specialized-decode-kernels-and-overlap | adds opt-in specialized decode kernel schedules for KDA verify/commit, DSA absorb/indexer/top-k exchange, O-projection and MoE tail collectives, DSpark fused QK-RMSNorm+RoPE, and wide tail up-projection overlap | NEAR |
| 21-kimi-specialized-decode-memory-hardening | enforces release-ordered P2P sentinel rearm in DCP/tail/sparse/drafter collectives, 4-byte atomic writes in small-batch front, MXFP8 exponent handling for non-finite and subnormal blocks, explicit `-inf` router padding, and unicast buffer key normalization | NEAR |
| 22-kimi-specialized-decode-wide-and-dspark-ar | adds opt-in DSpark fused AR+norm and unicast AR, wide latent AR+norm, single-wave wide hidden AR with fused up-projection add, and TRT-LLM sharded front push/gather | NEAR |
| 23-kimi-w34-loadtime-fp8-and-w4a4 | adds opt-in load-time BF16 to FP8/W4A8 conversion for allowlisted non-routed weights and DSpark weights, CPU-staged loading, dual-fused MoE middle paths, fused split-SiLU MXFP8 quantization, lossless FP8 DSA `q_b_proj`/`wq_index`, and thresholded eager prefill-only RCEIL W4A4 (`VLLM_KIMI_K3_W34_W4A4_MIN_M`) | NEAR |
| 24-kimi-w37-megamoe-ep8 | adds double-buffered shared `SymmBuffer` across variable per-layer expert counts in `DeepGemmMegaMoEExperts`, dual-stream `shared_down` and MegaMoE overlap, 16-bucket `_M_BUCKETS`, and `DepAttentionW34` support for FP8/W4A8 `o_proj` and split `g_proj` | NEAR |
| 25-kimi-w40-async-hardening | uses release-ordered `cluster_arrive()` and GPC-aware cluster caps in `oproj`, preserves the 5th KDA schedule field, sets `src.device` in `conf_compute_utils` D2H worker threads, adds fastsafetensors batch cap and `POSIX_FADV_DONTNEED` eviction, caps packed DSA block size via `VLLM_KIMI_K3_MAX_PACKED_BLOCK_SIZE`, and empties the default CUDA cache before graph capture | NEAR |
| 26-kimi-w41-shm-dpsync | adds `/dev/shm` atomic DP8 synchronization (`cpu_all_reduce_`) and global DP8 load balancing, CVM spin tuning (`VLLM_KIMI_K3_W41_SPIN_US`), and fused Markov DSpark confidence handling | NEAR |
| 27-kimi-w42-ep8-load-balance | adds static bijective EP8 expert permutation (`bias_snake`, `interleave`, or `file:<path>`) in `DeepGemmMegaMoEExperts` with matching post-load router weight permutation | NEAR |
| 28-kimi-w43-depkda-overlap | adds dedicated external SSM stream with zero-lock CUDA events for RecoverSSM/DSpark overlap, DP8 vCPU affinity pinning (`VLLM_KIMI_K3_PIN_VCPUS`), KDA metadata `update_block_table` reuse, and fused 69-layer RecoverSSM commit kernels | NEAR |
| 29-kimi-w45-tier1-prefill | adds asymmetric `SymmBuffer` (`slot0` prefill, `slot1` decode) with a 64-byte `symm_mem` EP8 barrier, hard-cap `/dev/shm` DP8 prefill load balancer and dynamic mixed-step scheduler budget, 3-stream prefill `shared_down`/`MegaMoE` overlap, zero-`record_stream` DRF, and ReplaySSM prefix-caching block alignment guard | NEAR |
| 30-kimi-w46-tier2-prefill | unlocks BF16 packed causal conv1d in `kda_conv.py`, multi-head packed FP8 indexer Q quantization, fused strided KDA `o_norm` + MXFP8 quantization, and fused MoE `routed_expert_norm` + MXFP8 quantization | NEAR |
| 31-kimi-nan-canary | adds opt-in post-capture real-forward finite checks across sample layers and final hidden states (`VLLM_KIMI_K3_NAN_CANARY=1`) | NEAR |
| 32-kimi-unpruned-dep8-sub4bit | adds opt-in load-time mixed 3-bit and 2-bit NVFP4 MoE quantization for unpruned 896-expert checkpoints (`KIMI_DEP8_NF3_UNPRUNED=1`), pure FP8 fused split-SiLU and RMSNorm kernels, W4A8 MSE3 scale search, edge-layer W4A8 scopes (`attn_edge14`), and post-capture CUDA cache flush | NEAR |
| 33-humming-mixed-width | patches the base image's `humming` (`0.1.18`) package in place with single-pass mixed 3-bit/2-bit SM100 UMMA grouped GEMM support (`use_mixed_b3_b2`) | NEAR |
| 34-kimi-dep8-lora-compat | preserves Multi-LoRA (`--enable-lora` targeting `o_proj`, `routed_expert_up_proj`, `down_proj`) under unpruned DEP8 (`KIMI_DEP8_NF3_UNPRUNED=1`) and `w34` FP8/W4A8 by keeping MoE projections as standard `LinearBase` modules, disabling `w46c` KDA `o_proj` bypass, initializing SM100 PDL `EpRouted` in `KimiK3ModelState` when `--enable-lora` disables `specialized_decode`, and routing `KimiMoE.forward` through `EpRouted` + LoRA-wrapped `shared_experts`/`routed_expert_up_proj` | NEAR |
| 35-class-admission-429 | adds opt-in class- and cache-aware per-rank HTTP `429` admission control (`VLLM_ADMIT_*`, off unless enabled by role and limit), separating short/warm requests from cold long requests (`> VLLM_ADMIT_LONG_CUTOFF_TOKENS` uncached tokens), yielding incoming cold longs to queued shorts, retrying untried DP ranks before returning `429` when `data_parallel_rank` is unset, acknowledging admission before prefill with drop-safe stream abort so streaming and non-streaming `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, and `/v1/responses` return HTTP `429` with `Retry-After` without delaying SSE keep-alive, and exposing `vllm:admission_rejections` Prometheus counters | NEAR |
| 36-kimi-dplb-and-cc-hostalloc-offload | opt-in KV-aware quadratic DP8 routing with high-watermark pin overflow (`VLLM_KIMI_EXP81_KV_DPLB=1`), `SimpleCPUOffloadConnector` compatibility with `expandable_segments:True` (physically pinned GPU KV pool), and opt-in CC-pinned `cudaHostAlloc` DMA host offload pool (`VLLM_NEAR_CPU_OFFLOAD_HOSTALLOC=1`) | NEAR |
| 37-kimi-dense-kv-reclaim | opt-in zero-MoE-drift load-time HBM reclamation: per-group-128 INT8 `embed_tokens` with fused Triton gather (`VLLM_KIMI_EXP81_EMBED_INT8=1`), DeepGEMM E8M0 FP8 `lm_head` (`VLLM_KIMI_EXP81_LMHEAD_FP8=1`), and DeepGEMM E8M0 FP8 `vision_tower`/`mm_projector` (`VLLM_KIMI_EXP81_VIT_FP8=1`) | NEAR |
| 38-kimi-zerosync-punica-lora | opt-in ZeroSync Punica LoRA metadata preparation (`VLLM_KIMI_EXP81_ZEROSYNC_PUNICA=1`) eliminating per-step `cudaStreamSynchronize` stalls in `punica_gpu.py` while preserving bit-exact Base/LoRA isolation | NEAR |
| 39-kimi-cutedsl-int8-kda-state | opt-in native Blackwell SM100 CuTe-DSL (`tcgen05`) per-row INT8+FP32 KDA state compression (`VLLM_KIMI_EXP81_KDA_INT8_STATE=1`) using planar 128B-aligned `[H=96, V+4=132, K=128] uint8` blocks (`-48.4%` state bytes, collapsing KDA HMA groups from 14 to 9) | NEAR |

## Environment variables

Core switches from `r3` remain unchanged and opt-in; DEP8, prefill/decode, and admission-control
switches added in patches `23-35`:

| variable | default | meaning |
|---|---|---|
| `VLLM_KIMI_K3_W34_LOADTIME_FP8` | `0` | `1` enables load-time BF16 to FP8/W4A8 weight conversion for non-routed linears |
| `VLLM_KIMI_K3_W34_W4A8_SCOPE` | `none` | scope for load-time W4A8 (`none`, `all`) |
| `VLLM_KIMI_K3_W34_DSPARK` | `0` | `fp8` quantizes DSpark linear weights to FP8 E8M0 at load time |
| `VLLM_KIMI_K3_W34_FUSE_MOE_DUAL` | `0` | `1` enables dual-fused MoE shared/routed projections |
| `VLLM_KIMI_K3_W34_W4A4_MIN_M` | `0` | minimum eager prefill token count (`> 0`, e.g. `512`) to dispatch eligible GEMMs to RCEIL W4A4 |
| `VLLM_KIMI_K3_W46_DSA_FP8_QB_WQI` | `0` | `1` converts DSA `q_b_proj` and `wq_index` to FP8 E8M0 at load time |
| `VLLM_KIMI_K3_W41_SHM_DPSYNC` | `1` | `1` uses `/dev/shm` atomic DP synchronization (`0` keeps upstream `cpu_all_reduce_`) |
| `VLLM_KIMI_K3_W41_SHM_DPLB` | `1` | `1` enables `/dev/shm` DP load balancing (`VLLM_KIMI_K3_W45_SHM_DPLB_V2=1` enables prefill-weighted V4) |
| `VLLM_KIMI_K3_W41_SPIN_US` | `2000` | SHM wait spin budget in microseconds (`0` uses pure `sched_yield` without sleep) |
| `VLLM_KIMI_K3_W42_EP8_PERM` | `bias_snake` | EP8 expert permutation (`bias_snake`, `interleave`, `file:<path>`, or `off`; bundled LPT table at `/usr/share/nearai/vllm-v0.1.0-kimi-k31-r6/ep8-perm/w42_lpt_perm.json`) |
| `VLLM_KIMI_K3_PIN_VCPUS` | `1` | `1` pins DP worker processes to disjoint vCPU ranges (`VLLM_KIMI_K3_VCPUS_PER_RANK`, default `16`) |
| `VLLM_KIMI_K3_W43_OVERLAP_SSM_COMMIT` | `1` | `1` overlaps RecoverSSM commit with DSpark on a dedicated external stream |
| `VLLM_KIMI_K3_W44_KDA_REUSE_META` | `1` | `1` reuses KDA metadata block-table updates across layers |
| `VLLM_KIMI_K3_W44B_FUSED_SSM_COMMIT` | `1` | `1` uses fused multi-layer RecoverSSM commit kernels |
| `VLLM_KIMI_K3_W45_SYMM_MAX_TOKENS` | `2048` | prefill slot token capacity for asymmetric `SymmBuffer` |
| `VLLM_KIMI_K3_W45_SYMM_DECODE_TOKENS` | `1536` | decode slot token capacity for asymmetric `SymmBuffer` |
| `VLLM_KIMI_K3_W45_PREFILL_FP8_DSA_PROJ` | `kv_inplace` | prefill FP8 DSA projection mode (`off`, `kv_inplace`, `kv_shadow`) |
| `VLLM_KIMI_K3_W45_MIXED_PREFILL_CAP` | `0` | mixed-step prefill chunk cap (`> 0`, e.g. `1536`, caps prefill tokens when another rank decodes) |
| `VLLM_KIMI_K3_W46_FUSED_KDA_ONORM` | `1` | `1` enables fused KDA `o_norm` + MXFP8 quantization when W34 FP8 is active |
| `VLLM_KIMI_K3_W46_FUSED_ROUTED_NORM` | `1` | `1` enables fused MoE `routed_expert_norm` + MXFP8 quantization |
| `VLLM_KIMI_K3_NAN_CANARY` | `0` | `1` runs post-capture finite checks on sample layers for `VLLM_KIMI_K3_NAN_CANARY_STEPS` steps |
| `KIMI_DEP8_NF3_UNPRUNED` | `0` | `1` enables load-time mixed 3-bit and 2-bit NVFP4 MoE quantization for unpruned 896-expert checkpoints (auto-detects pre-quantized `dep8_prequant/manifest.json` shards when present for fast direct GPU loading) |
| `KIMI_DEP8_PREQUANT_DIR` | auto | optional explicit path to `dep8_prequant/` directory containing `manifest.json` and `ep{0..7}_g{00..07}.safetensors` (otherwise auto-detected under `<model_dir>/dep8_prequant`) |
| `KIMI_DEP8_VERIFY_SHARD_SHA256` | `0` | `1` verifies full SHA-256 digests of pre-quantized `dep8_prequant/` shards against `manifest.json` on load (shard byte lengths and `schedule_sha256` are always checked) |
| `KIMI_DEP8_NF3_LPT_PERM` | bundled | path to the per-layer EP8 mixed-bit schedule (bundled at `/usr/share/nearai/vllm-v0.1.0-kimi-k31-r6/ep8-perm/unpruned_lpt_schedule.json`) |
| `KIMI_DEP8_NF3_SM100_TUNE` | `1` | `1` enables per-tier SM100 UMMA grouped GEMM tile schedules (`0` falls back to default Humming heuristics) |
| `KIMI_DEP8_NF3_PREFILL_CHUNK` | `24576` | token chunk size for eager DEP8 NVFP4 prefill (single-pass when `>= total_rows`) |
| `VLLM_MODEL_REVISION` | unset | optional HuggingFace revision override used when locating local `dep8_prequant/` snapshots (defaults to `--revision`) |
| `VLLM_KIMI_K3_W37_EP_ROUTED` | `0` | `1` enables direct NVLink P2P `EpRouted` decode path on DEP8 |
| `VLLM_KIMI_K3_W37_EP_ROUTED_PREWARM` | `1,8,16,32,64,80,96,128,160` | comma-separated token buckets prewarmed on `EpRouted` initialization |
| `VLLM_KIMI_K3_W37_EP_ROUTED_SELFTEST` | `1` | `1` runs startup cosine-similarity verification across `EpRouted` tiers (`0` skips) |
| `VLLM_KIMI_K3_W45F_FUSED_SPLIT_SILU` | `1` | `1` enables pure-FP8 fused split-SiLU quantization in `w34` / `w45` paths |
| `VLLM_KIMI_K3_W34_MSE3` | `1` | `1` enables 3-neighbor MSE scale search for load-time W4A8 quantization |
| `VLLM_ADMIT_ROLE` | `auto` | admission control role (`off` disables; `prefill` enables per-rank HTTP `429` admission; `auto` enables only when `kv_transfer_config.is_kv_producer` is true) |
| `VLLM_ADMIT_LONG_CUTOFF_TOKENS` | `65536` | uncached prompt-token threshold above which a request is classified as cold long (`0` disables long classification) |
| `VLLM_ADMIT_SHORT_MAX_TOKENS` | `0` | per-rank cap on remaining uncached tokens across short/warm requests (`0` disables short budget) |
| `VLLM_ADMIT_LONG_MAX_INFLIGHT` | `0` | per-rank cap on concurrent in-flight cold long requests (`0` disables long count cap) |
| `VLLM_ADMIT_LONG_YIELD_SHORT_TOKENS` | `0` | shed incoming cold longs when queued short uncached tokens exceed this per-rank watermark (`0` disables) |
| `VLLM_ADMIT_LONG_REJECT_ALL` | `0` | `1` rejects all cold long requests (`> VLLM_ADMIT_LONG_CUTOFF_TOKENS` uncached tokens) |
| `VLLM_ADMIT_RETRY_AFTER_SHORT_S` | `1` | `Retry-After` header in seconds for `overloaded_short` HTTP `429` responses |
| `VLLM_ADMIT_RETRY_AFTER_LONG_S` | `10` | `Retry-After` header in seconds for `overloaded_long_count` and `overloaded_long_yield` HTTP `429` responses |
| `VLLM_KIMI_EXP81_KV_DPLB` | `0` | `1` enables KV-aware quadratic DP8 routing and high-watermark pin overflow (`>=0.86` KV) |
| `VLLM_KIMI_EXP81_CPU_OFFLOAD_COMPAT` | `1` | `1` allows `SimpleCPUOffloadConnector` with `expandable_segments:True` and physically pins the GPU KV pool |
| `VLLM_NEAR_CPU_OFFLOAD_HOSTALLOC` | `0` | `1` allocates `SimpleCPUOffloadConnector` host pool via `cudaHostAlloc` (CC-pinned DMA under SEV-SNP) |
| `VLLM_KIMI_EXP81_EMBED_INT8` | `0` | `1` quantizes `embed_tokens` to per-g128 INT8 with fused Triton gather (`-1.08 GiB/GPU`) |
| `VLLM_KIMI_EXP81_LMHEAD_FP8` | `0` | `1` quantizes `lm_head` to Blackwell DeepGEMM E8M0 FP8 (`-1.09 GiB/GPU`) |
| `VLLM_KIMI_EXP81_VIT_FP8` | `0` | `1` quantizes `vision_tower` and `mm_projector` linears to DeepGEMM E8M0 FP8 (`-0.34 GiB/GPU`) |
| `VLLM_KIMI_EXP81_ZEROSYNC_PUNICA` | `0` | `1` eliminates per-step CPU-GPU syncs in Punica LoRA metadata preparation |
| `VLLM_KIMI_EXP81_KDA_INT8_STATE` | `0` | `1` enables SM100 CuTe-DSL per-row INT8+FP32 KDA state (`14 -> 9` HMA groups, `-35.7%` Mamba blocks/req) |

Defaults this image sets, which differ from stock `vllm/vllm-openai:kimi-k31`: 07 takes cached-token
counts from the engine; 08 caps stop lists and bad words; 09 flushes detokenization after 16
incomplete tokens; 10 rejects out-of-range `top_k` and `stream_interval`; 11 rejects a `uuid` over
128 characters; 12 resolves engine-side media fetches to public unicast IPs only and ignores
`HTTP_PROXY`/`HTTPS_PROXY`; 13 keeps no cookies; 25 sets `src.device` in confidential-compute D2H
threads and empties the CUDA cache before graph capture; 26 enables `/dev/shm` DP sync and load
balancing on DP > 1; 27 enables `bias_snake` EP8 expert permutation on EP > 1; 28 enables DP worker
vCPU pinning, KDA metadata reuse, and fused RecoverSSM commit overlap; 29 enables asymmetric
`SymmBuffer`, prefill TBO, and V4 SHM DP load balancing on DEP8; 30 enables packed BF16 causal
conv1d, multi-head indexer Q quantization, and fused routed norm quantization.

The image bundles `fi-autotune/autotune_configs_dp0_rank0.json`, a hashed FlashInfer SM100 tactic
table for Kimi-K3.1 shapes, at `/usr/share/nearai/vllm-v0.1.0-kimi-k31-r6/fi-autotune/` (unused
unless `KIMI_FI_PRELOAD_DIR` points to that directory), and `ep8-perm/w42_lpt_perm.json`, a static
per-layer EP8 expert permutation table, at
`/usr/share/nearai/vllm-v0.1.0-kimi-k31-r6/ep8-perm/w42_lpt_perm.json` (unused unless
`VLLM_KIMI_K3_W42_EP8_PERM` points to it).

The image also applies `patches/33-humming-mixed-width.diff` to the base image's `humming` (`0.1.18`) package in place, rebuilds its native launcher libraries and the `unpruned-runtime/` SM100 PDL CUDA extension from source during image build, and merges `ep8-perm/unpruned_lpt_part1.json` and `ep8-perm/unpruned_lpt_part2.json` into `/usr/share/nearai/vllm-v0.1.0-kimi-k31-r6/ep8-perm/unpruned_lpt_schedule.json` (unused unless `KIMI_DEP8_NF3_UNPRUNED=1`).

The image also symlinks any headers present under
`/usr/local/lib/python3.12/dist-packages/nvidia/cu13/include` and absent from
`/usr/local/cuda/include` so FlashInfer JIT compilation finds them without a wrapper script.

OS: openssl/libssl3t64 3.0.13-0ubuntu3.18, libc6/libc-bin/libc6-dev/libc-dev-bin 2.39-0ubuntu8.13
and linux-libc-dev 6.8.0-155.155, pinned by exact version; the `nearai.os.packages` label lists
all of them. The image needs no Python package upgrades.

`apply-patches.py` refuses any vLLM other than `0.1.dev24216+g266e88c05` and any FlashInfer other
than `0.7.3.dev20261102`, dry-runs and applies the patches in order, and checks every touched file
against `PATCHED-FILES.sha256`. Publish with
`.github/workflows/publish-vllm-v0.1.0-kimi-k31-r6.yaml` from a merged commit on main.
