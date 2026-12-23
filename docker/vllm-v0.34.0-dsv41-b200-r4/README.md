# vLLM v0.34.0 for DeepSeek-V4.1-Flash with a LoRA adapter and for GLM-5.3-Flash

Stock `vllm/vllm-openai` v0.34.0, pinned by digest, with the DS4.1 LoRA and confidential-computing
patches, a FlashInfer workspace check fix, quantized GLM-5.3-Flash MTP draft loading, opt-in GLM-5.3-Flash KDA changes, opt-in prefix-cache checkpoint and
eviction changes for hybrid Mamba/KDA models, an opt-in pinned host pool for the CPU KV offload connector, bounded request handling, and pinned OpenSSL and
glibc versions. Upstream numbers are vllm-project/vllm pull requests or commits and name where a patch comes from.

dsv41-b200-r4 = dsv41-b200-r3 (`docker/vllm-v0.34.0-dsv41-b200-r3`) + patches 49 to 52; patches 01 to 48, the bundled autotune tables, and the OS pins are byte-identical to b200-r3's. dsv41-b200-r3 = dsv41-b200-r1 (`docker/vllm-v0.34.0-dsv41-b200-r1`) + patches 44 to 48; patches 01 to 43, the bundled autotune tables, and the OS pins are byte-identical to b200-r1's. dsv41-b200-r1 = r14 (`docker/vllm-v0.34.0-dsv41-r14`) + patches 36 to 43, bundled SM100 FlashInfer autotune tables, CUDA 13 include symlinks, and updated Ubuntu 24.04 OpenSSL/glibc pins; patches 01 to 35 are byte-identical to r14's. r14 = r13 (`docker/vllm-v0.34.0-dsv41-r13`) + patch 35; patches 01 to 34 and the OS pins are byte-identical to
r13's. r13 is r12 (`docker/vllm-v0.34.0-dsv41-r12`) plus patches 31 to 34. r12 is r10 (`docker/vllm-v0.34.0-dsv41-r10`) plus patches 28 to 30. r10 is r9 (`docker/vllm-v0.34.0-dsv41-r9`) plus patches 26 and 27. r9 is r8 (`docker/vllm-v0.34.0-dsv41-r8`) plus patch 25. r8 is r7 (`docker/vllm-v0.34.0-dsv41-r7`) plus patch 24; r7 is r6 (`docker/vllm-v0.34.0-dsv41-r6`) plus patch 23. r6 is r5 (`docker/vllm-v0.34.0-dsv41-r5`) plus patch 22. r5 is r4 (`docker/vllm-v0.34.0-dsv41-r4`) with linux-libc-dev raised from 6.8.0-149.149
to 6.8.0-151.151. r4 is r3 (`docker/vllm-v0.34.0-dsv41-r3`) plus patches 20 and 21.
The series is carried forward from the v0.33.0 build (`docker/vllm-v0.33.0-dsv41-r3`). Two of
its patches are not needed on v0.34.0 and have no file here; the rest are renumbered 01-15 to keep
the series gap-free, and patches 16 to 22 are new. The "v0.33 no." column gives each patch's number in the v0.33.0 series.

| patch | v0.33 no. | what it does | status on v0.34.0 | origin |
|---|---|---|---|---|
| 01-dsv41-supports-lora-wo-b | 01 | the DS4.1 vision-language model accepts LoRA only when the adapter targets `wo_b` alone (no tower or connector LoRA) | reduced: v0.34.0 declares LoRA support itself, only the fail-closed check remains | NEAR |
| 02-moe-lora-only-when-targeted | 02 | builds MoE LoRA wrappers only when MoE modules are targeted | ported | NEAR |
| (none) | 03 | maps LoRA token indices onto decoder-replay rows | replaced by patch 17: v0.34.0 builds no decoder replay when LoRA is enabled | NEAR |
| 03-cc-disable-uva | 04 | `VLLM_NEAR_DISABLE_UVA=1` keeps the engine on explicit copies, so the GPU reads only memory it owns; checked before upstream's own detection | ported | NEAR |
| 04-engram-cpu-gather | 05 | gathers host Engram rows on the CPU under CC; inert with `cpu_offload:false` | ported (two hunks rewritten) | NEAR |
| 05-engram-fast-gather | 06 | one host sync per step and pinned async H2D for 04; inert with `cpu_offload:false` | ported | NEAR |
| 06-engram-peer-reads-kill-switch | 07 | `VLLM_NEAR_ENGRAM_PEER_READS=0` keeps the DP-collective Engram lookup instead of peer-HBM reads | ported | NEAR |
| 07-error-sanitizer-linear-time | 08 | the error-message path sanitizer runs in time linear in the message length | ported | #60233, tests from #52120 |
| 08-cached-tokens-from-engine-only | 09 | cached-token counts come from the engine; a client-sent count applies only with `VLLM_TRUST_REMOTE_PREFILL_CACHED_TOKENS=1` | ported | #64918 |
| 09-stop-and-bad-words-bounds | 10 | caps `stop_token_ids`, `stop` and `bad_words`, including `stop_token_ids` on the Responses API; also changes `deepseek_v32_encoding.py`: `render_message` takes a required `last_user_idx` and a new optional `last_assistant_idx`, `drop_thinking_messages` requires `last_user_idx`, and a tool message is rendered after the last assistant message seen by `encode_messages` instead of by scanning back | ported, extended | #54721 |
| 10-detok-bounded-holdback | 11 | flushes incremental detokenization after 16 tokens that never complete a UTF-8 character | ported | #63668 |
| 11-engine-add-rollback | 12 | rolls back request state when the engine add fails; requests with `top_k` below -1 or above 2**63-1, or `stream_interval` above 2**63-1, are rejected with a validation error; the Cohere `k` field has the same bound | ported, extended | #56212 |
| 12-mm-uuid-length-cap | 13 | caps a multimodal `uuid` at 128 characters, also for the renderer's direct `multi_modal_uuids` and for client-supplied multimodal feature hashes; a longer value is rejected | ported, extended | #57221 |
| 13-media-fetch-public-ips-only | 14 | engine-side media fetches resolve to public unicast IPs only (loopback, private, link-local, multicast, NAT64 and reserved addresses are refused), pin the resolved IP and re-check it after a redirect; both clients ignore proxy environment variables; the per-IP pool cache holds at most 64 pools and is closed with the session | ported | #57825, extended |
| 14-media-client-no-cookies | 15 | shared media HTTP clients keep no cookies: a `Set-Cookie` response header is not stored or sent back | ported | #56588 |
| 15-cc-explicit-copies | 16 | confidential-compute mode comes from `VLLM_CONFIDENTIAL_COMPUTE=1` alone (no hardware auto-detection); a failed D2H copy raises at the next event, stream or device synchronize or query; `VLLM_CONFIDENTIAL_COMPUTE_KEEP_UVA=1` keeps the runner's UVA buffers | reduced: the explicit-copy machinery is upstream in v0.34.0 | NEAR delta on top of #59981 |
| 16-engram-prestage-full-graph | (new) | Stage host-memory Engram rows before CUDA graph replay so decode can use FULL graphs; off unless `VLLM_NEAR_ENGRAM_PRESTAGE=1` (needs `VLLM_NEAR_ENGRAM_FAST_GATHER=1`); `VLLM_NEAR_ENGRAM_PRESTAGE_CHECK=N` compares the first N prestaged steps with the in-forward rows and logs counts only | new | NEAR |
| 17-lora-decoder-replay | (new) | with `VLLM_NEAR_LORA_DECODER_REPLAY=1`, decoder SWA bounded replay stays on when LoRA is enabled; the replay rows get their own LoRA token indices, and replay raises an error instead of running without them; replay under a CUDA graph is refused with LoRA; off by default, where v0.34.0's behavior (no replay with LoRA) is unchanged | new | NEAR |
| 18-dp-global-prefill-cadence | (new) | with `VLLM_NEAR_DP_GLOBAL_PREFILL_CADENCE=1` and a prefill schedule interval above 1, data-parallel engine ranks share one prefill release interval: one CPU all-reduce on each release step tells every rank whether any rank was capacity-bound, the per-rank capacity escape is cleared, the interval halves (floor `VLLM_NEAR_DP_GLOBAL_PREFILL_CADENCE_MIN`, default 2) when any rank was bound and doubles back after `VLLM_NEAR_DP_GLOBAL_PREFILL_CADENCE_RESTORE` (default 2) clear releases; the three variables must be equal on all ranks; off by default, where v0.34.0's behavior is unchanged | new | NEAR |
| 19-glm5next-mtp-quant-weight-mapper | (new) | the GLM-5.3-Flash MTP draft applies the quantization config's checkpoint weight and cache-scale mappers to its own layer's weights, so a W4AFP8 checkpoint's routed-expert tensors load under the packed names the W4A8 MoE method registers; checkpoints whose mappers rename nothing load as before | new | NEAR, glm5next counterpart of upstream #68632 |
| 20-glm5next-kda-fp8-projections | (new) | with `VLLM_NEAR_KDA_FP8=1`, the GLM-5.3-Flash KDA layer's `in_proj_qkvbfg_a` and `o_proj` linears are quantized online to fp8 (per-output-channel weight scale, dynamic per-token activation scale) while the weights load; other KDA parameters keep their dtype; off by default | new | NEAR |
| 21-glm5next-kda-contiguous-slices | (new) | with `VLLM_NEAR_KDA_SLICE=1`, the KDA layer in a mixed spec-decode step uses slices instead of `index_select` and `index_copy_` when the spec and non-spec tokens are two contiguous ranges, decided from host-side metadata without a device sync; any other layout takes the existing path; `VLLM_NEAR_KDA_SLICE_VERIFY=1` checks the plan against the index tensors (one sync per step, debugging only); off by default | new | NEAR |
| 22-nixl-agent-thread-sync | (new) | the NIXL KV connector creates its agent with `NIXL_THREAD_SYNC_STRICT`, so the handshake thread and the engine thread no longer call the agent concurrently without a lock | ported | #59877 (fixes #59870) |
| 23-nixl-no-progress-thread | (new) | the NIXL KV connector reads `enable_prog_thread` (default `true`) from `kv_connector_extra_config` and passes it to its NIXL agent config; with `false`, the UCX progress thread is off and the engine drives UCX progress from its own step calls. Under confidential computing with Protected PCIe, the progress thread can block in the CUDA driver while holding the UCX worker lock. The effective value is logged once at INFO; a non-boolean value stops the engine at startup; the build checks that NIXL accepts the option | new | NEAR |
| 24-flashinfer-cc-pinned-workspace-check | (new) | FlashInfer SM90 sparse MLA FP8 KV under confidential computing: the planner no longer requires the host scratch workspace to report `is_pinned()`, because pinned host tensors report false there although the allocation succeeds and the buffer is only copied to the device with an explicit copy; the CPU-device and contiguity checks stay. The patch is to the installed FlashInfer 0.7.3 (`flashinfer/jit/attention/modules.py`), not to vLLM; `apply-patches.py` refuses any other FlashInfer version or an unexpected original file | new | NEAR |
| 25-class-admission-429 | (new) | class-aware engine admission for prefill engines: an add request that would exceed a per-rank uncached-token backlog limit is refused before any KV or connector state is allocated, and the client gets HTTP 429 with `Retry-After`; see "Patch 25" below | new | NEAR |
| 26-mamba-mid-block-state-cache | (new) | on a hybrid model with a Mamba or KDA layer in `align` mode and a prefix match unit smaller than the block size, a block that a chunk leaves holding a state that is not its block-end state is no longer published under the full-block hash; the state is recorded per request and cached under the matching partial hash instead | ported | #67717 (merged upstream) |
| 27-partial-hit-cow-defer | (new) | a partial prefix-cache hit whose copy-on-write source block was keyed in the same scheduling step is deferred to the next step, because that block's KV is written by this step's forward pass, after the copy would run | ported | #67451 (open upstream, not merged) |
| 28-nixl-mamba-checkpoint-cut | (new) | NIXL P/D on a hybrid model with prefix caching and a Mamba or KDA group in `align` mode: the prefiller stops at the last Mamba checkpoint a local prefill would cache, and the decoder loads up to that point and recomputes the prompt tail, so the transferred state is one the decoder can prefix-cache; in pull mode the prefiller's reported count wins when the two sides disagree; the NIXL connector version becomes 1017; see "Patches 28 and 29" below | ported | #67064 (open upstream, not merged) |
| 29-requery-connector-after-hybrid-reconcile | (new) | when a decoder's full-attention prefix hit diverges from its Mamba hit and the first connector query finds nothing to load, the scheduler asks the connector again from the reconciled hit, so the decoder loads the missing state instead of recomputing from the older checkpoint | new | NEAR |
| 30-admission-long-reject-all | (new) | with `VLLM_ADMIT_LONG_REJECT_ALL=1`, patch 25's admission refuses every long request (uncached tokens above `VLLM_ADMIT_LONG_CUTOFF_TOKENS`) with `overloaded_long_count`, whatever the in-flight count; P/D requests stay exempt; off by default | new | NEAR |
| 31-onepass-prompt-checkpoint | (new) | with `VLLM_NEAR_ONEPASS_CKPT=1` on a GLM-5.3-Flash KDA layer with the FlashKDA prefill backend, MTP and `--prefix-match-unit`, a final prompt chunk that stays inside one block saves its prompt checkpoint in the same pass (into the first speculative scratch block) instead of splitting the chunk in two; the scheduler, the cache manager and the worker share one predicate and the scheduler reads the flag from the cache spec the worker built; off by default | new | NEAR |
| 32-prefix-checkpoint-marker | (new) | with `VLLM_NEAR_PREFIX_CKPT=1`, a fresh prompt's chunk ends at its stable-prefix checkpoint (the last prefix-match-unit boundary of the shared system prompt and tools) and the Mamba/KDA state there is cached, so later requests that share only that prefix resume from it; new module `near_prefix_ckpt.py`; see "Patches 31 to 34" below; off by default | new | NEAR |
| 33-mamba-aware-evict | (new) | with `VLLM_NEAR_MAMBA_AWARE_EVICT` set, a hybrid model's Mamba/KDA group keeps a request's prompt-boundary state referenced until the request is freed and frees attention groups before Mamba groups (`hold`), and a finished request moves the Mamba states it superseded to the front of the eviction queue (`lru`); new module `near_mamba_evict.py`; off by default | new | NEAR, from #61282 and #63808 |
| 34-cpu-offload-host-alloc | (new) | with `VLLM_NEAR_CPU_OFFLOAD_HOSTALLOC=1`, the host pool of `SimpleCPUOffloadConnector` is one `cudaHostAlloc` allocation, carved into the per-layer views, instead of an mmap that is pinned in chunks; freed with `cudaFreeHost` at worker shutdown; off by default | new | NEAR |
| 35-admission-host-tier-hits | (new) | patch 25's uncached estimate subtracts the host-tier prefix hit of the CPU offload connector as well as the GPU hit, read with a probe that pins and records nothing; see "Patch 25" below | new | NEAR |
| 36-engram-packed-upload | (new) | with `VLLM_NEAR_ENGRAM_PACKED_UPLOAD=1` (and optional `VLLM_NEAR_ENGRAM_PACKED_INFWD=1`), packs host Engram fp4/scale rows into a single contiguous H2D transfer for prestage and in-forward paths; off by default | new | NEAR |
| 37-engram-fast-gather-v3b | (new) | with `VLLM_NEAR_ENGRAM_FAST_C_TRITON=1`, fuses 2-layer CPU/OpenMP Engram row gathers with optional token deduplication (`VLLM_NEAR_ENGRAM_DEDUP=1`) and Triton GPU scatter; new module `vllm_near_fast_engram.py`; off by default | new | NEAR |
| 38-flashinfer-onesided-lamport | (new) | keys `FlashInferNVLinkOneSided` all-to-all communicators by `(top_k, num_experts)`, supports configurable `FLASHINFER_FD_EXCHANGE_DIR` for IPC descriptor exchange across containers, and adds opt-in SM100 lock-free Lamport + PDL (`VLLM_NEAR_FI_ONESIDED_LAMPORT=1`); off by default | new | NEAR |
| 39-shm-cpu-allreduce | (new) | with `VLLM_NEAR_SHM_ALLREDUCE=1`, replaces Gloo CPU all-reduce on DP step-sync with a lock-free `/dev/shm` atomic ring (`VLLM_NEAR_SHM_AR_SPIN_US`, `VLLM_NEAR_SHM_AR_CHECK`); new module `vllm/distributed/near_shm_ar.py`; off by default | new | NEAR |
| 40-safe-nccl-no-graph-mixing | (new) | with `VLLM_NEAR_SAFE_NO_GRAPH_MIXING=1` and `NCCL_GRAPH_MIXING_SUPPORT=0`, synchronizes stream transitions between CUDA graph replays and uncaptured PyNCCL collectives; new module `vllm_near_safe_nomix.py`; off by default | new | NEAR |
| 41-local-gpu-id-override | (new) | with `VLLM_NEAR_LOCAL_GPU_ID=<idx>`, pins a single-rank container to physical GPU `<idx>` while keeping all GPUs visible in `CUDA_VISIBLE_DEVICES` for direct NVLink `cuda_ipc` P/D KV transfers; off by default | new | NEAR |
| 42-incremental-tokenize | (new) | with `VLLM_INCREMENTAL_TOKENIZE=1`, reuses cached prefix token IDs cut at special-token boundaries across multi-turn prompts for both `truncation_side="left"` and `"right"` (`VLLM_INCREMENTAL_TOKENIZE_MIN_CHARS`, `VLLM_INCREMENTAL_TOKENIZE_SHADOW_RATE`); new module `vllm/renderers/incremental_tokenize.py`; off by default | new | NEAR |
| 43-flashinfer-autotune-preload | (new) | with `VLLM_NEAR_FI_PRELOAD_DIR`, seeds FlashInfer autotune cache JSONs from a local directory (with fallback to `autotune_configs_dp0_rank0.json`); bundled SM100 tables at `/usr/share/nearai/vllm-v0.34.0-dsv41-b200-r4/fi-autotune/{16k,64k}`; off by default | new | NEAR |
| 44-engram-async-prefill | (new) | with `VLLM_NEAR_ENGRAM_ASYNC_INFWD=1`, overlaps CPU/OpenMP Engram row gathers and side-stream H2D/Triton dequantization with model layers for uncaptured eager steps with at least `VLLM_NEAR_ENGRAM_ASYNC_MIN_NT` tokens (default `2049`); new module `vllm_near_async_engram.py`; off by default | new | NEAR |
| 45-engram-v5-priv-staging-and-prestage-opt | (new) | adds private cacheable host staging, 4-cacheline prefetch, multi-thread unique-row dedup, OCP MX E8M0 qNaN handling, and DRF stream synchronization to the async and fast Engram paths, plus opt-in real-token prestage slicing (`VLLM_NEAR_PRESTAGE_OPT=1`) and an HBM-Engram guard in `model_state.py`; feature switches off by default | new | NEAR |
| 46-mega-attn-megamoe-wob-and-r1-lora | (new) | adds opt-in SM100 `DeepseekV4MegaAttnAttention` (`DS41F_MEGA_ATTN_WOB_LORA=1`) and `flashinfer_moe_ep_mega_deep_gemm` (`DS41F_MEGAMOE_WOB_LORA=1`) unlocks when LoRA targets only non-attention/non-MoE `wo_b` modules (fail-closed otherwise), plus opt-in meta-safe rank-1 LoRA epilogue fusion (`DS41F_R1_LORA_FUSE=1`, new module `vllm_near_dsv41_r1_lora.py`); off by default | new | NEAR |
| 47-b200-fastlaunch | (new) | with `VLLM_LAB_FAST_LAUNCH=1`, precomputes parameter-binding plans in `kernel_launcher` and memoizes compiled `MHCPreNormKernel` executors; new module `vllm/model_executor/warmup/jit_warmup_fastlaunch.py`; off by default | new | NEAR |
| 48-dspark-l0-broadcast-mega-mhc-markov-safe | (new) | clamps token indices to `[0, VOCAB)` in `FusedMarkovSampler` before `transition_probs` indexing (always on), plus opt-in DSpark layer-0 broadcast pre-sum (`DS41F_DSPARK_L0_BROADCAST=1`) and single-kernel DeepGEMM `mega_mhc` aux hidden-state fusion (`DS41F_MEGA_MHC_AUX=1`) | new | NEAR |
| 49-engram-split-hbm | (new) | with `DS41F_ENGRAM_HBM_HASH_IDX` (comma-separated Engram hash-layer indices), places selected Engram embedding tables in HBM while keeping unselected layers on CPU offload, prestage, and async in-forward gather; off by default | new | NEAR |
| 50-adaptive-verify-lora-zerosync | (new) | with `DS41F_ADAPTIVE_VERIFY_LORA=1`, allows LoRA with adaptive speculative verification by rebuilding Punica token/sampler metadata on GPU from post-reallocation `query_start_loc` and `cu_num_logits`; with `DS41F_ZEROSYNC_PUNICA=1`, prepares Punica GPU metadata without host-device syncs using CPU-side active slot sets; off by default | new | NEAR |
| 51-hybrid-suffix-dspark | (new) | adds opt-in GPU-resident hybrid suffix + DSpark speculative drafting (`DS41F_HYBRID_SUFFIX_DSPARK=1`, new module `vllm_near_hybrid_suffix_dspark.py`) with causal DSpark-gated stitching, decoupled DSpark core steps (`DS41F_DSPARK_CORE_STEPS`, `DS41F_HYBRID_DSPARK_CORE_K`), CUDA-graph slack filling (`DS41F_CG_SLACK_FILL=1`), `FusedMarkovSampler` adaptive-verification support (`DS41F_FUSED_MARKOV_ADAPTIVE=1`), and configurable compressor minimum block size (`DS41F_COMPRESSOR_BLOCK_SIZE`); off by default | new | NEAR |
| 52-engram-nf4-hbm | (new) | with `DS41F_ENGRAM_HBM_NF4_IDX` (comma-separated Engram hash-layer indices), quantizes selected FP8+UE8M0 Engram tables at load time to GPU-resident packed NF4 group-32 with BF16 scales and looks them up via a 64-bit-indexed Triton kernel (`vllm_near_nf4_engram.py`); off by default | new | NEAR |
| (none) | 17 | keeps the EP fault flag referenced until the copy stream has read it | upstream-obsolete: v0.34.0 holds the flag itself | upstream fbcadab2 |

Defaults this image sets, which differ from stock v0.34.0: 08 takes cached-token counts from the
engine; 09 caps stop lists and changes tool-message rendering for DeepSeek chat templates; 10
flushes detokenization after 16 incomplete tokens; 11 rejects out-of-range `top_k` and
`stream_interval`; 12 rejects a `uuid` over 128 characters; 13 resolves engine-side media fetches
to public unicast IPs only and ignores `HTTP_PROXY`/`HTTPS_PROXY`; 14 keeps no cookies; 15 turns
confidential-compute mode on only from `VLLM_CONFIDENTIAL_COMPUTE=1`.

`VLLM_CONFIDENTIAL_COMPUTE_KEEP_UVA=1` (patch 15) affects only the runner buffers.
`VLLM_NEAR_DISABLE_UVA=1` (patch 03) takes precedence over it.

Patch 16 changes nothing unless `VLLM_NEAR_ENGRAM_PRESTAGE=1` is set.
Patch 17 changes nothing unless `VLLM_NEAR_LORA_DECODER_REPLAY=1` is set.
Patch 18 changes nothing unless `VLLM_NEAR_DP_GLOBAL_PREFILL_CADENCE=1` is set.
Do not enable it with elastic expert parallelism or engine fault tolerance: a rank that restarts or joins starts from the base interval and its collectives would no longer match its peers.
Patch 19 changes only how the GLM-5.3-Flash MTP draft loads its weights.
Patch 23 changes nothing unless `enable_prog_thread` is set to `false` in `kv_connector_extra_config`.
Patch 24 relaxes only the pinned-memory check in FlashInfer's workspace validation; it changes nothing else.
Patch 25 changes nothing unless a `VLLM_ADMIT_*` limit is set.
Patches 26 and 27 matter only on hybrid models with prefix caching when the server runs with `--prefix-match-unit`; without it they change nothing.
Patch 28 is on by default for NIXL P/D on a hybrid model with prefix caching and a Mamba or KDA group in `align` mode, and it changes the NIXL connector version for every model; both sides of a P/D pair must run it, or the handshake fails with a compatibility hash mismatch.
Patch 29 runs only on a decoder whose full-attention and Mamba prefix hits diverge on a connector that allows it (NIXL).
With patch 28 every decoder recomputes a short prompt tail, so its steps mix prefill and decode tokens. Run decoders with `--compilation-config` `cudagraph_mode` `FULL_AND_PIECEWISE` and capture sizes up to 2048; with `FULL_DECODE_ONLY` those mixed steps run without CUDA graphs and decode slows.
Patch 30 changes nothing unless `VLLM_ADMIT_LONG_REJECT_ALL` is set.
Patches 20 and 21 change nothing unless `VLLM_NEAR_KDA_FP8=1` or `VLLM_NEAR_KDA_SLICE=1` is set.
Patches 31 to 34 change nothing unless `VLLM_NEAR_ONEPASS_CKPT=1`, `VLLM_NEAR_PREFIX_CKPT=1`, `VLLM_NEAR_MAMBA_AWARE_EVICT` or `VLLM_NEAR_CPU_OFFLOAD_HOSTALLOC=1` is set.

Limits of patches 20 and 21. Set the variables before the server starts: `VLLM_NEAR_KDA_SLICE` is read
once at import and `VLLM_NEAR_KDA_FP8` when each KDA layer is built.

- `VLLM_NEAR_KDA_FP8=1` (patch 20) is not checked for shapes at startup; test each tensor-parallel size you deploy.
  The merged `in_proj_qkvbfg_a` projection has, per rank, an output width of
  `3 * (num_heads * head_dim / tp) + num_heads / tp + 2 * head_dim` (the two `head_dim` shards are replicated, not split).
  The fp8 kernels may need `num_heads / tp` to be a multiple of 16. If it is not, kernel selection can fail or fall
  back to a slower path when the weights load. The patch adds no check for this.
- The fp8 override replaces the layer's quantization config, whatever the checkpoint declares. It assumes the
  checkpoint stores `in_proj_qkvbfg_a` and `o_proj` in bf16 (the KDA layers already ignore the checkpoint's
  quantization config). A checkpoint that stores these projections already quantized is not supported and
  would fail at load, possibly with an unclear error.
- A separate online-quantization config is built for each layer, so the loader's per-layer quantization summary may not combine them.
  This affects only that summary.
- `VLLM_NEAR_KDA_SLICE=1` (patch 21) uses slices only when the spec-decode and non-spec tokens form one block each,
  with all spec sequences first or all non-spec sequences first. Any other layout takes the original
  `index_select` path for that step. One known case is a batch with zero-length padded sequences after a
  non-speculative step is followed by a speculative one. The fallback is silent and costs only speed; it
  does not mean the option is broken. `VLLM_NEAR_KDA_SLICE_VERIFY=1` checks the plan but does not report fallbacks.

## Patch 25: class-aware admission (HTTP 429 + Retry-After)

Off unless a limit below is set; with none set, behavior is unchanged. The engine core and the API server both
read these variables, so set them on the same container.

| variable | default | meaning |
|---|---|---|
| `VLLM_ADMIT_SHORT_MAX_TOKENS` | unset (off) | refuse a short request when the uncached tokens already queued for prefill plus its own exceed this, per engine core |
| `VLLM_ADMIT_LONG_MAX_INFLIGHT` | unset (off) | refuse a long request when this many long requests are already admitted and have not finished prefill, per engine core |
| `VLLM_ADMIT_LONG_YIELD_SHORT_TOKENS` | unset (off) | refuse a long request while queued short uncached tokens exceed this |
| `VLLM_ADMIT_LONG_CUTOFF_TOKENS` | 65536 | uncached prompt tokens at or below this make a request short |
| `VLLM_ADMIT_RETRY_AFTER_SHORT_S` | 1 | `Retry-After` seconds for a refused short request |
| `VLLM_ADMIT_RETRY_AFTER_LONG_S` | 10 | `Retry-After` seconds for a refused long request |
| `VLLM_ADMIT_LONG_REJECT_ALL` | unset (off) | patch 30: `1`, `true`, `yes` or `on` refuses every long request, whatever the in-flight count; meant for a decode engine run with `VLLM_ADMIT_ROLE=prefill`, so that a direct request that misses the decoder's prefix cache is refused while P/D requests stay exempt |
| `VLLM_ADMIT_ROLE` | unset | forces the role for any engine, including one with no KV connector; set it to `prefill` only on prefill engines (a `kv_producer` engine is enabled without it) |

- A lone short request is always admitted: a short request is refused only if the short backlog is above zero and
  the backlog plus its own uncached tokens exceed `VLLM_ADMIT_SHORT_MAX_TOKENS`. Size the limit with this in mind;
  one short request larger than the limit still gets through when nothing is queued.
- Naming: the module (`admission_p26`), its class, the `_p26_*` request attributes and the test variables use
  "p26"/"P26", a historic name; the patch file is number 25 in this series.
- Class is by uncached tokens: the prompt length minus the GPU and host-tier prefix-cache hits, read with
  side-effect-free probes at the moment of the decision. A long conversation with a warm cache counts as short.
- Patch 35, host tier: when the scheduler's connector is, or a `MultiConnector` child of it is, the simple CPU offload
  connector, the hit in its host cache past the GPU hit is subtracted too. The probe is the cache coordinator's
  `find_longest_cache_hit` with the scheduler's own arguments (GPU hit rounded down to a block, hashes after it,
  `num_tokens - 1` as the limit; no hit when the request skips external reads or a chunked-local group is misaligned).
  It never calls `get_num_new_matched_tokens`, so nothing is pinned or recorded. The connector is looked up once per
  engine core. If the host probe raises, the GPU-only count is used and the exception class name is logged once. Each
  add re-probes the host tier for at most 64 not-started queued requests; the rest keep their stored estimate.
- A refused request gets an `overloaded_short`, `overloaded_long_count` or `overloaded_long_yield` error from the engine
  core before the request is added, so it holds no KV blocks or connector state. The API server answers 429 with
  `Retry-After`. The counter `vllm:admission_rejections{reason}` counts refusals per API server process.
- The backlog is recomputed from the scheduler's request table on each add, so finish, abort, disconnect and preemption
  cannot leave a stale count.
- The decode side never sheds: a `kv_consumer` engine, a request that carries remote-prefill parameters, session
  continuations, resumable and pooling requests are admitted. If the GPU probe fails, the request is admitted.
- A streaming request refused by the engine core gets a 200 with an in-stream error, as in stock vLLM; use it with
  non-streaming prefill legs.

`tests/` holds 79 CPU-only tests (`test_admission.py`, `test_real_scheduler.py`). It is hashed in `SHA256SUMS` for
review and, deliberately, is not copied into the image. Run the tests against a patched vLLM tree with `PYTHONPATH`
pointing at it and three variables set: `P26_ADMISSION` (path to the patched tree's
`vllm/v1/core/sched/admission_p26.py`), `P26_UTILS` (vLLM's `tests/v1/core/utils.py`) and `P26_MODEL` (a local model
directory read only for its config): `python3 -m pytest -q -p no:cacheprovider tests/`.

Known limits of patch 25:

- The backlog is recomputed on every add by re-probing the prefix cache for each request that has not started. The cost
  of one add therefore grows with the queue depth (waiting requests times prompt blocks) and runs on the engine-core
  loop, only when a limit is set. It has not been measured under a deep queue.
- The serving layer's `Retry-After` header is derived from the error code and message mapping in the patch. Rewording
  those messages without updating the mapping drops the header; the 429 status is unaffected.

## Patches 26 and 27: prefix-cache fixes with `--prefix-match-unit`

Both patches touch only `vllm/v1/core/{block_pool,kv_cache_manager,single_type_kv_cache_manager}.py` and are verbatim
backports; they apply to v0.34.0 with line offsets only.

- Patch 26 (vllm-project/vllm#67717, merged upstream). With a hybrid model whose Mamba or KDA state is cached in `align`
  mode and a prefix match unit smaller than the block size, a request resumed from a mid-block state could publish a
  block under the full-block hash while that block held the earlier, mid-block state. A later request matching the full
  hash would then resume from the wrong state. The patch adds a `_refine_block_mask` hook to the base cache manager; the
  Mamba manager records which blocks hold a mid-block state and excludes them from the full-block hash.
- Patch 27 (vllm-project/vllm#67451, still open upstream, not merged). When a partial prefix hit copies a block
  (copy-on-write) whose source block was keyed in the same scheduling step, the source's KV is not yet written when the
  copy runs. The block pool now remembers the blocks keyed in the current step and the cache manager defers such a
  request to the next step. Because the pull request is unmerged, upstream may still change it; re-diff against its final
  form before carrying it into a later image.

Cost: patch 27 adds one scheduling step of latency to each affected partial hit. Patch 26 matters only for resumed
chunks that reach the block after the next one, which at a 4736-token block means prompts of roughly 9.5k tokens or more.

`tests/` also holds the backport tests: `upstream-67717-test.diff` and `upstream-67451-test.diff` are the upstream test
hunks for `tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py` (apply them to vLLM v0.34.0's copy of that
file), and `test_pmu64_block4736.py` is a scheduler-level regression test at block size 4736 with a prefix match unit of
64; it imports helpers from the patched upstream test file. They are CPU-only, run from a vLLM v0.34.0 source tree with
patches 26 and 27 applied, and fail without the patches.

## Patches 28 and 29: NIXL P/D transfers stop at the Mamba checkpoint

- Patch 28 (vllm-project/vllm#67064, open upstream, not merged). Without it, the prefiller stops one token (or the
  speculative lookahead) short of the prompt, and the decoder receives a Mamba state at a position it cannot
  prefix-cache. With it, both sides compute the same cut from the prompt length: the last block-aligned Mamba
  checkpoint that a local prefill of the prompt would cache, after the hash lookahead and the EAGLE/MTP block drop.
  The decoder recomputes the tail past the cut, which is at most about one block. The connector binds to the cache
  manager only when prefix caching is on and a Mamba group is in `align` mode; otherwise the cut is as before.
  The prefiller then keeps one block less of its own prefix cache per P/D request, because the block ending at the
  cut is not hashed on the prefill side.
- The NIXL connector version is 1017 instead of upstream's 16, off the upstream sequence, so a peer without patch 28
  never matches. The build checks the value.
- Patch 29. NIXL lets a decoder report a full-attention hit that is longer than its Mamba hit. With patch 28 the load
  target is the cut, so a full-attention hit that already reaches the cut makes the first query return nothing; the
  scheduler then reconciles to the hit every group agrees on. Patch 29 queries the connector again from that point,
  so the decoder loads the blocks up to the cut, with the state at the cut. The re-query is skipped for requests that
  skip reading external KV, with bounded SWA replay, with an auxiliary output connector, and for a reconciled hit that
  is not block-aligned. A pending lookup falls back to recompute, as before.

`tests/test_nixl_checkpoint_cut.py` holds the CPU tests for patches 28 and 29: the upstream cases, cuts at block
size 2432, the re-query, the version change and a mixed-pair refusal through the real handshake path. They import the
patched vLLM and run inside the built image without a GPU:
`python3 -m pytest -q -p no:cacheprovider tests/test_nixl_checkpoint_cut.py`.

## Patches 31 to 34: checkpoint, eviction and host-pool options for hybrid models

All four are off by default, and with their variables unset the behaviour is the r12 behaviour.

| variable | default | meaning |
|---|---|---|
| `VLLM_NEAR_ONEPASS_CKPT` | unset (off) | `1` turns on patch 31; read when the cache spec is built, so set it on every engine of a deployment (scheduler and worker read it from the spec) |
| `VLLM_NEAR_PREFIX_CKPT` | unset (off) | `1` turns on patch 32; read once when the scheduler is built |
| `VLLM_NEAR_PREFIX_CKPT_MARKER_IDS` | unset | comma-separated token ids; the first occurrence of any of them in a prompt, plus one, is the stable-prefix length (the chat template's first user-turn role token). A request can also set `stable_prefix_tokens` in `vllm_xargs` (0 turns it off for that request) |
| `VLLM_NEAR_PREFIX_CKPT_MIN_TOKENS` | 512 | a stable prefix shorter than this is ignored |
| `VLLM_NEAR_PREFIX_CKPT_ADMIT` | `second` | `second` splits at the checkpoint only when the same prefix hash was seen on an earlier request (bounded in-memory set of hashes); `first` splits on first sight |
| `VLLM_NEAR_MAMBA_AWARE_EVICT` | unset (off) | `1` (also `true`, `yes`, `on`, `all`) turns on both parts; `hold` only the boundary-state hold and the free order; `lru` only the superseded-state demotion; any other value stops the engine at startup |
| `VLLM_NEAR_CPU_OFFLOAD_HOSTALLOC` | unset (off) | `1` turns on patch 34 |

- Patch 31 applies to a KDA layer whose prefill backend is FlashKDA, with `num_speculative_tokens` of 1 or more and
  `--prefix-match-unit`; with the Triton prefill backend or without MTP the chunk split is unchanged. A chunk that
  crosses a block boundary already takes the single-pass path in stock vLLM.
- Patch 32 stores only a placement hint on the request. The state cached at the checkpoint is the model's own state
  after the request's first tokens, keyed by the hash of those tokens (and cache salt) like any prefix-cache entry. A
  wrong hint costs at most one extra prefill pass for that request.
- Patch 33 `hold` takes one extra reference on the one reusable block per running request until it is freed.
- Patch 34 allocates the whole pool with one `cudaHostAlloc` call per worker, sized as the sum of the per-layer bytes
  rounded up to the page size; `cpu_hugepage_block_size` is ignored on this path. The boot log line
  `SimpleCPUOffloadWorker [CPU]: host pool bytes=N method=cudaHostAlloc` reports the size.

Image-level requirements, so a deployment that pins only this image does not miss them:

- Prefill engines that use the host pool run `--kv-transfer-config` with a `MultiConnector` holding the NIXL connector
  and `SimpleCPUOffloadConnector` with `kv_role` `kv_both`, `lazy_offload` `false` and `cpu_bytes_to_use` set; give
  the container `VLLM_NEAR_CPU_OFFLOAD_HOSTALLOC=1` and an unlimited memlock ulimit. Do not use
  `--kv-offloading-size`: it replaces the NIXL connector.
- Pinned host memory is `cpu_bytes_to_use` per data-parallel rank, not per container; the host must have that much
  physical memory in addition to the engine's other use.
- The pinned allocation takes longer on first touch than on later runs, so engine start-up takes longer.
- Decoders run `--compilation-config` `cudagraph_mode` `FULL_AND_PIECEWISE` with capture sizes up to 2048 (patch 28
  makes decoder steps mix prefill and decode tokens).
- Both sides of a P/D pair run this image family from r12 on: the NIXL connector version stays 1017.

`tests/` also holds CPU tests for these patches: `test_onepass_scheduler_manager.py` (scheduler split, cache manager and
worker agreement, flag off equal to the r12 split) and `test_kda_state_reference.py` (a reference check of the
checkpoint state) run with a patched vLLM v0.34.0 source tree and vLLM's `tests/` on `PYTHONPATH`, with `--noconftest`
and `VLLM_TARGET_DEVICE=cpu`; `test_host_alloc_pool.py` runs standalone against the patched worker with the CUDA
runtime stubbed. None is copied into the image.

## Patches 36 to 48: B200 4P+4D P/D and confidential-compute switches

All feature switches added by patches 36 to 48 are opt-in and preserve r14 behavior when unset (the `FusedMarkovSampler` index bounds clamp in patch 48 is always active when `dspark_fused_markov` is enabled).

| variable | default | meaning |
|---|---|---|
| `VLLM_NEAR_ENGRAM_PACKED_UPLOAD` | `0` | `1` packs prestaged Engram H2D uploads (requires `VLLM_NEAR_ENGRAM_PRESTAGE=1`) |
| `VLLM_NEAR_ENGRAM_PACKED_INFWD` | `0` | `1` enables packed Engram upload on the in-forward path |
| `VLLM_NEAR_ENGRAM_FAST_C_TRITON` | `0` | `1` enables fused 2-layer C/OpenMP Engram gather + Triton scatter (`VLLM_NEAR_ENGRAM_OMP_THREADS` controls threads, `VLLM_NEAR_ENGRAM_DEDUP=1` deduplicates tokens) |
| `FLASHINFER_FD_EXCHANGE_DIR` | unset | directory for FlashInfer NVLink one-sided file-descriptor exchange (e.g. a `/dev/shm` path shared across ranks) |
| `VLLM_NEAR_FI_ONESIDED_LAMPORT` | `0` | `1` enables the SM100 lock-free Lamport + PDL path on `FlashInferNVLinkOneSided` (`VLLM_NEAR_FI_ONESIDED_LAMPORT_MAX_TOKENS` optional cap) |
| `VLLM_NEAR_SHM_ALLREDUCE` | `0` | `1` replaces Gloo CPU all-reduce on DP step-sync with `/dev/shm` atomics (`VLLM_NEAR_SHM_AR_SPIN_US`, `VLLM_NEAR_SHM_AR_CHECK`) |
| `VLLM_NEAR_SAFE_NO_GRAPH_MIXING` | `0` | `1` (with `NCCL_GRAPH_MIXING_SUPPORT=0`) enforces stream synchronization on graph-to-eager and eager-to-graph PyNCCL transitions |
| `VLLM_NEAR_LOCAL_GPU_ID` | unset | physical GPU index override for `ParallelConfig.get_local_gpu_index` when all GPUs stay visible in `CUDA_VISIBLE_DEVICES` for NVLink `cuda_ipc` P/D |
| `VLLM_INCREMENTAL_TOKENIZE` | `0` | `1` enables special-token-cut incremental prompt tokenization for both left and right `truncation_side` (`VLLM_INCREMENTAL_TOKENIZE_MIN_CHARS`, `VLLM_INCREMENTAL_TOKENIZE_SHADOW_RATE`) |
| `VLLM_NEAR_FI_PRELOAD_DIR` | unset | directory holding FlashInfer autotune JSONs to seed before warmup; bundled SM100 tables live under `/usr/share/nearai/vllm-v0.34.0-dsv41-b200-r4/fi-autotune/16k` (decode/general) and `/usr/share/nearai/vllm-v0.34.0-dsv41-b200-r4/fi-autotune/64k` (high-batch prefill) |
| `VLLM_NEAR_ENGRAM_ASYNC_INFWD` | `0` | `1` enables background-thread CPU/OpenMP gather and side-stream H2D/Triton dequantization for uncaptured in-forward Engram steps above `VLLM_NEAR_ENGRAM_ASYNC_MIN_NT` (default `2049`, `VLLM_NEAR_ENGRAM_ASYNC_OMP_THREADS` controls threads, `VLLM_NEAR_ENGRAM_PF_DIST` sets prefetch distance, `VLLM_NEAR_ENGRAM_ASYNC_STATS=1` enables periodic wait summaries) |
| `VLLM_NEAR_PRESTAGE_OPT` | `0` | `1` slices host Engram prestage hashes to real tokens in private cacheable RAM and skips redundant in-graph hash computation when CPU prestage is active |
| `DS41F_MEGA_ATTN_WOB_LORA` | `0` | `1` enables SM100 `DeepseekV4MegaAttnAttention` when LoRA targets only `wo_b` (fail-closed if any other attention child carries a LoRA wrapper) |
| `DS41F_MEGAMOE_WOB_LORA` | `0` | `1` permits FlashInfer MegaMoE backends when `target_modules` excludes MoE layers (e.g. `wo_b` only) |
| `DS41F_R1_LORA_FUSE` | `0` | `1` enables meta-safe rank-1 LoRA epilogue fusion on `wo_b` (`--max-lora-rank 1`, `DS41F_R1_LORA_VERIFY_FIRST=1` checks Step-1 parity) |
| `VLLM_LAB_FAST_LAUNCH` | `0` | `1` activates precomputed `kernel_launcher` dispatch plans and memoized `MHCPreNormKernel` warmup executors |
| `DS41F_DSPARK_L0_BROADCAST` | `0` | `1` passes 2D inputs to DSpark layer 0 and pre-sums `hc_attn_fn` across `hc_mult` copies |
| `DS41F_MEGA_MHC_AUX` | `0` | `1` allows single-kernel DeepGEMM `mega_mhc` on DSpark auxiliary hidden-state layers |

## Patches 49 to 52: split HBM Engram, zero-sync LoRA, hybrid suffix DSpark, and NF4 HBM Engram

All feature switches added by patches 49 to 52 are opt-in and preserve b200-r3 behavior when unset.

| variable | default | meaning |
|---|---|---|
| `DS41F_ENGRAM_HBM_HASH_IDX` | unset | comma-separated Engram hash-layer indices (e.g. `0`) kept in FP8 HBM while other Engram layers remain on CPU offload |
| `DS41F_ENGRAM_HBM_NF4_IDX` | unset | comma-separated Engram hash-layer indices (e.g. `1`) quantized at load time to GPU-resident packed NF4 group-32 with BF16 scales |
| `DS41F_ADAPTIVE_VERIFY_LORA` | `0` | `1` permits LoRA with adaptive speculative verification and rebuilds Punica metadata on GPU from post-reallocation `query_start_loc` and `cu_num_logits` |
| `DS41F_ZEROSYNC_PUNICA` | `0` | `1` builds Punica GPU token/sampler metadata from CPU-side active slot sets without per-step device-to-host syncs |
| `DS41F_COMPRESSOR_BLOCK_SIZE` | `8` | positive integer lower bound on the DeepSeek-V4.1 sparse-attention compressor block size to keep KV block alignment uniform across P/D roles with different speculative lookaheads |
| `DS41F_HYBRID_SUFFIX_DSPARK` | `0` | `1` enables the GPU-resident hybrid suffix + DSpark speculator bridge |
| `DS41F_DSPARK_CORE_STEPS` | target `num_speculative_tokens` | positive integer decoupling DSpark parallel drafting steps from target `num_speculative_tokens` |
| `DS41F_HYBRID_DSPARK_CORE_K` | `6` | number of leading draft positions retained for pure DSpark when suffix drafting does not trigger |
| `DS41F_HYBRID_CORE_FLOOR` | `0.85` | minimum confidence score applied to retained DSpark core positions (`0.0` preserves the DSpark confidence head unchanged) |
| `DS41F_SUFFIX_CONF_FLOOR` | `0.96` | minimum confidence score applied to suffix-overridden draft positions (`0.0` uses the online Beta-Bernoulli survival estimate) |
| `DS41F_SUFFIX_MAX_DEPTH` | `24` | maximum suffix match depth tracked in the GPU suffix index |
| `DS41F_SUFFIX_CORPUS_TOKENS` | `1048576` | shared cross-request GPU token ring capacity (`0` disables corpus lookup) |
| `DS41F_SUFFIX_MIN_DEPTH` | `6` | minimum matching suffix length required before hard/causal suffix stitching activates |
| `DS41F_SUFFIX_ULTRA_DEPTH` | `16` | matching suffix length at which position 0 is also overridden (`0` keeps causal DSpark gating on position 0 at all depths) |
| `DS41F_SUFFIX_CAUSAL_GATE` | `0` | `1` retains DSpark's sampled token and probability at position 0 and stitches suffix tokens onto positions `1..K-1` only when position 0 agrees with the suffix |
| `DS41F_SUFFIX_SOFT_DEPTH` | `4` | lower match depth for survival-compared soft suffix activation (`0` disables soft activation) |
| `DS41F_SUFFIX_SOFT_MARGIN` | `0.30` | expected-survival margin required for soft suffix activation over DSpark |
| `DS41F_SUFFIX_MIN_EMIT` | `5` | minimum number of valid continuation tokens required to emit a suffix draft |
| `DS41F_CG_SLACK_FILL` | `0` | `1` expands adaptive verification's token budget up to the next captured CUDA graph size |
| `DS41F_FUSED_MARKOV_ADAPTIVE` | `0` | `1` allows `FusedMarkovSampler` together with adaptive speculative verification |

OS: openssl/libssl3t64 3.0.13-0ubuntu3.18, libc6/libc-bin/libc6-dev/libc-dev-bin 2.39-0ubuntu8.13
and linux-libc-dev 6.8.0-155.155, pinned by exact version; the `nearai.os.packages` label lists
all of them. The image needs no Python package upgrades.

To bump an apt pin, change the version in every place it appears: the `pkgs=` list and the
`apt-get install` arguments in the `Dockerfile`, and the `nearai.os.packages` and
`nearai.os.linux_libc_dev` labels. Then refresh `SHA256SUMS` and the `Dockerfile` and `SHA256SUMS`
pins in the publish workflow.

`apply-patches.py` refuses any vLLM other than 0.34.0, any FlashInfer other than 0.7.3 and any original
`flashinfer/jit/attention/modules.py` other than the expected file, dry-runs and applies the patches in order,
and checks every touched file against `PATCHED-FILES.sha256`. Publish with
`.github/workflows/publish-vllm-v0.34.0-dsv41-b200-r4.yaml` from a merged commit on main.
