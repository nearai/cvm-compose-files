# vLLM v0.35.0 for DeepSeek-V4.1-Flash LoRA and GLM-5.3-Flash

Stock `vllm/vllm-openai` v0.35.0, pinned by digest, with DeepSeek-V4.1-Flash LoRA and confidential-computing
patches, a FlashInfer 0.7.6.post1 workspace check adjustment, quantized GLM-5.3-Flash MTP draft loading,
opt-in GLM-5.3-Flash KDA options, opt-in prefix-cache checkpoint and eviction options for hybrid Mamba/KDA
models, an opt-in pinned host pool for the CPU KV offload connector, bounded request handling and opt-in
caller multimodal UUIDs, metadata-only warning and error records from vLLM's `init_logger` loggers, an
xgrammar 0.2.9 native module whose log lines hold only the time, source location and level, and pinned
OpenSSL and glibc versions. Upstream numbers are vllm-project/vllm pull requests or commits and name where
a patch comes from.

Four patches from the v0.34.0 series (`docker/vllm-v0.34.0-dsv41-r16`) are upstream in v0.35.0 and have no
file here: stop/bad-words bounds (#54721), NIXL agent thread sync (#59877), Mamba mid-block state caching
(#67717), and NIXL Mamba checkpoint backoff (#67064, opt-in via `kv_connector_extra_config`). The remaining
patches plus three v0.35.0 additions (`09-stop-token-ids-set-refresh`, `15-mm-caller-uuid-opt-in`, and
`35-glm5next-python-mm-processor`) are numbered `01-35` without gaps.

| patch | what it does | origin |
|---|---|---|
| 01-dsv41-supports-lora-wo-b | the DS4.1 vision-language model accepts LoRA only when the adapter targets `wo_b` alone (no tower or connector LoRA) | NEAR |
| 02-moe-lora-only-when-targeted | builds MoE LoRA wrappers only when MoE modules are targeted | NEAR |
| 03-cc-disable-uva | `VLLM_NEAR_DISABLE_UVA=1` keeps the engine on explicit copies, so the GPU reads only memory it owns; checked before upstream's own detection | NEAR |
| 04-engram-cpu-gather | gathers host Engram rows on the CPU under CC; inert with `cpu_offload:false` | NEAR |
| 05-engram-fast-gather | one host sync per step and pinned async H2D for patch 04; inert with `cpu_offload:false` | NEAR |
| 06-engram-peer-reads-kill-switch | `VLLM_NEAR_ENGRAM_PEER_READS=0` keeps the DP-collective Engram lookup instead of peer-HBM reads | NEAR |
| 07-error-sanitizer-linear-time | the error-message path sanitizer runs in time linear in the message length | NEAR, from #60233 |
| 08-cached-tokens-from-engine-only | cached-token counts come from the engine; a client-sent count applies only with `VLLM_TRUST_REMOTE_PREFILL_CACHED_TOKENS=1` | #64918 |
| 09-stop-token-ids-set-refresh | refreshes `_stop_token_ids_set` after `update_from_generation_config` appends extra EOS token ids | NEAR |
| 10-detok-bounded-holdback | flushes incremental detokenization after 16 tokens that never complete a UTF-8 character | #63668 |
| 11-engine-add-rollback | rolls back request state when engine add fails; requests with `top_k` below -1 or above 2**63-1, or `stream_interval` above 2**63-1, are rejected with a validation error; the Cohere `k` field has the same bound | #56212, extended |
| 12-mm-uuid-length-cap | caps a multimodal `uuid` at 128 characters, also for the renderer's direct `multi_modal_uuids` and for client-supplied multimodal feature hashes | #57221, extended |
| 13-media-fetch-public-ips-only | engine-side media fetches resolve to public unicast IPs only (loopback, private, link-local, multicast, NAT64 and reserved addresses are refused), pin the resolved IP and re-check it after a redirect; both clients ignore proxy environment variables; the per-IP pool cache holds at most 64 pools and is closed with the session | #57825, extended |
| 14-media-client-no-cookies | shared media HTTP clients keep no cookies: a `Set-Cookie` response header is not stored or sent back | #56588 |
| 15-mm-caller-uuid-opt-in | multimodal items are hashed by content with the `content:` domain tag by default; caller-supplied multimodal UUIDs apply only when `VLLM_TRUST_CALLER_MM_UUID=1`, under the separate `uuid:` domain tag | NEAR, on top of #66473 |
| 16-cc-explicit-copies | confidential-compute mode comes from `VLLM_CONFIDENTIAL_COMPUTE=1` alone (no hardware auto-detection); a failed D2H copy raises at the next event, stream or device synchronize or query; `VLLM_CONFIDENTIAL_COMPUTE_KEEP_UVA=1` keeps the runner's UVA buffers | NEAR delta on top of #59981 |
| 17-engram-prestage-full-graph | stages host-memory Engram rows before CUDA graph replay so decode can use FULL graphs; off unless `VLLM_NEAR_ENGRAM_PRESTAGE=1` (needs `VLLM_NEAR_ENGRAM_FAST_GATHER=1`); `VLLM_NEAR_ENGRAM_PRESTAGE_CHECK=N` compares the first N prestaged steps with the in-forward rows and logs counts only | NEAR |
| 18-lora-decoder-replay | with `VLLM_NEAR_LORA_DECODER_REPLAY=1`, decoder SWA bounded replay stays on when LoRA is enabled; the replay rows get their own LoRA token indices, and replay raises an error instead of running without them; replay under a CUDA graph is refused with LoRA; off by default | NEAR |
| 19-dp-global-prefill-cadence | with `VLLM_NEAR_DP_GLOBAL_PREFILL_CADENCE=1` and a prefill schedule interval above 1, data-parallel engine ranks share one prefill release interval via one CPU all-reduce on each release step; the interval halves (floor `VLLM_NEAR_DP_GLOBAL_PREFILL_CADENCE_MIN`, default 2) when any rank was capacity-bound and doubles back after `VLLM_NEAR_DP_GLOBAL_PREFILL_CADENCE_RESTORE` (default 2) clear releases; the three variables must match on all ranks; off by default | NEAR |
| 20-glm5next-mtp-quant-weight-mapper | the GLM-5.3-Flash MTP draft applies the quantization config's checkpoint weight and cache-scale mappers to its own layer's weights, so a W4AFP8 checkpoint's routed-expert tensors load under the packed names the W4A8 MoE method registers | NEAR, glm5next counterpart of #68632 |
| 21-glm5next-kda-fp8-projections | with `VLLM_NEAR_KDA_FP8=1`, the GLM-5.3-Flash KDA layer's `in_proj_qkvbfg_a` and `o_proj` linears are quantized online to fp8 (per-output-channel weight scale, dynamic per-token activation scale) while the weights load; other KDA parameters keep their dtype; off by default | NEAR |
| 22-glm5next-kda-contiguous-slices | with `VLLM_NEAR_KDA_SLICE=1`, the KDA layer in a mixed spec-decode step (when fused FlashInfer decode is inactive) uses slices instead of `index_select` and `index_copy_` when the spec and non-spec tokens are two contiguous ranges, decided from host-side metadata without a device sync; `VLLM_NEAR_KDA_SLICE_VERIFY=1` checks the plan against the index tensors (debugging only); off by default | NEAR |
| 23-nixl-no-progress-thread | the NIXL KV connector reads `enable_prog_thread` (default `true`) from `kv_connector_extra_config` and passes it to its NIXL agent config; with `false`, the UCX progress thread is off and the engine drives UCX progress from its own step calls; a non-boolean value stops the engine at startup | NEAR |
| 24-flashinfer-cc-pinned-workspace-check | FlashInfer SM90 sparse MLA FP8 KV under confidential computing: the planner accepts an unpinned CPU host scratch workspace while keeping CPU-device and contiguity checks; applies to installed FlashInfer 0.7.6.post1 (`flashinfer/jit/attention/modules.py`) | NEAR |
| 25-class-admission-429 | opt-in class-aware engine admission for prefill engines: an add request that would exceed a per-rank uncached-token backlog limit is refused before KV or connector state is allocated, and the client receives HTTP 429 with `Retry-After`; see "Patch 25" below | NEAR |
| 26-partial-hit-cow-defer | a partial prefix-cache hit whose copy-on-write source block was keyed in the same scheduling step is deferred to the next step so the source block's KV is written before the copy runs | #67451 |
| 27-requery-connector-after-hybrid-reconcile | when a decoder's full-attention prefix hit diverges from its Mamba hit and the first connector query finds nothing to load, the scheduler asks the connector again from the reconciled hit so the decoder loads the missing state instead of recomputing from the older checkpoint | NEAR |
| 28-admission-long-reject-all | with `VLLM_ADMIT_LONG_REJECT_ALL=1`, patch 25's admission refuses every long request (uncached tokens above `VLLM_ADMIT_LONG_CUTOFF_TOKENS`) with `overloaded_long_count`, regardless of in-flight count; P/D requests stay exempt; off by default | NEAR |
| 29-onepass-prompt-checkpoint | with `VLLM_NEAR_ONEPASS_CKPT=1` on a GLM-5.3-Flash KDA layer whose prefill backend supports checkpoints, MTP and `--prefix-match-unit`, a final prompt chunk that stays inside one block exports its prompt checkpoint in the same pass into the first speculative scratch block instead of splitting the chunk in two; scheduler, cache manager and worker share one predicate and read the flag via `MambaManager.Params`; off by default | NEAR |
| 30-prefix-checkpoint-marker | with `VLLM_NEAR_PREFIX_CKPT=1`, a fresh prompt's chunk ends at its stable-prefix checkpoint (the last prefix-match-unit boundary of the shared system prompt and tools) and caches the Mamba/KDA state there so later requests sharing only that prefix resume from it; new module `near_prefix_ckpt.py`; off by default | NEAR |
| 31-mamba-aware-evict | with `VLLM_NEAR_MAMBA_AWARE_EVICT` set (`1`, `true`, `yes`, `on`, `all`, or `hold`), a hybrid model's Mamba/KDA group holds a request's prompt-boundary state referenced until the request is freed and frees attention groups before Mamba groups (superseded-state demotion is native in v0.35.0; `lru` is accepted as a no-op for config compatibility); new module `near_mamba_evict.py`; off by default | NEAR, from #61282 |
| 32-cpu-offload-host-alloc | with `VLLM_NEAR_CPU_OFFLOAD_HOSTALLOC=1`, the host pool of `SimpleCPUOffloadConnector` is one `cudaHostAlloc` allocation carved into per-layer views instead of an mmap pinned in chunks; freed with `cudaFreeHost` at worker shutdown; off by default | NEAR |
| 33-admission-host-tier-hits | patch 25's uncached estimate subtracts the host-tier prefix hit of the CPU offload connector as well as the GPU hit, read with a side-effect-free probe; see "Patch 25" below | NEAR |
| 34-metadata-diagnostics | a record at WARNING or above, or with exception info, from a logger created by `vllm.logger.init_logger` has a message with only an event name and an exception class; the engine-error report adds up to three counts; model-execution and `run_engine_core` failures raise `RuntimeError` with a fixed message; multiprocess-executor workers send no exception text with a failure; see "Patch 34" below | NEAR |
| 35-glm5next-python-mm-processor | registers `Glm5NextMultiModalProcessor` (`Glm4vMultiModalProcessor` subclass) and `Glm4vDummyInputsBuilder` for `Glm5NextForConditionalGeneration` when running the Python frontend (`VLLM_USE_RUST_FRONTEND=0`), keeping `Glm5NextProfilingProcessor` for `VLLM_USE_RUST_FRONTEND=1` | NEAR (from v0.34.0) |

Defaults this image sets, which differ from stock v0.35.0: 07 runs path sanitization in linear time; 08 takes
cached-token counts from the engine; 09 keeps `stop_token_ids_set` synchronized when extra EOS ids are added;
10 flushes detokenization after 16 incomplete tokens; 11 rejects out-of-range `top_k` and `stream_interval`;
12 rejects a `uuid` over 128 characters; 13 resolves engine-side media fetches to public unicast IPs only and
ignores `HTTP_PROXY`/`HTTPS_PROXY`; 14 keeps no cookies; 15 hashes multimodal inputs by content unless
`VLLM_TRUST_CALLER_MM_UUID=1`; 16 turns confidential-compute mode on only from `VLLM_CONFIDENTIAL_COMPUTE=1`;
34 reduces warning and error records from loggers created by `vllm.logger.init_logger` to an event name and an
exception class, and replaces model-execution, `run_engine_core` and worker failure text with fixed messages;
35 registers the Python multimodal processor on `Glm5NextForConditionalGeneration` when `VLLM_USE_RUST_FRONTEND=0`.
xgrammar's native log lines hold only the time, source location and level (see "xgrammar native module").

`VLLM_CONFIDENTIAL_COMPUTE_KEEP_UVA=1` (patch 16) affects only the runner buffers.
`VLLM_NEAR_DISABLE_UVA=1` (patch 03) takes precedence over it.

Patch 17 changes nothing unless `VLLM_NEAR_ENGRAM_PRESTAGE=1` is set.
Patch 18 changes nothing unless `VLLM_NEAR_LORA_DECODER_REPLAY=1` is set.
Patch 19 changes nothing unless `VLLM_NEAR_DP_GLOBAL_PREFILL_CADENCE=1` is set.
Patch 19 does not support elastic expert parallelism or engine fault tolerance: a rank that restarts or joins starts from the base interval, so its collectives do not match its peers'.
Patch 20 changes only how the GLM-5.3-Flash MTP draft loads its weights.
Patches 21 and 22 change nothing unless `VLLM_NEAR_KDA_FP8=1` or `VLLM_NEAR_KDA_SLICE=1` is set.
Patch 23 changes nothing unless `enable_prog_thread` is set to `false` in `kv_connector_extra_config`.
Patch 24 relaxes only the pinned-memory check in FlashInfer's workspace validation; it changes nothing else.
Patch 25 changes nothing unless a `VLLM_ADMIT_*` limit is set.
Patch 26 matters only on hybrid models with prefix caching when the server runs with `--prefix-match-unit`.
Patch 27 runs only on a decoder whose full-attention and Mamba prefix hits diverge on a connector that allows it (NIXL).
Patch 28 changes nothing unless `VLLM_ADMIT_LONG_REJECT_ALL` is set.
Patches 29 to 32 change nothing unless `VLLM_NEAR_ONEPASS_CKPT=1`, `VLLM_NEAR_PREFIX_CKPT=1`, `VLLM_NEAR_MAMBA_AWARE_EVICT` or `VLLM_NEAR_CPU_OFFLOAD_HOSTALLOC=1` is set.

Limits of patches 21 and 22. The variables take effect at start-up: `VLLM_NEAR_KDA_SLICE` is read once at
import and `VLLM_NEAR_KDA_FP8` when each KDA layer is built.

- `VLLM_NEAR_KDA_FP8=1` (patch 21) is not checked for shapes at startup.
  The merged `in_proj_qkvbfg_a` projection has, per rank, an output width of
  `3 * (num_heads * head_dim / tp) + num_heads / tp + 2 * head_dim` (the two `head_dim` shards are replicated, not split).
  The fp8 kernels may need `num_heads / tp` to be a multiple of 16. If it is not, kernel selection can fail or fall
  back to a slower path when the weights load.
- The fp8 override replaces the layer's quantization config, assuming the checkpoint stores `in_proj_qkvbfg_a`
  and `o_proj` in bf16. A checkpoint storing these projections already quantized is not supported.
- A separate online-quantization config is built for each layer, so the loader's per-layer quantization summary may not combine them.
- `VLLM_NEAR_KDA_SLICE=1` (patch 22) applies when fused FlashInfer decode is inactive (`num_fused_decodes == 0`) and
  the spec-decode and non-spec tokens form one contiguous block each, with all spec sequences first or all non-spec
  sequences first. Any other layout takes the stock `index_select` path for that step. `VLLM_NEAR_KDA_SLICE_VERIFY=1`
  checks the plan (one device sync per step, debugging only).

## Patch 25: class-aware admission (HTTP 429 + Retry-After)

Off unless a limit below is set; with none set, behavior is unchanged. The engine core and the API server both
read these variables from the container's environment.

| variable | default | meaning |
|---|---|---|
| `VLLM_ADMIT_SHORT_MAX_TOKENS` | unset (off) | refuse a short request when the uncached tokens already queued for prefill plus its own exceed this, per engine core |
| `VLLM_ADMIT_LONG_MAX_INFLIGHT` | unset (off) | refuse a long request when this many long requests are already admitted and have not finished prefill, per engine core |
| `VLLM_ADMIT_LONG_YIELD_SHORT_TOKENS` | unset (off) | refuse a long request while queued short uncached tokens exceed this |
| `VLLM_ADMIT_LONG_CUTOFF_TOKENS` | 65536 | uncached prompt tokens at or below this make a request short |
| `VLLM_ADMIT_RETRY_AFTER_SHORT_S` | 1 | `Retry-After` seconds for a refused short request |
| `VLLM_ADMIT_RETRY_AFTER_LONG_S` | 10 | `Retry-After` seconds for a refused long request |
| `VLLM_ADMIT_LONG_REJECT_ALL` | unset (off) | patch 28: `1`, `true`, `yes` or `on` refuses every long request, regardless of in-flight count; meant for a decode engine run with `VLLM_ADMIT_ROLE=prefill`, so that a direct request that misses the decoder's prefix cache is refused while P/D requests stay exempt |
| `VLLM_ADMIT_ROLE` | unset | forces the role for any engine, including one with no KV connector; with `prefill` the engine sheds like a prefill engine (a `kv_producer` engine does so without it) |

- A lone short request is always admitted, even one larger than the limit: a short request is refused only if the
  short backlog is above zero and the backlog plus its own uncached tokens exceed `VLLM_ADMIT_SHORT_MAX_TOKENS`.
- Naming: the module (`admission_p26`), its class, the `_p26_*` request attributes and the test variables use
  "p26"/"P26"; the patch file is number 25 in this series.
- Class is by uncached tokens: the prompt length minus the GPU and host-tier prefix-cache hits, read with
  side-effect-free probes at the moment of the decision. A long conversation with a warm cache counts as short.
- Patch 33, host tier: when the scheduler's connector is, or a `MultiConnector` child of it is, the simple CPU offload
  connector, the hit in its host cache past the GPU hit is subtracted too. The probe is the cache coordinator's
  `find_longest_cache_hit` with the scheduler's own arguments (GPU hit rounded down to a block, hashes after it,
  `num_tokens - 1` as the limit; no hit when the request skips external reads or a chunked-local group is misaligned).
  It never calls `get_num_new_matched_tokens`, so nothing is pinned or recorded. The connector is looked up once per
  engine core. If the host probe raises, the GPU-only count is used and one warning is logged, in patch 34's form. Each
  add re-probes the host tier for at most 64 not-started queued requests; the rest keep their stored estimate.
- A refused request gets an `overloaded_short`, `overloaded_long_count` or `overloaded_long_yield` error from the engine
  core before the request is added, so it holds no KV blocks or connector state. The API server answers 429 with
  `Retry-After`. The counter `vllm:admission_rejections{reason}` counts refusals per API server process.
- The backlog is recomputed from the scheduler's request table on each add, so finish, abort, disconnect and preemption
  leave no stale count.
- The decode side never sheds: a `kv_consumer` engine, a request that carries remote-prefill parameters, session
  continuations, resumable and pooling requests are admitted. If the GPU probe fails, the request is admitted.
- A streaming request refused by the engine core gets a 200 with an in-stream error, as in stock vLLM; the 429 and
  `Retry-After` reach only non-streaming requests.

`tests/` holds CPU-only tests (`test_admission.py`, `test_real_scheduler.py`). They are hashed in `SHA256SUMS` for
review and are not copied into the image. They run against a patched vLLM tree on `PYTHONPATH` and read three
variables: `P26_ADMISSION` (path to the patched tree's `vllm/v1/core/sched/admission_p26.py`), `P26_UTILS` (vLLM's
`tests/v1/core/utils.py`) and `P26_MODEL` (a local model directory read only for its config).

Known limits of patch 25:

- The backlog is recomputed on every add by re-probing the prefix cache for each request that has not started. The cost
  of one add therefore grows with the queue depth (waiting requests times prompt blocks) and runs on the engine-core
  loop, only when a limit is set.
- The serving layer's `Retry-After` header is derived from the error code and message mapping in the patch. Rewording
  those messages without updating the mapping drops the header; the 429 status is unaffected.

## Patch 26: partial-hit copy-on-write deferral with `--prefix-match-unit`

Patch 26 (backport of vllm-project/vllm#67451) touches `vllm/v1/core/{block_pool,kv_cache_manager,single_type_kv_cache_manager}.py`.
When a partial prefix hit copies a block (copy-on-write) whose source block was keyed in the same scheduling step, the
source's KV is not yet written when the copy runs. The block pool tracks the blocks keyed in the current step and the
cache manager defers such a request to the next step (adding one scheduling step of latency to each affected partial hit).

`tests/` holds `upstream-67451-test.diff` (for vLLM v0.35.0's `tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py`)
and `test_pmu64_block4736.py` (scheduler-level tests at block size 4736 with a prefix match unit of 64 covering both
upstream #67717 and patch 26). Both are CPU-only and run from a vLLM v0.35.0 source tree with patches applied.

## NIXL Mamba checkpoint backoff and patch 27

Upstream v0.35.0 carries NIXL Mamba checkpoint backoff (#67064, `NIXL_CONNECTOR_VERSION == 17`) behind an opt-in
`kv_connector_extra_config` setting: `"mamba_checkpoint_backoff": true` (default `false`).

- With `"mamba_checkpoint_backoff": true` on both P and D, the prefiller stops at the last Mamba checkpoint a local
  prefill would cache, and the decoder loads up to that point and recomputes the prompt tail, so the transferred state
  is prefix-cacheable on D. Both sides of a P/D pair must agree on `"mamba_checkpoint_backoff"` (push mode includes it
  in the compatibility hash).
- With `"mamba_checkpoint_backoff": true`, decoders recompute a short prompt tail, so their steps mix prefill and
  decode tokens; run decoders with `--compilation-config` `cudagraph_mode` `FULL_AND_PIECEWISE` and capture sizes up
  to 2048 so mixed steps use CUDA graphs.
- Patch 27. NIXL lets a decoder report a full-attention hit longer than its Mamba hit. When the full-attention hit
  already reaches the load target, the first connector query returns nothing and the scheduler reconciles to the hit
  every group agrees on. Patch 27 queries the connector again from that reconciled point so the decoder loads the blocks
  up to the cut instead of recomputing from the older checkpoint. The re-query is skipped for requests that skip reading
  external KV, with bounded SWA replay, with an auxiliary output connector, and for an unaligned reconciled hit.

`tests/test_nixl_checkpoint_cut.py` holds the CPU tests for upstream `mamba_checkpoint_backoff`, push-mode compatibility
hash enforcement, and patch 27's re-query. They import the patched vLLM and run inside the built image without a GPU.

## Patches 29 to 32: checkpoint, eviction and host-pool options for hybrid models

All four are off by default.

| variable | default | meaning |
|---|---|---|
| `VLLM_NEAR_ONEPASS_CKPT` | unset (off) | `1` turns on patch 29 for each engine whose environment sets it; read when the cache config is built (scheduler and worker read it via `MambaManager.Params` and `MambaBase`) |
| `VLLM_NEAR_PREFIX_CKPT` | unset (off) | `1` turns on patch 30; read once when the scheduler is built |
| `VLLM_NEAR_PREFIX_CKPT_MARKER_IDS` | unset | comma-separated token ids; the first occurrence of any of them in a prompt, plus one, is the stable-prefix length (the chat template's first user-turn role token). A request can also set `stable_prefix_tokens` in `vllm_xargs` (0 turns it off for that request) |
| `VLLM_NEAR_PREFIX_CKPT_MIN_TOKENS` | 512 | a stable prefix shorter than this is ignored |
| `VLLM_NEAR_PREFIX_CKPT_ADMIT` | `second` | `second` splits at the checkpoint only when the same prefix hash was seen on an earlier request (bounded in-memory set of hashes); `first` splits on first sight |
| `VLLM_NEAR_MAMBA_AWARE_EVICT` | unset (off) | `1` (also `true`, `yes`, `on`, `all`, `hold`) turns on boundary-state hold and attention-first free order; `lru` is accepted as a no-op (superseded-state demotion is native in v0.35.0); any other value stops the engine at startup |
| `VLLM_NEAR_CPU_OFFLOAD_HOSTALLOC` | unset (off) | `1` turns on patch 32 |

- Patch 29 applies to a KDA layer whose prefill backend supports checkpoints (FlashKDA or FlashInfer), with
  `num_speculative_tokens` of 1 or more and `--prefix-match-unit`; with the Triton prefill backend or without MTP the
  chunk split is unchanged. A chunk that crosses a block boundary already takes the single-pass path in stock vLLM.
- Patch 30 stores only a placement hint on the request. The state cached at the checkpoint is the model's own state
  after the request's first tokens, keyed by the hash of those tokens (and cache salt) like any prefix-cache entry. A
  wrong hint costs at most one extra prefill pass for that request.
- Patch 31 `hold` takes one extra reference on the one reusable block per running request until it is freed.
- Patch 32 allocates the whole pool with one `cudaHostAlloc` call per worker, sized as the sum of the per-layer bytes
  rounded up to the page size; `cpu_hugepage_block_size` is ignored on this path. The boot log line
  `SimpleCPUOffloadWorker [CPU]: host pool bytes=N method=cudaHostAlloc` reports the size.

Image-level requirements:

- Prefill engines that use the host pool run `--kv-transfer-config` with a `MultiConnector` holding the NIXL connector
  and `SimpleCPUOffloadConnector` with `kv_role` `kv_both`, `lazy_offload` `false` and `cpu_bytes_to_use` set, in a
  container with `VLLM_NEAR_CPU_OFFLOAD_HOSTALLOC=1` and an unlimited memlock ulimit, and without
  `--kv-offloading-size`, which replaces the NIXL connector.
- Pinned host memory is `cpu_bytes_to_use` per data-parallel rank, not per container; the host must have that much
  physical memory in addition to the engine's other use.
- The pinned allocation takes longer on first touch than on later runs, so engine start-up takes longer.
- Decoders using `"mamba_checkpoint_backoff": true` run `--compilation-config` `cudagraph_mode` `FULL_AND_PIECEWISE`
  with capture sizes up to 2048.
- Both sides of a P/D pair run matching v0.35.0 NIXL settings (`NIXL_CONNECTOR_VERSION == 17` and matching
  `"mamba_checkpoint_backoff"`).

`tests/` holds CPU tests for these patches: `test_onepass_scheduler_manager.py` (scheduler split, cache manager and
worker agreement) and `test_kda_state_reference.py` (reference check of the checkpoint state) run with a patched vLLM
v0.35.0 source tree and vLLM's `tests/` on `PYTHONPATH`, with `--noconftest` and `VLLM_TARGET_DEVICE=cpu`;
`test_host_alloc_pool.py` runs standalone against the patched worker with the CUDA runtime stubbed. None is copied
into the image.

## Patch 34: metadata-only warning and error records

Always on; no variable changes it.

- Every logger created with `vllm.logger.init_logger` passes each record at WARNING or above, and each record with
  exception info at any level, through one function before the record is created. The message becomes a JSON object
  with `event` (`vllm_diagnostic`, or `engine_execution_error` for the engine-error report below) and
  `exception_class`: `MemoryError`, `TimeoutError`, `ValueError`, `TypeError`, `AssertionError`, `RuntimeError` or
  `OSError` when the exception is an instance of one of them (checked in that order), `Exception` for any other
  exception and `none` without one. Message arguments, exception text, tracebacks, `extra` fields and stack
  information are dropped. The record keeps its level, logger name, timestamp and source file and line.
- INFO and DEBUG records without exception info are unchanged, and so are records from loggers not created with
  `init_logger`.
- An exception caught by the engine core's model-execution error handler (`log_error_detail`, around the wait for
  a step's model output) is logged as one record with `event` `engine_execution_error` and, when it can read them,
  three counts (`new_requests`, `cached_requests` and `scheduled_tokens`), then raised as
  `RuntimeError("Model execution failed") from None`; with engine fault tolerance on, the `fault_info` in the
  engine's fault-tolerance status is then `RuntimeError`. An exception raised outside that handler, such as while
  a step is submitted, keeps its own class there. An engine core process started by `run_engine_core` raises
  `RuntimeError("Engine process failed") from None` when building the engine core or its busy loop raises.
- A worker of the multiprocess executor reports a failed call with the fixed message `Worker execution failed`; a
  failure that carries KV connector output sends that output and no message. With that executor, a runtime LoRA load
  whose adapter is missing returns HTTP 500 (`InternalServerError`).

`tests/test_metadata_diagnostics.py` (12 tests) is copied into the image and runs against the installed package during
the build. `tests/test_mm_hash_domain.py` (5 tests) is also copied into the image and runs during the build to verify
patch 15's default content-hashing and `VLLM_TRUST_CALLER_MM_UUID=1` opt-in behavior.

## xgrammar native module

The `xgrammar-build` stage rebuilds `xgrammar/libxgrammar_bindings.so` from the xgrammar 0.2.9 sdist, and the image
carries that file in place of the base image's. Every other xgrammar file is the base image's, so the `RECORD` file in
xgrammar's `.dist-info` lists the hash and size of the base image's module.

- `xgrammar/sdist-requirements.txt` pins the sdist by hash, and `xgrammar/build-requirements.txt` pins cmake,
  scikit-build-core and pathspec. The compiler, setuptools-scm and apache-tvm-ffi are the base image's.
- `xgrammar/log-prefix-only.diff` changes `LogMessage` in `cpp/support/logging.h`, the class behind xgrammar's INFO,
  DEBUG and WARNING log lines: a line holds the time (`HH:MM:SS`), the source file and line and the level, and no
  message text.
- The build refuses an installed xgrammar other than 0.2.9 and checks the module against `xgrammar/BUILT-FILES.sha256`.

`tests/test_structured_output_requests.py` (5 tests) is copied into the image and runs during the build, after the
module is replaced, with a byte-level vocabulary built by the test. Its 69 structured-output cases cover JSON schemas,
EBNF and Lark grammars, regular expressions, a choice, structural tags and tool parameters. It verifies that every
request and direct call produces its expected result, that no case marker or pattern appears on stdout or stderr, and
that every stderr line is an xgrammar log line holding only the time, source location and level.

## OS packages and build checks

OS: openssl/libssl3t64 3.0.13-0ubuntu3.18, libc6/libc-bin/libc6-dev/libc-dev-bin 2.39-0ubuntu8.13
and linux-libc-dev 6.8.0-155.155, pinned by exact version; the `nearai.os.packages` label lists
all of them. The image needs no Python package upgrades.

`apply-patches.py` refuses any vLLM other than 0.35.0, any FlashInfer other than 0.7.6.post1 and any original
`flashinfer/jit/attention/modules.py` other than the expected file, dry-runs and applies the patches in order with
`--fuzz=0`, and checks every touched file against `PATCHED-FILES.sha256`.
