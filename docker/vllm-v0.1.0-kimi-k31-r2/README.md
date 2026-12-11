# vLLM Kimi-K3.1 for expert-pruned checkpoints with Multi-LoRA and confidential computing

Stock `vllm/vllm-openai:kimi-k31` (`0.1.dev24216+g266e88c05`), pinned by digest, with per-layer
non-uniform routed expert counts, Multi-LoRA support on Kimi K3 and K3.1, confidential-compute
environment switches, opt-in KDA bf16 prewarm and FlashInfer decode autotune preload, bounded
request handling, and pinned OpenSSL and glibc versions. Upstream numbers are vllm-project/vllm
pull requests.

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

## Environment variables

All confidential-computing, specialized-decode, and Kimi serving switches are opt-in; with none
set, the engine keeps its upstream behavior on these paths. Core switches:

| variable | default | meaning |
|---|---|---|
| `VLLM_DISABLE_UVA` | `0` | `1` disables zero-copy UVA host buffer views |
| `VLLM_KIMI_K3_LATENT_MOE_TAIL_FUSION` | `1` | `0` disables latent-MoE tail fusion |
| `VLLM_ALLREDUCE_USE_FLASHINFER` | upstream | `0` disables FlashInfer IPC all-reduce in fused all-reduce + Gemma RMSNorm |
| `VLLM_DIRECT_CP` | `1` | `0` disables direct symmetric-memory context-parallel exchange |
| `KIMI_PREWARM_KDA_BF16` | `0` | `1` pre-compiles KDA bf16 decode tiles on rank 0 before CUDA graph capture |
| `KIMI_FI_DECODE_AUTOTUNE` | `0` | `1` restricts FlashInfer autotune dummy runs to decode token counts |
| `KIMI_FI_DECODE_MAX_M` | `256` | upper token count for `KIMI_FI_DECODE_AUTOTUNE=1` |
| `KIMI_FI_ONLY_BUCKETS` | unset | comma-separated token counts for targeted FlashInfer autotuning |
| `KIMI_FI_PRELOAD_DIR` | unset | directory holding `autotune_configs_dp0_rank*.json` to install before loading (bundled at `/usr/share/nearai/vllm-v0.1.0-kimi-k31-r2/fi-autotune`) |
| `KIMI_FI_PRELOAD_SKIP_QKVG` | `0` | `1` skips `_autotune_kimi_k3_kda_qkvg` during FlashInfer warmup |
| `KIMI_AUTOTUNE_KDA_QKVG` | `0` | `1` runs KDA overlap autotuning even when `--disable-flashinfer-autotune` is set |
| `VLLM_DCP_Q_REPLICATE` | `0` | `1` replicates DSA `q_b_proj` across the DCP group |

Defaults this image sets, which differ from stock `vllm/vllm-openai:kimi-k31`: 07 takes cached-token
counts from the engine; 08 caps stop lists and bad words; 09 flushes detokenization after 16
incomplete tokens; 10 rejects out-of-range `top_k` and `stream_interval`; 11 rejects a `uuid` over
128 characters; 12 resolves engine-side media fetches to public unicast IPs only and ignores
`HTTP_PROXY`/`HTTPS_PROXY`; 13 keeps no cookies.

The image bundles `fi-autotune/autotune_configs_dp0_rank0.json`, a hashed FlashInfer SM100 tactic
table for Kimi-K3.1 shapes, at `/usr/share/nearai/vllm-v0.1.0-kimi-k31-r2/fi-autotune/`; it is
unused unless `KIMI_FI_PRELOAD_DIR` points to that directory.

The image also symlinks any headers present under
`/usr/local/lib/python3.12/dist-packages/nvidia/cu13/include` and absent from
`/usr/local/cuda/include` so FlashInfer JIT compilation finds them without a wrapper script.

OS: openssl/libssl3t64 3.0.13-0ubuntu3.18, libc6/libc-bin/libc6-dev/libc-dev-bin 2.39-0ubuntu8.13
and linux-libc-dev 6.8.0-155.155, pinned by exact version; the `nearai.os.packages` label lists
all of them. The image needs no Python package upgrades.

`apply-patches.py` refuses any vLLM other than `0.1.dev24216+g266e88c05` and any FlashInfer other
than `0.7.3.dev20261102`, dry-runs and applies the patches in order, and checks every touched file
against `PATCHED-FILES.sha256`. Publish with
`.github/workflows/publish-vllm-v0.1.0-kimi-k31-r2.yaml` from a merged commit on main.
