FROM vllm/vllm-openai@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1

LABEL org.opencontainers.image.title="vLLM v0.34.0 DeepSeek-V4.1-Flash B200 P/D and confidential-compute production derivative"
LABEL org.opencontainers.image.description="vLLM v0.34.0 with wo_b-only LoRA on DeepseekV41ForCausalLM, attention-only MoE LoRA, LoRA-aware decoder replay, DP-global prefill cadence, quantized GLM-5.3-Flash MTP draft loading, opt-in GLM-5.3-Flash KDA fp8 projections and contiguous slices, explicit-copy confidential-compute switch, opt-in NIXL UCX progress-thread control, class-aware engine admission, hybrid prefix-cache checkpoints and eviction, pinned CPU KV offload host pool, opt-in packed, fused C/OpenMP, private-staged, async overlapped, split-HBM, and load-time NF4 group-32 HBM Engram lookups, FlashInfer one-sided NVLink all-to-all with opt-in SM100 Lamport path, opt-in SM100 MegaAttn and MegaMoE wo_b-only LoRA unlocks and rank-1 LoRA epilogue fusion, opt-in zero-sync GPU Punica LoRA metadata and adaptive-verification LoRA support, opt-in GPU-resident hybrid suffix and decoupled DSpark speculative drafting with CUDA-graph slack filling, opt-in precomputed warmup FastLaunch, opt-in DSpark layer-0 broadcast and DeepGEMM mega_mhc aux fusion, bounds-guarded FusedMarkovSampler, opt-in shared-memory CPU all-reduce, stream-synchronized NCCL no-graph-mixing guard, per-rank physical GPU override for multi-GPU NVLink cuda_ipc P/D, opt-in incremental special-token prompt tokenization, opt-in SM100 FlashInfer autotune preload, bounded request handling, and pinned OpenSSL and glibc versions"
LABEL org.opencontainers.image.version="v0.34.0"
LABEL nearai.vllm.base="vllm/vllm-openai:v0.34.0"
LABEL nearai.vllm.base.linux_amd64.digest="sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484"
LABEL nearai.vllm.upstream.revision="62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
LABEL nearai.build.recipe="docker/vllm-v0.34.0-dsv41-b200-r4/Dockerfile"
LABEL nearai.vllm.patch_series="01-52"
LABEL nearai.vllm.patched_files_sha256="1fa8b4dfb4d8d9c7707c45e3cc9196beb26a44501c03e48349ca0c50d1c1c928"
LABEL nearai.os.linux_libc_dev="6.8.0-155.155"
LABEL nearai.os.packages="openssl=3.0.13-0ubuntu3.18 libssl3t64=3.0.13-0ubuntu3.18 libc6=2.39-0ubuntu8.13 libc-bin=2.39-0ubuntu8.13 libc6-dev=2.39-0ubuntu8.13 libc-dev-bin=2.39-0ubuntu8.13 linux-libc-dev=6.8.0-155.155"

COPY PROVENANCE SHA256SUMS PATCHED-FILES.sha256 apply-patches.py /usr/share/nearai/vllm-v0.34.0-dsv41-b200-r4/
COPY patches/ /usr/share/nearai/vllm-v0.34.0-dsv41-b200-r4/patches/
COPY fi-autotune/ /usr/share/nearai/vllm-v0.34.0-dsv41-b200-r4/fi-autotune/

RUN cd /usr/share/nearai/vllm-v0.34.0-dsv41-b200-r4 \
    && grep -v '  tests/' SHA256SUMS | sha256sum --check --strict - \
    && test -e /usr/local/lib/python3.12/dist-packages/vllm/v1/conf_compute_utils.py \
    && python3 apply-patches.py \
    && test -z "$(find /usr/local/lib/python3.12/dist-packages/vllm /usr/local/lib/python3.12/dist-packages/flashinfer \( -name '*.orig' -o -name '*.rej' \) -print -quit)" \
    && python3 -m compileall -q $(awk '{print "/usr/local/lib/python3.12/dist-packages/" $2}' PATCHED-FILES.sha256) \
    && if [ -d /usr/local/cuda/include ] && [ -d /usr/local/lib/python3.12/dist-packages/nvidia/cu13/include ]; then \
         for h in /usr/local/lib/python3.12/dist-packages/nvidia/cu13/include/*.h; do \
           b="$(basename "$h")"; if [ ! -e "/usr/local/cuda/include/$b" ]; then ln -s "$h" "/usr/local/cuda/include/$b"; fi; \
         done; \
       fi \
    && (cd / && CUDA_VISIBLE_DEVICES= python3 -c "import vllm.connections, vllm.v1.engine.core, vllm.sampling_params, vllm.v1.conf_compute_utils, vllm.v1.worker.gpu.buffer_utils, vllm.v1.worker.gpu.async_utils, vllm.v1.worker.gpu.spec_decode.utils, vllm.v1.worker.gpu.model_runner, vllm.v1.worker.gpu.spec_decode.dspark.config, vllm.v1.worker.gpu.spec_decode.dspark.speculator, vllm.v1.worker.gpu.spec_decode.dflash.speculator, vllm.v1.worker.gpu.spec_decode.adaptive_verification, vllm.lora.punica_wrapper.punica_gpu, vllm.models.deepseek_v41.compressor, vllm.models.deepseek_v41.decoder_replay_layers, vllm.models.deepseek_v41.nvidia.model, vllm.models.deepseek_v41.nvidia.model_state, vllm.models.deepseek_v41.nvidia.dspark, vllm.models.deepseek_v41.nvidia.ops.fused_markov, vllm.models.deepseek_v41.nvidia.ops.mega_mhc, vllm.models.deepseek_v41.nvidia.ops.mhc, vllm.models.deepseek_v41.common.engram, vllm.models.glm5next.common.mtp, vllm.models.glm5next.common.kda, vllm.v1.core.sched.admission_p26, vllm.v1.core.sched.scheduler, vllm.v1.core.near_prefix_ckpt, vllm.v1.core.near_mamba_evict, vllm.v1.core.kv_cache_coordinator, vllm.model_executor.layers.mamba.checkpoint, vllm.v1.simple_kv_offload.worker, vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler, vllm.v1.simple_kv_offload.manager, vllm.config.lora, vllm.config.parallel, vllm.distributed.device_communicators.all2all, vllm.distributed.device_communicators.pynccl, vllm.distributed.utils, vllm.distributed.near_shm_ar, vllm.renderers.base, vllm.renderers.incremental_tokenize, vllm.model_executor.warmup.flashinfer_autotune_cache, vllm.model_executor.warmup.jit_warmup_fastlaunch, flashinfer.comm.fd_exchange, vllm_near_async_engram, vllm_near_fast_engram, vllm_near_safe_nomix, vllm_near_dsv41_r1_lora, vllm_near_hybrid_suffix_dspark, vllm_near_nf4_engram") \
    && (cd / && CUDA_VISIBLE_DEVICES= python3 -c "from vllm.distributed.kv_transfer.kv_connector.v1.nixl import metadata; assert metadata.NIXL_CONNECTOR_VERSION == 1017") \
    && (cd / && CUDA_VISIBLE_DEVICES= python3 -c "import inspect; from vllm.distributed.nixl_utils import nixl_agent_config, nixl_thread_sync_t; assert nixl_thread_sync_t is not None; assert {'sync_mode', 'enable_prog_thread'} <= set(inspect.signature(nixl_agent_config).parameters)")

# libssl and libc6 back the engine's media fetches (TLS, DNS); every version here is pinned exactly.
RUN pkgs="openssl=3.0.13-0ubuntu3.18 libssl3t64=3.0.13-0ubuntu3.18 libc6=2.39-0ubuntu8.13 libc-bin=2.39-0ubuntu8.13 libc6-dev=2.39-0ubuntu8.13 libc-dev-bin=2.39-0ubuntu8.13 linux-libc-dev=6.8.0-155.155" \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        openssl=3.0.13-0ubuntu3.18 libssl3t64=3.0.13-0ubuntu3.18 \
        libc6=2.39-0ubuntu8.13 libc-bin=2.39-0ubuntu8.13 libc6-dev=2.39-0ubuntu8.13 libc-dev-bin=2.39-0ubuntu8.13 \
        linux-libc-dev=6.8.0-155.155 \
    && rm -rf /var/lib/apt/lists/* \
    && for pv in $pkgs; do test "$(dpkg-query -W -f='${Version}' "${pv%%=*}")" = "${pv#*=}" || exit 1; done
