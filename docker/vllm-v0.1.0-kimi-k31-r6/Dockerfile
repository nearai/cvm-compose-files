FROM vllm/vllm-openai@sha256:904520f3fefc32414abcedf6ba8dadc9c5978db1bcdaf40f58d6b9036ef30a99

LABEL org.opencontainers.image.title="vLLM Kimi-K3.1 Multi-LoRA confidential-compute production derivative"
LABEL org.opencontainers.image.description="vLLM kimi-k31 (266e88c05) with per-layer non-uniform routed expert counts, Multi-LoRA support on KimiLinearForCausalLM and KimiK3ForConditionalGeneration with fused-kernel fallbacks, attention-only MoE LoRA, confidential-compute explicit copies and unicast NVLink collectives, specialized decode kernels, DEP8 MegaMoE and prefill/decode runtime fusions, opt-in unpruned DEP8 sub-4-bit NVFP4 MoE runtime with SM100 PDL kernels, opt-in FlashInfer decode autotune preload, opt-in KV-aware DP8 routing and CC-pinned host-RAM L2 prefix offload, opt-in zero-drift dense HBM reclamation (INT8 embeddings, FP8 lm_head and ViT), opt-in ZeroSync Punica LoRA, opt-in SM100 CuTe-DSL per-row INT8 KDA state compression, bounded request handling, and pinned OpenSSL and glibc versions"
LABEL org.opencontainers.image.version="v0.1.0"
LABEL nearai.vllm.base="vllm/vllm-openai:kimi-k31"
LABEL nearai.vllm.base.linux_amd64.digest="sha256:88175ddf4f59944ccbb24c6b60c1bc535a160be3c4f09a3b08702c5e301a599e"
LABEL nearai.vllm.upstream.revision="266e88c051ca46607fd9de20216bd58426f80052"
LABEL nearai.build.recipe="docker/vllm-v0.1.0-kimi-k31-r6/Dockerfile"
LABEL nearai.vllm.patch_series="01-39"
LABEL nearai.vllm.patched_files_sha256="0a360b705f0eb9f639ff1d2f3f8906332c00b4af0420028e90d86af92d3dcbf3"
LABEL nearai.os.linux_libc_dev="6.8.0-155.155"
LABEL nearai.os.packages="openssl=3.0.13-0ubuntu3.18 libssl3t64=3.0.13-0ubuntu3.18 libc6=2.39-0ubuntu8.13 libc-bin=2.39-0ubuntu8.13 libc6-dev=2.39-0ubuntu8.13 libc-dev-bin=2.39-0ubuntu8.13 linux-libc-dev=6.8.0-155.155"

COPY PROVENANCE SHA256SUMS PATCHED-FILES.sha256 apply-patches.py trivy-ignore.yaml /usr/share/nearai/vllm-v0.1.0-kimi-k31-r6/
COPY patches/ /usr/share/nearai/vllm-v0.1.0-kimi-k31-r6/patches/
COPY fi-autotune/ /usr/share/nearai/vllm-v0.1.0-kimi-k31-r6/fi-autotune/
COPY ep8-perm/ /usr/share/nearai/vllm-v0.1.0-kimi-k31-r6/ep8-perm/
COPY unpruned-runtime/ /usr/share/nearai/vllm-v0.1.0-kimi-k31-r6/unpruned-runtime/

RUN cd /usr/share/nearai/vllm-v0.1.0-kimi-k31-r6 \
    && grep -v '  tests/' SHA256SUMS | sha256sum --check --strict - \
    && python3 apply-patches.py \
    && test -z "$(find /usr/local/lib/python3.12/dist-packages/vllm /usr/local/lib/python3.12/dist-packages/flashinfer /usr/local/lib/python3.12/dist-packages/humming \( -name '*.orig' -o -name '*.rej' \) -print -quit)" \
    && python3 -m compileall -q $(awk '$2 ~ /\.py$/ {print "/usr/local/lib/python3.12/dist-packages/" $2}' PATCHED-FILES.sha256) \
    && if [ -d /usr/local/cuda/include ] && [ -d /usr/local/lib/python3.12/dist-packages/nvidia/cu13/include ]; then \
         for h in /usr/local/lib/python3.12/dist-packages/nvidia/cu13/include/*.h; do \
           b="$(basename "$h")"; if [ ! -e "/usr/local/cuda/include/$b" ]; then ln -s "$h" "/usr/local/cuda/include/$b"; fi; \
         done; \
       fi \
    && python3 /usr/share/nearai/vllm-v0.1.0-kimi-k31-r6/unpruned-runtime/build_runtime.py \
    && python3 -m compileall -q /usr/share/nearai/vllm-v0.1.0-kimi-k31-r6/unpruned-runtime \
    && (cd / && CUDA_VISIBLE_DEVICES= python3 -c "import sys; sys.path.insert(0, '/usr/share/nearai/vllm-v0.1.0-kimi-k31-r6/unpruned-runtime'); import humming, dep8_v22_runtime; assert hasattr(humming.config.LayerConfig, 'use_mixed_b3_b2'); _ops = dep8_v22_runtime._get_dep8_ops(); assert hasattr(_ops, 'ep_nvfp4_p2p_dispatch') and hasattr(_ops, 'ep_count_local_pairs') and hasattr(_ops, 'ep_fused_unpermute_combine_rmsnorm') and hasattr(_ops, 'quant_bf16_to_mxfp4_mse3'); import vllm.connections, vllm.sampling_params, vllm.distributed.utils, vllm.v1.conf_compute_utils, vllm.v1.core.sched.admission_p26, vllm.v1.core.sched.scheduler, vllm.v1.engine.async_llm, vllm.v1.engine.core_client, vllm.v1.engine.output_processor, vllm.v1.worker.gpu_worker, vllm.v1.worker.gpu.model_runner, vllm.v1.worker.gpu.model_states.recoverssm, vllm.v1.worker.gpu.spec_decode.dspark.utils, vllm.model_executor.layers.attention.mla_attention, vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe, vllm.model_executor.layers.fused_moe.layer, vllm.model_executor.layers.fused_allreduce_gemma_rms_norm, vllm.model_executor.model_loader.weight_utils, vllm.model_executor.models.qwen3_dflash, vllm.model_executor.warmup.kernel_warmup, vllm.model_executor.warmup.kimi_k3_triton_warmup, vllm.v1.attention.ops.cp_common, vllm.v1.simple_kv_offload.cuda_mem_ops, vllm.v1.simple_kv_offload.worker, vllm.lora.punica_wrapper.punica_gpu, kimi_exp81_reclaim_helpers, kimi_exp81_kda_int8_helpers, kimi_exp81_kda_int8_cutedsl, vllm.utils.platform_utils, vllm.models.kimi_k3.common.dsa_cache, vllm.models.kimi_k3.nvidia.model, vllm.models.kimi_k3.nvidia.model_state, vllm.models.kimi_k3.nvidia.kda, vllm.models.kimi_k3.nvidia.kda_metadata, vllm.models.kimi_k3.nvidia.mla, vllm.models.kimi_k3.nvidia.dsa, vllm.models.kimi_k3.nvidia.latent_moe_runner, vllm.models.kimi_k3.nvidia.low_latency_gemm, vllm.models.kimi_k3.nvidia.ops.dsa_indexer, vllm.models.kimi_k3.nvidia.ops.kda_conv, vllm.models.kimi_k3.nvidia.ops.recoverssm, vllm.models.kimi_k3.nvidia.recoverssm.kernels, vllm.models.kimi_k3.nvidia.specialized_decode.runtime, vllm.models.kimi_k3.nvidia.specialized_decode.runtime.dep, vllm.models.kimi_k3.nvidia.specialized_decode.runtime.hybrid, vllm.models.kimi_k3.nvidia.specialized_decode.runtime.providers, flashinfer.comm.trtllm_ar, flashinfer.fused_moe.utils; from vllm.model_executor.models.interfaces import supports_lora; from vllm.models.kimi_k3.nvidia.model import KimiLinearForCausalLM, KimiK3ForConditionalGeneration; assert supports_lora(KimiLinearForCausalLM) and supports_lora(KimiK3ForConditionalGeneration)")

# libssl and libc6 back the engine's media fetches (TLS, DNS); every version here is pinned exactly.
RUN pkgs="openssl=3.0.13-0ubuntu3.18 libssl3t64=3.0.13-0ubuntu3.18 libc6=2.39-0ubuntu8.13 libc-bin=2.39-0ubuntu8.13 libc6-dev=2.39-0ubuntu8.13 libc-dev-bin=2.39-0ubuntu8.13 linux-libc-dev=6.8.0-155.155" \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        openssl=3.0.13-0ubuntu3.18 libssl3t64=3.0.13-0ubuntu3.18 \
        libc6=2.39-0ubuntu8.13 libc-bin=2.39-0ubuntu8.13 libc6-dev=2.39-0ubuntu8.13 libc-dev-bin=2.39-0ubuntu8.13 \
        linux-libc-dev=6.8.0-155.155 \
    && rm -rf /var/lib/apt/lists/* \
    && for pv in $pkgs; do test "$(dpkg-query -W -f='${Version}' "${pv%%=*}")" = "${pv#*=}" || exit 1; done
