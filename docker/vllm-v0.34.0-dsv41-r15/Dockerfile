FROM vllm/vllm-openai@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1

LABEL org.opencontainers.image.title="vLLM v0.34.0 DeepSeek-V4.1-Flash LoRA and GLM-5.3-Flash production derivative"
LABEL org.opencontainers.image.description="vLLM v0.34.0 with GLM-5.3-Flash and DeepSeek-V4.1 support, bounded request handling, and scalar warning and error diagnostics"
LABEL org.opencontainers.image.version="v0.34.0"
LABEL nearai.vllm.base="vllm/vllm-openai:v0.34.0"
LABEL nearai.vllm.base.linux_amd64.digest="sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484"
LABEL nearai.vllm.upstream.revision="62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
LABEL nearai.build.recipe="docker/vllm-v0.34.0-dsv41-r15/Dockerfile"
LABEL nearai.vllm.patch_series="01-36"
LABEL nearai.vllm.patched_files_sha256="d5f7a01e7310d112c3d3b9711d3e94867825a65248fca3b90710f713e4353840"
LABEL nearai.os.linux_libc_dev="6.8.0-151.151"
LABEL nearai.os.packages="openssl=3.0.13-0ubuntu3.16 libssl3t64=3.0.13-0ubuntu3.16 libc6=2.39-0ubuntu8.12 libc-bin=2.39-0ubuntu8.12 libc6-dev=2.39-0ubuntu8.12 libc-dev-bin=2.39-0ubuntu8.12 linux-libc-dev=6.8.0-151.151"

COPY PROVENANCE SHA256SUMS PATCHED-FILES.sha256 apply-patches.py /usr/share/nearai/vllm-v0.34.0-dsv41-r15/
COPY patches/ /usr/share/nearai/vllm-v0.34.0-dsv41-r15/patches/

COPY tests/test_metadata_diagnostics.py /usr/share/nearai/vllm-v0.34.0-dsv41-r15/tests/

RUN cd /usr/share/nearai/vllm-v0.34.0-dsv41-r15 \
    && grep -v '  tests/' SHA256SUMS | sha256sum --check --strict - \
    && test -e /usr/local/lib/python3.12/dist-packages/vllm/v1/conf_compute_utils.py \
    && grep '  tests/test_metadata_diagnostics.py$' SHA256SUMS | sha256sum --check --strict - \
    && python3 apply-patches.py \
    && python3 tests/test_metadata_diagnostics.py -v \
    && test -z "$(find /usr/local/lib/python3.12/dist-packages/vllm /usr/local/lib/python3.12/dist-packages/flashinfer \( -name '*.orig' -o -name '*.rej' \) -print -quit)" \
    && python3 -m compileall -q $(awk '{print "/usr/local/lib/python3.12/dist-packages/" $2}' PATCHED-FILES.sha256) \
    && (cd / && CUDA_VISIBLE_DEVICES= python3 -c "import vllm.connections, vllm.v1.engine.core, vllm.sampling_params, vllm.v1.conf_compute_utils, vllm.v1.worker.gpu.buffer_utils, vllm.v1.worker.gpu.async_utils, vllm.v1.worker.gpu.spec_decode.utils, vllm.models.deepseek_v41.decoder_replay_layers, vllm.models.deepseek_v41.nvidia.model, vllm.models.glm5next.common.mtp, vllm.models.glm5next.common.kda, vllm.v1.core.sched.admission_p26, vllm.v1.core.sched.scheduler, vllm.v1.core.near_prefix_ckpt, vllm.v1.core.near_mamba_evict, vllm.v1.core.kv_cache_coordinator, vllm.model_executor.layers.mamba.checkpoint, vllm.v1.simple_kv_offload.worker, vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler, vllm.v1.simple_kv_offload.manager") \
    && (cd / && CUDA_VISIBLE_DEVICES= python3 -c "from vllm.distributed.kv_transfer.kv_connector.v1.nixl import metadata; assert metadata.NIXL_CONNECTOR_VERSION == 1017") \
    && (cd / && CUDA_VISIBLE_DEVICES= python3 -c "import inspect; from vllm.distributed.nixl_utils import nixl_agent_config, nixl_thread_sync_t; assert nixl_thread_sync_t is not None; assert {'sync_mode', 'enable_prog_thread'} <= set(inspect.signature(nixl_agent_config).parameters)")

# libssl and libc6 back the engine's media fetches (TLS, DNS); every version here is pinned exactly.
RUN pkgs="openssl=3.0.13-0ubuntu3.16 libssl3t64=3.0.13-0ubuntu3.16 libc6=2.39-0ubuntu8.12 libc-bin=2.39-0ubuntu8.12 libc6-dev=2.39-0ubuntu8.12 libc-dev-bin=2.39-0ubuntu8.12 linux-libc-dev=6.8.0-151.151" \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        openssl=3.0.13-0ubuntu3.16 libssl3t64=3.0.13-0ubuntu3.16 \
        libc6=2.39-0ubuntu8.12 libc-bin=2.39-0ubuntu8.12 libc6-dev=2.39-0ubuntu8.12 libc-dev-bin=2.39-0ubuntu8.12 \
        linux-libc-dev=6.8.0-151.151 \
    && rm -rf /var/lib/apt/lists/* \
    && for pv in $pkgs; do test "$(dpkg-query -W -f='${Version}' "${pv%%=*}")" = "${pv#*=}" || exit 1; done
