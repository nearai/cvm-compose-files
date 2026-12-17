# Built against the base image's compiler and apache-tvm-ffi, so the module matches the runtime that loads it.
FROM vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56 AS xgrammar-build

COPY xgrammar/build-requirements.txt xgrammar/sdist-requirements.txt xgrammar/log-prefix-only.diff /work/

RUN pip install --no-cache-dir --only-binary :all: --require-hashes -r /work/build-requirements.txt \
    && pip download --no-cache-dir --no-deps --no-binary :all: --no-build-isolation --require-hashes \
        -r /work/sdist-requirements.txt -d /work/sdist \
    && tar -xzf /work/sdist/xgrammar-0.2.9.tar.gz -C /work \
    && cd /work/xgrammar-0.2.9 \
    && patch -p1 -s --fuzz=0 --forward --no-backup-if-mismatch -i /work/log-prefix-only.diff \
    && pip wheel --no-cache-dir --no-deps --no-build-isolation --no-index -w /work/wheel . \
    && python3 -m zipfile -e /work/wheel/xgrammar-0.2.9-cp314-cp314-linux_x86_64.whl /work/unpacked

FROM vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56

ARG BUILD_SOURCE_REVISION

LABEL org.opencontainers.image.title="vLLM v0.35.0 DeepSeek-V4.1-Flash LoRA and GLM-5.3-Flash production derivative"
LABEL org.opencontainers.image.description="vLLM v0.35.0 with wo_b-only LoRA on DeepseekV41ForCausalLM, attention-only MoE LoRA, LoRA-aware decoder replay, DP-global prefill cadence, quantized GLM-5.3-Flash MTP draft loading, Python multimodal processor registration for GLM-5.3-Flash, opt-in GLM-5.3-Flash KDA fp8 projections and contiguous slices, explicit-copy confidential-compute controls, CC-safe Engram gathers and opt-in prestage, opt-in NIXL UCX progress-thread disable, opt-in class-aware engine admission with HTTP 429 and Retry-After (plus host-tier prefix hits and long-reject-all mode), partial-hit copy-on-write deferral, NIXL connector re-query after hybrid prefix-hit reconcile, opt-in one-pass Mamba/KDA prompt checkpoints, opt-in stable-prefix checkpoint marker, opt-in Mamba-aware eviction boundary hold, opt-in pinned host pool for the CPU KV offload connector, FlashInfer 0.7.6.post1 workspace validation for unpinned confidential-compute host buffers, bounded request handling and opt-in caller multimodal UUIDs, metadata-only warning and error records from vLLM's init_logger loggers, an xgrammar 0.2.9 native module rebuilt from its sdist whose log lines hold only the time, source location and level, and pinned OpenSSL and glibc versions"
LABEL org.opencontainers.image.vendor="NEAR AI"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.version="v0.35.0"
LABEL org.opencontainers.image.source="https://github.com/nearai/cvm-compose-files"
LABEL org.opencontainers.image.revision="${BUILD_SOURCE_REVISION}"
LABEL org.opencontainers.image.documentation="https://github.com/nearai/cvm-compose-files/tree/main/docker/vllm-v0.35.0-dsv41-r1"
LABEL org.opencontainers.image.base.name="docker.io/vllm/vllm-openai"
LABEL org.opencontainers.image.base.digest="sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56"
LABEL nearai.vllm.base="vllm/vllm-openai:v0.35.0"
LABEL nearai.vllm.base.linux_amd64.digest="sha256:2bc6605febd23ee04e059289f098f85346c403fb43c674df16279ed1aeb7d9ff"
LABEL nearai.vllm.upstream.revision="e16080dbffc222034c85eb8cc0bcce00a2ef0463"
LABEL nearai.build.repository="https://github.com/nearai/cvm-compose-files"
LABEL nearai.build.recipe="docker/vllm-v0.35.0-dsv41-r1/Dockerfile"
LABEL nearai.build.source_revision="${BUILD_SOURCE_REVISION}"
LABEL nearai.vllm.patch_series="01-35"
LABEL nearai.vllm.patched_files_sha256="107c30efed268f7e26b7a83bb3c1cfcd6cb19596ae4fe374ca70d8d6a85f8a55"
LABEL nearai.os.linux_libc_dev="6.8.0-155.155"
LABEL nearai.os.packages="openssl=3.0.13-0ubuntu3.18 libssl3t64=3.0.13-0ubuntu3.18 libc6=2.39-0ubuntu8.13 libc-bin=2.39-0ubuntu8.13 libc6-dev=2.39-0ubuntu8.13 libc-dev-bin=2.39-0ubuntu8.13 linux-libc-dev=6.8.0-155.155"

COPY PROVENANCE SHA256SUMS PATCHED-FILES.sha256 apply-patches.py /usr/share/nearai/vllm-v0.35.0-dsv41-r1/
COPY patches/ /usr/share/nearai/vllm-v0.35.0-dsv41-r1/patches/
COPY xgrammar/ /usr/share/nearai/vllm-v0.35.0-dsv41-r1/xgrammar/
COPY --from=xgrammar-build --chmod=755 /work/unpacked/xgrammar/libxgrammar_bindings.so /usr/local/lib/python3.14/dist-packages/xgrammar/libxgrammar_bindings.so

COPY tests/test_metadata_diagnostics.py tests/test_structured_output_requests.py tests/test_mm_hash_domain.py /usr/share/nearai/vllm-v0.35.0-dsv41-r1/tests/

RUN test -n "$BUILD_SOURCE_REVISION" \
    && cd /usr/share/nearai/vllm-v0.35.0-dsv41-r1 \
    && grep -v '  tests/' SHA256SUMS | sha256sum --check --strict - \
    && test -e /usr/local/lib/python3.14/dist-packages/vllm/v1/conf_compute_utils.py \
    && grep '  tests/test_metadata_diagnostics.py$' SHA256SUMS | sha256sum --check --strict - \
    && grep '  tests/test_structured_output_requests.py$' SHA256SUMS | sha256sum --check --strict - \
    && grep '  tests/test_mm_hash_domain.py$' SHA256SUMS | sha256sum --check --strict - \
    && python3 -c "from importlib.metadata import version; assert version('xgrammar') == '0.2.9'" \
    && (cd /usr/local/lib/python3.14/dist-packages && sha256sum --check --strict /usr/share/nearai/vllm-v0.35.0-dsv41-r1/xgrammar/BUILT-FILES.sha256) \
    && python3 apply-patches.py \
    && python3 tests/test_metadata_diagnostics.py -v \
    && python3 tests/test_structured_output_requests.py -v \
    && CUDA_VISIBLE_DEVICES= python3 tests/test_mm_hash_domain.py -v \
    && test -z "$(find /usr/local/lib/python3.14/dist-packages/vllm /usr/local/lib/python3.14/dist-packages/flashinfer \( -name '*.orig' -o -name '*.rej' \) -print -quit)" \
    && python3 -m compileall -q $(awk '{print "/usr/local/lib/python3.14/dist-packages/" $2}' PATCHED-FILES.sha256) \
    && (cd / && CUDA_VISIBLE_DEVICES= python3 -c "import vllm.connections, vllm.v1.engine.core, vllm.sampling_params, vllm.entrypoints.serve.exception_handling.utils, vllm.multimodal.processing.inputs, vllm.v1.conf_compute_utils, vllm.v1.worker.gpu.buffer_utils, vllm.v1.worker.gpu.async_utils, vllm.v1.worker.gpu.spec_decode.utils, vllm.models.deepseek_v41.decoder_replay_layers, vllm.models.deepseek_v41.nvidia.model, vllm.models.glm5next.common.model, vllm.models.glm5next.common.multimodal, vllm.models.glm5next.common.mtp, vllm.models.glm5next.common.kda, vllm.v1.core.sched.admission_p26, vllm.v1.core.sched.scheduler, vllm.v1.core.near_prefix_ckpt, vllm.v1.core.near_mamba_evict, vllm.v1.core.kv_cache_coordinator, vllm.model_executor.layers.mamba.abstract, vllm.model_executor.layers.mamba.checkpoint, vllm.v1.simple_kv_offload.worker, vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler, vllm.v1.simple_kv_offload.manager; from vllm.models.glm5next.common.multimodal import Glm5NextMultiModalProcessor; assert Glm5NextMultiModalProcessor is not None") \
    && (cd / && CUDA_VISIBLE_DEVICES= python3 -c "from vllm.distributed.kv_transfer.kv_connector.v1.nixl import metadata; assert metadata.NIXL_CONNECTOR_VERSION == 17") \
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
