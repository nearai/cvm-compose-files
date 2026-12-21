# Built against the base image's compiler and apache-tvm-ffi, so the module matches the runtime that loads it.
FROM vllm/vllm-openai@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1 AS xgrammar-build

COPY xgrammar/build-requirements.txt xgrammar/sdist-requirements.txt xgrammar/log-prefix-only.diff /work/

RUN pip install --no-cache-dir --only-binary :all: --require-hashes -r /work/build-requirements.txt \
    && pip download --no-cache-dir --no-deps --no-binary :all: --no-build-isolation --require-hashes \
        -r /work/sdist-requirements.txt -d /work/sdist \
    && tar -xzf /work/sdist/xgrammar-0.2.8.tar.gz -C /work \
    && cd /work/xgrammar-0.2.8 \
    && patch -p1 -s --forward --no-backup-if-mismatch -i /work/log-prefix-only.diff \
    && pip wheel --no-cache-dir --no-deps --no-build-isolation --no-index -w /work/wheel . \
    && python3 -m zipfile -e /work/wheel/xgrammar-0.2.8-cp312-cp312-linux_x86_64.whl /work/unpacked

FROM vllm/vllm-openai@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1 AS lattice-e8-build

COPY lattice-e8-mla/ /work/lattice-e8-mla/

RUN cd /work/lattice-e8-mla \
    && TORCH_CUDA_ARCH_LIST="9.0a" python3 setup_cuda.py build_ext --inplace \
    && test -f /work/lattice-e8-mla/lattice_e8_mla/_cuda.cpython-312-x86_64-linux-gnu.so

FROM vllm/vllm-openai@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1

LABEL org.opencontainers.image.title="vLLM v0.34.0 GLM-5.3-Flash Lattice-E8 confidential-compute production derivative"
LABEL org.opencontainers.image.description="vLLM v0.34.0 with patches 01-36 (confidential-compute explicit copies, NIXL P/D checkpointing, KDA fp8 projections and slices, class-aware admission, pinned host offload pool, metadata diagnostics, rebuilt xgrammar 0.2.8), Hopper sm_90a Lattice-E8-MLA sparse-MLA KV cache compression plugin, and pinned OpenSSL and glibc versions"
LABEL org.opencontainers.image.version="v0.34.0"
LABEL nearai.vllm.base="vllm/vllm-openai:v0.34.0"
LABEL nearai.vllm.base.linux_amd64.digest="sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484"
LABEL nearai.vllm.upstream.revision="62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
LABEL nearai.build.recipe="docker/vllm-v0.34.0-glm53-e8-r1/Dockerfile"
LABEL nearai.vllm.patch_series="01-36"
LABEL nearai.vllm.patched_files_sha256="aed190b1cea117367b97c2c9396fd37228497dbd3c10544caf5d9a1b1a6aef8f"
LABEL nearai.os.linux_libc_dev="6.8.0-155.155"
LABEL nearai.os.packages="openssl=3.0.13-0ubuntu3.18 libssl3t64=3.0.13-0ubuntu3.18 libc6=2.39-0ubuntu8.13 libc-bin=2.39-0ubuntu8.13 libc6-dev=2.39-0ubuntu8.13 libc-dev-bin=2.39-0ubuntu8.13 linux-libc-dev=6.8.0-155.155"

COPY PROVENANCE SHA256SUMS PATCHED-FILES.sha256 apply-patches.py /usr/share/nearai/vllm-v0.34.0-glm53-e8-r1/
COPY patches/ /usr/share/nearai/vllm-v0.34.0-glm53-e8-r1/patches/
COPY xgrammar/ /usr/share/nearai/vllm-v0.34.0-glm53-e8-r1/xgrammar/
COPY lattice-e8-mla/ /usr/share/nearai/vllm-v0.34.0-glm53-e8-r1/lattice-e8-mla/
COPY --from=xgrammar-build --chmod=755 /work/unpacked/xgrammar/libxgrammar_bindings.so /usr/local/lib/python3.12/dist-packages/xgrammar/libxgrammar_bindings.so
COPY lattice-e8-mla/lattice_e8_mla/ /usr/local/lib/python3.12/dist-packages/lattice_e8_mla/
COPY lattice-e8-mla/dist-info/ /usr/local/lib/python3.12/dist-packages/lattice_e8_mla-0.1.0.dist-info/
COPY --from=lattice-e8-build --chmod=755 /work/lattice-e8-mla/lattice_e8_mla/_cuda.cpython-312-x86_64-linux-gnu.so /usr/local/lib/python3.12/dist-packages/lattice_e8_mla/_cuda.cpython-312-x86_64-linux-gnu.so

COPY tests/test_metadata_diagnostics.py tests/test_structured_output_requests.py /usr/share/nearai/vllm-v0.34.0-glm53-e8-r1/tests/

RUN cd /usr/share/nearai/vllm-v0.34.0-glm53-e8-r1 \
    && sha256sum --check --strict SHA256SUMS \
    && test -e /usr/local/lib/python3.12/dist-packages/vllm/v1/conf_compute_utils.py \
    && python3 -c "from importlib.metadata import version; assert version('xgrammar') == '0.2.8'" \
    && (cd /usr/local/lib/python3.12/dist-packages && sha256sum --check --strict /usr/share/nearai/vllm-v0.34.0-glm53-e8-r1/xgrammar/BUILT-FILES.sha256) \
    && python3 apply-patches.py \
    && python3 tests/test_metadata_diagnostics.py -v \
    && python3 tests/test_structured_output_requests.py -v \
    && test -z "$(find /usr/local/lib/python3.12/dist-packages/vllm /usr/local/lib/python3.12/dist-packages/flashinfer \( -name '*.orig' -o -name '*.rej' \) -print -quit)" \
    && python3 -m compileall -q $(awk '{print "/usr/local/lib/python3.12/dist-packages/" $2}' PATCHED-FILES.sha256) /usr/local/lib/python3.12/dist-packages/lattice_e8_mla \
    && (cd / && CUDA_VISIBLE_DEVICES= python3 -c "import vllm.connections, vllm.v1.engine.core, vllm.sampling_params, vllm.v1.conf_compute_utils, vllm.v1.worker.gpu.buffer_utils, vllm.v1.worker.gpu.async_utils, vllm.v1.worker.gpu.spec_decode.utils, vllm.models.deepseek_v41.decoder_replay_layers, vllm.models.deepseek_v41.nvidia.model, vllm.models.glm5next.common.mtp, vllm.models.glm5next.common.kda, vllm.v1.core.sched.admission_p26, vllm.v1.core.sched.scheduler, vllm.v1.core.near_prefix_ckpt, vllm.v1.core.near_mamba_evict, vllm.v1.core.kv_cache_coordinator, vllm.model_executor.layers.mamba.checkpoint, vllm.v1.simple_kv_offload.worker, vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler, vllm.v1.simple_kv_offload.manager") \
    && (cd / && CUDA_VISIBLE_DEVICES= python3 -c "from vllm.distributed.kv_transfer.kv_connector.v1.nixl import metadata; assert metadata.NIXL_CONNECTOR_VERSION == 1017") \
    && (cd / && CUDA_VISIBLE_DEVICES= python3 -c "import inspect; from vllm.distributed.nixl_utils import nixl_agent_config, nixl_thread_sync_t; assert nixl_thread_sync_t is not None; assert {'sync_mode', 'enable_prog_thread'} <= set(inspect.signature(nixl_agent_config).parameters)") \
    && (cd / && CUDA_VISIBLE_DEVICES= python3 -c "from importlib.metadata import entry_points; eps = {ep.name: ep.value for ep in entry_points(group='vllm.general_plugins')}; assert eps.get('lattice_e8_mla') == 'lattice_e8_mla.plugin:register', eps; import torch, lattice_e8_mla, lattice_e8_mla._cuda, lattice_e8_mla.format, lattice_e8_mla.kernels, lattice_e8_mla.plugin; lattice_e8_mla.plugin.register(); from vllm.config.cache import KV_CACHE_DTYPES; assert 'lattice_e8_mla3' in KV_CACHE_DTYPES and 'lattice_e8_mla4' in KV_CACHE_DTYPES")

# libssl and libc6 back the engine's media fetches (TLS, DNS); every version here is pinned exactly.
RUN pkgs="openssl=3.0.13-0ubuntu3.18 libssl3t64=3.0.13-0ubuntu3.18 libc6=2.39-0ubuntu8.13 libc-bin=2.39-0ubuntu8.13 libc6-dev=2.39-0ubuntu8.13 libc-dev-bin=2.39-0ubuntu8.13 linux-libc-dev=6.8.0-155.155" \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        openssl=3.0.13-0ubuntu3.18 libssl3t64=3.0.13-0ubuntu3.18 \
        libc6=2.39-0ubuntu8.13 libc-bin=2.39-0ubuntu8.13 libc6-dev=2.39-0ubuntu8.13 libc-dev-bin=2.39-0ubuntu8.13 \
        linux-libc-dev=6.8.0-155.155 \
    && rm -rf /var/lib/apt/lists/* \
    && for pv in $pkgs; do test "$(dpkg-query -W -f='${Version}' "${pv%%=*}")" = "${pv#*=}" || exit 1; done
