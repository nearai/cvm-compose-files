FROM vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56

ARG BUILD_SOURCE_REVISION

LABEL org.opencontainers.image.title="NEAR AI vLLM v0.35.0 runtime with bounded request handling"
LABEL org.opencontainers.image.description="Upstream vLLM v0.35.0 with bounded request handling and opt-in caller multimodal UUIDs (patches 01-15) and pinned OpenSSL, glibc and linux-libc-dev versions"
LABEL org.opencontainers.image.vendor="NEAR AI"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.version="v0.35.0"
LABEL org.opencontainers.image.source="https://github.com/nearai/cvm-compose-files"
LABEL org.opencontainers.image.revision="${BUILD_SOURCE_REVISION}"
LABEL org.opencontainers.image.documentation="https://github.com/nearai/cvm-compose-files/tree/main/docker/vllm-v0.35.0-request-bounds-r1"
LABEL org.opencontainers.image.base.name="docker.io/vllm/vllm-openai"
LABEL org.opencontainers.image.base.digest="sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56"
LABEL nearai.vllm.base="vllm/vllm-openai:v0.35.0"
LABEL nearai.vllm.base.linux_amd64.digest="sha256:2bc6605febd23ee04e059289f098f85346c403fb43c674df16279ed1aeb7d9ff"
LABEL nearai.vllm.upstream.revision="e16080dbffc222034c85eb8cc0bcce00a2ef0463"
LABEL nearai.build.repository="https://github.com/nearai/cvm-compose-files"
LABEL nearai.build.recipe="docker/vllm-v0.35.0-request-bounds-r1/Dockerfile"
LABEL nearai.build.source_revision="${BUILD_SOURCE_REVISION}"
LABEL nearai.vllm.patch_series="01-15"
LABEL nearai.os.linux_libc_dev="6.8.0-155.155"
LABEL nearai.os.packages="openssl=3.0.13-0ubuntu3.18 libssl3t64=3.0.13-0ubuntu3.18 libc6=2.39-0ubuntu8.13 libc-bin=2.39-0ubuntu8.13 libc6-dev=2.39-0ubuntu8.13 libc-dev-bin=2.39-0ubuntu8.13 linux-libc-dev=6.8.0-155.155"

COPY PROVENANCE SHA256SUMS PATCHED-FILES.sha256 apply-patches.py test-cpu.sh /usr/share/nearai/vllm-v0.35.0-request-bounds-r1/
COPY patches/ /usr/share/nearai/vllm-v0.35.0-request-bounds-r1/patches/
COPY tests/ /usr/share/nearai/vllm-v0.35.0-request-bounds-r1/tests/

RUN test -n "$BUILD_SOURCE_REVISION" \
    && cd /usr/share/nearai/vllm-v0.35.0-request-bounds-r1 \
    && sha256sum --check --strict SHA256SUMS \
    && python3 apply-patches.py \
    && test -z "$(find /usr/local/lib/python3.14/dist-packages/vllm \( -name '*.orig' -o -name '*.rej' \) -print -quit)" \
    && python3 -m compileall -q $(awk '{print "/usr/local/lib/python3.14/dist-packages/" $2}' PATCHED-FILES.sha256) \
    && CUDA_VISIBLE_DEVICES= python3 -c "import vllm.connections, vllm.sampling_params, vllm.v1.structured_output.utils, vllm.multimodal.media.audio, vllm.multimodal.processing.inputs, vllm.entrypoints.openai.chat_completion.protocol, vllm.entrypoints.pooling.scoring.protocol" \
    && CUDA_VISIBLE_DEVICES= python3 tests/test_mm_hash_domain.py -v

# libssl and libc6 back the engine's media fetches (TLS, DNS); every version here is pinned exactly.
RUN pkgs="openssl=3.0.13-0ubuntu3.18 libssl3t64=3.0.13-0ubuntu3.18 libc6=2.39-0ubuntu8.13 libc-bin=2.39-0ubuntu8.13 libc6-dev=2.39-0ubuntu8.13 libc-dev-bin=2.39-0ubuntu8.13 linux-libc-dev=6.8.0-155.155" \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        openssl=3.0.13-0ubuntu3.18 libssl3t64=3.0.13-0ubuntu3.18 \
        libc6=2.39-0ubuntu8.13 libc-bin=2.39-0ubuntu8.13 libc6-dev=2.39-0ubuntu8.13 libc-dev-bin=2.39-0ubuntu8.13 \
        linux-libc-dev=6.8.0-155.155 \
    && rm -rf /var/lib/apt/lists/* \
    && for pv in $pkgs; do test "$(dpkg-query -W -f='${Version}' "${pv%%=*}")" = "${pv#*=}" || exit 1; done
