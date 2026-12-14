FROM lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97

ARG BUILD_SOURCE_REVISION

LABEL org.opencontainers.image.title="SGLang v1.0.0 with request validation and log redaction"
LABEL org.opencontainers.image.description="Upstream SGLang v1.0.0 with exact-rid aborts, request-content log redaction, request validation, and the sglang-diffusion media URL and request-field policy"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.source="https://github.com/nearai/cvm-compose-files"
LABEL org.opencontainers.image.revision="${BUILD_SOURCE_REVISION}"
LABEL org.opencontainers.image.base.name="docker.io/lmsysorg/sglang"
LABEL org.opencontainers.image.base.digest="sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97"
LABEL nearai.sglang.base.linux_amd64.digest="sha256:e48aa4d5616bcd0c6e817a91625b0664148b389be8d542fc987021ac8a0a2475"
LABEL nearai.sglang.upstream.revision="168f85b3a1d85935da845cef2dd7fdd777329db1"
LABEL nearai.sglang.upstream.build="https://github.com/sgl-project/sglang/actions/runs/46547654865"
LABEL nearai.build.repository="https://github.com/nearai/cvm-compose-files"
LABEL nearai.build.recipe="docker/sglang-v1.0.0-secure-r1/Dockerfile"
LABEL nearai.build.source_revision="${BUILD_SOURCE_REVISION}"
LABEL nearai.sglang.patch_series="01-11"
LABEL nearai.python.packages="nltk=3.10.3 defusedxml=0.7.1"
LABEL nearai.os.linux_libc_dev="6.8.0-151.151"

# The patches cover the Python server; the Rust server stays off.
ENV SGLANG_RUST_SERVER=0

COPY PROVENANCE SHA256SUMS SERIES apply-patches.py test-cpu.sh requirements.txt \
     /usr/share/nearai/sglang-v1.0.0-secure-r1/
COPY patches/ /usr/share/nearai/sglang-v1.0.0-secure-r1/patches/
COPY tests/ /usr/share/nearai/sglang-v1.0.0-secure-r1/tests/

RUN test -n "$BUILD_SOURCE_REVISION" \
    && cd /usr/share/nearai/sglang-v1.0.0-secure-r1 \
    && sha256sum --check --strict SHA256SUMS \
    && python3 apply-patches.py \
    && python3 -c "import sglang.srt.entrypoints.http_server, sglang.srt.managers.scheduler, sglang.srt.utils.log_redaction, sglang.srt.managers.abort_match" \
    && python3 -m pip install --no-cache-dir --no-deps --require-hashes --upgrade \
       -r /usr/share/nearai/sglang-v1.0.0-secure-r1/requirements.txt \
    && python3 -c 'from importlib.metadata import version; import defusedxml, nltk; assert version("defusedxml") == "0.7.1"; assert version("nltk") == "3.10.3"' \
    && test -e /opt/nvidia/nsight-compute/2025.3.1/host/target-linux-x64/plugins/efa_metrics/nic_sampler \
    && test -e /opt/nvidia/nsight-systems-cli/2026.4.1/target-linux-x64/plugins/efa_metrics/nic_sampler \
    && rm -f /opt/nvidia/nsight-compute/2025.3.1/host/target-linux-x64/plugins/efa_metrics/nic_sampler \
             /opt/nvidia/nsight-systems-cli/2026.4.1/target-linux-x64/plugins/efa_metrics/nic_sampler \
    && test ! -e /opt/nvidia/nsight-compute/2025.3.1/host/target-linux-x64/plugins/efa_metrics/nic_sampler \
    && test ! -e /opt/nvidia/nsight-systems-cli/2026.4.1/target-linux-x64/plugins/efa_metrics/nic_sampler

# The base carries linux-libc-dev (kernel headers) at this exact version. No Rust is built here
# (SGLANG_RUST_BUILD_MODE=never), so the cargo cache and the radix-tree build files go.
RUN test "$(dpkg-query -W -f='${Version}' linux-libc-dev)" = "6.8.0-151.151" \
    && test "$SGLANG_RUST_BUILD_MODE" = "never" \
    && test "$SGLANG_RUST_SERVER" = "0" \
    && rm -rf /root/.cargo/registry \
              /sgl-workspace/sglang/rust/sglang-radix-tree/Cargo.lock \
              /sgl-workspace/sglang/rust/sglang-radix-tree/target \
    && python3 -c "import sglang.srt.mem_cache.rust_tree_core.extension as e; assert e.RustUnifiedTreeCoreBinding"
