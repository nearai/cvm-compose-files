FROM lmsysorg/sglang@sha256:a5e89fd879e37fe08dedf8f764c3a9af54a018350b5e316b73f4dea3942f1850

ARG BUILD_SOURCE_REVISION

LABEL org.opencontainers.image.title="SGLang v1.0.1 with request validation and log redaction"
LABEL org.opencontainers.image.description="Upstream SGLang v1.0.1 with exact-rid aborts, request-content log redaction, request validation, and media input controls"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.source="https://github.com/nearai/cvm-compose-files"
LABEL org.opencontainers.image.revision="${BUILD_SOURCE_REVISION}"
LABEL org.opencontainers.image.base.name="docker.io/lmsysorg/sglang"
LABEL org.opencontainers.image.base.digest="sha256:a5e89fd879e37fe08dedf8f764c3a9af54a018350b5e316b73f4dea3942f1850"
LABEL nearai.sglang.base.linux_amd64.digest="sha256:23692ebf12789ecc8e6378349fae61e87dbf23478900699e74b899ec4eb113cc"
LABEL nearai.sglang.upstream.revision="48602b700b00aab999a28a1925c8012bec4c604a"
LABEL nearai.sglang.upstream.build="https://github.com/sgl-project/sglang/actions/runs/50418105560"
LABEL nearai.build.repository="https://github.com/nearai/cvm-compose-files"
LABEL nearai.build.recipe="docker/sglang-v1.0.1-secure-r2/Dockerfile"
LABEL nearai.build.source_revision="${BUILD_SOURCE_REVISION}"
LABEL nearai.sglang.patch_series="01-16"
LABEL nearai.python.packages="nltk=3.10.4 defusedxml=0.7.1"
LABEL nearai.os.linux_libc_dev="6.8.0-163.163"

# The patches cover the Python server; the Rust server stays off.
ENV SGLANG_RUST_SERVER=0

COPY PROVENANCE SHA256SUMS SERIES apply-patches.py test-cpu.sh requirements.txt \
     /usr/share/nearai/sglang-v1.0.1-secure-r2/
COPY patches/ /usr/share/nearai/sglang-v1.0.1-secure-r2/patches/
COPY tests/ /usr/share/nearai/sglang-v1.0.1-secure-r2/tests/

# The Nsight version directories follow the base image, so the EFA sampler is found by path.
RUN test -n "$BUILD_SOURCE_REVISION" \
    && cd /usr/share/nearai/sglang-v1.0.1-secure-r2 \
    && sha256sum --check --strict SHA256SUMS \
    && python3 apply-patches.py \
    && python3 -m pip uninstall -y av imageio-ffmpeg moviepy opencv-python-headless PyNvVideoCodec \
    && python3 -c 'import importlib.util as u; assert all(u.find_spec(m) is None for m in ("av", "imageio_ffmpeg", "moviepy", "cv2", "PyNvVideoCodec"))' \
    && python3 -c "import sglang.srt.entrypoints.http_server, sglang.srt.managers.scheduler, sglang.srt.utils.log_redaction, sglang.srt.managers.abort_match, sglang.multimodal_gen.runtime.entrypoints.http_server, sglang.multimodal_gen.runtime.entrypoints.openai.image_api, sglang.multimodal_gen.runtime.managers.gpu_worker, sglang.multimodal_gen.runtime.utils.vision" \
    && python3 -m pip install --no-cache-dir --no-deps --require-hashes --upgrade \
       -r /usr/share/nearai/sglang-v1.0.1-secure-r2/requirements.txt \
    && python3 -c 'from importlib.metadata import version; import defusedxml, nltk; assert version("defusedxml") == "0.7.1"; assert version("nltk") == "3.10.4"' \
    && find /opt/nvidia -path '*/plugins/efa_metrics/nic_sampler' -delete \
    && test -z "$(find /opt/nvidia -path '*/plugins/efa_metrics/nic_sampler')"

# System FFmpeg 6 packages are removed; torchcodec imports with no FFmpeg backend. The image builds no Rust code.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends --only-upgrade \
        linux-libc-dev=6.8.0-163.163 \
    && apt-get purge -y ffmpeg libavcodec60 libavdevice60 libavfilter9 libavformat60 \
        libavutil58 libpostproc57 libswresample4 libswscale7 \
    && rm -rf /var/lib/apt/lists/* \
    && test ! -e /usr/lib/x86_64-linux-gnu/libavcodec.so.60 \
    && test -z "$(find /usr /opt /sgl-workspace \( -name 'libavcodec*.so*' -o -name 'libavformat*.so*' -o -name 'libavutil*.so*' -o -name 'libavfilter*.so*' -o -name 'libavdevice*.so*' -o -name 'libswscale*.so*' -o -name 'libswresample*.so*' -o -name 'ffmpeg' -o -name 'ffmpeg-*' -o -name 'ffprobe' \) 2>/dev/null)" \
    && python3 -c "import torchcodec, torchcodec._core.ops; assert torchcodec.ffmpeg_major_version is None" \
    && test "$(dpkg-query -W -f='${Version}' linux-libc-dev)" = "6.8.0-163.163" \
    && test "$SGLANG_RUST_BUILD_MODE" = "never" \
    && test "$SGLANG_RUST_SERVER" = "0" \
    && rm -rf /root/.cargo/registry \
              /sgl-workspace/sglang/rust/sglang-radix-tree/Cargo.lock \
              /sgl-workspace/sglang/rust/sglang-radix-tree/target \
    && python3 -c "import sglang.srt.mem_cache.rust_tree_core.extension as e; assert e.RustUnifiedTreeCoreBinding"
