# vllm-v0.34.0-glm53-e8-r1

Production confidential-compute derivative image built on `vllm/vllm-openai:v0.34.0` (`sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`, `linux/amd64` digest `sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484`, upstream vLLM revision `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`).

Published from `main` via `.github/workflows/publish-vllm-v0.34.0-glm53-e8-r1.yaml`.

## Contents

### Lattice-E8-MLA Plugin (`lattice-e8-mla/`)

Installed under `/usr/local/lib/python3.12/dist-packages/lattice_e8_mla/` with entry point `lattice_e8_mla = lattice_e8_mla.plugin:register` in the `vllm.general_plugins` group (`dist-info/entry_points.txt`) and compiled Hopper `sm_90a` extension `_cuda.cpython-312-x86_64-linux-gnu.so`.

- **`format.py`**: Defines `MLAFormat` and registers cache dtype presets `lattice_e8_mla3` (3 code bits per dim, 212 B/row when `rope_dim=0`, 352 B/row when `rope_dim=64`) and `lattice_e8_mla4` (4 code bits per dim, 276 B/row when `rope_dim=0`, 416 B/row when `rope_dim=64`) for `latent_dim=512`.
- **`csrc/lattice_e8_mla.cu` and `cuda_ops.py`**: Compiled for Hopper (`TORCH_CUDA_ARCH_LIST="9.0a"` in `setup_cuda.py`). `cuda_ops.is_available()` requires exact compute capability `(9, 0)` alongside matching `CODE_LAYOUT`; `ensure_initialized()` configures dynamic shared memory limits eagerly across all `(L, R, SINGLE)` kernels before CUDA graph capture, `encode` clamps FP16 gains to `[-65504, 65504]`, and `stage1` clamps `valid_counts[t]` to `[0, K]`.
- **`kernels.py`**: Dispatches `encode`, `sparse_attention`, and `dequant_rows` to CUDA on Hopper (`sm_90`) unless `VLLM_LATTICE_E8_MLA_CUDA=0`. The CUDA path is enabled by default (`VLLM_LATTICE_E8_MLA_CUDA` defaults to enabled whenever `cuda_ops.supports(...)` is true). When CUDA is enabled on Hopper and dtype, contiguity, alignment (`kv_cache` `% 4` for `encode`, `% 16` for `sparse_attention`), or block-size guards are not met, `kernels.py` logs a one-time warning (`_warn_triton_fallback`) and falls back to Triton.
- **`backend.py` and `plugin.py`**: Registers `lattice_e8_mla3` and `lattice_e8_mla4` in vLLM's `KV_CACHE_DTYPES` and logs `cuda_available` / `cuda_enabled` at backend initialization.

### vLLM Patches (`patches/01-*.diff` – `patches/36-*.diff`)

Applied during build by `apply-patches.py` and verified against `PATCHED-FILES.sha256`:

- `01-dsv41-supports-lora-wo-b.diff` through `18-dp-global-prefill-cadence.diff`: DeepSeek/MLA/LoRA/Engram fixes, confidential-compute explicit copies (`15-cc-explicit-copies.diff`), error/detokenizer/media-fetch hardening, and DP prefill cadence.
- `19-glm5next-mtp-quant-weight-mapper.diff`, `20-glm5next-kda-fp8-projections.diff`, `21-glm5next-kda-contiguous-slices.diff`: GLM-5.3 MTP weight mapping and KDA FP8 projections/contiguous slices.
- `22-nixl-agent-thread-sync.diff` – `24-flashinfer-cc-pinned-workspace-check.diff`: NIXL sync mode (`NIXL_CONNECTOR_VERSION == 1017`), disabling progress thread under CC, and FlashInfer pinned workspace checks.
- `25-class-admission-429.diff`, `30-admission-long-reject-all.diff`, `35-admission-host-tier-hits.diff`: Class-aware 429 admission control (`VLLM_ADMIT_*`), long-request throttling, and host-tier hit accounting.
- `26-mamba-mid-block-state-cache.diff`, `27-partial-hit-cow-defer.diff`, `28-nixl-mamba-checkpoint-cut.diff`, `29-requery-connector-after-hybrid-reconcile.diff`, `31-onepass-prompt-checkpoint.diff`, `32-prefix-checkpoint-marker.diff`, `33-mamba-aware-evict.diff`: Hybrid Mamba/KDA prefix checkpointing (`VLLM_NEAR_ONEPASS_CKPT`, `VLLM_NEAR_PREFIX_CKPT`, `VLLM_NEAR_MAMBA_AWARE_EVICT`) and NIXL checkpoint cutting.
- `34-cpu-offload-host-alloc.diff`, `36-metadata-diagnostics.diff`: Pinned `cudaHostAlloc` host offload pool (`VLLM_NEAR_CPU_OFFLOAD_HOSTALLOC`) and structured-output/metadata diagnostics.

### Rebuilt `xgrammar` (`xgrammar/`)

Rebuilds `xgrammar==0.2.8` from sdist with `xgrammar/log-prefix-only.diff`, hash-pinned via `xgrammar/build-requirements.txt`, `xgrammar/sdist-requirements.txt`, and verified at build time against `xgrammar/BUILT-FILES.sha256`.

### Pinned OS Packages

`Dockerfile` installs and verifies exact versions of `openssl=3.0.13-0ubuntu3.18`, `libssl3t64=3.0.13-0ubuntu3.18`, `libc6=2.39-0ubuntu8.13`, `libc-bin=2.39-0ubuntu8.13`, `libc6-dev=2.39-0ubuntu8.13`, `libc-dev-bin=2.39-0ubuntu8.13`, and `linux-libc-dev=6.8.0-155.155`.

### Tests (`tests/`)

Copied into `/usr/share/nearai/vllm-v0.34.0-glm53-e8-r1/tests/` and integrity-checked via `SHA256SUMS`:

- `test_metadata_diagnostics.py` and `test_structured_output_requests.py` run during `docker build`.
- `test_lattice_e8_mla.py` verifies `MLAFormat` layouts, the exact `(9, 0)` capability check, one-time Triton fallback logging, `encode`/`dequant_rows` and `sparse_attention` accuracy vs float64 reference, CUDA/Triton parity, and last-row non-16B-aligned `rope_dim=0` boundary reads (`cp_async4` tail).
- `test_admission.py`, `test_host_alloc_pool.py`, `test_kda_state_reference.py`, `test_nixl_checkpoint_cut.py`, `test_onepass_scheduler_manager.py`, `test_pmu64_block4736.py`, `test_real_scheduler.py`, `upstream-67451-test.diff`, and `upstream-67717-test.diff` cover admission control, host-alloc offload pool behavior, KDA state layout/reference checks, NIXL checkpoint cutting, one-pass scheduler state management, hybrid KV block sizing, scheduler integration, and upstream regression diffs (`67451`, `67717`).
