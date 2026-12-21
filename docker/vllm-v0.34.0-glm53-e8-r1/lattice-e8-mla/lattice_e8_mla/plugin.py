# SPDX-License-Identifier: Apache-2.0
"""vLLM general plugin: registers the Lattice-E8-MLA cache dtypes and backend.

Loaded through the ``vllm.general_plugins`` entry point in every vLLM process
(API server, engine core, workers). Idempotent.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)
_DONE = False


def register() -> None:
    global _DONE
    if _DONE:
        return
    _DONE = True

    import torch

    from vllm.config.cache import KV_CACHE_DTYPES, register_kv_cache_dtype
    from vllm.v1.attention.backends.registry import register_backend
    from vllm.v1.kv_cache_interface import KVQuantMode

    from lattice_e8_mla.format import PRESETS
    backend_name = "LATTICE_E8_MLA_SPARSE"

    for name in PRESETS:
        if name in KV_CACHE_DTYPES:
            continue

        @register_kv_cache_dtype(name)
        class _Handler:
            def torch_dtype(self):
                return torch.uint8

            def quant_mode(self):
                # Opaque rows; the backend owns every kernel that touches them.
                return KVQuantMode.CUSTOM

        _Handler.name = name

    # Register on the static CUSTOM member (--attention-backend CUSTOM). A dynamic enum member
    # (BACKEND_NAME) created here does not exist yet when the engine-core process unpickles the
    # config, so `--attention-backend LATTICE_E8_MLA_SPARSE` fails at startup.
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    register_backend(AttentionBackendEnum.CUSTOM, "lattice_e8_mla.backend.LatticeE8MLASparseBackend")
    _patch_mla_attention()
    logger.info("Lattice-E8-MLA registered: --attention-backend CUSTOM (%s), --kv-cache-dtype %s",
                backend_name, "|".join(PRESETS))


def _patch_mla_attention() -> None:
    """After MLAAttention absorbs kv_b_proj into W_UK_T/W_UV, let our impl fold
    the latent rotation into them (vLLM has no post-absorption hook)."""
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

    if getattr(MLAAttention.process_weights_after_loading, "_lattice_e8", False):
        return
    orig = MLAAttention.process_weights_after_loading

    def process_weights_after_loading(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        fold = getattr(self.impl, "fold_rotation", None)
        if fold is not None:
            fold(self)

    process_weights_after_loading._lattice_e8 = True  # type: ignore[attr-defined]
    MLAAttention.process_weights_after_loading = process_weights_after_loading
