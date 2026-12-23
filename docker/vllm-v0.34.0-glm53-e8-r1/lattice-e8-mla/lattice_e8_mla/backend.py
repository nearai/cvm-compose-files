# SPDX-License-Identifier: Apache-2.0
"""vLLM sparse-MLA attention backend for the Lattice-E8-MLA latent cache.

Targets vLLM v0.34 sparse MLA. Selected with::

    --attention-backend CUSTOM --kv-cache-dtype lattice_e8_mla4

Differences from FLASHMLA_SPARSE (production BF16 sparse MLA backend):

* the cache row is the opaque E8 format of ``format.py`` (276 B/token for a
  NoPE 512-latent model instead of 1024 B bf16);
* every token, prefill included, runs through the absorbed sparse path
  (``forward_mqa``): the dense-MHA prefill would need the bf16 latents;
* ``LatticeE8MLASparseImpl`` inherits ``SparseMLACommonImpl`` directly without
  FA3's workspace or ``FlashMLASparseImpl``'s ``q_concat_buffer``, preserving
  maximum free GPU memory for the KV cache while inheriting
  ``FlashAttnMLASparseMetadataBuilder.update_draft_decode_metadata`` for MTP4;
* W_UK / W_UV carry the latent rotation (folded once after weight loading).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import AttentionCGSupport, AttentionLayer, MLAAttentionImpl, MultipleOf
from vllm.v1.attention.backends.mla.flashattn_mla_sparse import (
    FlashAttnMLASparseBackend,
    FlashAttnMLASparseMetadataBuilder,
)
from vllm.model_executor.layers.attention.sparse_mla_attention import SparseMLACommonImpl
from vllm.v1.attention.backends.mla.sparse_utils import align_blocks_to_rows
from vllm.v1.kv_cache_interface import AttentionSpec

from lattice_e8_mla import kernels
from lattice_e8_mla.format import PRESETS, MLAFormat, is_lattice_e8_mla

logger = init_logger(__name__)

BACKEND_NAME = "LATTICE_E8_MLA_SPARSE"


def _model_latent_dims(head_size: int) -> tuple[int, int]:
    """(kv_lora_rank, rope dims) from the model config; cache head_size = sum."""
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    lora = None
    if cfg is not None and cfg.model_config is not None:
        lora = getattr(cfg.model_config.hf_text_config, "kv_lora_rank", None)
    lora = lora or 512
    return lora, head_size - lora


class LatticeE8MLASparseBackend(FlashAttnMLASparseBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = list(PRESETS)  # type: ignore[assignment]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # The kernels index rows directly; 64 keeps the DSA indexer cache aligned.
        return [MultipleOf(64)]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        dtype = getattr(spec, "cache_dtype_str", None)
        if is_lattice_e8_mla(dtype):
            lora, rope = _model_latent_dims(spec.head_size)
            fmt = MLAFormat.from_cache_dtype(dtype, lora, rope)
            spec = replace(spec, state_content_bytes=fmt.row_bytes)
        return align_blocks_to_rows(spec)

    @staticmethod
    def get_name() -> str:
        return BACKEND_NAME

    @staticmethod
    def get_builder_cls() -> type["LatticeE8MLASparseMetadataBuilder"]:
        return LatticeE8MLASparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type[MLAAttentionImpl[Any]]:
        return LatticeE8MLASparseImpl

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major >= 8  # Triton tensor-core kernels (sm80+)

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        if not is_lattice_e8_mla(kv_cache_dtype):
            return f"{BACKEND_NAME} needs --kv-cache-dtype in {sorted(PRESETS)}"
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        if cfg is not None and cfg.model_config is not None:
            if cfg.parallel_config.decode_context_parallel_size > 1:
                return f"{BACKEND_NAME} does not support decode context parallelism"
            if not hasattr(cfg.model_config.hf_text_config, "index_topk"):
                return f"{BACKEND_NAME} requires a sparse (index_topk) MLA model"
            if cfg.attention_config.hisparse_config is not None:
                return f"{BACKEND_NAME} does not support HiSparse"
        return None


class LatticeE8MLASparseMetadataBuilder(FlashAttnMLASparseMetadataBuilder):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def build(self, common_prefix_len, common_attn_metadata, fast_build: bool = False):
        m = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if m.prefill is not None:
            # Prefill also takes the absorbed sparse path over the coded cache.
            m.prefill.use_dense_mha = False
        return m


class LatticeE8MLASparseImpl(SparseMLACommonImpl[Any]):
    group_conversion_decode_only: ClassVar[bool] = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        topk_indices_buffer: torch.Tensor | None = None,
        indexer: Any | None = None,
        **mla_args: Any,
    ) -> None:
        if any([alibi_slopes, sliding_window, logits_soft_cap]):
            raise NotImplementedError(f"{BACKEND_NAME} does not support alibi, sliding window or soft cap")
        if not is_lattice_e8_mla(kv_cache_dtype):
            raise NotImplementedError(f"{BACKEND_NAME} needs a lattice_e8_mla* kv cache dtype")
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            indexer=indexer,
            topk_indices_buffer=topk_indices_buffer,
            **mla_args,
        )
        assert self.topk_indices_buffer is not None, "sparse MLA needs an indexer or topk buffer"
        self.fmt = MLAFormat.from_cache_dtype(kv_cache_dtype, self.kv_lora_rank, self.qk_rope_head_dim)
        self.masked_mha_available = False
        self.supports_quant_query_input = False
        self._rot: torch.Tensor | None = None
        if kernels.cuda_ops.is_available() and kernels.os.environ.get("VLLM_LATTICE_E8_MLA_CUDA", "1") != "0":
            kernels.cuda_ops.ensure_initialized()
        logger.info_once(
            "Lattice-E8-MLA: %s, %d B/token (%.2f bits/latent value, %.2fx vs bf16, cuda_available=%s, cuda_enabled=%s)",
            kv_cache_dtype,
            self.fmt.row_bytes,
            self.fmt.bits_per_latent_value,
            self.fmt.compression_vs_bf16(),
            kernels.cuda_ops.is_available(),
            kernels.os.environ.get("VLLM_LATTICE_E8_MLA_CUDA", "1") != "0",
        )

    # -- weights ---------------------------------------------------------- #

    def fold_rotation(self, layer: torch.nn.Module) -> None:
        """W_UK_T (N,P,L) <- W_UK_T @ A_p ; W_UV (N,L,V) <- A_p^T @ W_UV."""
        from vllm.model_executor.utils import replace_parameter

        for name in ("W_UK_T_dcp_qrep", "W_UV_dcp", "W_K", "W_V"):
            if getattr(layer, name, None) is not None:
                raise NotImplementedError(f"{BACKEND_NAME}: cannot fold the rotation into {name}")
        wk, wv = layer.W_UK_T, layer.W_UV
        Ap = kernels.rotation_for_weights(self.kv_lora_rank, wk.device)
        replace_parameter(layer, "W_UK_T", (wk.double() @ Ap).to(wk.dtype).contiguous())
        replace_parameter(layer, "W_UV", (Ap.T @ wv.double()).to(wv.dtype).contiguous())

    # -- cache write ------------------------------------------------------ #

    def _rotation(self, device) -> torch.Tensor:
        if self._rot is None or self._rot.device != device:
            self._rot = kernels.rotation(self.kv_lora_rank, device)
            kernels.rotation_signs_u64(self.kv_lora_rank, device)
        return self._rot

    def do_kv_cache_update(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
        skip_scale: bool = False,
    ) -> None:
        if kv_cache.numel() == 0:
            return
        n = slot_mapping.shape[0]
        pe = k_pe.reshape(k_pe.shape[0], -1) if self.fmt.rope_dim else None
        kernels.encode(
            kv_c_normed[:n],
            None if pe is None else pe[:n],
            _as_rows(kv_cache, self.fmt),
            slot_mapping.flatten(),
            self.fmt,
            self._rotation(kv_c_normed.device),
        )

    # -- attention -------------------------------------------------------- #

    def _forward_mqa_kernel(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        valid_counts: torch.Tensor,
        *,
        layer: AttentionLayer,
        block_size: int,
        is_decode: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(q, tuple):
            ql, q_pe = q
        else:
            ql, q_pe = q[..., : self.kv_lora_rank], q[..., self.kv_lora_rank :]
        rows = _as_rows(kv_cache, self.fmt)
        out = kernels.sparse_attention(
            ql,
            q_pe if self.fmt.rope_dim else None,
            rows,
            topk_indices if topk_indices.dtype == torch.int32 else topk_indices.int(),
            valid_counts if valid_counts.dtype == torch.int32 else valid_counts.int(),
            self.scale,
            self.fmt,
        )
        return out, None

    def forward_mha(self, *args, **kwargs):  # pragma: no cover - never selected
        raise RuntimeError(f"{BACKEND_NAME} runs every token through forward_mqa")


def _as_rows(kv_cache: torch.Tensor, fmt: MLAFormat) -> torch.Tensor:
    """The cache as uint8 [num_blocks, block_size, ROW] (forward_impl may hand
    it over viewed as fp8, and the page view may carry a singleton head dim)."""
    c = kv_cache.view(torch.uint8) if kv_cache.dtype != torch.uint8 else kv_cache
    if c.dim() == 4:
        c = c.squeeze(1) if c.shape[1] == 1 else c.squeeze(2)
    assert c.shape[-1] == fmt.row_bytes, (tuple(c.shape), fmt.row_bytes)
    return c
