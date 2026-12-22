# SPDX-License-Identifier: Apache-2.0
"""Hopper (sm_90a) CUDA backend wrapper for Lattice-E8-MLA with Triton fallback."""

from __future__ import annotations

import functools
import math

import torch

from lattice_e8_mla.format import CODE_LAYOUT, MLAFormat

try:
    from lattice_e8_mla import _cuda as _ext
except Exception:
    _ext = None


def is_available() -> bool:
    if _ext is None:
        return False
    if getattr(_ext, "CODE_LAYOUT", None) != CODE_LAYOUT:
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


@functools.lru_cache(maxsize=None)
def _num_sms(dev_index: int) -> int:
    return torch.cuda.get_device_properties(dev_index).multi_processor_count


def ensure_initialized(device: torch.device | int | None = None) -> None:
    if not is_available():
        return
    if device is None:
        dev_index = torch.cuda.current_device()
    elif isinstance(device, torch.device):
        dev_index = torch.cuda.current_device() if device.index is None else int(device.index)
    else:
        dev_index = int(device)
    _ext.lattice_e8_mla_init_kernels(dev_index)


def supports(tensor: torch.Tensor, fmt: MLAFormat) -> bool:
    return (
        is_available()
        and tensor.is_cuda
        and tensor.dtype in (torch.bfloat16, torch.uint8)
        and fmt.latent_dim == 512
        and fmt.kbits == 2
        and fmt.lbits in (3, 4)
        and fmt.rope_dim in (0, 64)
    )


def _choose_splits(T: int, H: int, K: int, dev_index: int) -> int:
    hb = (H + 31) // 32
    progs = max(1, T * hb)
    target = 2 * _num_sms(dev_index)
    if progs >= target:
        return 1
    return int(max(1, min((target + progs - 1) // progs, max(1, K // 64), 32)))


def encode(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor | None,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    fmt: MLAFormat,
    signs_u64: torch.Tensor,
) -> None:
    betas = list(fmt.betas)
    while len(betas) < 4:
        betas.append(betas[-1])
    _ext.lattice_e8_mla_encode(
        kv_c,
        k_pe,
        kv_cache,
        slot_mapping.contiguous(),
        signs_u64,
        fmt.lbits,
        fmt.rope_dim,
        betas[:4],
        fmt.unbiased_gain,
    )


def sparse_attention(
    q: torch.Tensor,
    q_pe: torch.Tensor | None,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    valid_counts: torch.Tensor,
    scale: float,
    fmt: MLAFormat,
    num_splits: int | None = None,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
):
    T, H, D = q.shape
    if out is None:
        out = torch.empty((T, H, D), dtype=q.dtype, device=q.device)
    if T == 0:
        lse_empty = torch.empty((0, H), dtype=torch.float32, device=q.device) if return_lse else None
        return (out, lse_empty) if return_lse else out

    K = topk_indices.shape[1]
    S = num_splits or _choose_splits(T, H, K, q.device.index or 0)
    if return_lse and S == 1:
        raise NotImplementedError("return_lse requires num_splits > 1")

    inv_b = list(fmt.inv_betas)
    while len(inv_b) < 4:
        inv_b.append(inv_b[-1])

    vc = valid_counts.contiguous()
    if S == 1 and not return_lse:
        empty = torch.empty(0, dtype=torch.float32, device=q.device)
        _ext.lattice_e8_mla_sparse_attention(
            q, q_pe, kv_cache, topk_indices, vc,
            empty, empty, out, None, scale, 1, fmt.lbits, fmt.rope_dim, inv_b[:4],
        )
        return out

    mid = torch.empty((T, H, S, D), dtype=torch.float32, device=q.device)
    lse = torch.empty((T, H, S), dtype=torch.float32, device=q.device)
    lse_out = torch.empty((T, H), dtype=torch.float32, device=q.device) if return_lse else None
    _ext.lattice_e8_mla_sparse_attention(
        q, q_pe, kv_cache, topk_indices, vc,
        mid, lse, out, lse_out, scale, S, fmt.lbits, fmt.rope_dim, inv_b[:4],
    )
    return (out, lse_out) if return_lse else out


def dequant_rows(kv_cache: torch.Tensor, rows: torch.Tensor, fmt: MLAFormat) -> torch.Tensor:
    N = rows.shape[0]
    out = torch.empty((N, fmt.latent_dim), dtype=torch.float32, device=kv_cache.device)
    inv_b = list(fmt.inv_betas)
    while len(inv_b) < 4:
        inv_b.append(inv_b[-1])
    _ext.lattice_e8_mla_dequant(kv_cache, rows.int().contiguous(), out, fmt.lbits, fmt.rope_dim, inv_b[:4])
    return out
