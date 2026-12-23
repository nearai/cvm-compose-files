# SPDX-License-Identifier: Apache-2.0
"""Kernels for the Lattice-E8-MLA latent cache (4B-aligned coordinate-major layout in ``format.py``).

* ``encode``: rotate, E8-quantize and write latents (plus bf16 rope) into the
  paged cache (Hopper CUDA fast path when available, Triton fallback otherwise).
* ``sparse_attention``: absorbed-MLA attention over each query's top-k cache
  rows in natural coordinate order.
* ``dequant_rows``: decode given rows to fp32 (tests, debugging).

The query must already be in the rotated natural-order domain (``ql @ A``,
folded into W_UK) and the output stays there (``A^T`` folded into W_UV).
"""

from __future__ import annotations

import functools
import logging
import math
import os

import torch
import triton
import triton.language as tl

from lattice_e8_mla import cuda_ops
from lattice_e8_mla.format import ROTATION_SEED, MLAFormat

_logger = logging.getLogger(__name__)
_TRITON_FALLBACK_WARNED: set[tuple[str, str]] = set()


def _warn_triton_fallback(op: str, reason: str) -> None:
    key = (op, reason)
    if key not in _TRITON_FALLBACK_WARNED:
        _TRITON_FALLBACK_WARNED.add(key)
        _logger.warning("Lattice-E8-MLA %s falling back to Triton (%s)", op, reason)

LOG2E = 1.4426950408889634

# --------------------------------------------------------------------------- #
# Rotation
# --------------------------------------------------------------------------- #


def _hadamard(d: int) -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(d)


@functools.lru_cache(maxsize=None)
def _signs_cpu(d: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 2, (d,), generator=g) * 2 - 1


@functools.lru_cache(maxsize=None)
def _rotation_cpu(d: int, seed: int) -> torch.Tensor:
    s = _signs_cpu(d, seed).double()
    return s.unsqueeze(1) * _hadamard(d)  # diag(s) @ H, orthogonal, float64


@functools.lru_cache(maxsize=None)
def _rotation_signs_u64_cached(d: int, device: torch.device, seed: int) -> torch.Tensor:
    """Packed 64-bit sign mask: bit (i % 64) of word (i // 64) is 1 iff s[i] < 0."""
    neg = (_signs_cpu(d, seed) < 0).to(torch.int64).view(d // 64, 64)
    bits = torch.arange(64, dtype=torch.int64)
    words = (neg << bits).sum(-1)
    return words.to(device=device, non_blocking=False)


def rotation_signs_u64(d: int, device, seed: int = ROTATION_SEED) -> torch.Tensor:
    """Packed 64-bit sign mask: bit (i % 64) of word (i // 64) is 1 iff s[i] < 0."""
    return _rotation_signs_u64_cached(d, torch.device(device), seed)


def plane_perm(d: int) -> torch.Tensor:
    """Identity permutation kept for external callers; kernels now use natural order."""
    return torch.arange(d)


def rotation(d: int, device, dtype=torch.float32, seed: int = ROTATION_SEED) -> torch.Tensor:
    """A (d, d): encode as y = c @ A (natural coordinate order)."""
    return _rotation_cpu(d, seed).to(device=device, dtype=dtype)


def rotation_for_weights(d: int, device, dtype=torch.float64, seed: int = ROTATION_SEED):
    """A (d, d). Fold as W_UK_T' = W_UK_T @ A and W_UV' = A^T @ W_UV."""
    return _rotation_cpu(d, seed).to(device=device, dtype=dtype)


# --------------------------------------------------------------------------- #
# Encode
# --------------------------------------------------------------------------- #


@triton.jit
def _box_coset(t, LO: tl.constexpr, HI: tl.constexpr):
    """Closest even-sum integer point within [LO, HI]^8 per row of t [NB, 8]."""
    f = tl.minimum(tl.maximum(tl.floor(t + 0.5), LO), HI)
    up = tl.where(t >= f, f + 1.0, f - 1.0)
    alt = tl.where(up > HI, f - 1.0, tl.where(up < LO, f + 1.0, up))
    pen = (t - alt) * (t - alt) - (t - f) * (t - f)
    odd = (tl.sum(f.to(tl.int32), axis=1) & 1) != 0
    idx = tl.argmin(pen, axis=1)
    col = tl.arange(0, 8)
    sel = (col[None, :] == idx[:, None]) & odd[:, None]
    c = tl.where(sel, alt, f)
    err = tl.sum((t - c) * (t - c), axis=1)
    return c, err


@triton.jit
def _try_beta(u, beta, best_c, best_flag, best_err, best_j, j, LO, HI):
    x = u * beta
    c0, e0 = _box_coset(x - 0.25, LO, HI)
    c1, e1 = _box_coset(x - 0.75, LO, HI)
    use1 = e1 < e0
    c = tl.where(use1[:, None], c1, c0)
    e = tl.where(use1, e1, e0) / (beta * beta)
    better = e < best_err
    best_c = tl.where(better[:, None], c, best_c)
    best_flag = tl.where(better, use1.to(tl.int32), best_flag)
    best_err = tl.where(better, e, best_err)
    best_j = tl.where(better, j, best_j)
    return best_c, best_flag, best_err, best_j


@triton.jit
def _encode_kernel(
    Y_ptr,  # [N, D] float32, rotated (natural order)
    Pe_ptr,  # [N, R] bf16 rope part (unused when R == 0)
    Cache_ptr,  # uint8 cache base
    Cache16_ptr,  # same storage viewed as bf16 (rope stores)
    Slot_ptr,  # [N] slot mapping
    stride_y,
    stride_pe,
    stride_cb,  # bytes between cache blocks
    BLOCK_SIZE: tl.constexpr,
    ROW: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    ROPE_OFF: tl.constexpr,
    LBITS: tl.constexpr,
    KBITS: tl.constexpr,
    BETA_OFF: tl.constexpr,
    GAIN_OFF: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    B3: tl.constexpr,
    UNBIASED: tl.constexpr,
):
    n = tl.program_id(0)
    slot = tl.load(Slot_ptr + n).to(tl.int64)
    if slot < 0:
        return
    NB: tl.constexpr = D // 8
    L: tl.constexpr = 1 << LBITS
    LO: tl.constexpr = -(L // 2)
    HI: tl.constexpr = L // 2 - 1
    base = (slot // BLOCK_SIZE) * stride_cb + (slot % BLOCK_SIZE) * ROW

    rb = tl.arange(0, NB)
    col = tl.arange(0, 8)
    y = tl.load(Y_ptr + n * stride_y + rb[:, None] * 8 + col[None, :]).to(tl.float32)
    n2 = tl.sum(tl.sum(y * y, axis=1), axis=0)
    u = y * (tl.sqrt(D * 1.0) / tl.sqrt(tl.maximum(n2, 1e-30)))

    best_c = tl.zeros([NB, 8], dtype=tl.float32)
    best_flag = tl.zeros([NB], dtype=tl.int32)
    best_err = tl.full([NB], float("inf"), dtype=tl.float32)
    best_j = tl.zeros([NB], dtype=tl.int32)
    best_c, best_flag, best_err, best_j = _try_beta(u, B0, best_c, best_flag, best_err, best_j, 0, LO, HI)
    if KBITS >= 1:
        best_c, best_flag, best_err, best_j = _try_beta(u, B1, best_c, best_flag, best_err, best_j, 1, LO, HI)
    if KBITS >= 2:
        best_c, best_flag, best_err, best_j = _try_beta(u, B2, best_c, best_flag, best_err, best_j, 2, LO, HI)
        best_c, best_flag, best_err, best_j = _try_beta(u, B3, best_c, best_flag, best_err, best_j, 3, LO, HI)

    ib = tl.where(
        best_j == 0,
        1.0 / B0,
        tl.where(best_j == 1, 1.0 / B1, tl.where(best_j == 2, 1.0 / B2, 1.0 / B3)),
    )
    r = (best_c + 0.25 + 0.5 * best_flag[:, None].to(tl.float32)) * ib[:, None]
    yr = tl.sum(tl.sum(y * r, axis=1), axis=0)
    rr = tl.sum(tl.sum(r * r, axis=1), axis=0)
    if UNBIASED:
        # <g r, y> = |y|^2: no shrinkage of scores or outputs (see format.py).
        g_raw = tl.where(yr > 0, n2 / tl.maximum(yr, 1e-30), 0.0)
    else:
        g_raw = yr / tl.maximum(rr, 1e-30)
    g = tl.minimum(tl.maximum(g_raw, -65504.0), 65504.0).to(tl.float16)

    uc = (best_c + (L // 2)).to(tl.int32)
    is7 = col[None, :] == 7
    uc = tl.where(is7, (uc & ~1) | best_flag[:, None], uc)
    NG: tl.constexpr = NB // 4
    fsh = (LBITS * (col // 2))[None, :]
    even = (col % 2 == 0)[None, :]
    lo = tl.sum(tl.where(even, uc << fsh, 0), axis=1)  # [NB]
    hi = tl.sum(tl.where(even, 0, uc << fsh), axis=1)
    gsh = (4 * LBITS * tl.arange(0, 4))[None, :]
    slo = tl.sum(tl.reshape(lo, [NG, 4]).to(tl.int64) << gsh, axis=1)  # [NG]
    shi = tl.sum(tl.reshape(hi, [NG, 4]).to(tl.int64) << gsh, axis=1)
    rg = tl.arange(0, NG)
    for i in tl.static_range(LBITS):
        w = base + 4 * (i * NG + rg)
        tl.store(Cache_ptr + w, ((slo >> (16 * i)) & 0xFF).to(tl.uint8))
        tl.store(Cache_ptr + w + 1, ((slo >> (16 * i + 8)) & 0xFF).to(tl.uint8))
        tl.store(Cache_ptr + w + 2, ((shi >> (16 * i)) & 0xFF).to(tl.uint8))
        tl.store(Cache_ptr + w + 3, ((shi >> (16 * i + 8)) & 0xFF).to(tl.uint8))

    PB: tl.constexpr = 8 // KBITS
    j2 = tl.reshape(best_j, [NB // PB, PB])
    sh = tl.arange(0, PB) * KBITS
    bb = tl.sum(j2 << sh[None, :], axis=1)
    tl.store(Cache_ptr + base + BETA_OFF + tl.arange(0, NB // PB), bb.to(tl.uint8))

    gi = g.to(tl.int16, bitcast=True).to(tl.int32)
    tl.store(Cache_ptr + base + GAIN_OFF, (gi & 0xFF).to(tl.uint8))
    tl.store(Cache_ptr + base + GAIN_OFF + 1, ((gi >> 8) & 0xFF).to(tl.uint8))
    if R == 0 and ROW > GAIN_OFF + 2:
        pad = tl.arange(0, ROW - GAIN_OFF - 2)
        tl.store(Cache_ptr + base + GAIN_OFF + 2 + pad, 0)

    if R > 0:
        rr_ = tl.arange(0, R)
        pe = tl.load(Pe_ptr + n * stride_pe + rr_)
        tl.store(Cache16_ptr + (base + ROPE_OFF) // 2 + rr_, pe.to(tl.bfloat16))


def _betas4(fmt: MLAFormat) -> tuple[float, float, float, float]:
    b = list(fmt.betas)
    while len(b) < 4:
        b.append(b[-1])
    return b[0], b[1], b[2], b[3]


def _bf16_view(kv_cache: torch.Tensor) -> torch.Tensor:
    flat = kv_cache.as_strided((kv_cache.untyped_storage().nbytes() - kv_cache.storage_offset(),), (1,))
    return flat[: (flat.numel() // 2) * 2].view(torch.bfloat16)


def _use_cuda(tensor: torch.Tensor, fmt: MLAFormat) -> bool:
    if os.environ.get("VLLM_LATTICE_E8_MLA_CUDA", "1") == "0":
        return False
    return cuda_ops.supports(tensor, fmt)


def encode(
    kv_c: torch.Tensor,  # (N, D) latent, unrotated
    k_pe: torch.Tensor | None,  # (N, R) or None
    kv_cache: torch.Tensor,  # (num_blocks, block_size, ROW) uint8
    slot_mapping: torch.Tensor,  # (N,), negative = skip
    fmt: MLAFormat,
    A: torch.Tensor,  # (D, D) float32 rotation
) -> None:
    N = slot_mapping.shape[0]
    if N == 0:
        return
    assert kv_cache.dtype == torch.uint8 and kv_cache.shape[-1] == fmt.row_bytes
    assert kv_cache.stride(1) == fmt.row_bytes and kv_cache.stride(2) == 1
    if _use_cuda(kv_c, fmt):
        reasons = []
        if kv_c.dtype != torch.bfloat16:
            reasons.append(f"kv_c.dtype={kv_c.dtype}")
        if not kv_c.is_contiguous():
            reasons.append("kv_c non-contiguous")
        if kv_c.data_ptr() % 16 != 0:
            reasons.append("kv_c unaligned")
        if kv_cache.data_ptr() % 4 != 0:
            reasons.append("kv_cache unaligned")
        if kv_cache.stride(0) % 4 != 0:
            reasons.append(f"kv_cache.stride(0)={kv_cache.stride(0)}")
        if not reasons:
            pe_cuda = None if k_pe is None else k_pe[:N].reshape(N, fmt.rope_dim).contiguous()
            cuda_ops.encode(
                kv_c[:N],
                pe_cuda,
                kv_cache,
                slot_mapping,
                fmt,
                rotation_signs_u64(fmt.latent_dim, kv_c.device),
            )
            return
        _warn_triton_fallback("encode", ", ".join(reasons))
    y = kv_c[:N].float() @ A
    R = fmt.rope_dim
    pe = k_pe[:N].reshape(N, R) if R else y
    b0, b1, b2, b3 = _betas4(fmt)
    _encode_kernel[(N,)](
        y,
        pe,
        kv_cache,
        _bf16_view(kv_cache) if R else torch.empty(0, dtype=torch.bfloat16, device=kv_cache.device),
        slot_mapping,
        y.stride(0),
        pe.stride(0),
        kv_cache.stride(0),
        BLOCK_SIZE=kv_cache.shape[1],
        ROW=fmt.row_bytes,
        D=fmt.latent_dim,
        R=R,
        ROPE_OFF=fmt.rope_off,
        LBITS=fmt.lbits,
        KBITS=fmt.kbits,
        BETA_OFF=fmt.beta_off,
        GAIN_OFF=fmt.gain_off,
        B0=b0,
        B1=b1,
        B2=b2,
        B3=b3,
        UNBIASED=fmt.unbiased_gain,
        num_warps=2,
    )


# --------------------------------------------------------------------------- #
# Decode helpers
# --------------------------------------------------------------------------- #


@triton.jit
def _planes(
    Cache_ptr,
    bases,  # [BN] int64 byte address of each row
    mask,  # [BN]
    NB: tl.constexpr,
    LBITS: tl.constexpr,
    KBITS: tl.constexpr,
    BETA_OFF: tl.constexpr,
    GAIN_OFF: tl.constexpr,
    IB0: tl.constexpr,
    IB1: tl.constexpr,
    IB2: tl.constexpr,
    IB3: tl.constexpr,
):
    """[BN, NB] coordinate-major fields and per-block side info: value = (u + off) * scale."""
    NG: tl.constexpr = NB // 4
    rb = tl.arange(0, NB)
    s0 = 4 * LBITS * (rb % 4)
    t0 = s0 // 8
    a0 = 4 * ((t0 // 2) * NG + rb // 4) + t0 % 2
    addr = bases[:, None] + a0[None, :]
    m2 = mask[:, None]
    lo = tl.load(Cache_ptr + addr, mask=m2, other=0).to(tl.int32)
    hi = tl.load(Cache_ptr + addr + 2, mask=m2, other=0).to(tl.int32)
    if LBITS > 2:
        t1 = t0 + 1
        a1 = bases[:, None] + (4 * ((t1 // 2) * NG + rb // 4) + t1 % 2)[None, :]
        lo = lo | (tl.load(Cache_ptr + a1, mask=m2, other=0).to(tl.int32) << 8)
        hi = hi | (tl.load(Cache_ptr + a1 + 2, mask=m2, other=0).to(tl.int32) << 8)
        lo = lo >> (s0 % 8)[None, :]
        hi = hi >> (s0 % 8)[None, :]
    flag = (hi >> (3 * LBITS)) & 1
    lsb4: tl.constexpr = 1 | (1 << LBITS) | (1 << (2 * LBITS)) | (1 << (3 * LBITS))
    lsb3: tl.constexpr = 1 | (1 << LBITS) | (1 << (2 * LBITS))
    x = (lo & lsb4) ^ (hi & lsb3)
    x = x ^ (x >> 8)
    x = x ^ (x >> 4)
    x = x ^ (x >> 2)
    x = x ^ (x >> 1)
    par = x & 1
    g_lo = tl.load(Cache_ptr + bases + GAIN_OFF, mask=mask, other=0).to(tl.uint16)
    g_hi = tl.load(Cache_ptr + bases + GAIN_OFF + 1, mask=mask, other=0).to(tl.uint16)
    g = (g_lo | (g_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    # Masked rows must decode to exactly 0 (never NaN/Inf from garbage gains).
    g = tl.where(mask, g, 0.0)
    jb = rb * KBITS
    bb = tl.load(Cache_ptr + bases[:, None] + BETA_OFF + (jb // 8)[None, :], mask=m2, other=0).to(tl.int32)
    j = (bb >> (jb % 8)[None, :]) & ((1 << KBITS) - 1)
    ib = tl.where(j == 0, IB0, tl.where(j == 1, IB1, tl.where(j == 2, IB2, IB3)))
    scale = ib * g[:, None]
    L: tl.constexpr = 1 << LBITS
    off = (0.25 - (L // 2)) + 0.5 * flag.to(tl.float32)
    return lo, hi, par, off, scale


@triton.jit
def _coord(lo, hi, par, off, scale, CI: tl.constexpr, LBITS: tl.constexpr):
    """[BN, NB] fp32 values of coordinate CI of every 8-block (natural order)."""
    src = lo if CI % 2 == 0 else hi
    u = (src >> (LBITS * (CI // 2))) & ((1 << LBITS) - 1)
    if CI == 7:
        u = (u & ~1) | par
    return (u.to(tl.float32) + off) * scale


@triton.jit
def _qk(q_base, hm, lo, hi, par, off, scale, CI: tl.constexpr, LBITS: tl.constexpr, NB: tl.constexpr):
    q = tl.load(q_base + CI, mask=hm[:, None], other=0.0)
    k = _coord(lo, hi, par, off, scale, CI, LBITS).to(q.dtype)
    return tl.dot(q, tl.trans(k))


@triton.jit
def _pv(acc, alpha, p, lo, hi, par, off, scale, CI: tl.constexpr, LBITS: tl.constexpr):
    v = _coord(lo, hi, par, off, scale, CI, LBITS).to(p.dtype)
    return acc * alpha[:, None] + tl.dot(p, v)


@triton.jit
def _store_plane(ptrs, hm, acc, inv_l, CI: tl.constexpr, NB: tl.constexpr):
    tl.store(ptrs + CI, (acc * inv_l[:, None]).to(ptrs.dtype.element_ty), mask=hm[:, None])


# --------------------------------------------------------------------------- #
# Sparse attention
# --------------------------------------------------------------------------- #


@triton.jit
def _sparse_attn_kernel(
    Q_ptr,  # [T, H, D] natural-order rotated absorbed query
    Qpe_ptr,  # [T, H, R] (unused when R == 0)
    Cache_ptr,  # uint8 rows base: row r at byte r * ROW
    Cache16_ptr,  # bf16 view of the same storage
    Idx_ptr,  # [T, K] int32 global rows, -1 = none
    Cnt_ptr,  # [T] int32: only the first Cnt entries are read
    Out_ptr,  # [T, H, D] (SINGLE) or Mid_ptr [T, H, S, D] fp32
    Lse_ptr,  # [T, H, S] fp32 log2-sum-exp2 (unused when SINGLE)
    stride_qt,
    stride_qh,
    stride_pt,
    stride_ph,
    stride_it,
    stride_ot,
    stride_oh,
    stride_os,
    num_heads,
    num_splits,
    max_k,
    qk_scale,  # softmax scale * log2(e)
    ROW: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    ROPE_OFF: tl.constexpr,
    LBITS: tl.constexpr,
    KBITS: tl.constexpr,
    BETA_OFF: tl.constexpr,
    GAIN_OFF: tl.constexpr,
    IB0: tl.constexpr,
    IB1: tl.constexpr,
    IB2: tl.constexpr,
    IB3: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    SINGLE: tl.constexpr,
):
    NB: tl.constexpr = D // 8
    t = tl.program_id(0)
    hb = tl.program_id(1)
    sid = tl.program_id(2)
    cnt = tl.minimum(tl.maximum(tl.load(Cnt_ptr + t), 0), max_k)
    split_len = tl.cdiv(tl.cdiv(cnt, num_splits), BN) * BN
    start = sid * split_len
    end = tl.minimum(start + split_len, cnt)

    heads = hb * BH + tl.arange(0, BH)
    hm = heads < num_heads
    rb = tl.arange(0, NB)
    q_base = Q_ptr + t.to(tl.int64) * stride_qt + heads[:, None] * stride_qh + rb[None, :] * 8

    m_i = tl.full([BH], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BH], dtype=tl.float32)
    a0 = tl.zeros([BH, NB], dtype=tl.float32)
    a1 = tl.zeros([BH, NB], dtype=tl.float32)
    a2 = tl.zeros([BH, NB], dtype=tl.float32)
    a3 = tl.zeros([BH, NB], dtype=tl.float32)
    a4 = tl.zeros([BH, NB], dtype=tl.float32)
    a5 = tl.zeros([BH, NB], dtype=tl.float32)
    a6 = tl.zeros([BH, NB], dtype=tl.float32)
    a7 = tl.zeros([BH, NB], dtype=tl.float32)
    offs_n = tl.arange(0, BN)
    for s0 in range(start, end, BN):
        pos = s0 + offs_n
        nm = pos < end
        idx = tl.load(Idx_ptr + t.to(tl.int64) * stride_it + pos, mask=nm, other=-1)
        nm = nm & (idx >= 0)
        bases = tl.where(nm, idx, 0).to(tl.int64) * ROW
        lo, hi, par, off, scale = _planes(
            Cache_ptr, bases, nm, NB, LBITS, KBITS, BETA_OFF, GAIN_OFF, IB0, IB1, IB2, IB3
        )
        s = _qk(q_base, hm, lo, hi, par, off, scale, 0, LBITS, NB)
        s += _qk(q_base, hm, lo, hi, par, off, scale, 1, LBITS, NB)
        s += _qk(q_base, hm, lo, hi, par, off, scale, 2, LBITS, NB)
        s += _qk(q_base, hm, lo, hi, par, off, scale, 3, LBITS, NB)
        s += _qk(q_base, hm, lo, hi, par, off, scale, 4, LBITS, NB)
        s += _qk(q_base, hm, lo, hi, par, off, scale, 5, LBITS, NB)
        s += _qk(q_base, hm, lo, hi, par, off, scale, 6, LBITS, NB)
        s += _qk(q_base, hm, lo, hi, par, off, scale, 7, LBITS, NB)
        if R > 0:
            rr = tl.arange(0, R)
            qpe = tl.load(
                Qpe_ptr + t.to(tl.int64) * stride_pt + heads[:, None] * stride_ph + rr[None, :],
                mask=hm[:, None],
                other=0.0,
            )
            kpe = tl.load(
                Cache16_ptr + ((bases + ROPE_OFF) // 2)[:, None] + rr[None, :], mask=nm[:, None], other=0.0
            )
            s += tl.dot(qpe, tl.trans(kpe.to(qpe.dtype)))
        # Selection masking: masked keys never contribute, whatever their bytes.
        s = tl.where(nm[None, :], s * qk_scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        # Guard the fully-masked case: -inf - -inf would be NaN.
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_safe)
        p = tl.math.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        p = p.to(Q_ptr.dtype.element_ty)
        a0 = _pv(a0, alpha, p, lo, hi, par, off, scale, 0, LBITS)
        a1 = _pv(a1, alpha, p, lo, hi, par, off, scale, 1, LBITS)
        a2 = _pv(a2, alpha, p, lo, hi, par, off, scale, 2, LBITS)
        a3 = _pv(a3, alpha, p, lo, hi, par, off, scale, 3, LBITS)
        a4 = _pv(a4, alpha, p, lo, hi, par, off, scale, 4, LBITS)
        a5 = _pv(a5, alpha, p, lo, hi, par, off, scale, 5, LBITS)
        a6 = _pv(a6, alpha, p, lo, hi, par, off, scale, 6, LBITS)
        a7 = _pv(a7, alpha, p, lo, hi, par, off, scale, 7, LBITS)

    # Empty row or empty partition: output 0 and lse = -inf (never 0/0).
    inv_l = tl.where(l_i > 0, 1.0 / l_i, 0.0)
    if SINGLE:
        ptrs = Out_ptr + t.to(tl.int64) * stride_ot + heads[:, None] * stride_oh + rb[None, :] * 8
    else:
        ptrs = (
            Out_ptr
            + t.to(tl.int64) * stride_ot
            + heads[:, None] * stride_oh
            + sid * stride_os
            + rb[None, :] * 8
        )
    _store_plane(ptrs, hm, a0, inv_l, 0, NB)
    _store_plane(ptrs, hm, a1, inv_l, 1, NB)
    _store_plane(ptrs, hm, a2, inv_l, 2, NB)
    _store_plane(ptrs, hm, a3, inv_l, 3, NB)
    _store_plane(ptrs, hm, a4, inv_l, 4, NB)
    _store_plane(ptrs, hm, a5, inv_l, 5, NB)
    _store_plane(ptrs, hm, a6, inv_l, 6, NB)
    _store_plane(ptrs, hm, a7, inv_l, 7, NB)
    if not SINGLE:
        lse = tl.where(l_i > 0, m_i + tl.math.log2(tl.where(l_i > 0, l_i, 1.0)), float("-inf"))
        tl.store(Lse_ptr + (t * num_heads + heads) * num_splits + sid, lse, mask=hm)


@triton.jit
def _merge_kernel(
    Mid_ptr,  # [T, H, S, D] fp32
    Lse_ptr,  # [T, H, S] fp32 (log2)
    Out_ptr,  # [T, H, D]
    LseOut_ptr,  # [T, H] natural-log LSE
    stride_mt,
    stride_mh,
    stride_ms,
    stride_ot,
    stride_oh,
    num_heads,
    num_splits,
    D: tl.constexpr,
    BS: tl.constexpr,
    CHUNK: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    offs_s = tl.arange(0, BS)
    sm = offs_s < num_splits
    lse = tl.load(Lse_ptr + (t * num_heads + h) * num_splits + offs_s, mask=sm, other=float("-inf"))
    m = tl.max(lse, axis=0)
    # Guarded merge: all partitions empty -> output 0, not NaN.
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    w = tl.where(sm & (lse > float("-inf")), tl.math.exp2(lse - m_safe), 0.0)
    tot = tl.sum(w, axis=0)
    w = w * tl.where(tot > 0, 1.0 / tot, 0.0)
    base = Mid_ptr + t.to(tl.int64) * stride_mt + h * stride_mh
    offs_c = tl.arange(0, CHUNK)
    for c0 in tl.static_range(0, D, CHUNK):
        part = tl.load(base + offs_s[:, None] * stride_ms + c0 + offs_c[None, :], mask=sm[:, None], other=0.0)
        o = tl.sum(part * w[:, None], axis=0)
        tl.store(Out_ptr + t.to(tl.int64) * stride_ot + h * stride_oh + c0 + offs_c, o.to(Out_ptr.dtype.element_ty))
    lse_e = tl.where(tot > 0, (m_safe + tl.math.log2(tl.where(tot > 0, tot, 1.0))) * 0.6931471805599453, float("-inf"))
    tl.store(LseOut_ptr + t * num_heads + h, lse_e)


def _num_sms(device) -> int:
    if device.type != "cuda":
        return 8
    return torch.cuda.get_device_properties(device).multi_processor_count


def choose_splits(num_tokens: int, num_head_blocks: int, topk: int, bn: int, device) -> int:
    progs = max(1, num_tokens * num_head_blocks)
    target = 2 * _num_sms(device)
    if progs >= target:
        return 1
    return int(max(1, min(triton.cdiv(target, progs), topk // (2 * bn), 16)))


def sparse_attention(
    q: torch.Tensor,  # (T, H, D) natural-order rotated absorbed query
    q_pe: torch.Tensor | None,  # (T, H, R)
    kv_cache: torch.Tensor,  # uint8 cache; row r lives at byte r * ROW from its base
    topk_indices: torch.Tensor,  # (T, K) int32
    valid_counts: torch.Tensor,  # (T,) int32
    scale: float,
    fmt: MLAFormat,
    num_splits: int | None = None,
    out: torch.Tensor | None = None,
    block_h: int | None = None,
    block_n: int = 32,
    num_warps: int = 8,
    num_stages: int = 1,
    return_lse: bool = False,
):
    T, H, D = q.shape
    assert D == fmt.latent_dim and q.stride(-1) == 1
    assert topk_indices.dtype == torch.int32 and topk_indices.stride(-1) == 1
    R = fmt.rope_dim
    if R:
        assert q_pe is not None and q_pe.shape[-1] == R and q_pe.stride(-1) == 1
    else:
        q_pe = q
    if out is None:
        out = torch.empty((T, H, D), dtype=q.dtype, device=q.device)
    if T == 0:
        return (out, None) if return_lse else out
    if _use_cuda(q, fmt):
        reasons = []
        if q.dtype != torch.bfloat16:
            reasons.append(f"q.dtype={q.dtype}")
        if out.dtype != torch.bfloat16:
            reasons.append(f"out.dtype={out.dtype}")
        if q.stride(0) % 8 != 0 or q.stride(1) % 8 != 0:
            reasons.append(f"q.stride=({q.stride(0)}, {q.stride(1)})")
        if q.data_ptr() % 16 != 0:
            reasons.append("q unaligned")
        if kv_cache.data_ptr() % 16 != 0:
            reasons.append("kv_cache unaligned")
        if block_h is not None:
            reasons.append(f"block_h={block_h}")
        if block_n != 32:
            reasons.append(f"block_n={block_n}")
        if not reasons:
            return cuda_ops.sparse_attention(
                q,
                q_pe if R else None,
                kv_cache,
                topk_indices,
                valid_counts,
                scale,
                fmt,
                num_splits=num_splits,
                out=out,
                return_lse=return_lse,
            )
        _warn_triton_fallback("sparse_attention", ", ".join(reasons))
    BH = block_h or max(16, min(32, triton.next_power_of_2(H)))
    HB = triton.cdiv(H, BH)
    K = topk_indices.shape[1]
    S = num_splits or choose_splits(T, HB, K, block_n, q.device)
    ib = fmt.inv_betas + (fmt.inv_betas[-1],) * (4 - len(fmt.inv_betas))
    common = dict(
        ROW=fmt.row_bytes,
        D=D,
        R=R,
        ROPE_OFF=fmt.rope_off,
        LBITS=fmt.lbits,
        KBITS=fmt.kbits,
        BETA_OFF=fmt.beta_off,
        GAIN_OFF=fmt.gain_off,
        IB0=ib[0],
        IB1=ib[1],
        IB2=ib[2],
        IB3=ib[3],
        BH=BH,
        BN=block_n,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    c16 = _bf16_view(kv_cache) if R else torch.empty(0, dtype=torch.bfloat16, device=kv_cache.device)
    if S == 1:
        _sparse_attn_kernel[(T, HB, 1)](
            q, q_pe, kv_cache, c16, topk_indices, valid_counts, out, out,
            q.stride(0), q.stride(1), q_pe.stride(0), q_pe.stride(1), topk_indices.stride(0),
            out.stride(0), out.stride(1), 0, H, 1, K, scale * LOG2E, SINGLE=True, **common,
        )
        if return_lse:
            raise NotImplementedError("return_lse requires num_splits > 1")
        return out
    mid = torch.empty((T, H, S, D), dtype=torch.float32, device=q.device)
    lse = torch.empty((T, H, S), dtype=torch.float32, device=q.device)
    _sparse_attn_kernel[(T, HB, S)](
        q, q_pe, kv_cache, c16, topk_indices, valid_counts, mid, lse,
        q.stride(0), q.stride(1), q_pe.stride(0), q_pe.stride(1), topk_indices.stride(0),
        mid.stride(0), mid.stride(1), mid.stride(2), H, S, K, scale * LOG2E, SINGLE=False, **common,
    )
    lse_out = torch.empty((T, H), dtype=torch.float32, device=q.device)
    _merge_kernel[(T, H)](
        mid, lse, out, lse_out, mid.stride(0), mid.stride(1), mid.stride(2), out.stride(0), out.stride(1),
        H, S, D=D, BS=max(2, triton.next_power_of_2(S)), CHUNK=128, num_warps=4,
    )
    return (out, lse_out) if return_lse else out


# --------------------------------------------------------------------------- #
# Row dequant (tests / debugging)
# --------------------------------------------------------------------------- #


@triton.jit
def _dequant_kernel(
    Cache_ptr,
    Rows_ptr,  # [N] int32/int64 global rows
    Out_ptr,  # [N, D] fp32 plane order
    ROW: tl.constexpr,
    D: tl.constexpr,
    LBITS: tl.constexpr,
    KBITS: tl.constexpr,
    BETA_OFF: tl.constexpr,
    GAIN_OFF: tl.constexpr,
    IB0: tl.constexpr,
    IB1: tl.constexpr,
    IB2: tl.constexpr,
    IB3: tl.constexpr,
    BN: tl.constexpr,
    N,
):
    NB: tl.constexpr = D // 8
    pid = tl.program_id(0)
    rows = pid * BN + tl.arange(0, BN)
    m = rows < N
    r = tl.load(Rows_ptr + rows, mask=m, other=0).to(tl.int64)
    bases = r * ROW
    lo, hi, par, off, scale = _planes(Cache_ptr, bases, m, NB, LBITS, KBITS, BETA_OFF, GAIN_OFF, IB0, IB1, IB2, IB3)
    rb = tl.arange(0, NB)
    o = Out_ptr + rows.to(tl.int64)[:, None] * D + rb[None, :] * 8
    for ci in tl.static_range(8):
        tl.store(o + ci, _coord(lo, hi, par, off, scale, ci, LBITS), mask=m[:, None])


def dequant_rows(kv_cache: torch.Tensor, rows: torch.Tensor, fmt: MLAFormat) -> torch.Tensor:
    """fp32 (N, D) latents of the given global rows, rotated, in natural order."""
    N = rows.shape[0]
    if _use_cuda(kv_cache, fmt):
        return cuda_ops.dequant_rows(kv_cache, rows, fmt)
    out = torch.empty((N, fmt.latent_dim), dtype=torch.float32, device=kv_cache.device)
    ib = fmt.inv_betas + (fmt.inv_betas[-1],) * (4 - len(fmt.inv_betas))
    BN = 16
    _dequant_kernel[(triton.cdiv(N, BN),)](
        kv_cache, rows, out, ROW=fmt.row_bytes, D=fmt.latent_dim, LBITS=fmt.lbits, KBITS=fmt.kbits,
        BETA_OFF=fmt.beta_off, GAIN_OFF=fmt.gain_off, IB0=ib[0], IB1=ib[1], IB2=ib[2], IB3=ib[3], BN=BN, N=N,
    )
    return out
