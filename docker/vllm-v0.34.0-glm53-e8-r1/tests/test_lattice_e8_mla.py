# SPDX-License-Identifier: Apache-2.0
"""Self-contained correctness, boundary, and CUDA/Triton parity tests for Lattice-E8-MLA."""

from __future__ import annotations

import contextlib
import logging
import os
import types
from unittest import mock

import pytest
import torch

from lattice_e8_mla import cuda_ops, kernels
from lattice_e8_mla.format import MLAFormat


@contextlib.contextmanager
def _cuda_env(enabled: bool):
    prev = os.environ.get("VLLM_LATTICE_E8_MLA_CUDA")
    os.environ["VLLM_LATTICE_E8_MLA_CUDA"] = "1" if enabled else "0"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("VLLM_LATTICE_E8_MLA_CUDA", None)
        else:
            os.environ["VLLM_LATTICE_E8_MLA_CUDA"] = prev


def _ref_box_coset_e8(t: torch.Tensor, lo: int, hi: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact float64 closest even-sum integer point within [lo, hi]^8 per row."""
    f = torch.clamp(torch.floor(t + 0.5), min=float(lo), max=float(hi))
    up = torch.where(t >= f, f + 1.0, f - 1.0)
    alt = torch.where(up > hi, f - 1.0, torch.where(up < lo, f + 1.0, up))
    pen = (t - alt) ** 2 - (t - f) ** 2
    odd = (f.to(torch.int64).sum(dim=-1) & 1) != 0
    idx = pen.argmin(dim=-1)
    c = f.clone()
    rows = torch.arange(t.shape[0], device=t.device)
    c[rows[odd], idx[odd]] = alt[rows[odd], idx[odd]]
    err = ((t - c) ** 2).sum(dim=-1)
    return c, err


def _ref_quantize_e8(y: torch.Tensor, fmt: MLAFormat) -> torch.Tensor:
    """Reference E8 lattice quantizer + reconstruction in rotated latent space (float64)."""
    y64 = y.to(torch.float64)
    n, d = y64.shape
    nb = d // 8
    lo = -(fmt.levels // 2)
    hi = fmt.levels // 2 - 1

    out = torch.empty_like(y64)
    for r in range(n):
        yr_vec = y64[r]
        n2 = (yr_vec * yr_vec).sum()
        u = yr_vec.view(nb, 8) * torch.sqrt(torch.tensor(float(d), dtype=torch.float64, device=y.device) / torch.clamp(n2, min=1e-30))
        best_err = torch.full((nb,), float("inf"), dtype=torch.float64, device=y.device)
        best_r = torch.zeros((nb, 8), dtype=torch.float64, device=y.device)
        for beta in fmt.betas:
            x = u * beta
            c0, e0 = _ref_box_coset_e8(x - 0.25, lo, hi)
            c1, e1 = _ref_box_coset_e8(x - 0.75, lo, hi)
            use1 = e1 < e0
            c = torch.where(use1[:, None], c1, c0)
            e = torch.where(use1, e1, e0) / (beta * beta)
            better = e < best_err
            cand_r = (c + 0.25 + 0.5 * use1[:, None].to(torch.float64)) / beta
            best_r = torch.where(better[:, None], cand_r, best_r)
            best_err = torch.where(better, e, best_err)
        r_flat = best_r.reshape(d)
        yr = (yr_vec * r_flat).sum()
        rr = (r_flat * r_flat).sum()
        if fmt.unbiased_gain:
            gain = (n2 / torch.clamp(yr, min=1e-30)) if yr > 0 else torch.tensor(0.0, dtype=torch.float64, device=y.device)
        else:
            gain = yr / torch.clamp(rr, min=1e-30)
        out[r] = r_flat * gain.to(torch.float16).to(torch.float64)
    return out


def _ref_attention_from_dequant(
    q: torch.Tensor,
    q_pe: torch.Tensor | None,
    k_dequant_rot: torch.Tensor,
    k_pe: torch.Tensor | None,
    topk_indices: torch.Tensor,
    valid_counts: torch.Tensor,
    scale: float,
    fmt: MLAFormat,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Float64 reference over dequantized rotated KV rows and RoPE tail."""
    T, H, D = q.shape
    out = torch.zeros((T, H, D), dtype=torch.float64, device=q.device)
    lse = torch.full((T, H), float("-inf"), dtype=torch.float64, device=q.device)
    q64 = q.to(torch.float64)
    k64 = k_dequant_rot.to(torch.float64)
    qpe64 = q_pe.to(torch.float64) if (fmt.rope_dim and q_pe is not None) else None
    kpe64 = k_pe.to(torch.float64) if (fmt.rope_dim and k_pe is not None) else None

    for t in range(T):
        vc = int(valid_counts[t].item())
        if vc == 0:
            continue
        idx = topk_indices[t, :vc]
        valid = idx[idx >= 0].to(torch.long)
        if valid.numel() == 0:
            continue
        kv_rows = k64[valid]  # (M, D)
        scores = (q64[t] @ kv_rows.T) * scale  # (H, M)
        if qpe64 is not None and kpe64 is not None:
            scores = scores + (qpe64[t] @ kpe64[valid].T) * scale
        m = scores.max(dim=-1, keepdim=True).values
        probs = torch.exp(scores - m)
        denom = probs.sum(dim=-1, keepdim=True)
        out[t] = (probs / denom) @ kv_rows
        lse[t] = m.squeeze(-1) + torch.log(denom.squeeze(-1))
    return out, lse


def test_format_layout():
    fmt3_nope = MLAFormat.from_cache_dtype("lattice_e8_mla3", 512, 0)
    assert fmt3_nope.row_bytes == 212
    assert fmt3_nope.lbits == 3
    assert fmt3_nope.rope_off == 210

    fmt4_nope = MLAFormat.from_cache_dtype("lattice_e8_mla4", 512, 0)
    assert fmt4_nope.row_bytes == 276
    assert fmt4_nope.lbits == 4
    assert fmt4_nope.rope_off == 274

    fmt3_rope = MLAFormat.from_cache_dtype("lattice_e8_mla3", 512, 64)
    assert fmt3_rope.rope_off == 224
    assert fmt3_rope.row_bytes == 352

    fmt4_rope = MLAFormat.from_cache_dtype("lattice_e8_mla4", 512, 64)
    assert fmt4_rope.rope_off == 288
    assert fmt4_rope.row_bytes == 416


def test_cuda_is_available_requires_exact_sm90():
    fake_ext = types.SimpleNamespace(CODE_LAYOUT=cuda_ops.CODE_LAYOUT)
    with mock.patch.object(cuda_ops, "_ext", fake_ext), \
         mock.patch("torch.cuda.is_available", return_value=True):
        with mock.patch("torch.cuda.get_device_capability", return_value=(9, 0)):
            assert cuda_ops.is_available() is True
        with mock.patch("torch.cuda.get_device_capability", return_value=(10, 0)):
            assert cuda_ops.is_available() is False
        with mock.patch("torch.cuda.get_device_capability", return_value=(8, 9)):
            assert cuda_ops.is_available() is False


def test_triton_fallback_logs_warning_once(caplog):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for encode/sparse_attention fallback dispatch test")

    fmt = MLAFormat.from_cache_dtype("lattice_e8_mla3", 512, 0)
    device = torch.device("cuda:0")
    A = kernels.rotation(512, device, dtype=torch.float32)

    kernels._TRITON_FALLBACK_WARNED.clear()
    kv_c_fp16 = torch.randn((4, 512), dtype=torch.float16, device=device)
    kv_cache = torch.zeros((4, 1, fmt.row_bytes), dtype=torch.uint8, device=device)
    slot_mapping = torch.arange(4, dtype=torch.int32, device=device)

    with _cuda_env(True), \
         mock.patch.object(kernels.cuda_ops, "supports", return_value=True), \
         mock.patch.object(kernels, "_encode_kernel", mock.MagicMock()), \
         caplog.at_level(logging.WARNING, logger=kernels._logger.name):
        kernels.encode(kv_c_fp16, None, kv_cache, slot_mapping, fmt, A)
        kernels.encode(kv_c_fp16, None, kv_cache, slot_mapping, fmt, A)

    fallback_records = [r for r in caplog.records if "falling back to Triton" in r.message]
    assert len(fallback_records) == 1
    assert "kv_c.dtype=torch.float16" in fallback_records[0].message

    caplog.clear()
    q = torch.randn((1, 16, 512), dtype=torch.bfloat16, device=device)
    topk = torch.zeros((1, 16), dtype=torch.int32, device=device)
    vc = torch.ones((1,), dtype=torch.int32, device=device)
    with _cuda_env(True), \
         mock.patch.object(kernels.cuda_ops, "supports", return_value=True), \
         caplog.at_level(logging.WARNING, logger=kernels._logger.name):
        kernels.sparse_attention(q, None, kv_cache, topk, vc, 1.0 / (512 ** 0.5), fmt, block_h=16, num_splits=1)
        kernels.sparse_attention(q, None, kv_cache, topk, vc, 1.0 / (512 ** 0.5), fmt, block_h=16, num_splits=1)

    sa_records = [r for r in caplog.records if "sparse_attention falling back to Triton" in r.message]
    assert len(sa_records) == 1
    assert "block_h=16" in sa_records[0].message

    caplog.clear()
    with _cuda_env(False), \
         mock.patch.object(kernels, "_encode_kernel", mock.MagicMock()), \
         caplog.at_level(logging.WARNING, logger=kernels._logger.name):
        kernels.encode(kv_c_fp16, None, kv_cache, slot_mapping, fmt, A)
    assert not [r for r in caplog.records if "falling back to Triton" in r.message]


@pytest.mark.parametrize("cache_dtype", ["lattice_e8_mla3", "lattice_e8_mla4"])
@pytest.mark.parametrize("rope_dim", [0, 64])
@pytest.mark.parametrize("use_cuda", [False, True])
def test_encode_and_dequant_parity(cache_dtype: str, rope_dim: int, use_cuda: bool):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if use_cuda and not cuda_ops.is_available():
        pytest.skip("CUDA sm_90a extension not available on this GPU")

    torch.manual_seed(42)
    fmt = MLAFormat.from_cache_dtype(cache_dtype, 512, rope_dim)
    device = torch.device("cuda:0")
    N = 19
    kv_c = torch.randn((N, 512), dtype=torch.bfloat16, device=device)
    k_pe = torch.randn((N, rope_dim), dtype=torch.bfloat16, device=device) if rope_dim else None
    kv_cache = torch.zeros((4, 8, fmt.row_bytes), dtype=torch.uint8, device=device)
    slot_mapping = torch.tensor([0, 3, 7, 8, 12, 15, 16, 17, 19, 20, 21, 22, 24, 25, 27, 29, 30, 31, -1], dtype=torch.int32, device=device)
    A = kernels.rotation(512, device, dtype=torch.float32)

    with _cuda_env(use_cuda):
        kernels.encode(kv_c, k_pe, kv_cache, slot_mapping, fmt, A)
        valid_slots = slot_mapping[:-1]
        got = kernels.dequant_rows(kv_cache, valid_slots, fmt)

    ref_rot = _ref_quantize_e8(kv_c[:-1].float() @ A, fmt)
    cos = torch.nn.functional.cosine_similarity(got.double(), ref_rot, dim=-1)
    assert cos.min().item() > 0.999


@pytest.mark.parametrize("cache_dtype", ["lattice_e8_mla3", "lattice_e8_mla4"])
@pytest.mark.parametrize("rope_dim", [0, 64])
@pytest.mark.parametrize("num_splits", [1, None, 4])
def test_sparse_attention_accuracy_and_cuda_triton_parity(cache_dtype: str, rope_dim: int, num_splits: int | None):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    torch.manual_seed(123)
    fmt = MLAFormat.from_cache_dtype(cache_dtype, 512, rope_dim)
    device = torch.device("cuda:0")
    nrows, T, H, K = 73, 5, 64, 70
    kv_c = torch.randn((nrows, 512), dtype=torch.bfloat16, device=device)
    k_pe = torch.randn((nrows, rope_dim), dtype=torch.bfloat16, device=device) if rope_dim else None
    kv_cache = torch.zeros((nrows, 1, fmt.row_bytes), dtype=torch.uint8, device=device)
    slots = torch.arange(nrows, dtype=torch.int32, device=device)
    A = kernels.rotation(512, device, dtype=torch.float32)

    with _cuda_env(False):
        kernels.encode(kv_c, k_pe, kv_cache, slots, fmt, A)
        dequant_rot = kernels.dequant_rows(kv_cache, slots, fmt)

    q_raw = torch.randn((T, H, 512), dtype=torch.bfloat16, device=device)
    q = (q_raw.float() @ A).bfloat16()
    q_pe = torch.randn((T, H, rope_dim), dtype=torch.bfloat16, device=device) if rope_dim else None

    topk = torch.randint(0, nrows, (T, K), dtype=torch.int32, device=device)
    topk[:, -1] = nrows - 1
    valid_counts = torch.tensor([0, 1, 31, 33, K], dtype=torch.int32, device=device)
    scale = 1.0 / ((512 + rope_dim) ** 0.5)

    return_lse = num_splits == 4
    with _cuda_env(False):
        out_triton = kernels.sparse_attention(
            q, q_pe, kv_cache, topk, valid_counts, scale, fmt, num_splits=num_splits, return_lse=return_lse
        )
    out_t, lse_t = out_triton if return_lse else (out_triton, None)

    ref_out, ref_lse = _ref_attention_from_dequant(q, q_pe, dequant_rot, k_pe, topk, valid_counts, scale, fmt)
    active_mask = valid_counts > 0
    max_err_t = (out_t[active_mask].double() - ref_out[active_mask]).abs().max().item()
    assert max_err_t < 2e-2, f"Triton max_err={max_err_t}"
    assert (out_t[0] == 0).all()

    if cuda_ops.is_available():
        kv_cache_cuda = torch.zeros_like(kv_cache)
        with _cuda_env(True):
            kernels.encode(kv_c, k_pe, kv_cache_cuda, slots, fmt, A)
            out_cuda = kernels.sparse_attention(
                q, q_pe, kv_cache_cuda, topk, valid_counts, scale, fmt, num_splits=num_splits, return_lse=return_lse
            )
        out_c, lse_c = out_cuda if return_lse else (out_cuda, None)
        max_err_c = (out_c[active_mask].double() - ref_out[active_mask]).abs().max().item()
        assert max_err_c < 2e-2, f"CUDA max_err={max_err_c}"
        assert torch.allclose(out_c[active_mask].float(), out_t[active_mask].float(), atol=2.5e-2, rtol=2e-2)
        assert (out_c[0] == 0).all()
        if return_lse:
            assert lse_c is not None and lse_t is not None
            assert torch.allclose(lse_c[active_mask], lse_t[active_mask], atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("cache_dtype", ["lattice_e8_mla3", "lattice_e8_mla4"])
@pytest.mark.parametrize("nrows", [4, 33, 64])
def test_nope_last_row_boundary_all_alignments(cache_dtype: str, nrows: int):
    """Exercise non-16B-aligned R=0 rows right up to the exact end of kv_cache (cp_async4 tail)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    torch.manual_seed(999 + nrows)
    fmt = MLAFormat.from_cache_dtype(cache_dtype, 512, 0)
    assert fmt.row_bytes % 16 != 0 and fmt.row_bytes % 4 == 0
    device = torch.device("cuda:0")

    kv_c = torch.randn((nrows, 512), dtype=torch.bfloat16, device=device)
    kv_cache = torch.zeros((nrows, 1, fmt.row_bytes), dtype=torch.uint8, device=device)
    slots = torch.arange(nrows, dtype=torch.int32, device=device)
    A = kernels.rotation(512, device, dtype=torch.float32)

    q = (torch.randn((2, 64, 512), dtype=torch.bfloat16, device=device).float() @ A).bfloat16()
    # Hit rows with every mis = (idx * ROW) & 15 in {0, 4, 8, 12}, especially nrows - 1.
    tail = [max(0, nrows - 1 - k) for k in range(min(nrows, 8))]
    idx_list = (tail * ((32 + len(tail) - 1) // len(tail)))[:32]
    topk = torch.tensor([idx_list, list(reversed(idx_list))], dtype=torch.int32, device=device)
    valid_counts = torch.tensor([len(idx_list), 5], dtype=torch.int32, device=device)
    scale = 1.0 / (512 ** 0.5)

    with _cuda_env(False):
        kernels.encode(kv_c, None, kv_cache, slots, fmt, A)
        out_triton = kernels.sparse_attention(q, None, kv_cache, topk, valid_counts, scale, fmt, num_splits=2)

    if not cuda_ops.is_available():
        return

    with _cuda_env(True):
        out_cuda = kernels.sparse_attention(q, None, kv_cache, topk, valid_counts, scale, fmt, num_splits=2)
    torch.cuda.synchronize()
    assert torch.allclose(out_cuda.float(), out_triton.float(), atol=2.5e-2, rtol=2e-2)


def test_encode_unaligned_kv_cache_falls_back_to_triton(caplog):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    fmt = MLAFormat.from_cache_dtype("lattice_e8_mla3", 512, 0)
    device = torch.device("cuda:0")
    A = kernels.rotation(512, device, dtype=torch.float32)

    kernels._TRITON_FALLBACK_WARNED.clear()
    buf = torch.zeros((4 * fmt.row_bytes + 16,), dtype=torch.uint8, device=device)
    kv_cache_unaligned = buf[1 : 1 + 4 * fmt.row_bytes].view(4, 1, fmt.row_bytes)
    assert kv_cache_unaligned.data_ptr() % 4 != 0

    torch.manual_seed(7)
    kv_c = torch.randn((4, 512), dtype=torch.bfloat16, device=device)
    slots = torch.arange(4, dtype=torch.int32, device=device)

    with _cuda_env(True), \
         mock.patch.object(kernels.cuda_ops, "supports", return_value=True), \
         caplog.at_level(logging.WARNING, logger=kernels._logger.name):
        kernels.encode(kv_c, None, kv_cache_unaligned, slots, fmt, A)
        kernels.encode(kv_c, None, kv_cache_unaligned, slots, fmt, A)

    records = [r for r in caplog.records if "encode falling back to Triton" in r.message]
    assert len(records) == 1
    assert "kv_cache unaligned" in records[0].message

    with _cuda_env(False):
        dq = kernels.dequant_rows(kv_cache_unaligned, slots, fmt)
    ref_rot = _ref_quantize_e8(kv_c.float() @ A, fmt)
    assert torch.nn.functional.cosine_similarity(dq.double(), ref_rot, dim=-1).min().item() > 0.999


@pytest.mark.parametrize("use_cuda", [False, True])
def test_encode_clamps_fp16_gain_finite(use_cuda: bool):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if use_cuda and not cuda_ops.is_available():
        pytest.skip("CUDA sm_90a extension not available on this GPU")

    torch.manual_seed(11)
    fmt = MLAFormat.from_cache_dtype("lattice_e8_mla3", 512, 0)
    device = torch.device("cuda:0")
    kv_c = (torch.randn((4, 512), dtype=torch.float32, device=device) * 20000.0).bfloat16()
    kv_cache = torch.zeros((4, 1, fmt.row_bytes), dtype=torch.uint8, device=device)
    slots = torch.arange(4, dtype=torch.int32, device=device)
    A = kernels.rotation(512, device, dtype=torch.float32)

    with _cuda_env(use_cuda):
        kernels.encode(kv_c, None, kv_cache, slots, fmt, A)
        dq = kernels.dequant_rows(kv_cache, slots, fmt)

    gains = kv_cache[:, 0, fmt.gain_off : fmt.gain_off + 2].view(torch.float16).squeeze(-1)
    assert torch.isfinite(gains).all()
    assert (gains.abs() <= 65504.0).all()
    assert torch.isfinite(dq).all()


@pytest.mark.parametrize("use_cuda", [False, True])
def test_valid_counts_clamped_to_topk_width(use_cuda: bool):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if use_cuda and not cuda_ops.is_available():
        pytest.skip("CUDA sm_90a extension not available on this GPU")

    torch.manual_seed(29)
    fmt = MLAFormat.from_cache_dtype("lattice_e8_mla3", 512, 0)
    device = torch.device("cuda:0")
    nrows, T, H, K = 40, 3, 64, 32
    kv_c = torch.randn((nrows, 512), dtype=torch.bfloat16, device=device)
    kv_cache = torch.zeros((nrows, 1, fmt.row_bytes), dtype=torch.uint8, device=device)
    slots = torch.arange(nrows, dtype=torch.int32, device=device)
    A = kernels.rotation(512, device, dtype=torch.float32)
    q = (torch.randn((1, H, 512), dtype=torch.bfloat16, device=device).float() @ A).bfloat16().expand(T, H, 512).contiguous()
    row_idx = torch.arange(K, dtype=torch.int32, device=device)
    topk = row_idx.unsqueeze(0).expand(T, K).contiguous()
    valid_counts = torch.tensor([K + 256, -7, K], dtype=torch.int32, device=device)
    scale = 1.0 / (512 ** 0.5)

    with _cuda_env(use_cuda):
        kernels.encode(kv_c, None, kv_cache, slots, fmt, A)
        out = kernels.sparse_attention(q, None, kv_cache, topk, valid_counts, scale, fmt, num_splits=2)

    assert torch.isfinite(out).all()
    assert (out[1] == 0).all()
    assert torch.allclose(out[0], out[2], atol=1e-3, rtol=1e-3)


def test_cuda_graph_capture_both_single_and_split():
    if not torch.cuda.is_available() or not cuda_ops.is_available():
        pytest.skip("CUDA sm_90a required")

    torch.manual_seed(77)
    fmt = MLAFormat.from_cache_dtype("lattice_e8_mla3", 512, 64)
    device = torch.device("cuda:0")
    nrows, T, H, K = 32, 4, 64, 32
    kv_c = torch.randn((nrows, 512), dtype=torch.bfloat16, device=device)
    k_pe = torch.randn((nrows, 64), dtype=torch.bfloat16, device=device)
    kv_cache = torch.zeros((nrows, 1, fmt.row_bytes), dtype=torch.uint8, device=device)
    slots = torch.arange(nrows, dtype=torch.int32, device=device)
    A = kernels.rotation(512, device, dtype=torch.float32)

    with _cuda_env(True):
        kernels.encode(kv_c, k_pe, kv_cache, slots, fmt, A)

    q = (torch.randn((1, H, 512), dtype=torch.bfloat16, device=device).float() @ A).bfloat16().expand(T, H, 512).contiguous()
    q_pe = torch.randn((T, H, 64), dtype=torch.bfloat16, device=device)
    topk = torch.arange(K, dtype=torch.int32, device=device).unsqueeze(0).expand(T, K).contiguous()
    vc = torch.full((T,), K, dtype=torch.int32, device=device)
    scale = 1.0 / ((512 + 64) ** 0.5)

    cuda_ops.ensure_initialized(device)
    out1 = torch.empty((T, H, 512), dtype=torch.bfloat16, device=device)
    out2 = torch.empty((T, H, 512), dtype=torch.bfloat16, device=device)
    torch.cuda.synchronize()

    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1):
        cuda_ops.sparse_attention(q, q_pe, kv_cache, topk, vc, scale, fmt, num_splits=1, out=out1)
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        cuda_ops.sparse_attention(q, q_pe, kv_cache, topk, vc, scale, fmt, num_splits=2, out=out2)

    g1.replay()
    g2.replay()
    torch.cuda.synchronize()

    eager1 = cuda_ops.sparse_attention(q, q_pe, kv_cache, topk, vc, scale, fmt, num_splits=1)
    eager2 = cuda_ops.sparse_attention(q, q_pe, kv_cache, topk, vc, scale, fmt, num_splits=2)
    assert torch.isfinite(out1).all() and torch.isfinite(out2).all()
    assert torch.allclose(out1, eager1, atol=1e-3, rtol=1e-3)
    assert torch.allclose(out2, eager2, atol=1e-3, rtol=1e-3)
