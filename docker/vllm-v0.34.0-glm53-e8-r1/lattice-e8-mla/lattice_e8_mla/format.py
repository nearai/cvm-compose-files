# SPDX-License-Identifier: Apache-2.0
"""Lattice-E8-MLA: E8 lattice codes for the MLA latent KV cache.

An MLA cache row holds one token's compressed latent ``c`` (``kv_lora_rank``
D values, 512 for DeepSeek/GLM/Kimi) and optionally ``R`` rope (or extra
no-rope key) dims ``k_pe``. The latent is both the key (scores ``ql . c``) and
the value (``sum p c``), so it is stored once.

Encoding of the latent (E8 lattice code):

1. ``y = c @ A`` with ``A = diag(s) H``: a fixed random sign flip followed by
   the normalized Sylvester Hadamard. ``A`` is orthogonal.
2. ``u = y * sqrt(D) / ||y||`` (unit-variance coordinates).
3. ``u`` is split into D/8 blocks of 8. Each block is scaled by one of
   ``k = 2**KBITS`` constants ``beta_j`` and snapped to the closest point of
   the box-shaped E8 code ``(D8 + 1/4) u (D8 + 3/4)``, every integer coordinate
   in ``[-L/2, L/2 - 1]``. The block with the lowest error over the betas wins.
4. One fp16 gain per token, ``g = |y|^2 / <y, r>`` (default, "unbiased") or
   ``g = <y, r> / <r, r>`` (MSE-optimal, ``unbiased_gain=False``).

   The MSE-optimal gain makes ``y_hat`` the projection of ``y`` onto ``r``, so
   ``<y_hat, y> = (1 - delta) |y|^2`` with ``delta`` the relative distortion.
   Every score ``q . y_hat`` and every output ``sum p y_hat`` shrinks by
   ``1 - delta``
   (0.5% at 4 bits, 2% at 3 bits): a systematic softmax temperature bias.
   The unbiased gain gives ``<y_hat, y> = |y|^2`` exactly, so the error is
   orthogonal to ``y`` and the score error has zero mean over queries. It
   costs ``MSE / (1 - delta)``: 0.02 dB at 4 bits, 0.09 dB at 3 bits. Decoding is
   unchanged.

The rope part is copied as bf16.

Attention never rotates back. Scores and outputs are linear in ``c``, so with
``c ~= y_hat A^T``::

    ql . c  = (ql A) . y_hat              -> fold A into W_UK
    sum p c = (sum p y_hat) A^T           -> fold A^T into W_UV

The decode kernel operates in **natural coordinate order** (both CUDA and Triton
load ``q`` and store ``out`` in natural order, matching ``A = diag(s) H`` folded
directly into ``W_UK`` and ``W_UV``).

Row layout (bytes), D = 512, NB = 64, NG = NB // 4 = 16:

    [codes: LBITS * 4 * NG bytes]      coordinate-major, 4-block groups G=0..NG-1.
                                       In group G, blocks 4G+k (k=0..3) pack
                                       even coords (LO) and odd coords (HI) into
                                       LBITS 32-bit words at byte 4*(i*NG + G),
                                       low 16 bits = LO, high 16 bits = HI.
                                       The LSB of coord 7 holds the coset flag
                                       (implied by the even-sum D8 constraint).
    [betas: NB*KBITS/8 bytes]          block b at bit (b*KBITS)%8 of byte
                                       (b*KBITS)//8.
    [gain: fp16, little endian]
    [pad to 4 B when R == 0, or 16 B when R > 0]
    [rope: R bf16]
"""

from __future__ import annotations

import math
from dataclasses import dataclass

CODE_LAYOUT = 2  # coordinate-major, 4-byte aligned rows

# (levels L, number of betas k) -> betas, tuned for unit-variance Gaussian 8-blocks.
BETAS: dict[tuple[int, int], tuple[float, ...]] = {
    (4, 4): (1.44, 1.152, 0.922, 0.737),
    (8, 4): (2.56, 2.048, 1.638, 1.311),
    (16, 4): (4.8, 3.84, 3.072, 2.458),
}

# cache dtype -> log2(levels). All presets use 4 betas (2 bits per 8-block).
PRESETS: dict[str, int] = {
    "lattice_e8_mla4": 4,  # 276 B/row (4.3125 b/latent val); ~fp8 quality on GLM-5.3-Flash
    "lattice_e8_mla3": 3,  # 212 B/row (3.3125 b/latent val)
}
KBITS = 2
ROTATION_SEED = 0x5EA1


def is_lattice_e8_mla(cache_dtype: str | None) -> bool:
    return isinstance(cache_dtype, str) and cache_dtype in PRESETS


@dataclass(frozen=True)
class MLAFormat:
    latent_dim: int  # D (kv_lora_rank)
    rope_dim: int  # R, stored as bf16 (0 for NoPE models such as GLM-5.3-Flash)
    lbits: int
    kbits: int = KBITS
    unbiased_gain: bool = True

    @staticmethod
    def from_cache_dtype(cache_dtype: str, latent_dim: int, rope_dim: int) -> MLAFormat:
        if cache_dtype not in PRESETS:
            raise ValueError(
                f"unknown Lattice-E8-MLA cache dtype {cache_dtype!r}; valid: {', '.join(PRESETS)}"
            )
        if latent_dim < 64 or latent_dim & (latent_dim - 1):
            raise ValueError(f"latent dim must be a power of two >= 64, got {latent_dim}")
        if rope_dim % 16:
            raise ValueError(f"rope dim must be a multiple of 16, got {rope_dim}")
        return MLAFormat(latent_dim, rope_dim, PRESETS[cache_dtype])

    @property
    def levels(self) -> int:
        return 1 << self.lbits

    @property
    def nblocks(self) -> int:
        return self.latent_dim // 8

    @property
    def code_bytes(self) -> int:
        return self.nblocks * self.lbits

    @property
    def beta_off(self) -> int:
        return self.code_bytes

    @property
    def beta_bytes(self) -> int:
        return math.ceil(self.nblocks * self.kbits / 8)

    @property
    def gain_off(self) -> int:
        return self.beta_off + self.beta_bytes

    @property
    def latent_bytes(self) -> int:
        return self.gain_off + 2

    @property
    def rope_off(self) -> int:
        # 16-byte aligned so the bf16 rope part loads as whole vectors.
        return -(-self.latent_bytes // 16) * 16 if self.rope_dim else self.latent_bytes

    @property
    def row_bytes(self) -> int:
        if self.rope_dim:
            return self.rope_off + 2 * self.rope_dim
        return ((self.latent_bytes + 3) // 4) * 4

    @property
    def betas(self) -> tuple[float, ...]:
        return BETAS[(self.levels, 1 << self.kbits)]

    @property
    def inv_betas(self) -> tuple[float, ...]:
        return tuple(1.0 / b for b in self.betas)

    @property
    def bits_per_latent_value(self) -> float:
        used = self.latent_bytes if self.rope_dim else self.row_bytes
        return used * 8 / self.latent_dim

    def compression_vs_bf16(self) -> float:
        return 2 * (self.latent_dim + self.rope_dim) / self.row_bytes
