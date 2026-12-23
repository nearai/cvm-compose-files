// SPDX-License-Identifier: Apache-2.0
//
// Hopper (sm_90a) CUDA kernels for Lattice-E8-MLA:
//   * lattice_e8_mla_encode       — fused sign-flip + 512-pt FWHT + E8 encode + coordinate-major pack
//   * lattice_e8_mla_attn_stage1  — 8-warp (BH=32, 2x4) D-split mma.sync sparse absorbed-MLA attention
//   * lattice_e8_mla_attn_stage2  — guarded split-KV LSE merge
//   * lattice_e8_mla_dequant      — coordinate-major row dequantization to fp32

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <mutex>
#include <vector>

namespace lattice_e8_mla {

constexpr int D = 512;
constexpr int NB = D / 8;  // 64
constexpr int NG = NB / 4; // 16
constexpr int KB = 2;      // 4 betas per block
constexpr int TILE = 16;
constexpr int NWARPS = 8;
constexpr int BH = 32;

__host__ __device__ constexpr int pad_words(int w) {
  int r = (w + 3) & ~3;
  if ((r & 7) == 0) r += 4;
  return r;
}

template <int L, int R>
struct MlaFmt {
  static constexpr int LBITS = L;
  static constexpr int ROPE_DIM = R;
  static constexpr int CODE_BYTES = L * 4 * NG;           // 256 (L=4), 192 (L=3)
  static constexpr int BETA_OFF = CODE_BYTES;             // 256, 192
  static constexpr int BETA_BYTES = NB * KB / 8;          // 16
  static constexpr int GAIN_OFF = BETA_OFF + BETA_BYTES;  // 272, 208
  static constexpr int LATENT_BYTES = GAIN_OFF + 2;       // 274, 210
  static constexpr int ROPE_OFF = R ? ((LATENT_BYTES + 15) & ~15) : LATENT_BYTES;
  static constexpr int ROW = R ? (ROPE_OFF + 2 * R) : ((LATENT_BYTES + 3) & ~3);
  static constexpr int MAX_MIS = (ROW % 16 == 0) ? 0 : 12;
  static constexpr int CHUNKS = (MAX_MIS + ROW + 15) / 16;
  static constexpr int SROW_BYTES = pad_words(CHUNKS * 4) * 4;
};

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}

template <int IMM>
__device__ __forceinline__ uint32_t lop3(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(IMM));
  return r;
}

__device__ __forceinline__ uint32_t bf2_sub(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

__device__ __forceinline__ uint16_t float_to_bf16(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ void unpack_bf2(uint32_t u, float& lo, float& hi) {
  lo = __uint_as_float(u << 16);
  hi = __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t movtrans(uint32_t a) {
  uint32_t r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(a));
  return r;
}

__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1,
                                    uint32_t a2, uint32_t a3, uint32_t b0,
                                    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;");
}
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

__device__ __forceinline__ void fwht256_warp_unscaled(float v[8], int lane) {
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    float a = v[i], b = v[i + 1];
    v[i] = a + b;
    v[i + 1] = a - b;
  }
#pragma unroll
  for (int i = 0; i < 8; i += 4) {
    float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
    v[i] = a0 + b0;
    v[i + 2] = a0 - b0;
    v[i + 1] = a1 + b1;
    v[i + 3] = a1 - b1;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float a = v[i], b = v[i + 4];
    v[i] = a + b;
    v[i + 4] = a - b;
  }
#pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float p = __shfl_xor_sync(0xffffffffu, v[i], mask);
      v[i] = hi ? (p - v[i]) : (v[i] + p);
    }
  }
}

template <int L>
__device__ __forceinline__ void decode_block(const uint32_t* P, int k, float scale,
                                             uint32_t* out) {
  constexpr uint32_t VM = ((1u << L) - 1u) << 2;
  constexpr uint32_t VM2 = VM | (VM << 16);
  constexpr uint32_t LSB7 = 1u << 18;
  const int pf = L * (4 * k + 3);
  const uint32_t magic =
      (P[pf / 16] & (1u << (16 + pf % 16))) ? 0x42034203u : 0x42014201u;
  uint32_t par = 0;
#pragma unroll
  for (int c = 0; c < L; ++c) {
    uint32_t msk = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int p = L * (4 * k + i);
      if (p / 16 == c) msk |= (1u << (p % 16)) | (i < 3 ? 1u << (16 + p % 16) : 0u);
    }
    if (msk) par += __popc(P[c] & msk);
  }
  const uint32_t magic7 = lop3<0xEA>(par << 18, LSB7, magic);
  constexpr uint32_t c16 = L == 4 ? 0x4220u : (L == 3 ? 0x4210u : 0x4208u);
  constexpr uint32_t C = c16 | (c16 << 16);
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int p = L * (4 * k + m), c = p / 16, off = p % 16;
    uint32_t w;
    int sh;
    if (off + L <= 16) {
      w = P[c];
      sh = off;
    } else {
      w = prmt(P[c], P[c + 1], 0x6341u);
      sh = off - 8;
    }
    w = sh >= 2 ? w >> (sh - 2) : w << (2 - sh);
    const uint32_t h =
        m == 3 ? lop3<0xEA>(w, VM2 & ~LSB7, magic7) : lop3<0xEA>(w, VM2, magic);
    const uint32_t d = bf2_sub(h, C);
    float lo, hi;
    unpack_bf2(d, lo, hi);
    out[m] = pack_bf2(lo * scale, hi * scale);
  }
}

__device__ __forceinline__ float pick_scale_f(float g, float4 ib4, uint32_t jb, int k) {
  const uint32_t j = (jb >> (k * 2)) & 3u;
  const float ib = (j < 2u) ? ((j == 0u) ? ib4.x : ib4.y)
                            : ((j == 2u) ? ib4.z : ib4.w);
  return ib * g;
}

__device__ __forceinline__ int aligned_split_len(int cnt, int num_splits) {
  if (cnt <= 0) return 0;
  const int raw = (cnt + num_splits - 1) / num_splits;
  return (raw + TILE - 1) & ~(TILE - 1);
}

// ---- Encode kernel: 2 tokens/CTA, 2 warps (64 threads)/token ----

template <int L>
__device__ __forceinline__ void box_coset(const float u[8], float beta, float off,
                                          int c_out[8], float& err_out) {
  constexpr int LO = -(1 << (L - 1));
  constexpr int HI = (1 << (L - 1)) - 1;
  int sum_f = 0;
  float err = 0.f, best_pen = INFINITY;
  int best_idx = 0, best_alt = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float t = u[i] * beta - off;
    const float ff =
        fminf(fmaxf(floorf(t + 0.5f), static_cast<float>(LO)), static_cast<float>(HI));
    const float up = (t >= ff) ? (ff + 1.f) : (ff - 1.f);
    const float alt = (up > static_cast<float>(HI))
                          ? (ff - 1.f)
                          : ((up < static_cast<float>(LO)) ? (ff + 1.f) : up);
    const float df = t - ff, da = t - alt;
    const float pen = da * da - df * df;
    const int ai = static_cast<int>(alt);
    if (pen < best_pen) {
      best_pen = pen;
      best_idx = i;
      best_alt = ai;
    }
    const int fi = static_cast<int>(ff);
    c_out[i] = fi;
    sum_f += fi;
    err += df * df;
  }
  if (sum_f & 1) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i == best_idx) c_out[i] = best_alt;
    }
    err += best_pen;
  }
  err_out = err;
}

template <int L, int R, typename SlotT>
__global__ void lattice_e8_mla_encode_kernel(const __nv_bfloat16* __restrict__ kv_c,
                                     const __nv_bfloat16* __restrict__ k_pe,
                                     uint8_t* __restrict__ cache,
                                     const SlotT* __restrict__ slot_mapping,
                                     const uint64_t* __restrict__ signs_u64,
                                     int N, int block_size,
                                     int64_t stride_cn, int64_t stride_pn,
                                     int64_t stride_cb, float4 betas4,
                                     bool unbiased_gain) {
  using F = MlaFmt<L, R>;
  __shared__ float smem_wht[2][2][256];
  __shared__ float smem_red[2][2][2];  // [tok][warp][yr/n2, rr]

  const int tok_in_cta = threadIdx.x >> 6;  // 0 or 1
  const int t64 = threadIdx.x & 63;
  const int w = t64 >> 5;
  const int lane = t64 & 31;
  const int n = blockIdx.x * 2 + tok_in_cta;
  const bool active = (n < N);
  const int64_t slot_id = active ? static_cast<int64_t>(slot_mapping[n]) : -1;
  const bool write = (active && slot_id >= 0);

  float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (write) {
    const uint4 raw = *reinterpret_cast<const uint4*>(
        kv_c + static_cast<int64_t>(n) * stride_cn + 8 * t64);
    unpack_bf2(raw.x, y[0], y[1]);
    unpack_bf2(raw.y, y[2], y[3]);
    unpack_bf2(raw.z, y[4], y[5]);
    unpack_bf2(raw.w, y[6], y[7]);
    const uint64_t smask = signs_u64[t64 >> 3];
    const int sshift = (t64 & 7) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if ((smask >> (sshift + i)) & 1ull) y[i] = -y[i];
    }
    fwht256_warp_unscaled(y, lane);
    *reinterpret_cast<float4*>(&smem_wht[tok_in_cta][w][8 * lane]) =
        make_float4(y[0], y[1], y[2], y[3]);
    *reinterpret_cast<float4*>(&smem_wht[tok_in_cta][w][8 * lane + 4]) =
        make_float4(y[4], y[5], y[6], y[7]);
  }
  __syncthreads();

  float n2 = 0.f;
  if (write) {
    const float4 p0 = *reinterpret_cast<const float4*>(&smem_wht[tok_in_cta][w ^ 1][8 * lane]);
    const float4 p1 =
        *reinterpret_cast<const float4*>(&smem_wht[tok_in_cta][w ^ 1][8 * lane + 4]);
    constexpr float INV_SQRT_512 = 0.044194173824159216f;
    const float s = (w == 0) ? 1.f : -1.f;
    y[0] = (s * y[0] + p0.x) * INV_SQRT_512;
    y[1] = (s * y[1] + p0.y) * INV_SQRT_512;
    y[2] = (s * y[2] + p0.z) * INV_SQRT_512;
    y[3] = (s * y[3] + p0.w) * INV_SQRT_512;
    y[4] = (s * y[4] + p1.x) * INV_SQRT_512;
    y[5] = (s * y[5] + p1.y) * INV_SQRT_512;
    y[6] = (s * y[6] + p1.z) * INV_SQRT_512;
    y[7] = (s * y[7] + p1.w) * INV_SQRT_512;
#pragma unroll
    for (int i = 0; i < 8; ++i) n2 += y[i] * y[i];
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, d);
    if (lane == 0) smem_red[tok_in_cta][w][0] = n2;
  }
  __syncthreads();

  int best_c[8];
  int best_flag = 0, best_j = 0;
  float yr = 0.f, rr = 0.f;
  const float betas[4] = {betas4.x, betas4.y, betas4.z, betas4.w};
  const float inv_betas[4] = {1.f / betas4.x, 1.f / betas4.y, 1.f / betas4.z, 1.f / betas4.w};

  if (write) {
    n2 = smem_red[tok_in_cta][0][0] + smem_red[tok_in_cta][1][0];
    constexpr float SQRT_512 = 22.627416997969522f;
    const float inv_rms = SQRT_512 * rsqrtf(fmaxf(n2, 1e-30f));
    float u[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) u[i] = y[i] * inv_rms;

    float best_err = INFINITY, best_ib = inv_betas[0];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int c0[8], c1[8];
      float e0, e1;
      box_coset<L>(u, betas[j], 0.25f, c0, e0);
      box_coset<L>(u, betas[j], 0.75f, c1, e1);
      const bool use1 = (e1 < e0);
      const float e = (use1 ? e1 : e0) * (inv_betas[j] * inv_betas[j]);
      if (e < best_err) {
        best_err = e;
        best_flag = use1 ? 1 : 0;
        best_j = j;
        best_ib = inv_betas[j];
#pragma unroll
        for (int i = 0; i < 8; ++i) best_c[i] = use1 ? c1[i] : c0[i];
      }
    }

    const float off = 0.25f + 0.5f * static_cast<float>(best_flag);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float r = (static_cast<float>(best_c[i]) + off) * best_ib;
      yr += y[i] * r;
      rr += r * r;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      yr += __shfl_xor_sync(0xffffffffu, yr, d);
      rr += __shfl_xor_sync(0xffffffffu, rr, d);
    }
    if (lane == 0) {
      smem_red[tok_in_cta][w][0] = yr;
      smem_red[tok_in_cta][w][1] = rr;
    }
  }
  __syncthreads();

  if (!write) return;

  yr = smem_red[tok_in_cta][0][0] + smem_red[tok_in_cta][1][0];
  rr = smem_red[tok_in_cta][0][1] + smem_red[tok_in_cta][1][1];
  const float g_raw =
      unbiased_gain ? (yr > 0.f ? n2 / fmaxf(yr, 1e-30f) : 0.f) : (yr / fmaxf(rr, 1e-30f));
  const float g = fminf(fmaxf(g_raw, -65504.f), 65504.f);
  const uint16_t g_bits = __half_as_ushort(__float2half_rn(g));

  const int64_t blk = slot_id / block_size;
  const int64_t off = slot_id % block_size;
  uint8_t* dst = cache + blk * stride_cb + off * F::ROW;

  // Pack coordinate-major codes within each 4-thread group (same warp).
  constexpr int HALF = 1 << (L - 1);
  uint32_t lo = 0u, hi = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t uci = static_cast<uint32_t>(best_c[i] + HALF);
    if (i == 7) uci = (uci & ~1u) | static_cast<uint32_t>(best_flag);
    if ((i & 1) == 0)
      lo |= uci << (L * (i >> 1));
    else
      hi |= uci << (L * (i >> 1));
  }
  const int grp = t64 >> 2, k = t64 & 3, base_lane = lane & ~3;
  uint64_t slo = 0, shi = 0;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const uint32_t lk = __shfl_sync(0xffffffffu, lo, base_lane + kk);
    const uint32_t hk = __shfl_sync(0xffffffffu, hi, base_lane + kk);
    slo |= static_cast<uint64_t>(lk) << (4 * L * kk);
    shi |= static_cast<uint64_t>(hk) << (4 * L * kk);
  }
  if (k < L) {
    const uint32_t word = static_cast<uint32_t>((slo >> (16 * k)) & 0xFFFFu) |
                          (static_cast<uint32_t>((shi >> (16 * k)) & 0xFFFFu) << 16);
    *reinterpret_cast<uint32_t*>(dst + 4 * (k * NG + grp)) = word;
  }

  // Pack 2-bit beta indices: 32 blocks per warp -> 2 uint32 words per warp.
  uint32_t bw = static_cast<uint32_t>(best_j) << (2 * (lane & 15));
#pragma unroll
  for (int d = 8; d > 0; d >>= 1) bw |= __shfl_xor_sync(0xffffffffu, bw, d);
  if (lane == 0 || lane == 16) {
    *reinterpret_cast<uint32_t*>(dst + F::BETA_OFF + 4 * (2 * w + (lane >> 4))) = bw;
  }

  if constexpr (R == 0) {
    if (t64 == 0) {
      *reinterpret_cast<uint32_t*>(dst + F::GAIN_OFF) = static_cast<uint32_t>(g_bits);
    }
  } else {
    if (t64 == 0) {
      *reinterpret_cast<uint16_t*>(dst + F::GAIN_OFF) = g_bits;
      *reinterpret_cast<uint16_t*>(dst + F::GAIN_OFF + 2) = 0;
    } else if (t64 <= 3) {
      *reinterpret_cast<uint32_t*>(dst + F::GAIN_OFF + 4 * t64) = 0u;
    }
    if (t64 < R / 2 && k_pe != nullptr) {
      const uint32_t pe2 = *reinterpret_cast<const uint32_t*>(
          k_pe + static_cast<int64_t>(n) * stride_pn + 2 * t64);
      *reinterpret_cast<uint32_t*>(dst + F::ROPE_OFF + 4 * t64) = pe2;
    }
  }
}

// ---- Sparse attention stage 1: 8-warp (BH=32) D-split mma.sync ----

template <int L, int R, int NST>
struct __align__(16) Stage1Smem {
  using F = MlaFmt<L, R>;
  uint2 q_smem[4][2][16][8][4];                        // 32,768 B
  uint16_t c_smem[TILE][520];                          // 16,640 B
  uint8_t raw_smem[NST][TILE][F::SROW_BYTES];          // ~7.7-13.8 KB
  float s_smem[4][2][TILE][8];                         // 4,096 B
  uint32_t q_pe_smem[R > 0 ? 32 : 1][R > 0 ? 32 : 1];  // 4,096 B (R=64) or 4 B (R=0)
  uint32_t mis_smem[NST][TILE];                        // 128 B
  uint8_t valid_smem[NST][TILE];                       // 32 B
};

template <int L, int R, int NST, bool SINGLE>
__global__ void __launch_bounds__(NWARPS * 32, 2)
lattice_e8_mla_attn_stage1_kernel(const __nv_bfloat16* __restrict__ q,
                          const __nv_bfloat16* __restrict__ q_pe,
                          const uint8_t* __restrict__ cache,
                          const int* __restrict__ topk_indices,
                          const int* __restrict__ valid_counts,
                          float* __restrict__ mid,
                          float* __restrict__ lse_out,
                          __nv_bfloat16* __restrict__ out,
                          int64_t stride_qt, int64_t stride_qh,
                          int64_t stride_pt, int64_t stride_ph,
                          int64_t stride_it,
                          int64_t stride_mt, int64_t stride_mh, int64_t stride_ms,
                          int64_t stride_ot, int64_t stride_oh,
                          float sm_scale_log2, int num_heads, int num_splits,
                          int max_k, float4 ib4) {
  using F = MlaFmt<L, R>;
  using SmemLayout = Stage1Smem<L, R, NST>;
  extern __shared__ unsigned char smem_buf[];
  SmemLayout& sm = *reinterpret_cast<SmemLayout*>(smem_buf);

  const int t = blockIdx.x, hb = blockIdx.y, sid = blockIdx.z;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wh = warp >> 1;  // 0..3 (8 heads/warp = 32 heads total)
  const int wd = warp & 1;   // 0..1 (256 dims/warp = 512 dims total)
  const int g = lane >> 2, t_th = lane & 3;

  const int raw_cnt = valid_counts[t];
  const int cnt = raw_cnt < 0 ? 0 : (raw_cnt > max_k ? max_k : raw_cnt);
  const int split_len = aligned_split_len(cnt, num_splits);
  const int start = sid * split_len;
  const int end = min(start + split_len, cnt);

  // Load Q slice [256 * wd .. +255] across 8 heads [8 * wh .. +7] into bank-conflict-free SMEM.
  {
    const int k_q = lane >> 1;     // 0..15 (16-dim MMA K chunks)
    const int half16 = lane & 1;   // 0: dims 0..7, 1: dims 8..15
    const int64_t qt_off = static_cast<int64_t>(t) * stride_qt;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      const int gh = hb * BH + wh * 8 + h;
      uint4 qv = make_uint4(0, 0, 0, 0);
      if (gh < num_heads) {
        qv = *reinterpret_cast<const uint4*>(
            q + qt_off + static_cast<int64_t>(gh) * stride_qh + 256 * wd + 8 * lane);
      }
      const uint4 peer = make_uint4(
          __shfl_xor_sync(0xffffffffu, qv.x, 1),
          __shfl_xor_sync(0xffffffffu, qv.y, 1),
          __shfl_xor_sync(0xffffffffu, qv.z, 1),
          __shfl_xor_sync(0xffffffffu, qv.w, 1));
      if (half16 == 0) {
        sm.q_smem[wh][wd][k_q][h][0] = make_uint2(qv.x, peer.x);
        sm.q_smem[wh][wd][k_q][h][1] = make_uint2(qv.y, peer.y);
      } else {
        sm.q_smem[wh][wd][k_q][h][2] = make_uint2(peer.z, qv.z);
        sm.q_smem[wh][wd][k_q][h][3] = make_uint2(peer.w, qv.w);
      }
    }
    if constexpr (R > 0) {
      if (wd == 0) {
        const int64_t pt_off = static_cast<int64_t>(t) * stride_pt;
        const __nv_bfloat16* qp_t = q_pe + pt_off;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
          const int gh = hb * BH + wh * 8 + h;
          uint32_t pv = 0u;
          if (gh < num_heads) {
            pv = *reinterpret_cast<const uint32_t*>(
                qp_t + static_cast<int64_t>(gh) * stride_ph + 2 * lane);
          }
          sm.q_pe_smem[wh * 8 + h][lane] = pv;
        }
      }
    }
  }

  float o[16][4];
#pragma unroll
  for (int m = 0; m < 16; ++m) o[m][0] = o[m][1] = o[m][2] = o[m][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

  const int ntiles = (end > start) ? ((end - start + TILE - 1) / TILE) : 0;
  const int* idx_row = topk_indices + static_cast<int64_t>(t) * stride_it;
  const int row_in_tile = threadIdx.x >> 4;  // 0..15 (16 threads per row)
  const int sub = threadIdx.x & 15;          // 0..15

  auto issue = [&](int ti) {
    if (ti < ntiles) {
      const int stage = ti % NST;
      const int pos = start + ti * TILE + row_in_tile;
      const int idx = (pos < end) ? idx_row[pos] : -1;
      const bool v = (pos < end && idx >= 0);
      if (v) {
        const uint8_t* raw_row = cache + static_cast<int64_t>(idx) * F::ROW;
        const uint32_t mis = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(raw_row) & 15);
        if (sub == 0) {
          sm.valid_smem[stage][row_in_tile] = 1;
          sm.mis_smem[stage][row_in_tile] = mis;
        }
        const uint8_t* src_a = raw_row - mis;
        const uint32_t dst_a =
            static_cast<uint32_t>(__cvta_generic_to_shared(&sm.raw_smem[stage][row_in_tile][0]));
        if constexpr (F::ROW % 16 == 0) {
#pragma unroll
          for (int c = sub; c < F::CHUNKS; c += 16) {
            cp_async16(dst_a + 16 * c, src_a + 16 * c);
          }
        } else {
          // Non-16-aligned rows (R=0) must stop at mis + F::ROW so the last row in kv_cache never over-reads.
          const uint32_t end_off = mis + static_cast<uint32_t>(F::ROW);
#pragma unroll
          for (int c = sub; c < F::CHUNKS; c += 16) {
            const uint32_t off = static_cast<uint32_t>(16 * c);
            if (off + 16 <= end_off) {
              cp_async16(dst_a + off, src_a + off);
            } else {
              for (uint32_t k = off; k + 4 <= end_off; k += 4) {
                cp_async4(dst_a + k, src_a + k);
              }
            }
          }
        }
      } else {
        if (sub == 0) {
          sm.valid_smem[stage][row_in_tile] = 0;
          sm.mis_smem[stage][row_in_tile] = 0;
        }
      }
    }
    cp_commit();
  };

#pragma unroll
  for (int s = 0; s < NST - 1; ++s) issue(s);

  const int row_dec = wd * 8 + g;      // 0..15
  const int grp_dec = wh * 4 + t_th;   // 0..15 (32 dims each -> 512 dims)
  for (int ti = 0; ti < ntiles; ++ti) {
    issue(ti + NST - 1);
    cp_wait<NST - 1>();
    __syncthreads();

    const int stage = ti % NST;

    // Cooperative E8 decode across all 8 warps into c_smem[16][520] (1 row x 1 grp per thread).
    if (sm.valid_smem[stage][row_dec] != 0) {
      const uint8_t* r = &sm.raw_smem[stage][row_dec][0] + sm.mis_smem[stage][row_dec];
      const float gain = __half2float(
          __ushort_as_half(*reinterpret_cast<const uint16_t*>(r + F::GAIN_OFF)));
      uint32_t P[L];
#pragma unroll
      for (int p = 0; p < L; ++p) P[p] = *reinterpret_cast<const uint32_t*>(r + p * NB + 4 * grp_dec);
      const uint32_t jb = static_cast<uint32_t>(r[F::BETA_OFF + grp_dec]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t c[4];
        decode_block<L>(P, k, pick_scale_f(gain, ib4, jb, k), c);
        *reinterpret_cast<uint4*>(&sm.c_smem[row_dec][32 * grp_dec + 8 * k]) =
            make_uint4(c[0], c[1], c[2], c[3]);
      }
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        *reinterpret_cast<uint4*>(&sm.c_smem[row_dec][32 * grp_dec + 8 * k]) = z;
      }
    }
    __syncthreads();

    // QK^T: each warp (wh, wd) computes partial dot product over 256 dims x 8 heads.
    float sa[4] = {0.f, 0.f, 0.f, 0.f};
    const int d_off = 256 * wd + 2 * t_th;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const int col0 = d_off + 16 * k;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.c_smem[g][col0]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.c_smem[g + 8][col0]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.c_smem[g][col0 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.c_smem[g + 8][col0 + 8]);
      const uint2 qv = sm.q_smem[wh][wd][k][g][t_th];
      mma(sa, a0, a1, a2, a3, qv.x, qv.y);
    }

    const bool v0 = (wd == 0) ? (sm.valid_smem[stage][g] != 0) : false;
    const bool v1 = (wd == 0) ? (sm.valid_smem[stage][g + 8] != 0) : false;
    if constexpr (R > 0) {
      if (wd == 0) {
        const uint8_t* r0 = &sm.raw_smem[stage][g][0] + sm.mis_smem[stage][g];
        const uint8_t* r1 = &sm.raw_smem[stage][g + 8][0] + sm.mis_smem[stage][g + 8];
        const uint32_t* kp0 = reinterpret_cast<const uint32_t*>(r0 + F::ROPE_OFF);
        const uint32_t* kp1 = reinterpret_cast<const uint32_t*>(r1 + F::ROPE_OFF);
#pragma unroll
        for (int kr = 0; kr < R / 16; ++kr) {
          const uint32_t a0 = v0 ? kp0[8 * kr + t_th] : 0u;
          const uint32_t a1 = v1 ? kp1[8 * kr + t_th] : 0u;
          const uint32_t a2 = v0 ? kp0[8 * kr + 4 + t_th] : 0u;
          const uint32_t a3 = v1 ? kp1[8 * kr + 4 + t_th] : 0u;
          const uint32_t b0 = sm.q_pe_smem[wh * 8 + g][8 * kr + t_th];
          const uint32_t b1 = sm.q_pe_smem[wh * 8 + g][8 * kr + 4 + t_th];
          mma(sa, a0, a1, a2, a3, b0, b1);
        }
      }
    }

    if (wd == 0) {
      sm.s_smem[wh][0][g][2 * t_th] = v0 ? sa[0] : -INFINITY;
      sm.s_smem[wh][0][g][2 * t_th + 1] = v0 ? sa[1] : -INFINITY;
      sm.s_smem[wh][0][g + 8][2 * t_th] = v1 ? sa[2] : -INFINITY;
      sm.s_smem[wh][0][g + 8][2 * t_th + 1] = v1 ? sa[3] : -INFINITY;
    } else {
      sm.s_smem[wh][1][g][2 * t_th] = sa[0];
      sm.s_smem[wh][1][g][2 * t_th + 1] = sa[1];
      sm.s_smem[wh][1][g + 8][2 * t_th] = sa[2];
      sm.s_smem[wh][1][g + 8][2 * t_th + 1] = sa[3];
    }
    __syncthreads();

    // Online softmax (both wd=0 and wd=1 of wh compute identical weights over heads [2*t_th, 2*t_th+1]).
    float s[4];
    {
      const float r0h0 = sm.s_smem[wh][0][g][2 * t_th];
      const float r0h1 = sm.s_smem[wh][0][g][2 * t_th + 1];
      const float r1h0 = sm.s_smem[wh][0][g + 8][2 * t_th];
      const float r1h1 = sm.s_smem[wh][0][g + 8][2 * t_th + 1];
      s[0] = (r0h0 == -INFINITY)
                 ? -INFINITY
                 : (r0h0 + sm.s_smem[wh][1][g][2 * t_th]) * sm_scale_log2;
      s[1] = (r0h1 == -INFINITY)
                 ? -INFINITY
                 : (r0h1 + sm.s_smem[wh][1][g][2 * t_th + 1]) * sm_scale_log2;
      s[2] = (r1h0 == -INFINITY)
                 ? -INFINITY
                 : (r1h0 + sm.s_smem[wh][1][g + 8][2 * t_th]) * sm_scale_log2;
      s[3] = (r1h1 == -INFINITY)
                 ? -INFINITY
                 : (r1h1 + sm.s_smem[wh][1][g + 8][2 * t_th + 1]) * sm_scale_log2;
    }

    float x0 = fmaxf(s[0], s[2]), x1 = fmaxf(s[1], s[3]);
#pragma unroll
    for (int d = 4; d < 32; d <<= 1) {
      x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, d));
      x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, d));
    }
    const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
    const float m0_safe = (n0 == -INFINITY) ? 0.f : n0;
    const float m1_safe = (n1 == -INFINITY) ? 0.f : n1;
    const float al0 = (m0 == -INFINITY) ? 0.f : exp2f(m0 - m0_safe);
    const float al1 = (m1 == -INFINITY) ? 0.f : exp2f(m1 - m1_safe);
    m0 = n0;
    m1 = n1;
    const float p0 = exp2f(s[0] - m0_safe), p1 = exp2f(s[1] - m1_safe);
    const float p2 = exp2f(s[2] - m0_safe), p3 = exp2f(s[3] - m1_safe);
    l0 = l0 * al0 + p0 + p2;
    l1 = l1 * al1 + p1 + p3;
    if (__any_sync(0xffffffffu, al0 != 1.f || al1 != 1.f)) {
#pragma unroll
      for (int m = 0; m < 16; ++m) {
        o[m][0] *= al0;
        o[m][1] *= al1;
        o[m][2] *= al0;
        o[m][3] *= al1;
      }
    }
    const uint32_t pb0 = movtrans(pack_bf2(p0, p1));
    const uint32_t pb1 = movtrans(pack_bf2(p2, p3));

    // O_w^T += C_w^T @ P^T reading decoded latents once from c_smem[16][520].
    const int tk0 = 2 * t_th, tk1 = tk0 + 8;
#pragma unroll
    for (int m = 0; m < 16; ++m) {
      const int d0 = 256 * wd + 16 * m + g, d1 = d0 + 8;
      const uint32_t a0 = static_cast<uint32_t>(sm.c_smem[tk0][d0]) |
                          (static_cast<uint32_t>(sm.c_smem[tk0 + 1][d0]) << 16);
      const uint32_t a1 = static_cast<uint32_t>(sm.c_smem[tk0][d1]) |
                          (static_cast<uint32_t>(sm.c_smem[tk0 + 1][d1]) << 16);
      const uint32_t a2 = static_cast<uint32_t>(sm.c_smem[tk1][d0]) |
                          (static_cast<uint32_t>(sm.c_smem[tk1 + 1][d0]) << 16);
      const uint32_t a3 = static_cast<uint32_t>(sm.c_smem[tk1][d1]) |
                          (static_cast<uint32_t>(sm.c_smem[tk1 + 1][d1]) << 16);
      mma(o[m], a0, a1, a2, a3, pb0, pb1);
    }
  }
  cp_wait<0>();

  // Epilogue: each warp writes its own 256 output dims directly (no cross-warp merge).
#pragma unroll
  for (int d = 4; d < 32; d <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, d);
    l1 += __shfl_xor_sync(0xffffffffu, l1, d);
  }
  const float inv_l0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
  const float inv_l1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
  const int h0 = hb * BH + wh * 8 + 2 * t_th;
  const int h1 = h0 + 1;

  if constexpr (SINGLE) {
    const int64_t o_base = static_cast<int64_t>(t) * stride_ot;
#pragma unroll
    for (int m = 0; m < 16; ++m) {
      const int d0 = 256 * wd + 16 * m + g;
      const int d1 = d0 + 8;
      if (h0 < num_heads) {
        *reinterpret_cast<uint16_t*>(out + o_base + static_cast<int64_t>(h0) * stride_oh + d0) =
            float_to_bf16(o[m][0] * inv_l0);
        *reinterpret_cast<uint16_t*>(out + o_base + static_cast<int64_t>(h0) * stride_oh + d1) =
            float_to_bf16(o[m][2] * inv_l0);
      }
      if (h1 < num_heads) {
        *reinterpret_cast<uint16_t*>(out + o_base + static_cast<int64_t>(h1) * stride_oh + d0) =
            float_to_bf16(o[m][1] * inv_l1);
        *reinterpret_cast<uint16_t*>(out + o_base + static_cast<int64_t>(h1) * stride_oh + d1) =
            float_to_bf16(o[m][3] * inv_l1);
      }
    }
  } else {
    const int64_t m_base = static_cast<int64_t>(t) * stride_mt + static_cast<int64_t>(sid) * stride_ms;
#pragma unroll
    for (int m = 0; m < 16; ++m) {
      const int d0 = 256 * wd + 16 * m + g;
      const int d1 = d0 + 8;
      if (h0 < num_heads) {
        mid[m_base + static_cast<int64_t>(h0) * stride_mh + d0] = o[m][0] * inv_l0;
        mid[m_base + static_cast<int64_t>(h0) * stride_mh + d1] = o[m][2] * inv_l0;
      }
      if (h1 < num_heads) {
        mid[m_base + static_cast<int64_t>(h1) * stride_mh + d0] = o[m][1] * inv_l1;
        mid[m_base + static_cast<int64_t>(h1) * stride_mh + d1] = o[m][3] * inv_l1;
      }
    }
    if (wd == 0 && g == 0) {
      if (h0 < num_heads) lse_out[(static_cast<int64_t>(t) * num_heads + h0) * num_splits + sid] =
          (l0 > 0.f) ? (m0 + log2f(l0)) : -INFINITY;
      if (h1 < num_heads) lse_out[(static_cast<int64_t>(t) * num_heads + h1) * num_splits + sid] =
          (l1 > 0.f) ? (m1 + log2f(l1)) : -INFINITY;
    }
  }
}

// ---- Sparse attention stage 2: guarded split-KV LSE merge ----

constexpr int MAX_SPLITS = 64;

__global__ void lattice_e8_mla_attn_stage2_kernel(const float* __restrict__ mid,
                                          const float* __restrict__ lse,
                                          __nv_bfloat16* __restrict__ out,
                                          float* __restrict__ lse_out,
                                          int64_t stride_mt, int64_t stride_mh,
                                          int64_t stride_ms, int64_t stride_ot,
                                          int64_t stride_oh,
                                          int num_heads, int num_splits) {
  __shared__ float smem_m[4];
  __shared__ float smem_w[MAX_SPLITS];
  __shared__ float smem_tot[4];

  const int t = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x;  // 0..127 -> 4 dims each (4 * 128 = 512)
  const int warp = tid >> 5, lane = tid & 31;
  const float* lse_h = lse + (static_cast<int64_t>(t) * num_heads + h) * num_splits;

  float m_loc = -INFINITY;
  for (int s = tid; s < num_splits; s += 128) m_loc = fmaxf(m_loc, lse_h[s]);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, d));
  if (lane == 0) smem_m[warp] = m_loc;
  __syncthreads();

  float m = fmaxf(fmaxf(smem_m[0], smem_m[1]), fmaxf(smem_m[2], smem_m[3]));
  float m_safe = (m == -INFINITY) ? 0.f : m;

  float tot_loc = 0.f;
  for (int s = tid; s < num_splits; s += 128) {
    const float ls = lse_h[s];
    const float w = (ls > -INFINITY) ? exp2f(ls - m_safe) : 0.f;
    smem_w[s] = w;
    tot_loc += w;
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) tot_loc += __shfl_xor_sync(0xffffffffu, tot_loc, d);
  if (lane == 0) smem_tot[warp] = tot_loc;
  __syncthreads();

  const float tot = smem_tot[0] + smem_tot[1] + smem_tot[2] + smem_tot[3];
  const float inv_tot = (tot > 0.f) ? (1.f / tot) : 0.f;
  const float* base = mid + static_cast<int64_t>(t) * stride_mt + static_cast<int64_t>(h) * stride_mh;

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int s = 0; s < num_splits; ++s) {
    const float w = smem_w[s] * inv_tot;
    if (w != 0.f) {
      const float4 p = *reinterpret_cast<const float4*>(base + static_cast<int64_t>(s) * stride_ms + 4 * tid);
      acc.x += p.x * w;
      acc.y += p.y * w;
      acc.z += p.z * w;
      acc.w += p.w * w;
    }
  }
  const uint32_t o01 = pack_bf2(acc.x, acc.y);
  const uint32_t o23 = pack_bf2(acc.z, acc.w);
  *reinterpret_cast<uint64_t*>(out + static_cast<int64_t>(t) * stride_ot +
                               static_cast<int64_t>(h) * stride_oh + 4 * tid) =
      static_cast<uint64_t>(o01) | (static_cast<uint64_t>(o23) << 32);

  if (tid == 0 && lse_out != nullptr) {
    lse_out[static_cast<int64_t>(t) * num_heads + h] =
        (tot > 0.f) ? (m_safe + log2f(tot)) * 0.6931471805599453f : -INFINITY;
  }
}

// ---- Row dequant kernel (tests / debugging): 2 rows/CTA, 64 threads/row ----

template <int L, int R>
__global__ void lattice_e8_mla_dequant_kernel(const uint8_t* __restrict__ cache,
                                      const int* __restrict__ rows,
                                      float* __restrict__ out, int N, float4 ib4) {
  using F = MlaFmt<L, R>;
  const int row_idx = blockIdx.x * 2 + (threadIdx.x >> 6);
  const int t64 = threadIdx.x & 63;
  if (row_idx >= N) return;
  const int64_t r = static_cast<int64_t>(rows[row_idx]);
  const uint8_t* row = cache + r * F::ROW;
  const float g = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(row + F::GAIN_OFF)));
  const int grp = t64 >> 2, k = t64 & 3;
  uint32_t P[L];
#pragma unroll
  for (int p = 0; p < L; ++p) P[p] = *reinterpret_cast<const uint32_t*>(row + p * NB + 4 * grp);
  const uint32_t jb = static_cast<uint32_t>(row[F::BETA_OFF + grp]);

  // Match reference.py fp32 order: ib * g in fp32 (without bf16 intermediate on decode).
  constexpr uint32_t VM = (1u << L) - 1u;
  const int pf = L * (4 * k + 3);
  const int flag = (P[pf / 16] >> (16 + pf % 16)) & 1;
  uint32_t par = 0;
#pragma unroll
  for (int c = 0; c < L; ++c) {
    uint32_t msk = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int p = L * (4 * k + i);
      if (p / 16 == c) msk |= (1u << (p % 16)) | (i < 3 ? 1u << (16 + p % 16) : 0u);
    }
    if (msk) par += __popc(P[c] & msk);
  }
  const int par1 = static_cast<int>(par & 1u);
  const uint32_t j = (jb >> (k * 2)) & 3u;
  const float ib = (j == 0) ? ib4.x : ((j == 1) ? ib4.y : ((j == 2) ? ib4.z : ib4.w));
  const float scale = ib * g;
  const float off = (0.25f - static_cast<float>(1 << (L - 1))) + 0.5f * static_cast<float>(flag);
  float v[8];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int p = L * (4 * k + m), c = p / 16, poff = p % 16;
    uint32_t w;
    int sh;
    if (poff + L <= 16) {
      w = P[c];
      sh = poff;
    } else {
      w = prmt(P[c], P[c + 1], 0x6341u);
      sh = poff - 8;
    }
    w >>= sh;
    const int u0 = static_cast<int>(w & VM);
    const int u1 = (m == 3) ? ((static_cast<int>((w >> 16) & VM) & ~1) | par1)
                            : static_cast<int>((w >> 16) & VM);
    v[2 * m] = (static_cast<float>(u0) + off) * scale;
    v[2 * m + 1] = (static_cast<float>(u1) + off) * scale;
  }
  float* dst = out + static_cast<int64_t>(row_idx) * D + 8 * t64;
  *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
  *reinterpret_cast<float4*>(dst + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

// ---- Launchers ----

template <int L, int R>
void launch_encode(const torch::Tensor& kv_c, const c10::optional<torch::Tensor>& k_pe,
                   torch::Tensor& cache, const torch::Tensor& slot_mapping,
                   const torch::Tensor& signs_u64, const std::vector<double>& betas,
                   bool unbiased_gain) {
  using F = MlaFmt<L, R>;
  const int N = slot_mapping.size(0);
  if (N <= 0) return;
  TORCH_CHECK(kv_c.scalar_type() == at::kBFloat16 && kv_c.size(1) == D && kv_c.stride(1) == 1 &&
              kv_c.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(kv_c.data_ptr()) % 16 == 0);
  TORCH_CHECK(cache.size(2) == F::ROW && cache.stride(1) == F::ROW && cache.stride(2) == 1 &&
              cache.stride(0) % 4 == 0 && reinterpret_cast<uintptr_t>(cache.data_ptr()) % 4 == 0);
  TORCH_CHECK(signs_u64.size(0) == D / 64 && signs_u64.is_contiguous());
  TORCH_CHECK(slot_mapping.is_contiguous());
  const __nv_bfloat16* pe_ptr = nullptr;
  int64_t stride_pn = 0;
  if constexpr (R > 0) {
    TORCH_CHECK(k_pe.has_value() && k_pe->scalar_type() == at::kBFloat16 &&
                k_pe->size(1) == R && k_pe->stride(1) == 1 && k_pe->stride(0) % 2 == 0);
    pe_ptr = reinterpret_cast<const __nv_bfloat16*>(k_pe->data_ptr());
    stride_pn = k_pe->stride(0);
  }
  const float4 b4 = make_float4(betas[0], betas[1], betas[2], betas[3]);
  const int grid = (N + 1) / 2;
  auto stream = c10::cuda::getCurrentCUDAStream();
  if (slot_mapping.scalar_type() == at::kLong) {
    lattice_e8_mla_encode_kernel<L, R, int64_t><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_c.data_ptr()), pe_ptr,
        cache.data_ptr<uint8_t>(), slot_mapping.data_ptr<int64_t>(),
        reinterpret_cast<const uint64_t*>(signs_u64.data_ptr()),
        N, cache.size(1), kv_c.stride(0), stride_pn, cache.stride(0), b4, unbiased_gain);
  } else {
    TORCH_CHECK(slot_mapping.scalar_type() == at::kInt, "slot_mapping must be int32 or int64");
    lattice_e8_mla_encode_kernel<L, R, int32_t><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_c.data_ptr()), pe_ptr,
        cache.data_ptr<uint8_t>(), slot_mapping.data_ptr<int32_t>(),
        reinterpret_cast<const uint64_t*>(signs_u64.data_ptr()),
        N, cache.size(1), kv_c.stride(0), stride_pn, cache.stride(0), b4, unbiased_gain);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int L, int R, bool SINGLE>
void configure_stage1_smem_one() {
  constexpr size_t smem_bytes = sizeof(Stage1Smem<L, R, 2>);
  if constexpr (smem_bytes > 48 * 1024) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        lattice_e8_mla_attn_stage1_kernel<L, R, 2, SINGLE>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)));
  }
}

void configure_all_stage1_smem(int dev) {
  static std::mutex mu;
  static uint64_t dev_mask = 0;
  if (dev >= 0 && dev < 64 && (dev_mask & (1ull << dev))) return;
  std::lock_guard<std::mutex> lock(mu);
  if (dev >= 0 && dev < 64 && (dev_mask & (1ull << dev))) return;
  const c10::cuda::CUDAGuard guard(dev);
  configure_stage1_smem_one<4, 0, true>();
  configure_stage1_smem_one<4, 0, false>();
  configure_stage1_smem_one<3, 0, true>();
  configure_stage1_smem_one<3, 0, false>();
  configure_stage1_smem_one<4, 64, true>();
  configure_stage1_smem_one<4, 64, false>();
  configure_stage1_smem_one<3, 64, true>();
  configure_stage1_smem_one<3, 64, false>();
  if (dev >= 0 && dev < 64) dev_mask |= (1ull << dev);
}

template <int L, int R, bool SINGLE>
void launch_attn_stage1(const torch::Tensor& q, const c10::optional<torch::Tensor>& q_pe,
                        const torch::Tensor& cache, const torch::Tensor& topk_indices,
                        const torch::Tensor& valid_counts, torch::Tensor& mid,
                        torch::Tensor& lse, torch::Tensor& out,
                        double scale, int num_splits, const std::vector<double>& inv_betas) {
  using F = MlaFmt<L, R>;
  const int T = q.size(0), H = q.size(1);
  if (T <= 0) return;
  const int K = static_cast<int>(topk_indices.size(1));
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && q.size(2) == D && q.stride(2) == 1 &&
              q.stride(1) % 8 == 0 && q.stride(0) % 8 == 0 &&
              reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16 == 0,
              "kv_cache base must be 16-byte aligned");
  const __nv_bfloat16* qp_ptr = nullptr;
  int64_t stride_pt = 0, stride_ph = 0;
  if constexpr (R > 0) {
    TORCH_CHECK(q_pe.has_value() && q_pe->scalar_type() == at::kBFloat16 &&
                q_pe->size(0) == T && q_pe->size(1) == H && q_pe->size(2) == R &&
                q_pe->stride(2) == 1 && q_pe->stride(1) % 2 == 0 && q_pe->stride(0) % 2 == 0);
    qp_ptr = reinterpret_cast<const __nv_bfloat16*>(q_pe->data_ptr());
    stride_pt = q_pe->stride(0);
    stride_ph = q_pe->stride(1);
  }
  const float4 ib4 = make_float4(inv_betas[0], inv_betas[1], inv_betas[2], inv_betas[3]);
  const float sl2 = static_cast<float>(scale) * 1.4426950408889634f;
  dim3 grid(T, (H + BH - 1) / BH, num_splits);
  auto stream = c10::cuda::getCurrentCUDAStream();
  constexpr size_t smem_bytes = sizeof(Stage1Smem<L, R, 2>);
  auto kernel = lattice_e8_mla_attn_stage1_kernel<L, R, 2, SINGLE>;
  configure_all_stage1_smem(q.device().index());
  if constexpr (SINGLE) {
    TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.size(0) == T &&
                out.size(1) == H && out.size(2) == D && out.stride(2) == 1);
    kernel<<<grid, NWARPS * 32, smem_bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), qp_ptr,
        cache.data_ptr<uint8_t>(), topk_indices.data_ptr<int>(),
        valid_counts.data_ptr<int>(), nullptr, nullptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        q.stride(0), q.stride(1), stride_pt, stride_ph, topk_indices.stride(0),
        0, 0, 0, out.stride(0), out.stride(1), sl2, H, num_splits, K, ib4);
  } else {
    TORCH_CHECK(mid.scalar_type() == at::kFloat && lse.scalar_type() == at::kFloat);
    kernel<<<grid, NWARPS * 32, smem_bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), qp_ptr,
        cache.data_ptr<uint8_t>(), topk_indices.data_ptr<int>(),
        valid_counts.data_ptr<int>(), mid.data_ptr<float>(), lse.data_ptr<float>(),
        nullptr, q.stride(0), q.stride(1), stride_pt, stride_ph, topk_indices.stride(0),
        mid.stride(0), mid.stride(1), mid.stride(2), 0, 0, sl2, H, num_splits, K, ib4);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int L, int R>
void launch_dequant(const torch::Tensor& cache, const torch::Tensor& rows,
                    torch::Tensor& out, const std::vector<double>& inv_betas) {
  const int N = rows.size(0);
  if (N <= 0) return;
  TORCH_CHECK(rows.scalar_type() == at::kInt && rows.is_contiguous());
  TORCH_CHECK(out.scalar_type() == at::kFloat && out.size(0) == N && out.size(1) == D &&
              out.is_contiguous());
  const float4 ib4 = make_float4(inv_betas[0], inv_betas[1], inv_betas[2], inv_betas[3]);
  const int grid = (N + 1) / 2;
  lattice_e8_mla_dequant_kernel<L, R><<<grid, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
      cache.data_ptr<uint8_t>(), rows.data_ptr<int>(), out.data_ptr<float>(), N, ib4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace lattice_e8_mla

void lattice_e8_mla_encode(torch::Tensor kv_c, c10::optional<torch::Tensor> k_pe,
                   torch::Tensor cache, torch::Tensor slot_mapping,
                   torch::Tensor signs_u64, int64_t lbits, int64_t rope_dim,
                   std::vector<double> betas, bool unbiased_gain) {
  TORCH_CHECK(cache.scalar_type() == at::kByte);
  const c10::cuda::OptionalCUDAGuard guard(kv_c.device());
#define MLA_ENC(L, R)                                                         \
  if (lbits == L && rope_dim == R)                                            \
    return lattice_e8_mla::launch_encode<L, R>(kv_c, k_pe, cache, slot_mapping,       \
                                       signs_u64, betas, unbiased_gain);
  MLA_ENC(4, 0)
  MLA_ENC(3, 0)
  MLA_ENC(4, 64)
  MLA_ENC(3, 64)
#undef MLA_ENC
  TORCH_CHECK(false, "unsupported Lattice-E8-MLA config for CUDA encode");
}

void lattice_e8_mla_sparse_attention(torch::Tensor q, c10::optional<torch::Tensor> q_pe,
                             torch::Tensor cache, torch::Tensor topk_indices,
                             torch::Tensor valid_counts, torch::Tensor mid,
                             torch::Tensor lse, torch::Tensor out,
                             c10::optional<torch::Tensor> lse_out,
                             double scale, int64_t num_splits,
                             int64_t lbits, int64_t rope_dim,
                             std::vector<double> inv_betas) {
  TORCH_CHECK(cache.scalar_type() == at::kByte);
  TORCH_CHECK(topk_indices.scalar_type() == at::kInt && topk_indices.stride(1) == 1);
  TORCH_CHECK(valid_counts.scalar_type() == at::kInt && valid_counts.is_contiguous());
  TORCH_CHECK(num_splits >= 1 && num_splits <= lattice_e8_mla::MAX_SPLITS, "invalid num_splits");
  const c10::cuda::OptionalCUDAGuard guard(q.device());
  const int T = q.size(0), H = q.size(1);
  if (T <= 0) return;

  if (num_splits == 1 && !lse_out.has_value()) {
#define MLA_ATTN1(L, R)                                                               \
  if (lbits == L && rope_dim == R)                                                    \
    return lattice_e8_mla::launch_attn_stage1<L, R, true>(q, q_pe, cache, topk_indices,       \
                                                  valid_counts, mid, lse, out, scale, \
                                                  1, inv_betas);
    MLA_ATTN1(4, 0)
    MLA_ATTN1(3, 0)
    MLA_ATTN1(4, 64)
    MLA_ATTN1(3, 64)
#undef MLA_ATTN1
    TORCH_CHECK(false, "unsupported Lattice-E8-MLA config for CUDA attention");
  }

  {
#define MLA_ATTN_M(L, R)                                                              \
  if (lbits == L && rope_dim == R) {                                                  \
    lattice_e8_mla::launch_attn_stage1<L, R, false>(q, q_pe, cache, topk_indices,             \
                                            valid_counts, mid, lse, out, scale,       \
                                            static_cast<int>(num_splits), inv_betas); \
    goto merge;                                                                       \
  }
    MLA_ATTN_M(4, 0)
    MLA_ATTN_M(3, 0)
    MLA_ATTN_M(4, 64)
    MLA_ATTN_M(3, 64)
#undef MLA_ATTN_M
    TORCH_CHECK(false, "unsupported Lattice-E8-MLA config for CUDA attention");
  }
merge:
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.size(0) == T &&
              out.size(1) == H && out.size(2) == lattice_e8_mla::D &&
              out.stride(2) == 1 && out.stride(1) % 4 == 0 && out.stride(0) % 4 == 0);
  float* lse_out_ptr = nullptr;
  if (lse_out.has_value()) {
    TORCH_CHECK(lse_out->scalar_type() == at::kFloat && lse_out->is_contiguous());
    lse_out_ptr = lse_out->data_ptr<float>();
  }
  dim3 mgrid(T, H);
  lattice_e8_mla::lattice_e8_mla_attn_stage2_kernel<<<mgrid, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
      mid.data_ptr<float>(), lse.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), lse_out_ptr,
      mid.stride(0), mid.stride(1), mid.stride(2), out.stride(0), out.stride(1),
      H, static_cast<int>(num_splits));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void lattice_e8_mla_dequant(torch::Tensor cache, torch::Tensor rows, torch::Tensor out,
                    int64_t lbits, int64_t rope_dim, std::vector<double> inv_betas) {
  TORCH_CHECK(cache.scalar_type() == at::kByte);
  const c10::cuda::OptionalCUDAGuard guard(cache.device());
#define MLA_DQ(L, R) \
  if (lbits == L && rope_dim == R) return lattice_e8_mla::launch_dequant<L, R>(cache, rows, out, inv_betas);
  MLA_DQ(4, 0)
  MLA_DQ(3, 0)
  MLA_DQ(4, 64)
  MLA_DQ(3, 64)
#undef MLA_DQ
  TORCH_CHECK(false, "unsupported Lattice-E8-MLA config for CUDA dequant");
}

void lattice_e8_mla_init_kernels(int64_t device_index) {
  lattice_e8_mla::configure_all_stage1_smem(static_cast<int>(device_index));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("lattice_e8_mla_init_kernels", &lattice_e8_mla_init_kernels);
  m.def("lattice_e8_mla_encode", &lattice_e8_mla_encode);
  m.def("lattice_e8_mla_sparse_attention", &lattice_e8_mla_sparse_attention);
  m.def("lattice_e8_mla_dequant", &lattice_e8_mla_dequant);
  m.attr("CODE_LAYOUT") = 2;
}
