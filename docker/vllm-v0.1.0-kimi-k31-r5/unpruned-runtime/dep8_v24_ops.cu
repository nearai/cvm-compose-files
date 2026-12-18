// SM100 PDL-chained NVFP4(E4M3/16) P2P dispatch, permute, SiTU, fused combine+RMSNorm+FP8, and load-time quant ops.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <climits>
#include <cstdint>
#include <cmath>

namespace {

constexpr int MAX_SCAN_BLOCKS = 128;
constexpr int MAX_LOCAL_E = 128;
constexpr int kLatent = 3584;
constexpr int kTopK = 16;
constexpr int kFlagStride = 128;
constexpr int kNvfp4PktStride = 2048; // [0..1792) x_fp4 (112 x int4), [1792..2016) sf_i32 (14 x int4), [2016..2020) float tok_sc

__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

template <typename KernelFunc, typename... Args>
inline void launch_pdl(KernelFunc func, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute attr[1] = {};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg, func, args...);
    TORCH_CHECK(err == cudaSuccess, "cudaLaunchKernelEx failed: ", cudaGetErrorString(err));
}

__device__ __forceinline__ void fwht16_1thread(float v[16]) {
    #pragma unroll
    for (int i = 0; i < 16; i += 2) {
        float a = v[i], b = v[i + 1]; v[i] = a + b; v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float a = v[i + j], b = v[i + j + 2]; v[i + j] = a + b; v[i + j + 2] = a - b;
        }
    }
    #pragma unroll
    for (int i = 0; i < 16; i += 8) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = v[i + j], b = v[i + j + 4]; v[i + j] = a + b; v[i + j + 4] = a - b;
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = v[j], b = v[j + 8];
        v[j] = (a + b) * 0.25f;
        v[j + 8] = (a - b) * 0.25f;
    }
}

__device__ __forceinline__ float fast_tanh_sm100(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t sc) {
    if (sc == 255 || sc == 0) return 0.0f;
    return __uint_as_float((uint32_t)sc << 23);
}

__device__ __forceinline__ uint8_t f32_to_e8m0_ceil(float x) {
    if (x <= 0.0f) return 1;
    uint32_t bits = __float_as_uint(x);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u) ++exp;
    if (exp < 1u) exp = 1u;
    if (exp > 254u) exp = 254u;
    return (uint8_t)exp;
}

__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float e4m3_u8_to_f32(uint8_t b) {
    if (b == 0u) return 0.0f;
    uint32_t exp = (b >> 3) & 0xFu;
    uint32_t man = b & 7u;
    if (exp == 0u) return static_cast<float>(man) * (1.0f / 512.0f);
    return __uint_as_float(((exp + 120u) << 23) | (man << 20));
}

__device__ __forceinline__ uint32_t f32x2_to_e2m1x2_u32(float a, float b) {
    uint32_t out;
    asm volatile(
        "{\n\t"
        ".reg .b8 byte0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n\t"
        "cvt.u32.u8 %0, byte0;\n\t"
        "}"
        : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float decode_e2m1_reg(uint32_t nib) {
    uint32_t mag = nib & 7u;
    uint32_t sign = (nib & 8u) << 28;
    uint32_t bits = (mag <= 1u) ? (mag * 0x3F000000u) : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22));
    return __uint_as_float(sign | bits);
}

__device__ __forceinline__ float2 decode_e2m1x2_sm100(uint32_t b_u32) {
    uint32_t h2;
    asm volatile(
        "{\n\t"
        ".reg .b8 b0;\n\t"
        "cvt.u8.u32 b0, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "}"
        : "=r"(h2) : "r"(b_u32));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem_max) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nwarps = (blockDim.x + 31) >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
    }
    if (lane == 0) smem_max[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < nwarps) ? smem_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wv = fmaxf(wv, __shfl_xor_sync(0xFFFFFFFFu, wv, off));
        }
        if (lane == 0) smem_max[0] = wv;
    }
    __syncthreads();
    return smem_max[0];
}

// ===== Four Over Six (4/6) NVFP4(E4M3/16) Row Quantizer =====
__device__ __forceinline__ void quant_46_group_reg(
    const float v[16], float grp_amax, float tok_sc, float rcp_tok,
    uint2& out_qv, uint8_t& out_gs_u8
) {
    uint8_t gs6_u8 = f32_to_e4m3(grp_amax * rcp_tok * (1.0f / 6.0f));
    float eff6 = e4m3_u8_to_f32(gs6_u8) * tok_sc;
    float rcp6 = (eff6 > 0.0f) ? __frcp_rn(eff6) : 0.0f;
    uint32_t lo6 = 0u, hi6 = 0u;
    float err6 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t b0 = f32x2_to_e2m1x2_u32(v[2 * j] * rcp6, v[2 * j + 1] * rcp6);
        lo6 |= (b0 << (j * 8));
        float2 q0 = decode_e2m1x2_sm100(b0);
        float d0 = fmaf(q0.x, eff6, -v[2 * j]);
        float d1 = fmaf(q0.y, eff6, -v[2 * j + 1]);
        err6 = fmaf(d0, d0, fmaf(d1, d1, err6));
        uint32_t b1 = f32x2_to_e2m1x2_u32(v[8 + 2 * j] * rcp6, v[8 + 2 * j + 1] * rcp6);
        hi6 |= (b1 << (j * 8));
        float2 q1 = decode_e2m1x2_sm100(b1);
        float d2 = fmaf(q1.x, eff6, -v[8 + 2 * j]);
        float d3 = fmaf(q1.y, eff6, -v[8 + 2 * j + 1]);
        err6 = fmaf(d2, d2, fmaf(d3, d3, err6));
    }
    uint8_t gs4_u8 = f32_to_e4m3(grp_amax * rcp_tok * 0.25f);
    float eff4 = e4m3_u8_to_f32(gs4_u8) * tok_sc;
    float rcp4 = (eff4 > 0.0f) ? __frcp_rn(eff4) : 0.0f;
    uint32_t lo4 = 0u, hi4 = 0u;
    float err4 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t b0 = f32x2_to_e2m1x2_u32(v[2 * j] * rcp4, v[2 * j + 1] * rcp4);
        lo4 |= (b0 << (j * 8));
        float2 q0 = decode_e2m1x2_sm100(b0);
        float d0 = fmaf(q0.x, eff4, -v[2 * j]);
        float d1 = fmaf(q0.y, eff4, -v[2 * j + 1]);
        err4 = fmaf(d0, d0, fmaf(d1, d1, err4));
        uint32_t b1 = f32x2_to_e2m1x2_u32(v[8 + 2 * j] * rcp4, v[8 + 2 * j + 1] * rcp4);
        hi4 |= (b1 << (j * 8));
        float2 q1 = decode_e2m1x2_sm100(b1);
        float d2 = fmaf(q1.x, eff4, -v[8 + 2 * j]);
        float d3 = fmaf(q1.y, eff4, -v[8 + 2 * j + 1]);
        err4 = fmaf(d2, d2, fmaf(d3, d3, err4));
    }
    bool use4 = (err4 < err6);
    out_gs_u8 = use4 ? gs4_u8 : gs6_u8;
    out_qv = use4 ? make_uint2(lo4, hi4) : make_uint2(lo6, hi6);
}

__device__ __forceinline__ void quant_nvfp4_16_row(
    float v[16], float* s_max, uint2& out_qv, int32_t& out_sword, float& out_tok_sc
) {
    float grp_amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) grp_amax = fmaxf(grp_amax, fabsf(v[j]));
    float tok_amax = block_reduce_max(grp_amax, s_max);
    float tok_sc = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (4.0f * 448.0f))) : 1.0f;
    float rcp_tok = (tok_amax > 0.0f) ? __frcp_rn(tok_sc) : 0.0f;

    uint8_t gs_u8;
    quant_46_group_reg(v, grp_amax, tok_sc, rcp_tok, out_qv, gs_u8);

    int lane = threadIdx.x & 31;
    uint32_t s0 = (uint32_t)gs_u8;
    uint32_t s1 = __shfl_sync(0xFFFFFFFFu, s0, lane + 1);
    uint32_t s2 = __shfl_sync(0xFFFFFFFFu, s0, lane + 2);
    uint32_t s3 = __shfl_sync(0xFFFFFFFFu, s0, lane + 3);
    out_sword = (int32_t)(s0 | (s1 << 8) | (s2 << 16) | (s3 << 24));
    out_tok_sc = tok_sc;
}

// ===== P2P Memory Primitives (matching EpComm/EpCombine exact protocol) =====
__device__ __forceinline__ void fence_sys_dev() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}
__device__ __forceinline__ void store_sys_u32(uint64_t addr, uint32_t val) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}
__device__ __forceinline__ void store_gpu_u32(uint64_t addr, uint32_t val) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}
__device__ __forceinline__ uint32_t load_sys_u32(uint64_t addr) {
    uint32_t val;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
}
__device__ __forceinline__ int32_t load_plain_i32(uint64_t addr) {
    int32_t val;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
}
__device__ __forceinline__ int4 load_volatile_int4(uint64_t addr) {
    int4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(addr) : "memory");
    return v;
}
__device__ __forceinline__ void store_int4_global(uint64_t addr, const int4& v) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t atomic_add_gpu_u32(uint64_t addr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
}

// ===== 1. DIRECT NVFP4(E4M3/16) P2P DISPATCH (2048 B/row int4 bursts, 1 fence_sys, PDL!) =====
__global__ void ep_nvfp4_p2p_dispatch_kernel(
    const __nv_bfloat16* __restrict__ latent,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    const int64_t* __restrict__ peers,
    int tokens, int rank, int ranks, int row_stride,
    int64_t off_x, int64_t off_ids, int64_t off_weights,
    int64_t off_src, int64_t off_tdone, int64_t off_dflag
) {
    int token = blockIdx.x;
    pdl_wait();
    if (token >= tokens) {
        pdl_launch_dependents();
        return;
    }
    int tid = threadIdx.x; // 224 threads (16 elems/thread = 3584)
    int lane = tid & 31;
    __shared__ uint32_t s_mask;
    __shared__ float s_max[8];
    __shared__ alignas(16) uint8_t s_pkt[kNvfp4PktStride];

    if (tid < 32) {
        int local_exp = (int)peers[ranks + 1];
        uint32_t bit = 0u;
        if (lane < 16) {
            int eid = ids[token * 16 + lane];
            if (eid >= 0) {
                int r_dst = eid / local_exp;
                if ((unsigned)r_dst < (unsigned)ranks) bit = 1u << (uint32_t)r_dst;
            }
        }
        uint32_t mask = __reduce_or_sync(0xFFFFFFFFu, bit);
        if (lane == 0) s_mask = mask;
    }

    const int4* xr = reinterpret_cast<const int4*>(latent + (int64_t)token * kLatent);
    int4 b0 = xr[tid * 2], b1 = xr[tid * 2 + 1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&b0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&b1);
    float v[16];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(p0[j]), f1 = __bfloat1622float2(p1[j]);
        v[2 * j] = f0.x; v[2 * j + 1] = f0.y;
        v[8 + 2 * j] = f1.x; v[8 + 2 * j + 1] = f1.y;
    }
    fwht16_1thread(v);
    uint2 qv; int32_t sword; float tok_sc;
    quant_nvfp4_16_row(v, s_max, qv, sword, tok_sc); // includes __syncthreads()

    // Pack contiguous 2048B packet in shared memory: [0..1792) fp4, [1792..2016) sf_i32, [2016..2020) tok_sc
    reinterpret_cast<uint2*>(s_pkt)[tid] = qv;
    if ((tid & 3) == 0) reinterpret_cast<int32_t*>(s_pkt + 1792)[tid >> 2] = sword;
    if (tid == 0) {
        *reinterpret_cast<float*>(s_pkt + 2016) = tok_sc;
        *reinterpret_cast<uint32_t*>(s_pkt + 2020) = 0u;
        *reinterpret_cast<uint64_t*>(s_pkt + 2024) = 0ull;
        *reinterpret_cast<uint64_t*>(s_pkt + 2032) = 0ull;
        *reinterpret_cast<uint64_t*>(s_pkt + 2040) = 0ull;
    }
    __syncthreads();

    uint32_t mask = s_mask;
    int64_t slot = (int64_t)rank * row_stride + token;
    int4 pkt_v = (tid < 128) ? reinterpret_cast<const int4*>(s_pkt)[tid] : make_int4(0, 0, 0, 0);
    int k_meta = tid - 128;
    int32_t id_val = (k_meta >= 0 && k_meta < 16) ? ids[token * 16 + k_meta] : 0;
    uint32_t wt_val = (k_meta >= 0 && k_meta < 16) ? __float_as_uint(weights[token * 16 + k_meta]) : 0u;
    uint32_t src_val = (uint32_t)((rank << 16) | token);

    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        if (d < ranks && ((mask >> (uint32_t)d) & 1u)) {
            uint64_t base = (uint64_t)peers[(d == rank) ? ranks : d];
            if (tid < 128) {
                store_int4_global(base + off_x + slot * kNvfp4PktStride + tid * 16, pkt_v);
            } else if (k_meta < 16) {
                *reinterpret_cast<int32_t*>(base + off_ids + slot * 64 + k_meta * 4) = id_val;
                *reinterpret_cast<uint32_t*>(base + off_weights + slot * 64 + k_meta * 4) = wt_val;
            } else if (tid == 144) {
                *reinterpret_cast<uint32_t*>(base + off_src + slot * kFlagStride) = src_val;
            }
        }
    }

    // Single system-scope release fence + arrival barrier
    fence_sys_dev();
    __syncthreads();

    if (tid < 32) {
        uint64_t local = (uint64_t)peers[ranks];
        int last = 0;
        if (lane == 0) {
            last = (atomic_add_gpu_u32(local + off_tdone, 1u) == (uint32_t)(tokens - 1)) ? 1 : 0;
            if (last) store_gpu_u32(local + off_tdone, 0u);
        }
        last = __shfl_sync(0xFFFFFFFFu, last, 0);
        if (last) {
            if (lane < ranks) {
                uint64_t tgt = (uint64_t)peers[(lane == rank) ? ranks : lane];
                store_sys_u32(tgt + off_dflag + (int64_t)kFlagStride * rank, 1u);
            }
            int pending = (lane < ranks) ? 1 : 0;
            while (__any_sync(0xFFFFFFFFu, pending)) {
                if (pending) {
                    if (load_sys_u32(local + off_dflag + (int64_t)kFlagStride * lane) != 0u) {
                        pending = 0;
                    }
                }
            }
            fence_sys_dev();
            if (lane < ranks) {
                store_gpu_u32(local + off_dflag + (int64_t)kFlagStride * lane, 0u);
            }
        }
    }
    pdl_launch_dependents();
}

// ===== 2. FAST 4-BANK WARP-PARALLEL SCAN + 128-THREAD INT4 COPY-ONLY PERMUTE (PDL!) =====
__global__ void ep_count_and_scan_fast_kernel(
    const int32_t* __restrict__ ids,
    int32_t* __restrict__ offs,
    int32_t* __restrict__ slot_idx,
    int rows, int topk, int ids_stride, int local_offset, int E, int max_pairs
) {
    __shared__ int32_t s_cnt[4][128];
    __shared__ int32_t s_pos[128];
    __shared__ int32_t s_warp_tot[4];
    int tid = threadIdx.x; // 512 threads (16 warps)
    int warp = tid >> 5;
    int lane = tid & 31;
    int bank = warp & 3;

    s_cnt[tid >> 7][tid & 127] = 0;
    pdl_wait();
    __syncthreads();

    int total = rows * topk;
    int total4 = total >> 2;
    int topk4 = topk >> 2;
    for (int i = tid; i < total4; i += blockDim.x) {
        int rr = i / topk4;
        int kk = (i % topk4) << 2;
        int4 v = *reinterpret_cast<const int4*>(ids + (int64_t)rr * ids_stride + kk);
        int e0 = v.x - local_offset, e1 = v.y - local_offset, e2 = v.z - local_offset, e3 = v.w - local_offset;
        if ((unsigned)e0 < (unsigned)E) atomicAdd(&s_cnt[bank][e0], 1);
        if ((unsigned)e1 < (unsigned)E) atomicAdd(&s_cnt[bank][e1], 1);
        if ((unsigned)e2 < (unsigned)E) atomicAdd(&s_cnt[bank][e2], 1);
        if ((unsigned)e3 < (unsigned)E) atomicAdd(&s_cnt[bank][e3], 1);
    }
    __syncthreads();

    // 4-warp parallel exclusive prefix scan over 128 expert buckets (zero serial loop!)
    if (tid < 128) {
        int c = (tid < E) ? (s_cnt[0][tid] + s_cnt[1][tid] + s_cnt[2][tid] + s_cnt[3][tid]) : 0;
        int inc = c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
            if (lane >= off) inc += n;
        }
        if (lane == 31) s_warp_tot[warp] = inc;
        s_cnt[0][tid] = inc - c; // exclusive within warp
    }
    __syncthreads();
    if (tid < 128) {
        int w_base = 0;
        if (warp >= 1) w_base += s_warp_tot[0];
        if (warp >= 2) w_base += s_warp_tot[1];
        if (warp >= 3) w_base += s_warp_tot[2];
        int exc = s_cnt[0][tid] + w_base;
        if (tid < E) {
            s_pos[tid] = exc;
            offs[tid] = (exc < max_pairs) ? exc : max_pairs;
        } else if (tid == E) {
            offs[E] = (exc < max_pairs) ? exc : max_pairs;
        }
    }
    __syncthreads();

    // Scatter slot indices (overflow-safe clamped)
    int4* slot4 = reinterpret_cast<int4*>(slot_idx);
    for (int i = tid; i < total4; i += blockDim.x) {
        int rr = i / topk4;
        int kk = (i % topk4) << 2;
        int4 v = *reinterpret_cast<const int4*>(ids + (int64_t)rr * ids_stride + kk);
        int4 r;
        int e0 = v.x - local_offset;
        r.x = ((unsigned)e0 < (unsigned)E) ? atomicAdd(&s_pos[e0], 1) : -1;
        if (r.x >= max_pairs) r.x = -1;
        int e1 = v.y - local_offset;
        r.y = ((unsigned)e1 < (unsigned)E) ? atomicAdd(&s_pos[e1], 1) : -1;
        if (r.y >= max_pairs) r.y = -1;
        int e2 = v.z - local_offset;
        r.z = ((unsigned)e2 < (unsigned)E) ? atomicAdd(&s_pos[e2], 1) : -1;
        if (r.z >= max_pairs) r.z = -1;
        int e3 = v.w - local_offset;
        r.w = ((unsigned)e3 < (unsigned)E) ? atomicAdd(&s_pos[e3], 1) : -1;
        if (r.w >= max_pairs) r.w = -1;
        slot4[i] = r;
    }
    pdl_launch_dependents();
}

__global__ void ep_par_hist_kernel(
    const int32_t* __restrict__ ids, int32_t* __restrict__ blk_cnts,
    int total, int topk, int ids_stride, int local_offset, int E, int chunk
) {
    __shared__ int32_t s_cnt[MAX_LOCAL_E];
    int tid = threadIdx.x;
    if (tid < MAX_LOCAL_E) s_cnt[tid] = 0;
    __syncthreads();
    int start = blockIdx.x * chunk;
    int end = min(total, start + chunk);
    for (int idx = start + tid; idx < end; idx += blockDim.x) {
        int r = idx / topk, k = idx % topk;
        int e = ids[(int64_t)r * ids_stride + k] - local_offset;
        if ((unsigned)e < (unsigned)E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid < E) blk_cnts[blockIdx.x * 128 + tid] = s_cnt[tid];
}

__global__ void ep_par_scan_kernel(
    int32_t* __restrict__ blk_cnts, int32_t* __restrict__ offs,
    int num_blocks, int E, int max_pairs
) {
    __shared__ int32_t s_tot[128];
    __shared__ int32_t s_base[128];
    int e = threadIdx.x;
    if (e < E) {
        int sum = 0;
        for (int b = 0; b < num_blocks; ++b) {
            int c = blk_cnts[b * 128 + e];
            blk_cnts[b * 128 + e] = sum;
            sum += c;
        }
        s_tot[e] = sum;
    }
    __syncthreads();
    if (e == 0) {
        int acc = 0;
        for (int i = 0; i < E; ++i) {
            offs[i] = (acc < max_pairs) ? acc : max_pairs;
            s_base[i] = acc;
            acc += s_tot[i];
        }
        offs[E] = (acc < max_pairs) ? acc : max_pairs;
    }
    __syncthreads();
    if (e < E) {
        int base = s_base[e];
        for (int b = 0; b < num_blocks; ++b) blk_cnts[b * 128 + e] += base;
    }
}

__global__ void ep_par_scatter_slots_kernel(
    const int32_t* __restrict__ ids, const int32_t* __restrict__ blk_cnts,
    int32_t* __restrict__ slot_idx, int total, int topk, int ids_stride, int local_offset, int E, int chunk, int max_pairs
) {
    __shared__ int32_t s_pos[128];
    int tid = threadIdx.x;
    if (tid < E) s_pos[tid] = blk_cnts[blockIdx.x * 128 + tid];
    __syncthreads();
    int start = blockIdx.x * chunk;
    int end = min(total, start + chunk);
    for (int idx = start + tid; idx < end; idx += blockDim.x) {
        int r = idx / topk, k = idx % topk;
        int e = ids[(int64_t)r * ids_stride + k] - local_offset;
        if ((unsigned)e < (unsigned)E) {
            int p = atomicAdd(&s_pos[e], 1);
            slot_idx[idx] = (p < max_pairs) ? p : -1;
        } else {
            slot_idx[idx] = -1;
        }
    }
}

__global__ void ep_count_only_fast_kernel(
    const int32_t* __restrict__ ids,
    int32_t* __restrict__ offs,
    int rows, int topk, int ids_stride, int local_offset, int E
) {
    __shared__ int32_t s_cnt[4][128];
    __shared__ int32_t s_warp_tot[4];
    int tid = threadIdx.x; // 512 threads (16 warps)
    int warp = tid >> 5;
    int lane = tid & 31;
    int bank = warp & 3;

    s_cnt[tid >> 7][tid & 127] = 0;
    __syncthreads();

    int total = rows * topk;
    int total4 = total >> 2;
    int topk4 = topk >> 2;
    for (int i = tid; i < total4; i += blockDim.x) {
        int rr = i / topk4;
        int kk = (i % topk4) << 2;
        int4 v = *reinterpret_cast<const int4*>(ids + (int64_t)rr * ids_stride + kk);
        int e0 = v.x - local_offset, e1 = v.y - local_offset, e2 = v.z - local_offset, e3 = v.w - local_offset;
        if ((unsigned)e0 < (unsigned)E) atomicAdd(&s_cnt[bank][e0], 1);
        if ((unsigned)e1 < (unsigned)E) atomicAdd(&s_cnt[bank][e1], 1);
        if ((unsigned)e2 < (unsigned)E) atomicAdd(&s_cnt[bank][e2], 1);
        if ((unsigned)e3 < (unsigned)E) atomicAdd(&s_cnt[bank][e3], 1);
    }
    __syncthreads();

    if (tid < 128) {
        int c = (tid < E) ? (s_cnt[0][tid] + s_cnt[1][tid] + s_cnt[2][tid] + s_cnt[3][tid]) : 0;
        int inc = c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
            if (lane >= off) inc += n;
        }
        if (lane == 31) s_warp_tot[warp] = inc;
        s_cnt[0][tid] = inc - c;
    }
    __syncthreads();
    if (tid <= E) {
        int w_base = 0;
        if (warp >= 1) w_base += s_warp_tot[0];
        if (warp >= 2) w_base += s_warp_tot[1];
        if (warp >= 3) w_base += s_warp_tot[2];
        offs[tid] = s_cnt[0][tid] + w_base;
    }
}

inline void launch_count_and_scan(
    const int32_t* ids, int32_t* offs, int32_t* slot_idx, int32_t* blk_cnts,
    int rows, int topk, int ids_stride, int local_offset, int E, int max_pairs, cudaStream_t stream, bool use_pdl
) {
    int total = rows * topk;
    if (rows <= 1536 && (total & 3) == 0) {
        if (use_pdl) {
            launch_pdl(ep_count_and_scan_fast_kernel, dim3(1), dim3(512), stream,
                       ids, offs, slot_idx, rows, topk, ids_stride, local_offset, E, max_pairs);
        } else {
            ep_count_and_scan_fast_kernel<<<1, 512, 0, stream>>>(
                ids, offs, slot_idx, rows, topk, ids_stride, local_offset, E, max_pairs);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    } else {
        int num_blocks = min(MAX_SCAN_BLOCKS, (total + 511) / 512);
        int chunk = (total + num_blocks - 1) / num_blocks;
        ep_par_hist_kernel<<<num_blocks, 256, 0, stream>>>(ids, blk_cnts, total, topk, ids_stride, local_offset, E, chunk);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        ep_par_scan_kernel<<<1, 128, 0, stream>>>(blk_cnts, offs, num_blocks, E, max_pairs);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        ep_par_scatter_slots_kernel<<<num_blocks, 256, 0, stream>>>(
            ids, blk_cnts, slot_idx, total, topk, ids_stride, local_offset, E, chunk, max_pairs);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

// 128-thread int4 copy-only permute from 2048 B/row NVFP4 packet buffer (warp-ballot slot compaction + PDL!)
__global__ void ep_nvfp4_pkt_permute_kernel(
    const uint8_t* __restrict__ pkt_in,
    const int32_t* __restrict__ slot_idx,
    uint8_t* __restrict__ x_perm_fp4,
    int32_t* __restrict__ sf_perm_i32,
    float* __restrict__ tok_sc_out,
    int rows, int topk, int D, int pkt_stride
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x; // 128 threads: 128 * 16B = 2048B exact!
    __shared__ int32_t s_slots[16];
    __shared__ int32_t s_nhits;

    pdl_wait();
    if (tid < 32) {
        int s = (tid < topk) ? slot_idx[(int64_t)r * topk + tid] : -1;
        uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, s >= 0);
        if (s >= 0) {
            int pos = __popc(hit_mask & ((1u << tid) - 1u));
            s_slots[pos] = s;
        }
        if (tid == 0) s_nhits = __popc(hit_mask);
    }
    __syncthreads();
    int nhits = s_nhits;
    if (nhits == 0) {
        pdl_launch_dependents();
        return;
    }

    int4 pkt_v = reinterpret_cast<const int4*>(pkt_in + (int64_t)r * pkt_stride)[tid];
    int half_D = D >> 1;   // 1792 = 112 * 16
    int sf_words = D >> 6; // 56 = 14 * 4

    for (int i = 0; i < nhits; ++i) {
        int s = s_slots[i];
        if (tid < 112) {
            reinterpret_cast<int4*>(x_perm_fp4 + (int64_t)s * half_D)[tid] = pkt_v;
        } else if (tid < 126) {
            reinterpret_cast<int4*>(sf_perm_i32 + (int64_t)s * sf_words)[tid - 112] = pkt_v;
        } else if (tid == 126) {
            tok_sc_out[s] = __int_as_float(pkt_v.x);
        }
    }
    pdl_launch_dependents();
}

// ===== 3. PREFILL 2048B/TOK NVFP4 PACK =====
__global__ void ep_bf16_to_nvfp4_pack_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint8_t* __restrict__ packed_out,
    int rows, int D, int pack_stride
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    __shared__ float s_max[8];
    const int4* xr = reinterpret_cast<const int4*>(x_bf16 + (int64_t)r * D);
    int4 b0 = xr[tid * 2], b1 = xr[tid * 2 + 1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&b0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&b1);
    float v[16];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(p0[j]), f1 = __bfloat1622float2(p1[j]);
        v[2 * j] = f0.x; v[2 * j + 1] = f0.y;
        v[8 + 2 * j] = f1.x; v[8 + 2 * j + 1] = f1.y;
    }
    fwht16_1thread(v);
    uint2 qv; int32_t sword; float tok_sc;
    quant_nvfp4_16_row(v, s_max, qv, sword, tok_sc);

    uint8_t* row_p = packed_out + (int64_t)r * pack_stride;
    int half_D = D >> 1;
    reinterpret_cast<uint2*>(row_p)[tid] = qv;
    if ((tid & 3) == 0) reinterpret_cast<int32_t*>(row_p + half_D)[tid >> 2] = sword;
    if (tid == 0) *reinterpret_cast<float*>(row_p + half_D + (D >> 4)) = tok_sc;
}


// ===== 3b. PREFILL FUSED 2176B/TOK PACK (NVFP4 + topk_ids + topk_weights + pad -> 1 SINGLE ALL-GATHER!) =====
__global__ void ep_bf16_to_nvfp4_pack_fused_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ ti_in,
    const float* __restrict__ tw_in,
    uint8_t* __restrict__ packed_out,
    int T_valid, int T_max, int D, int pack_stride
) {
    int r = blockIdx.x;
    if (r >= T_max) return;
    int tid = threadIdx.x; // 224 threads for D=3584
    uint8_t* row_p = packed_out + (int64_t)r * pack_stride;
    if (r >= T_valid) {
        if (tid < kTopK) {
            reinterpret_cast<int32_t*>(row_p + 2048)[tid] = -1;
            reinterpret_cast<float*>(row_p + 2112)[tid] = 0.0f;
        }
        return;
    }
    __shared__ float s_max[8];
    const int4* xr = reinterpret_cast<const int4*>(x_bf16 + (int64_t)r * D);
    int4 b0 = xr[tid * 2], b1 = xr[tid * 2 + 1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&b0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&b1);
    float v[16];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(p0[j]), f1 = __bfloat1622float2(p1[j]);
        v[2 * j] = f0.x; v[2 * j + 1] = f0.y;
        v[8 + 2 * j] = f1.x; v[8 + 2 * j + 1] = f1.y;
    }
    fwht16_1thread(v);
    uint2 qv; int32_t sword; float tok_sc;
    quant_nvfp4_16_row(v, s_max, qv, sword, tok_sc);

    int half_D = D >> 1;
    reinterpret_cast<uint2*>(row_p)[tid] = qv;
    if ((tid & 3) == 0) reinterpret_cast<int32_t*>(row_p + half_D)[tid >> 2] = sword;
    if (tid == 0) *reinterpret_cast<float*>(row_p + half_D + (D >> 4)) = tok_sc;
    if (tid < kTopK) {
        reinterpret_cast<int32_t*>(row_p + 2048)[tid] = ti_in[(int64_t)r * kTopK + tid];
        reinterpret_cast<float*>(row_p + 2112)[tid] = tw_in[(int64_t)r * kTopK + tid];
    }
}

// ===== 4. TURBO DYNAMIC-SCALE SiTU + FWHT_16 + 4/6 NVFP4 (SM100 PDL!) =====
__global__ void fused_situ_mul_nvfp4_r16_turbo_kernel(
    const __nv_bfloat16* __restrict__ gu,
    const int32_t* __restrict__ offs, int E,
    uint8_t* __restrict__ a_fp4, int32_t* __restrict__ a_sf_i32, float* __restrict__ a_tok_sc,
    int I
) {
    pdl_wait();
    int total_pairs = offs[E];
    int tid = threadIdx.x; // 192 threads for I=3072 (6 warps, 16 elems/thread)
    __shared__ float s_max[8];

    // Grid-stride loop covers every active pair up to MAX_DECODE_PAIRS even under
    // skewed routing while keeping a fixed CUDA-graph launch geometry.
    for (int r = blockIdx.x; r < total_pairs; r += gridDim.x) {
        const __nv_bfloat16* g_row = gu + (int64_t)r * (2 * I);
        const __nv_bfloat16* u_row = g_row + I;
        int4 gb0 = reinterpret_cast<const int4*>(g_row)[tid * 2];
        int4 gb1 = reinterpret_cast<const int4*>(g_row)[tid * 2 + 1];
        int4 ub0 = reinterpret_cast<const int4*>(u_row)[tid * 2];
        int4 ub1 = reinterpret_cast<const int4*>(u_row)[tid * 2 + 1];

        const __nv_bfloat162* gp0 = reinterpret_cast<const __nv_bfloat162*>(&gb0);
        const __nv_bfloat162* gp1 = reinterpret_cast<const __nv_bfloat162*>(&gb1);
        const __nv_bfloat162* up0 = reinterpret_cast<const __nv_bfloat162*>(&ub0);
        const __nv_bfloat162* up1 = reinterpret_cast<const __nv_bfloat162*>(&ub1);

        float v[16];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 g0 = __bfloat1622float2(gp0[j]), u0 = __bfloat1622float2(up0[j]);
            float2 g1 = __bfloat1622float2(gp1[j]), u1 = __bfloat1622float2(up1[j]);
            auto situ_da = [](float g, float u) __attribute__((always_inline)) -> float {
                float t = fast_tanh_sm100(g * 0.25f);
                float tu = fast_tanh_sm100(u * 0.04f);
                float p1 = 1.0f + t;
                return (50.0f * t * p1 * p1 * __frcp_rn(fmaf(t, t, 1.0f))) * tu;
            };
            v[2 * j]         = situ_da(g0.x, u0.x);
            v[2 * j + 1]     = situ_da(g0.y, u0.y);
            v[8 + 2 * j]     = situ_da(g1.x, u1.x);
            v[8 + 2 * j + 1] = situ_da(g1.y, u1.y);
        }

        fwht16_1thread(v);
        uint2 qv; int32_t sword; float tok_sc;
        quant_nvfp4_16_row(v, s_max, qv, sword, tok_sc);

        reinterpret_cast<uint2*>(a_fp4 + (int64_t)r * (I >> 1))[tid] = qv;
        if ((tid & 3) == 0) a_sf_i32[(int64_t)r * (I >> 6) + (tid >> 2)] = sword;
        if (tid == 0) a_tok_sc[r] = tok_sc;
        __syncthreads();
    }
    pdl_launch_dependents();
}

// ===== 5. FUSED WEIGHTED UNPERMUTE + P2P COMBINE + BARRIER + REDUCE + RMSNORM + DIRECT FP8(1x128) QUANT (PDL!) =====
__global__ void ep_fused_unpermute_combine_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ y_perm,
    const int32_t* __restrict__ slot_idx,
    const int32_t* __restrict__ own_ids,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ normed_bf16,
    uint8_t* __restrict__ q_fp8_out,
    int32_t* __restrict__ s_ue8m0_out,
    const int64_t* __restrict__ peers,
    int tokens, int m_pad, int rank, int ranks, int row_stride, int invalid_eid,
    int64_t off_ids, int64_t off_weights, int64_t off_src, int64_t off_comb,
    int64_t off_cdone, int64_t off_seen, int64_t off_cflag,
    int s_stride_m, int s_stride_k, float eps, int emit_fp8
) {
    int cta = blockIdx.x;
    int grid = gridDim.x;
    int tid = threadIdx.x; // 224 threads = 7 warps * 32 lanes, 16 elems/thread = 3584
    int warp = tid >> 5;
    int lane = tid & 31;
    int rows = ranks * row_stride;
    uint64_t local = (uint64_t)peers[ranks];

    __shared__ int32_t s_slots[16];
    __shared__ float s_w[16];
    __shared__ int32_t s_nhits;
    __shared__ uint32_t s_mask;
    __shared__ float s_part[8];

    pdl_wait();

    // Phase 1: Unpermute-on-the-fly directly from y_perm -> P2P-store to peers[source].comb (ZERO self.out HBM R/W!)
    for (int r = cta; r < rows; r += grid) {
        int32_t src = load_plain_i32(local + off_src + (int64_t)r * kFlagStride);
        __syncthreads();
        if (src != -1) {
            if (tid < 32) {
                int s = (tid < kTopK) ? slot_idx[(int64_t)r * kTopK + tid] : -1;
                float w = (tid < kTopK) ? reinterpret_cast<const float*>(local + off_weights + (int64_t)r * 64)[tid] : 0.0f;
                uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, s >= 0);
                if (s >= 0) {
                    int pos = __popc(hit_mask & ((1u << tid) - 1u));
                    s_slots[pos] = s;
                    s_w[pos] = w;
                }
                if (tid == 0) s_nhits = __popc(hit_mask);
            }
            __syncthreads();
            int nhits = s_nhits;
            int source = src >> 16;
            if (source == rank) source = ranks;
            uint64_t dest = (uint64_t)peers[source] + off_comb;
            int64_t comb_slot = (int64_t)((src & 0xFFFF) * ranks + rank) * kLatent;

            int4 out0_v, out1_v;
            if (nhits == 0) {
                out0_v = make_int4(0, 0, 0, 0);
                out1_v = make_int4(0, 0, 0, 0);
            } else {
                float acc[16] = {0};
                int base = tid * 16;
                for (int i = 0; i < nhits; ++i) {
                    int s = s_slots[i];
                    float w = s_w[i];
                    int4 yb0 = reinterpret_cast<const int4*>(y_perm + (int64_t)s * kLatent + base)[0];
                    int4 yb1 = reinterpret_cast<const int4*>(y_perm + (int64_t)s * kLatent + base)[1];
                    const __nv_bfloat162* yp0 = reinterpret_cast<const __nv_bfloat162*>(&yb0);
                    const __nv_bfloat162* yp1 = reinterpret_cast<const __nv_bfloat162*>(&yb1);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f0 = __bfloat1622float2(yp0[j]), f1 = __bfloat1622float2(yp1[j]);
                        acc[2 * j]     = fmaf(w, f0.x, acc[2 * j]);
                        acc[2 * j + 1] = fmaf(w, f0.y, acc[2 * j + 1]);
                        acc[8 + 2 * j]     = fmaf(w, f1.x, acc[8 + 2 * j]);
                        acc[8 + 2 * j + 1] = fmaf(w, f1.y, acc[8 + 2 * j + 1]);
                    }
                }
                __nv_bfloat162 b0[4], b1[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    b0[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
                    b1[j] = __floats2bfloat162_rn(acc[8 + 2 * j], acc[8 + 2 * j + 1]);
                }
                out0_v = *reinterpret_cast<const int4*>(b0);
                out1_v = *reinterpret_cast<const int4*>(b1);
            }
            uint64_t dst_addr = dest + (comb_slot + tid * 16) * 2;
            store_int4_global(dst_addr, out0_v);
            store_int4_global(dst_addr + 16, out1_v);

            // Re-arm receive slot metadata identically to EpCombine
            if (tid < kTopK) {
                store_gpu_u32(local + off_ids + (int64_t)r * 64 + tid * 4, (uint32_t)invalid_eid);
                store_gpu_u32(local + off_weights + (int64_t)r * 64 + tid * 4, 0u);
            }
            if (tid == kTopK) {
                store_gpu_u32(local + off_src + (int64_t)r * kFlagStride, 0xFFFFFFFFu);
            }
            __syncthreads();
        }
    }

    // Phase 2: Exact EpCombine system release + cdone/cflag/seen arrival barrier
    fence_sys_dev();
    __syncthreads();
    int waiters = min(grid, tokens);
    if (tid < 32) {
        int last_send = 0;
        if (lane == 0) {
            last_send = (atomic_add_gpu_u32(local + off_cdone, 1u) == (uint32_t)(grid - 1)) ? 1 : 0;
            if (last_send) store_gpu_u32(local + off_cdone, 0u);
        }
        last_send = __shfl_sync(0xFFFFFFFFu, last_send, 0);
        if (last_send) {
            if (lane < ranks) {
                uint64_t tgt = (uint64_t)peers[(lane == rank) ? ranks : lane];
                store_sys_u32(tgt + off_cflag + (int64_t)kFlagStride * rank, 1u);
            }
        }
        if (cta < waiters) {
            int pending = (lane < ranks) ? 1 : 0;
            while (__any_sync(0xFFFFFFFFu, pending)) {
                if (pending) {
                    if (load_sys_u32(local + off_cflag + (int64_t)kFlagStride * lane) != 0u) {
                        pending = 0;
                    }
                }
            }
            int last_wait = 0;
            if (lane == 0) {
                last_wait = (atomic_add_gpu_u32(local + off_seen, 1u) == (uint32_t)(waiters - 1)) ? 1 : 0;
                if (last_wait) store_gpu_u32(local + off_seen, 0u);
            }
            last_wait = __shfl_sync(0xFFFFFFFFu, last_wait, 0);
            if (last_wait && lane < ranks) {
                store_gpu_u32(local + off_cflag + (int64_t)kFlagStride * lane, 0u);
            }
        }
    }
    __syncthreads();
    // Zero any pad rows if m_pad > tokens across all CTAs (works for all tokens, including tokens >= grid).
    if (emit_fp8 && m_pad > tokens) {
        for (int t = tokens + cta; t < m_pad; t += grid) {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(q_fp8_out + (int64_t)t * kLatent)[tid] = z;
            if (lane == 0) s_ue8m0_out[(int64_t)t * s_stride_m + (int64_t)warp * s_stride_k] = 0x7F7F7F7F;
        }
    }
    if (cta >= waiters) {
        pdl_launch_dependents();
        return;
    }
    fence_sys_dev();

    // Load norm gamma once into registers
    int4 g0_v = reinterpret_cast<const int4*>(norm_weight + tid * 16)[0];
    int4 g1_v = reinterpret_cast<const int4*>(norm_weight + tid * 16)[1];
    const __nv_bfloat162* gp0 = reinterpret_cast<const __nv_bfloat162*>(&g0_v);
    const __nv_bfloat162* gp1 = reinterpret_cast<const __nv_bfloat162*>(&g1_v);
    float gam[16];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fg0 = __bfloat1622float2(gp0[j]), fg1 = __bfloat1622float2(gp1[j]);
        gam[2 * j] = fg0.x; gam[2 * j + 1] = fg0.y;
        gam[8 + 2 * j] = fg1.x; gam[8 + 2 * j + 1] = fg1.y;
    }

    int local_exp = (int)peers[ranks + 1];

    // Phase 3: Reduce across active destination ranks + RMSNorm + direct FP8(1x128) UE8M0 quant!
    for (int t = cta; t < tokens; t += grid) {
        if (tid < 32) {
            uint32_t bit = 0u;
            if (lane < kTopK) {
                int eid = own_ids[(int64_t)t * kTopK + lane];
                if (eid >= 0) {
                    int rd = eid / local_exp;
                    if ((unsigned)rd < (unsigned)ranks) bit = 1u << (uint32_t)rd;
                }
            }
            uint32_t m = __reduce_or_sync(0xFFFFFFFFu, bit);
            if (lane == 0) s_mask = m;
        }
        __syncthreads();
        uint32_t mask = s_mask;

        float vals[16] = {0};
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            if (d < ranks && ((mask >> (uint32_t)d) & 1u)) {
                uint64_t addr = local + off_comb + ((int64_t)(t * ranks + d) * kLatent + tid * 16) * 2;
                int4 w0 = load_volatile_int4(addr);
                int4 w1 = load_volatile_int4(addr + 16);
                const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
                const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(wp0[j]), f1 = __bfloat1622float2(wp1[j]);
                    vals[2 * j] += f0.x; vals[2 * j + 1] += f0.y;
                    vals[8 + 2 * j] += f1.x; vals[8 + 2 * j + 1] += f1.y;
                }
            }
        }
        // Round through BF16 (exact parity with EpCombine!) and accumulate sum of squares
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            __nv_bfloat162 b = __floats2bfloat162_rn(vals[2 * j], vals[2 * j + 1]);
            float2 f = __bfloat1622float2(b);
            vals[2 * j] = f.x; vals[2 * j + 1] = f.y;
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0) s_part[warp] = sq;
        __syncthreads();
        float tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 7; ++w) tot_sq += s_part[w];
        float rstd = rsqrtf(tot_sq * (1.0f / 3584.0f) + eps);

        if (emit_fp8) {
            // 8 threads x 16 elems = EXACTLY 128 elems! 7 warps x 4 groups = 28 groups = 3584!
            float y[16];
            float amax = 1e-10f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float v = vals[j] * rstd * gam[j];
                y[j] = v;
                amax = fmaxf(amax, fabsf(v));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            float raw = amax * (1.0f / 448.0f);
            uint32_t rbits = __float_as_uint(raw);
            int has_m = ((rbits & 0x7FFFFFu) != 0u) ? 1 : 0;
            int exp = (int)((rbits >> 23) & 0xFFu) + has_m;
            exp = max(1, min(253, exp));
            float inv_sc = __uint_as_float((uint32_t)(254 - exp) << 23);

            uint8_t qb[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float scaled = fminf(fmaxf(y[j] * inv_sc, -448.0f), 448.0f);
                qb[j] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3));
            }
            reinterpret_cast<uint4*>(q_fp8_out + (int64_t)t * kLatent)[tid] = *reinterpret_cast<const uint4*>(qb);

            // Pack 4 subgroup exponents (lanes 0, 8, 16, 24) into 1 int32 word per warp!
            uint32_t e0 = (uint32_t)(exp & 0xFF);
            uint32_t e1 = __shfl_sync(0xFFFFFFFFu, e0, 8);
            uint32_t e2 = __shfl_sync(0xFFFFFFFFu, e0, 16);
            uint32_t e3 = __shfl_sync(0xFFFFFFFFu, e0, 24);
            if (lane == 0) {
                int32_t packed = (int32_t)(e0 | (e1 << 8) | (e2 << 16) | (e3 << 24));
                s_ue8m0_out[(int64_t)t * s_stride_m + (int64_t)warp * s_stride_k] = packed;
            }
        } else {
            __nv_bfloat162 o0[4], o1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                o0[j] = __floats2bfloat162_rn(vals[2 * j] * rstd * gam[2 * j], vals[2 * j + 1] * rstd * gam[2 * j + 1]);
                o1[j] = __floats2bfloat162_rn(vals[8 + 2 * j] * rstd * gam[8 + 2 * j], vals[8 + 2 * j + 1] * rstd * gam[8 + 2 * j + 1]);
            }
            reinterpret_cast<int4*>(normed_bf16 + (int64_t)t * kLatent + tid * 16)[0] = *reinterpret_cast<const int4*>(o0);
            reinterpret_cast<int4*>(normed_bf16 + (int64_t)t * kLatent + tid * 16)[1] = *reinterpret_cast<const int4*>(o1);
        }
        __syncthreads();
    }
    pdl_launch_dependents();
}

// ===== 6. SKIP-EMPTY WEIGHTED UNPERMUTE (for prefill) =====
__global__ void ep_weighted_unpermute_bf16_kernel(
    const __nv_bfloat16* __restrict__ y_perm,
    const int32_t* __restrict__ slot_idx,
    const float* __restrict__ weights,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows, int topk, int w_stride, int D, int skip_empty
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    __shared__ int32_t s_slots[16];
    __shared__ float s_w[16];
    __shared__ int32_t s_nhits;
    if (tid < 32) {
        int s = (tid < topk) ? slot_idx[(int64_t)r * topk + tid] : -1;
        float w = (tid < topk) ? weights[(int64_t)r * w_stride + tid] : 0.0f;
        uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, s >= 0);
        if (s >= 0) {
            int pos = __popc(hit_mask & ((1u << tid) - 1u));
            s_slots[pos] = s;
            s_w[pos] = w;
        }
        if (tid == 0) s_nhits = __popc(hit_mask);
    }
    __syncthreads();
    int nhits = s_nhits;
    int base = tid * 16;
    if (nhits == 0) {
        if (!skip_empty) {
            int4 z = make_int4(0, 0, 0, 0);
            reinterpret_cast<int4*>(out_bf16 + (int64_t)r * D + base)[0] = z;
            reinterpret_cast<int4*>(out_bf16 + (int64_t)r * D + base)[1] = z;
        }
        return;
    }
    float acc[16] = {0};
    for (int i = 0; i < nhits; ++i) {
        int s = s_slots[i];
        float w = s_w[i];
        int4 yb0 = reinterpret_cast<const int4*>(y_perm + (int64_t)s * D + base)[0];
        int4 yb1 = reinterpret_cast<const int4*>(y_perm + (int64_t)s * D + base)[1];
        const __nv_bfloat162* yp0 = reinterpret_cast<const __nv_bfloat162*>(&yb0);
        const __nv_bfloat162* yp1 = reinterpret_cast<const __nv_bfloat162*>(&yb1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(yp0[j]), f1 = __bfloat1622float2(yp1[j]);
            acc[2 * j]     = fmaf(w, f0.x, acc[2 * j]);
            acc[2 * j + 1] = fmaf(w, f0.y, acc[2 * j + 1]);
            acc[8 + 2 * j]     = fmaf(w, f1.x, acc[8 + 2 * j]);
            acc[8 + 2 * j + 1] = fmaf(w, f1.y, acc[8 + 2 * j + 1]);
        }
    }
    __nv_bfloat162 out0[4], out1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        out0[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
        out1[j] = __floats2bfloat162_rn(acc[8 + 2 * j], acc[8 + 2 * j + 1]);
    }
    reinterpret_cast<int4*>(out_bf16 + (int64_t)r * D + base)[0] = *reinterpret_cast<const int4*>(out0);
    reinterpret_cast<int4*>(out_bf16 + (int64_t)r * D + base)[1] = *reinterpret_cast<const int4*>(out1);
}

// ===== 7. LOAD-TIME 9-NEIGHBOR FINE-E4M3 MSE + 4/6 NVFP4 QUANTIZER (3-bit & 2-bit) =====
__global__ void quant_nvfp4_b5_r16_from_mxfp4_kernel(
    const uint8_t* __restrict__ w_pk,
    const uint8_t* __restrict__ w_sc,
    const float* __restrict__ g_sc,
    int32_t* __restrict__ q_out,
    uint8_t* __restrict__ sc_out,
    int E, int N, int K, int bits
) {
    int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int num_g = K >> 4;
    int64_t total_g = (int64_t)E * N * num_g;
    if (gid >= total_g) return;
    int g = (int)(gid % num_g);
    int64_t row_id = gid / num_g;
    int e = (int)(row_id / N);

    float in_sc = e8m0_to_f32(w_sc[row_id * (K >> 5) + (g >> 1)]);
    const uint8_t* wp = w_pk + row_id * (K >> 1) + (g << 3);
    float v[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t b = wp[i];
        v[2 * i]     = decode_e2m1_reg(b & 0xFu) * in_sc;
        v[2 * i + 1] = decode_e2m1_reg((b >> 4) & 0xFu) * in_sc;
    }
    fwht16_1thread(v);
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    float gs_exp = g_sc[e];
    if (amax == 0.0f || gs_exp <= 0.0f) {
        sc_out[gid] = 0;
        int32_t* qo = q_out + gid * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) qo[i] = 0;
        return;
    }

    float max_lv = (bits == 3) ? 6.0f : 1.5f;
    uint8_t base_u8 = f32_to_e4m3(amax / (max_lv * gs_exp));
    int b0 = (int)base_u8;
    int best_u8 = b0;
    float best_err = 1e30f;

    #pragma unroll
    for (int d = -18; d <= 2; ++d) {
        int cand = b0 + d;
        if (cand < 1) cand = 1;
        if (cand > 126) cand = 126;
        float eff = e4m3_u8_to_f32((uint8_t)cand) * gs_exp;
        float rcp = 1.0f / eff;
        float err = 0.0f;
        if (bits == 3) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float a = fabsf(v[i]) * rcp;
                float q = (a < 1.0f) ? 0.5f : ((a < 2.25f) ? 1.5f : ((a < 4.5f) ? 3.0f : 6.0f));
                float diff = (v[i] < 0.0f ? -q : q) * eff - v[i];
                err = fmaf(diff, diff, err);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float a = fabsf(v[i]) * rcp;
                float q = (a < 1.0f) ? 0.5f : 1.5f;
                float diff = (v[i] < 0.0f ? -q : q) * eff - v[i];
                err = fmaf(diff, diff, err);
            }
        }
        if (err < best_err) { best_err = err; best_u8 = cand; }
    }

    sc_out[gid] = (uint8_t)best_u8;
    float rcp = 1.0f / (e4m3_u8_to_f32((uint8_t)best_u8) * gs_exp);
    int32_t* qo = q_out + gid * 16;
    if (bits == 3) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float x = v[i];
            float a = fabsf(x) * rcp;
            int mag = (a < 1.0f) ? 0 : ((a < 2.25f) ? 1 : ((a < 4.5f) ? 2 : 3));
            qo[i] = (x < 0.0f) ? (4 | mag) : mag;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float x = v[i];
            float a = fabsf(x) * rcp;
            int mag = (a < 1.0f) ? 0 : 1;
            qo[i] = (x < 0.0f) ? (2 | mag) : mag;
        }
    }
}

// ===== 8. LOAD-TIME 3-NEIGHBOR MSE3 E8M0/32 MXFP4 QUANTIZER (for non-routed W4A8!) =====
__global__ void quant_bf16_to_mxfp4_mse3_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    uint8_t* __restrict__ w_fp4_out,
    uint8_t* __restrict__ w_sf_out,
    int N, int K
) {
    int64_t g_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int num_g = K >> 5;
    int64_t total_g = (int64_t)N * num_g;
    if (g_idx >= total_g) return;
    int g = (int)(g_idx % num_g);
    int n = (int)(g_idx / num_g);

    const __nv_bfloat16* rp = w_bf16 + (int64_t)n * K + (g << 5);
    float v[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = __bfloat162float(rp[i]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    if (amax == 0.0f) {
        w_sf_out[g_idx] = 127;
        uint8_t* op = w_fp4_out + (int64_t)n * (K >> 1) + (g << 4);
        #pragma unroll
        for (int i = 0; i < 16; ++i) op[i] = 0;
        return;
    }
    int e0 = (int)f32_to_e8m0_ceil(amax * (1.0f / 6.0f));
    int best_e = e0;
    float best_err = 1e30f;
    uint8_t best_b[16];
    #pragma unroll
    for (int de = 0; de >= -2; --de) {
        int e = max(1, e0 + de);
        float sc = e8m0_to_f32((uint8_t)e);
        float rcp = 1.0f / sc;
        float err = 0.0f;
        uint8_t tmp[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint32_t b = f32x2_to_e2m1x2_u32(v[2 * i] * rcp, v[2 * i + 1] * rcp);
            tmp[i] = (uint8_t)b;
            float d0 = decode_e2m1_reg(b & 0xFu) * sc - v[2 * i];
            float d1 = decode_e2m1_reg((b >> 4) & 0xFu) * sc - v[2 * i + 1];
            err = fmaf(d0, d0, fmaf(d1, d1, err));
        }
        if (err < best_err) {
            best_err = err; best_e = e;
            #pragma unroll
            for (int i = 0; i < 16; ++i) best_b[i] = tmp[i];
        }
    }
    w_sf_out[g_idx] = (uint8_t)best_e;
    uint8_t* op = w_fp4_out + (int64_t)n * (K >> 1) + (g << 4);
    #pragma unroll
    for (int i = 0; i < 16; ++i) op[i] = best_b[i];
}

} // namespace

// ===== C++ Entrypoints =====
void ep_nvfp4_p2p_dispatch(
    torch::Tensor latent, torch::Tensor ids, torch::Tensor weights, torch::Tensor peers,
    int64_t rank, int64_t ranks, int64_t row_stride,
    int64_t off_x, int64_t off_ids, int64_t off_weights,
    int64_t off_src, int64_t off_tdone, int64_t off_dflag
) {
    TORCH_CHECK(latent.size(1) == kLatent, "ep_nvfp4_p2p_dispatch: expected D=", kLatent, ", got ", latent.size(1));
    TORCH_CHECK(ids.size(1) == kTopK && weights.size(1) == kTopK, "ep_nvfp4_p2p_dispatch: expected topk=", kTopK);
    TORCH_CHECK(ranks >= 1 && ranks <= 8 && rank >= 0 && rank < ranks, "ep_nvfp4_p2p_dispatch: invalid rank/ranks");
    int tokens = (int)latent.size(0);
    if (tokens == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream(latent.device().index()).stream();
    launch_pdl(
        ep_nvfp4_p2p_dispatch_kernel, dim3(tokens), dim3(224), stream,
        reinterpret_cast<const __nv_bfloat16*>(latent.data_ptr<at::BFloat16>()),
        ids.data_ptr<int32_t>(), weights.data_ptr<float>(), peers.data_ptr<int64_t>(),
        tokens, (int)rank, (int)ranks, (int)row_stride,
        off_x, off_ids, off_weights, off_src, off_tdone, off_dflag
    );
}

void ep_count_local_pairs(
    torch::Tensor ids, torch::Tensor offs, torch::Tensor blk_cnts,
    int64_t local_offset, int64_t E
) {
    int rows = (int)ids.size(0);
    int topk = (int)ids.size(1);
    TORCH_CHECK(E >= 1 && E <= 127, "ep_count_local_pairs: E must be in [1, 127], got ", E);
    TORCH_CHECK(topk == kTopK, "ep_count_local_pairs: expected topk=", kTopK, ", got ", topk);
    TORCH_CHECK(offs.size(0) >= E + 1, "ep_count_local_pairs: offs too small");
    if (rows == 0) {
        offs.narrow(0, 0, E + 1).zero_();
        return;
    }
    int total = rows * topk;
    auto stream = at::cuda::getCurrentCUDAStream(ids.device().index()).stream();
    if (rows <= 1536 && (total & 3) == 0) {
        ep_count_only_fast_kernel<<<1, 512, 0, stream>>>(
            ids.data_ptr<int32_t>(), offs.data_ptr<int32_t>(),
            rows, topk, (int)ids.stride(0), (int)local_offset, (int)E
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        int num_blocks = min(MAX_SCAN_BLOCKS, (total + 511) / 512);
        int chunk = (total + num_blocks - 1) / num_blocks;
        ep_par_hist_kernel<<<num_blocks, 256, 0, stream>>>(
            ids.data_ptr<int32_t>(), blk_cnts.data_ptr<int32_t>(),
            total, topk, (int)ids.stride(0), (int)local_offset, (int)E, chunk
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        ep_par_scan_kernel<<<1, 128, 0, stream>>>(
            blk_cnts.data_ptr<int32_t>(), offs.data_ptr<int32_t>(),
            num_blocks, (int)E, INT_MAX
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

void ep_nvfp4_p2p_permute(
    torch::Tensor pkt_in, torch::Tensor ids,
    torch::Tensor offs, torch::Tensor slot_idx,
    torch::Tensor x_perm_fp4, torch::Tensor sf_perm_i32, torch::Tensor tok_sc_out,
    torch::Tensor blk_cnts, int64_t local_offset, int64_t E, int64_t D, int64_t use_pdl
) {
    int rows = (int)ids.size(0);
    int topk = (int)ids.size(1);
    int max_pairs = (int)x_perm_fp4.size(0);
    TORCH_CHECK(E >= 1 && E <= 127, "ep_nvfp4_p2p_permute: E must be in [1, 127], got ", E);
    TORCH_CHECK(topk == kTopK, "ep_nvfp4_p2p_permute: expected topk=", kTopK, ", got ", topk);
    TORCH_CHECK(D == kLatent, "ep_nvfp4_p2p_permute: expected D=", kLatent, ", got ", D);
    TORCH_CHECK(offs.size(0) >= E + 1, "ep_nvfp4_p2p_permute: offs too small");
    TORCH_CHECK(pkt_in.size(1) >= kNvfp4PktStride, "ep_nvfp4_p2p_permute: pkt_in stride too small");
    TORCH_CHECK(max_pairs >= 1, "ep_nvfp4_p2p_permute: max_pairs must be >= 1");
    if (rows == 0) {
        offs.narrow(0, 0, E + 1).zero_();
        return;
    }
    auto stream = at::cuda::getCurrentCUDAStream(ids.device().index()).stream();
    launch_count_and_scan(
        ids.data_ptr<int32_t>(), offs.data_ptr<int32_t>(), slot_idx.data_ptr<int32_t>(),
        blk_cnts.data_ptr<int32_t>(), rows, topk, (int)ids.stride(0), (int)local_offset, (int)E, max_pairs, stream, use_pdl != 0
    );
    if (use_pdl != 0) {
        launch_pdl(
            ep_nvfp4_pkt_permute_kernel, dim3(rows), dim3(128), stream,
            pkt_in.data_ptr<uint8_t>(), slot_idx.data_ptr<int32_t>(),
            x_perm_fp4.data_ptr<uint8_t>(), sf_perm_i32.data_ptr<int32_t>(), tok_sc_out.data_ptr<float>(),
            rows, topk, (int)D, (int)pkt_in.size(1)
        );
    } else {
        ep_nvfp4_pkt_permute_kernel<<<rows, 128, 0, stream>>>(
            pkt_in.data_ptr<uint8_t>(), slot_idx.data_ptr<int32_t>(),
            x_perm_fp4.data_ptr<uint8_t>(), sf_perm_i32.data_ptr<int32_t>(), tok_sc_out.data_ptr<float>(),
            rows, topk, (int)D, (int)pkt_in.size(1)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

void ep_bf16_to_nvfp4_pack(torch::Tensor x_bf16, torch::Tensor packed_out) {
    int rows = (int)x_bf16.size(0);
    int D = (int)x_bf16.size(1);
    int pack_stride = (int)packed_out.size(1);
    TORCH_CHECK(D == kLatent, "ep_bf16_to_nvfp4_pack: expected D=", kLatent, ", got ", D);
    TORCH_CHECK(pack_stride >= kNvfp4PktStride, "ep_bf16_to_nvfp4_pack: pack_stride too small");
    if (rows == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream(x_bf16.device().index()).stream();
    ep_bf16_to_nvfp4_pack_kernel<<<rows, D >> 4, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr<at::BFloat16>()),
        packed_out.data_ptr<uint8_t>(), rows, D, pack_stride
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void ep_bf16_to_nvfp4_pack_fused(
    torch::Tensor x_bf16, torch::Tensor ti, torch::Tensor tw, torch::Tensor packed_out
) {
    int T_valid = (int)x_bf16.size(0);
    int T_max = (int)packed_out.size(0);
    int D = (int)x_bf16.size(1);
    int pack_stride = (int)packed_out.size(1);
    TORCH_CHECK(D == kLatent, "ep_bf16_to_nvfp4_pack_fused: expected D=", kLatent, ", got ", D);
    TORCH_CHECK(ti.size(1) == kTopK && tw.size(1) == kTopK, "ep_bf16_to_nvfp4_pack_fused: expected topk=", kTopK);
    TORCH_CHECK(pack_stride >= 2176, "ep_bf16_to_nvfp4_pack_fused: pack_stride < 2176");
    if (T_max == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream(packed_out.device().index()).stream();
    ep_bf16_to_nvfp4_pack_fused_kernel<<<T_max, D >> 4, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr<at::BFloat16>()),
        ti.data_ptr<int32_t>(), tw.data_ptr<float>(),
        packed_out.data_ptr<uint8_t>(), T_valid, T_max, D, pack_stride
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fused_situ_mul_nvfp4_r16_turbo(
    torch::Tensor gu, torch::Tensor offs,
    torch::Tensor a_fp4, torch::Tensor a_sf_i32, torch::Tensor a_tok_sc,
    int64_t grid_lim, int64_t use_pdl
) {
    int I = (int)gu.size(1) >> 1;
    int E = (int)offs.size(0) - 1;
    TORCH_CHECK(I == 3072, "fused_situ_mul_nvfp4_r16_turbo: expected I=3072, got ", I);
    TORCH_CHECK(E >= 1 && E <= 127, "fused_situ_mul_nvfp4_r16_turbo: E must be in [1, 127], got ", E);
    int blocks = (int)std::min<int64_t>(grid_lim, a_fp4.size(0));
    if (blocks <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream(gu.device().index()).stream();
    if (use_pdl != 0) {
        launch_pdl(
            fused_situ_mul_nvfp4_r16_turbo_kernel, dim3(blocks), dim3(I >> 4), stream,
            reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr<at::BFloat16>()),
            offs.data_ptr<int32_t>(), E,
            a_fp4.data_ptr<uint8_t>(), a_sf_i32.data_ptr<int32_t>(), a_tok_sc.data_ptr<float>(), I
        );
    } else {
        fused_situ_mul_nvfp4_r16_turbo_kernel<<<blocks, I >> 4, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr<at::BFloat16>()),
            offs.data_ptr<int32_t>(), E,
            a_fp4.data_ptr<uint8_t>(), a_sf_i32.data_ptr<int32_t>(), a_tok_sc.data_ptr<float>(), I
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

void ep_fused_unpermute_combine_rmsnorm(
    torch::Tensor y_perm, torch::Tensor slot_idx, torch::Tensor own_ids,
    torch::Tensor norm_weight, torch::Tensor normed_bf16,
    torch::Tensor q_fp8_out, torch::Tensor s_ue8m0_out, torch::Tensor peers,
    int64_t tokens, int64_t m_pad, int64_t rank, int64_t ranks, int64_t row_stride, int64_t invalid_eid,
    int64_t off_ids, int64_t off_weights, int64_t off_src, int64_t off_comb,
    int64_t off_cdone, int64_t off_seen, int64_t off_cflag,
    double eps, int64_t emit_fp8
) {
    TORCH_CHECK(y_perm.size(1) == kLatent, "ep_fused_unpermute_combine_rmsnorm: expected D=", kLatent);
    TORCH_CHECK(slot_idx.size(1) == kTopK && own_ids.size(1) == kTopK, "ep_fused_unpermute_combine_rmsnorm: expected topk=", kTopK);
    TORCH_CHECK(ranks >= 1 && ranks <= 8 && rank >= 0 && rank < ranks, "ep_fused_unpermute_combine_rmsnorm: invalid rank/ranks");
    int grid = (tokens > 64) ? 148 : 128;
    auto stream = at::cuda::getCurrentCUDAStream(y_perm.device().index()).stream();
    int s_sm = (emit_fp8 != 0) ? (int)s_ue8m0_out.stride(0) : 0;
    int s_sk = (emit_fp8 != 0) ? (int)s_ue8m0_out.stride(1) : 0;
    uint8_t* q_ptr = (emit_fp8 != 0) ? reinterpret_cast<uint8_t*>(q_fp8_out.data_ptr()) : nullptr;
    int32_t* s_ptr = (emit_fp8 != 0) ? s_ue8m0_out.data_ptr<int32_t>() : nullptr;
    __nv_bfloat16* bf_ptr = (emit_fp8 == 0) ? reinterpret_cast<__nv_bfloat16*>(normed_bf16.data_ptr<at::BFloat16>()) : nullptr;

    launch_pdl(
        ep_fused_unpermute_combine_rmsnorm_kernel, dim3(grid), dim3(224), stream,
        reinterpret_cast<const __nv_bfloat16*>(y_perm.data_ptr<at::BFloat16>()),
        slot_idx.data_ptr<int32_t>(), own_ids.data_ptr<int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>()),
        bf_ptr, q_ptr, s_ptr, peers.data_ptr<int64_t>(),
        (int)tokens, (int)m_pad, (int)rank, (int)ranks, (int)row_stride, (int)invalid_eid,
        off_ids, off_weights, off_src, off_comb, off_cdone, off_seen, off_cflag,
        s_sm, s_sk, (float)eps, (int)emit_fp8
    );
}

void ep_weighted_unpermute_bf16(
    torch::Tensor y_perm, torch::Tensor slot_idx, torch::Tensor weights,
    torch::Tensor out_bf16, int64_t skip_empty
) {
    int rows = (int)slot_idx.size(0);
    int topk = (int)slot_idx.size(1);
    int D = (int)out_bf16.size(1);
    TORCH_CHECK(topk == kTopK, "ep_weighted_unpermute_bf16: expected topk=", kTopK, ", got ", topk);
    TORCH_CHECK(D == kLatent, "ep_weighted_unpermute_bf16: expected D=", kLatent, ", got ", D);
    if (rows == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream(y_perm.device().index()).stream();
    ep_weighted_unpermute_bf16_kernel<<<rows, D >> 4, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(y_perm.data_ptr<at::BFloat16>()),
        slot_idx.data_ptr<int32_t>(), weights.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr<at::BFloat16>()),
        rows, topk, (int)weights.stride(0), D, (int)skip_empty
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void quant_nvfp4_b5_r16_from_mxfp4(
    torch::Tensor w_pk, torch::Tensor w_sc, torch::Tensor g_sc,
    torch::Tensor q_out, torch::Tensor sc_out, int64_t bits
) {
    int E = (int)w_pk.size(0);
    int N = (int)w_pk.size(1);
    int K = (int)w_pk.size(2) * 2;
    int64_t total_g = (int64_t)E * N * (K >> 4);
    int threads = 256;
    int blocks = (int)((total_g + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream(w_pk.device().index()).stream();
    quant_nvfp4_b5_r16_from_mxfp4_kernel<<<blocks, threads, 0, stream>>>(
        w_pk.data_ptr<uint8_t>(), w_sc.data_ptr<uint8_t>(), g_sc.data_ptr<float>(),
        q_out.data_ptr<int32_t>(), sc_out.data_ptr<uint8_t>(), E, N, K, (int)bits
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void quant_bf16_to_mxfp4_mse3(torch::Tensor w_bf16, torch::Tensor w_fp4_out, torch::Tensor w_sf_out) {
    int N = (int)w_bf16.size(0);
    int K = (int)w_bf16.size(1);
    int64_t total_g = (int64_t)N * (K >> 5);
    int threads = 256;
    int blocks = (int)((total_g + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream(w_bf16.device().index()).stream();
    quant_bf16_to_mxfp4_mse3_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr<at::BFloat16>()),
        w_fp4_out.data_ptr<uint8_t>(), w_sf_out.data_ptr<uint8_t>(), N, K
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ep_nvfp4_p2p_dispatch", &ep_nvfp4_p2p_dispatch);
    m.def("ep_count_local_pairs", &ep_count_local_pairs);
    m.def("ep_nvfp4_p2p_permute", &ep_nvfp4_p2p_permute);
    m.def("ep_bf16_to_nvfp4_pack", &ep_bf16_to_nvfp4_pack);
    m.def("ep_bf16_to_nvfp4_pack_fused", &ep_bf16_to_nvfp4_pack_fused);
    m.def("fused_situ_mul_nvfp4_r16_turbo", &fused_situ_mul_nvfp4_r16_turbo);
    m.def("ep_fused_unpermute_combine_rmsnorm", &ep_fused_unpermute_combine_rmsnorm);
    m.def("ep_weighted_unpermute_bf16", &ep_weighted_unpermute_bf16);
    m.def("quant_nvfp4_b5_r16_from_mxfp4", &quant_nvfp4_b5_r16_from_mxfp4);
    m.def("quant_bf16_to_mxfp4_mse3", &quant_bf16_to_mxfp4_mse3);
}
