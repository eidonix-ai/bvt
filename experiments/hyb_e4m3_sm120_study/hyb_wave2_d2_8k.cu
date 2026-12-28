// SPDX-License-Identifier: Apache-2.0
// Wave-2 Standalone CUDA Extension:
//   1. HYB-8K-D2 (4096 x u16 = 8 KiB SMEM, 0 swap ops, 16,384 signed pairs, 1 IMAD + pair_msb)
//      WAVA Encoder (D=64, R150..R400) — supports h_per_row=1 for (4x32) lane-tiled D=64!
//   2. HYB-8K-D2 SM120 Coop-BM128 (BM=128, BN=128, 2 CTAs/SM, 41 KiB SMEM) & M=1 GEMV (R200, R250, R300, R400)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

static constexpr uint32_t HYB_HMUL = 0x61C86A4Du;
static constexpr uint32_t HYB_HADD = 0x85EBCA6Bu;

// =============================================================================
// PART 1: HYB-8K-D2 WAVA Encoder (LUT_BITS=12, IS_D4=0, D=64, S<=1024)
// Uses 64 KiB dyn SMEM (s_bp) + 16 KiB static half2 s_lut[4096] + 8 KiB dp = 88 KiB (< 99 KiB SM120!)
// =============================================================================
__device__ __forceinline__ float2 hyb8k_d2_decode_pair(uint32_t h, const half2* __restrict__ s_lut) {
    uint32_t idx = (h >> 18) & 0xFFFu;
    float2 w = __half22float2(s_lut[idx]);
    if ((h >> 30) & 1u) w.x = -w.x;
    if ((h >> 31) & 1u) w.y = -w.y;
    return w;
}

template <int D_PAIRS, int K_STEP, int S_BITS>
__global__ void hyb8k_d2_wava_kernel(
    const float* __restrict__ target,
    const float* __restrict__ h_diag,
    const half2* __restrict__ g_lut_h2,
    float* __restrict__ q_out,
    uint8_t* __restrict__ v_out,
    int* __restrict__ direct_closed_cnt,
    int N,
    int top_k_fallback,
    int h_per_row,
    int wava_revs
) {
    constexpr int S = 1 << S_BITS;
    constexpr int B = 1 << K_STEP;
    constexpr int SHIFT = S_BITS - K_STEP;
    constexpr int N_THREADS = 256;
    constexpr int STATES_PER_THR = (S + N_THREADS - 1) / N_THREADS;

    extern __shared__ uint8_t dyn_smem[];
    uint8_t* s_bp = dyn_smem;

    __shared__ half2 s_lut[4096];
    __shared__ float s_x[2 * D_PAIRS];
    __shared__ float s_h[2 * D_PAIRS];
    __shared__ float s_dp0[S];
    __shared__ float s_dp1[S];
    __shared__ float s_cyc_cost[S];
    __shared__ float s_red[N_THREADS];
    __shared__ int s_best_s;
    __shared__ uint8_t s_best_v[D_PAIRS];
    __shared__ int s_closed;
    __shared__ float s_best_cyc_cost;

    const int tid = threadIdx.x;
    for (int i = tid; i < 4096; i += N_THREADS) s_lut[i] = g_lut_h2[i];
    if (!h_per_row) {
        for (int i = tid; i < 2 * D_PAIRS; i += N_THREADS) s_h[i] = h_diag[i];
    }
    __syncthreads();

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        for (int i = tid; i < 2 * D_PAIRS; i += N_THREADS) {
            s_x[i] = target[(size_t)row * (2 * D_PAIRS) + i];
            if (h_per_row) s_h[i] = h_diag[(size_t)row * (2 * D_PAIRS) + i];
        }
        for (int i = tid; i < S; i += N_THREADS) s_dp0[i] = 0.0f;
        __syncthreads();

        for (int rev = 0; rev < wava_revs; ++rev) {
            if (rev > 0) {
                float my_min = 1e30f;
                for (int i = tid; i < S; i += N_THREADS) {
                    float v = s_dp0[i];
                    if (v < my_min) my_min = v;
                }
                s_red[tid] = my_min;
                __syncthreads();
                for (int st = N_THREADS >> 1; st > 0; st >>= 1) {
                    if (tid < st && s_red[tid + st] < s_red[tid]) s_red[tid] = s_red[tid + st];
                    __syncthreads();
                }
                float mval = s_red[0];
                for (int i = tid; i < S; i += N_THREADS) s_dp0[i] -= mval;
                __syncthreads();
            }

            for (int t = 0; t < D_PAIRS; ++t) {
                const float x0 = s_x[2 * t];
                const float x1 = s_x[2 * t + 1];
                const float h0 = s_h[2 * t];
                const float h1 = s_h[2 * t + 1];
                const float n2hx0 = -2.0f * h0 * x0;
                const float n2hx1 = -2.0f * h1 * x1;
                const float* dp_in = (t & 1) ? s_dp1 : s_dp0;
                float* dp_out      = (t & 1) ? s_dp0 : s_dp1;

                #pragma unroll
                for (int k = 0; k < STATES_PER_THR; ++k) {
                    int s = tid + k * N_THREADS;
                    if (s >= S) break;
                    uint32_t v_sym = (uint32_t)s >> SHIFT;
                    uint32_t base_sp = ((uint32_t)s & ((1u << SHIFT) - 1u)) << K_STEP;
                    uint32_t win_base = (v_sym << S_BITS) | base_sp;
                    uint32_t h = win_base * HYB_HMUL + HYB_HADD;

                    float best_c = 1e30f;
                    uint8_t best_b = 0;
                    for (int b = 0; b < B; ++b) {
                        float2 w = hyb8k_d2_decode_pair(h, s_lut);
                        float c = dp_in[base_sp | (uint32_t)b]
                                + w.x * fmaf(h0, w.x, n2hx0)
                                + w.y * fmaf(h1, w.y, n2hx1);
                        if (c < best_c) { best_c = c; best_b = (uint8_t)b; }
                        h += HYB_HMUL;
                    }
                    dp_out[s] = best_c;
                    s_bp[t * S + s] = best_b;
                }
                __syncthreads();
            }
        }

        // Parallel circular closure check across ALL S states simultaneously (matches hyb_wava_cuda.cu!)
        for (int k = 0; k < STATES_PER_THR; ++k) {
            int s = tid + k * N_THREADS;
            if (s >= S) break;
            int cur = s;
            for (int t = D_PAIRS - 1; t >= 0; --t) {
                uint32_t b = (uint32_t)s_bp[t * S + cur];
                cur = (int)((((uint32_t)cur & ((1u << SHIFT) - 1u)) << K_STEP) | b);
            }
            float cyc_c = 1e30f;
            if (cur == s) {
                int c2 = s;
                float acc = 0.0f;
                for (int t = D_PAIRS - 1; t >= 0; --t) {
                    uint32_t b = (uint32_t)s_bp[t * S + c2];
                    uint32_t v_sym = (uint32_t)c2 >> SHIFT;
                    uint32_t sp = (((uint32_t)c2 & ((1u << SHIFT) - 1u)) << K_STEP) | b;
                    uint32_t win = sp | (v_sym << S_BITS);
                    float2 w = hyb8k_d2_decode_pair(win * HYB_HMUL + HYB_HADD, s_lut);
                    float d0 = w.x - s_x[2 * t], d1 = w.y - s_x[2 * t + 1];
                    acc += s_h[2 * t] * d0 * d0 + s_h[2 * t + 1] * d1 * d1;
                    c2 = (int)sp;
                }
                cyc_c = acc;
            }
            s_cyc_cost[s] = cyc_c;
        }
        __syncthreads();

        if (tid == 0) {
            int best_s = -1;
            float best_v = 1e29f;
            for (int s = 0; s < S; ++s) {
                if (s_cyc_cost[s] < best_v) { best_v = s_cyc_cost[s]; best_s = s; }
            }
            if (best_s >= 0) {
                s_closed = 1;
                s_best_cyc_cost = best_v;
                if (direct_closed_cnt != nullptr) atomicAdd(direct_closed_cnt, 1);
                int cur = best_s;
                for (int t = D_PAIRS - 1; t >= 0; --t) {
                    uint32_t b = (uint32_t)s_bp[t * S + cur];
                    uint32_t v_sym = (uint32_t)cur >> SHIFT;
                    uint32_t sp = (((uint32_t)cur & ((1u << SHIFT) - 1u)) << K_STEP) | b;
                    s_best_v[t] = (uint8_t)v_sym;
                    cur = (int)sp;
                }
            } else {
                s_closed = 0;
                s_best_cyc_cost = 1e30f;
            }
        }
        __syncthreads();

        if (!s_closed) {
            for (int i = tid; i < S; i += N_THREADS) s_cyc_cost[i] = s_dp0[i];
            __syncthreads();
            for (int cand = 0; cand < top_k_fallback; ++cand) {
                if (tid == 0) {
                    int bs = 0; float bv = s_cyc_cost[0];
                    for (int s = 1; s < S; ++s) {
                        if (s_cyc_cost[s] < bv) { bv = s_cyc_cost[s]; bs = s; }
                    }
                    s_best_s = bs;
                    s_cyc_cost[bs] = 1e30f;
                }
                __syncthreads();
                int s0 = s_best_s;
                for (int i = tid; i < S; i += N_THREADS) s_dp0[i] = (i == s0) ? 0.0f : 1e20f;
                __syncthreads();

                for (int t = 0; t < D_PAIRS; ++t) {
                    const float x0 = s_x[2 * t], x1 = s_x[2 * t + 1];
                    const float h0 = s_h[2 * t], h1 = s_h[2 * t + 1];
                    const float n2hx0 = -2.0f * h0 * x0, n2hx1 = -2.0f * h1 * x1;
                    const float* dp_in = (t & 1) ? s_dp1 : s_dp0;
                    float* dp_out      = (t & 1) ? s_dp0 : s_dp1;

                    #pragma unroll
                    for (int k = 0; k < STATES_PER_THR; ++k) {
                        int s = tid + k * N_THREADS;
                        if (s >= S) break;
                        uint32_t v_sym = (uint32_t)s >> SHIFT;
                        uint32_t base_sp = ((uint32_t)s & ((1u << SHIFT) - 1u)) << K_STEP;
                        uint32_t h = ((v_sym << S_BITS) | base_sp) * HYB_HMUL + HYB_HADD;
                        float best_c = 1e20f; uint8_t best_b = 0;
                        for (int b = 0; b < B; ++b) {
                            float prev_c = dp_in[base_sp | (uint32_t)b];
                            if (prev_c < 1e19f) {
                                float2 w = hyb8k_d2_decode_pair(h, s_lut);
                                float c = prev_c + w.x * fmaf(h0, w.x, n2hx0) + w.y * fmaf(h1, w.y, n2hx1);
                                if (c < best_c) { best_c = c; best_b = (uint8_t)b; }
                            }
                            h += HYB_HMUL;
                        }
                        dp_out[s] = best_c;
                        s_bp[t * S + s] = best_b;
                    }
                    __syncthreads();
                }
                if (tid == 0) {
                    float cyc_c = s_dp0[s0];
                    if (cyc_c < s_best_cyc_cost) {
                        s_best_cyc_cost = cyc_c;
                        int cur = s0;
                        for (int t = D_PAIRS - 1; t >= 0; --t) {
                            uint32_t b = (uint32_t)s_bp[t * S + cur];
                            uint32_t v_sym = (uint32_t)cur >> SHIFT;
                            uint32_t sp = (((uint32_t)cur & ((1u << SHIFT) - 1u)) << K_STEP) | b;
                            s_best_v[t] = (uint8_t)v_sym;
                            cur = (int)sp;
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (tid < D_PAIRS) {
            uint32_t win = ((uint32_t)s_best_v[tid]) << S_BITS;
            int rem = S_BITS, pos = tid;
            while (rem > 0) {
                pos = (pos == 0) ? (D_PAIRS - 1) : (pos - 1);
                uint32_t vp = (uint32_t)s_best_v[pos];
                if (rem >= K_STEP) { rem -= K_STEP; win |= (vp << rem); }
                else { win |= (vp >> (K_STEP - rem)); rem = 0; }
            }
            float2 w = hyb8k_d2_decode_pair(win * HYB_HMUL + HYB_HADD, s_lut);
            q_out[(size_t)row * (2 * D_PAIRS) + 2 * tid]     = w.x;
            q_out[(size_t)row * (2 * D_PAIRS) + 2 * tid + 1] = w.y;
            if (v_out != nullptr) v_out[(size_t)row * D_PAIRS + tid] = s_best_v[tid];
        }
        __syncthreads();
    }
}

extern "C" int hyb8k_d2_wava_encode_cuda(
    const float* target, const float* h_diag, const half2* g_lut_h2,
    float* q_out, uint8_t* v_out, int* direct_closed_cnt,
    int N, int d_pairs, int k_step, int s_bits, int top_k_fallback, int h_per_row, int wava_revs,
    cudaStream_t stream
) {
    if (N <= 0) return 0;
    int grid = N < 752 ? N : 752;
    #define LAUNCH8K(DP, KS, SB) do { \
        size_t sm = (size_t)(DP) * (size_t)(1 << (SB)); \
        cudaFuncSetAttribute(hyb8k_d2_wava_kernel<DP, KS, SB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); \
        hyb8k_d2_wava_kernel<DP, KS, SB><<<grid, 256, sm, stream>>>( \
            target, h_diag, g_lut_h2, q_out, v_out, direct_closed_cnt, N, top_k_fallback, h_per_row, wava_revs); \
        return (int)cudaGetLastError(); \
    } while (0)
    if (d_pairs == 64) {
        if (k_step == 3 && s_bits == 10)      LAUNCH8K(64, 3, 10);
        else if (k_step == 4 && s_bits == 10) LAUNCH8K(64, 4, 10);
        else if (k_step == 5 && s_bits == 10) LAUNCH8K(64, 5, 10);
        else if (k_step == 6 && s_bits == 10) LAUNCH8K(64, 6, 10);
        else if (k_step == 7 && s_bits == 9)  LAUNCH8K(64, 7,  9);
        else if (k_step == 8 && s_bits == 8)  LAUNCH8K(64, 8,  8);
    }
    return -1;
}

// =============================================================================
// PART 2: HYB-8K-D2 SM120 Coop-BM128 + M=1 GEMV (8 KiB SMEM, 0 swap ops, 2 CTAs/SM!)
// =============================================================================
__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ uint32_t ptx_shf_r(uint32_t lo, uint32_t hi, uint32_t s) {
    uint32_t out;
    asm volatile("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(s));
    return out;
}
__device__ __forceinline__ void cp_async_16b(uint32_t dst_smem, const void* src_gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_smem), "l"(src_gmem));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_addr));
}
__device__ __forceinline__ void mma_mxf8f6f4_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint32_t e2) {
    uint32_t out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"((uint16_t)e2));
    return out;
}
__device__ __forceinline__ uint32_t fma_f16x2(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t out;
    asm volatile("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ uint32_t unpack_hyb8k_d2(uint32_t win, const uint16_t* __restrict__ s_lut) {
    uint32_t h = win * HYB_HMUL + HYB_HADD;
    uint32_t idx = (h >> 18) & 0xFFFu;
    uint32_t p = (uint32_t)s_lut[idx];
    uint32_t sgn = ((h & 0x40000000u) >> 23) | ((h & 0x80000000u) >> 16);
    return p ^ sgn;
}

template <int K_STEP, int S_BITS>
struct SliceD64 { uint32_t w[5]; };

template <int K_STEP, int S_BITS>
__device__ __forceinline__ SliceD64<K_STEP, S_BITS> load_slice_d64(const uint32_t* __restrict__ row_ptr, int t4) {
    SliceD64<K_STEP, S_BITS> s;
    constexpr int RING_WORDS = 2 * K_STEP;
    constexpr int LANE_BITS = 16 * K_STEP;
    constexpr int NEED_BITS = 15 * K_STEP + (S_BITS + K_STEP);
    constexpr int NEED_U32 = (NEED_BITS + 31) / 32;
    int bit_start = t4 * LANE_BITS;
    int w0 = bit_start >> 5;
    if constexpr ((LANE_BITS & 31) == 0) {
        #pragma unroll
        for (int i = 0; i < NEED_U32; ++i) {
            int idx = w0 + i; if (idx >= RING_WORDS) idx -= RING_WORDS;
            s.w[i] = __ldg(row_ptr + idx);
        }
    } else {
        uint32_t raw[5];
        constexpr int LOAD_U32 = (NEED_BITS + 16 + 31) / 32;
        #pragma unroll
        for (int i = 0; i < LOAD_U32; ++i) {
            int idx = w0 + i; if (idx >= RING_WORDS) idx -= RING_WORDS;
            raw[i] = __ldg(row_ptr + idx);
        }
        bool shift16 = ((bit_start & 16) != 0);
        #pragma unroll
        for (int i = 0; i < NEED_U32; ++i) {
            uint32_t sh = (i + 1 < LOAD_U32) ? ptx_shf_r(raw[i], raw[i + 1], 16u) : (raw[i] >> 16);
            s.w[i] = shift16 ? sh : raw[i];
        }
    }
    return s;
}

template <int K_STEP, int S_BITS, int KS>
__device__ __forceinline__ void decode_4pairs_8k_d2(
    const SliceD64<K_STEP, S_BITS>& s, const uint16_t* __restrict__ s_lut, uint32_t& b0, uint32_t& b1
) {
    constexpr uint32_t WIN_MASK = (1u << (S_BITS + K_STEP)) - 1u;
    auto gp = [&](int p_idx) -> uint32_t {
        int bpos = p_idx * K_STEP;
        int wi = bpos >> 5, sh = bpos & 31;
        uint32_t win = (sh == 0) ? s.w[wi] : ptx_shf_r(s.w[wi], s.w[wi + 1], (uint32_t)sh);
        return unpack_hyb8k_d2(win & WIN_MASK, s_lut);
    };
    b0 = gp(KS * 4 + 0) | (gp(KS * 4 + 1) << 16);
    b1 = gp(KS * 4 + 2) | (gp(KS * 4 + 3) << 16);
}

template <int K_STEP, int S_BITS>
__global__ __launch_bounds__(256, 2) void coop_bm128_hyb8k_d2_kernel(
    const uint8_t* __restrict__ A_e4m3, const uint8_t* __restrict__ A_sfa,
    const uint32_t* __restrict__ W_codes, const half* __restrict__ row_scales,
    const uint16_t* __restrict__ lut1, float* __restrict__ C_out, int M, int N, int K
) {
    constexpr int ROW_WORDS = 2 * K_STEP;
    __shared__ __align__(128) uint8_t s_A[2][128 * 128];
    __shared__ __align__(16)  uint8_t s_sfa[2][128 * 4];
    __shared__ __align__(16)  uint16_t s_lut[4096];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_in_8 = lane >> 2, t4 = lane & 3;
    for (int i = tid; i < 4096; i += 256) s_lut[i] = __ldg(lut1 + i);

    const int bm = blockIdx.y * 128, bn = blockIdx.x * 128;
    const int n_k128 = K >> 7, n_k32 = K >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int m_base = wm * 64, n16_0 = (bn >> 4) + wn * 2, n16_1 = n16_0 + 1;

    auto stage_a = [&](int stg, int k128) {
        uint32_t s_base = smem_u32(s_A[stg]);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx16 = tid + it * 256;
            int r = idx16 >> 3, c16 = idx16 & 7;
            int ks_c = c16 >> 1, c_in_32 = c16 & 1, swz = (r >> 2) & 1;
            int g_row = bm + r;
            uint32_t dst = s_base + (uint32_t)(ks_c * 4096 + r * 32 + ((c_in_32 ^ swz) << 4));
            if (g_row < M) cp_async_16b(dst, A_e4m3 + (size_t)g_row * K + (size_t)k128 * 128 + c16 * 16);
        }
        if (tid < 128) {
            int g_row = bm + tid;
            *(uint32_t*)(&s_sfa[stg][tid * 4]) = (g_row < M)
                ? *(const uint32_t*)(A_sfa + (size_t)g_row * n_k32 + k128 * 4) : 0x7F7F7F7Fu;
        }
        asm volatile("cp.async.commit_group;\n");
    };
    if (n_k128 > 0) stage_a(0, 0);
    __syncthreads();

    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int ld_r_loc = lane & 15, ld_c_hi = lane >> 4;
    const int sfa_m_loc = r_in_8 + ((t4 & 1) << 3);

    for (int k128 = 0; k128 < n_k128; ++k128) {
        int cur = k128 & 1, nxt = cur ^ 1;
        if (k128 + 1 < n_k128) stage_a(nxt, k128 + 1);

        const size_t sb0_off = ((size_t)n16_0 * n_k128 + k128) * (16 * ROW_WORDS);
        const size_t sb1_off = ((size_t)n16_1 * n_k128 + k128) * (16 * ROW_WORDS);
        SliceD64<K_STEP, S_BITS> bsl[4];
        bsl[0] = load_slice_d64<K_STEP, S_BITS>(W_codes + sb0_off + (size_t)r_in_8 * ROW_WORDS, t4);
        bsl[1] = load_slice_d64<K_STEP, S_BITS>(W_codes + sb0_off + (size_t)(r_in_8 + 8) * ROW_WORDS, t4);
        bsl[2] = load_slice_d64<K_STEP, S_BITS>(W_codes + sb1_off + (size_t)r_in_8 * ROW_WORDS, t4);
        bsl[3] = load_slice_d64<K_STEP, S_BITS>(W_codes + sb1_off + (size_t)(r_in_8 + 8) * ROW_WORDS, t4);

        if (k128 + 1 < n_k128) asm volatile("cp.async.wait_group 1;\n");
        else asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        uint32_t sA_cur = smem_u32(s_A[cur]);
        auto run_ks = [&]<int KS>() {
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) decode_4pairs_8k_d2<K_STEP, S_BITS, KS>(bsl[ni], s_lut, b0[ni], b1[ni]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int r_a = m_base + mi * 16 + ld_r_loc;
                int swz = (r_a >> 2) & 1;
                uint32_t a_addr = sA_cur + (uint32_t)(KS * 4096 + r_a * 32 + ((ld_c_hi ^ swz) << 4));
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, a_addr);
                uint32_t sfa = (uint32_t)s_sfa[cur][(m_base + mi * 16 + sfa_m_loc) * 4 + KS];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_mxf8f6f4_m16n8k32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                          a0, a1, a2, a3, b0[ni], b1[ni], sfa, 127u);
                }
            }
        };
        run_ks.template operator()<0>();
        run_ks.template operator()<1>();
        run_ks.template operator()<2>();
        run_ks.template operator()<3>();
        __syncthreads();
    }

    const int n_cols[4] = {n16_0 * 16, n16_0 * 16 + 8, n16_1 * 16, n16_1 * 16 + 8};
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int c0 = n_cols[ni] + t4 * 2, c1 = c0 + 1;
        float sc0 = (c0 < N) ? __half2float(__ldg(row_scales + c0)) : 0.0f;
        float sc1 = (c1 < N) ? __half2float(__ldg(row_scales + c1)) : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int rm0 = bm + m_base + mi * 16 + r_in_8, rm1 = rm0 + 8;
            if (rm0 < M && c1 < N) { C_out[(size_t)rm0 * N + c0] = acc[mi][ni][0] * sc0; C_out[(size_t)rm0 * N + c1] = acc[mi][ni][1] * sc1; }
            if (rm1 < M && c1 < N) { C_out[(size_t)rm1 * N + c0] = acc[mi][ni][2] * sc0; C_out[(size_t)rm1 * N + c1] = acc[mi][ni][3] * sc1; }
        }
    }
}

template <int K_STEP, int S_BITS>
__global__ __launch_bounds__(256, 4) void gemv_m1_hyb8k_d2_kernel(
    const half* __restrict__ X_f16, const uint32_t* __restrict__ W_codes,
    const half* __restrict__ row_scales, const uint16_t* __restrict__ lut1,
    float* __restrict__ Y_out, int N, int K
) {
    constexpr int ROW_WORDS = 2 * K_STEP;
    __shared__ __align__(16) uint16_t s_lut[4096];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row_in_w = lane >> 2, t4 = lane & 3;
    for (int i = tid; i < 4096; i += 256) s_lut[i] = __ldg(lut1 + i);
    __syncthreads();

    const int n_k128 = K >> 7;
    const int g_n16 = blockIdx.x * 4 + (warp >> 1);
    const int row_in_16 = ((warp & 1) << 3) + row_in_w;
    const int g_row = g_n16 * 16 + row_in_16;
    if (g_row >= N) return;

    float sum = 0.0f;
    for (int k128 = 0; k128 < n_k128; ++k128) {
        const size_t sb_off = ((size_t)g_n16 * n_k128 + k128) * (16 * ROW_WORDS);
        SliceD64<K_STEP, S_BITS> sl = load_slice_d64<K_STEP, S_BITS>(W_codes + sb_off + (size_t)row_in_16 * ROW_WORDS, t4);
        uint32_t acc_h2 = 0u;
        auto acc_ks = [&]<int KS>() {
            uint32_t b0, b1;
            decode_4pairs_8k_d2<K_STEP, S_BITS, KS>(sl, s_lut, b0, b1);
            int k_lo = k128 * 128 + KS * 32 + t4 * 4;
            int k_hi = k_lo + 16;
            const uint32_t* x_lo = reinterpret_cast<const uint32_t*>(X_f16 + k_lo);
            const uint32_t* x_hi = reinterpret_cast<const uint32_t*>(X_f16 + k_hi);
            acc_h2 = fma_f16x2(cvt_e4m3x2_to_f16x2(b0 & 0xFFFFu), __ldg(x_lo + 0), acc_h2);
            acc_h2 = fma_f16x2(cvt_e4m3x2_to_f16x2(b0 >> 16),     __ldg(x_lo + 1), acc_h2);
            acc_h2 = fma_f16x2(cvt_e4m3x2_to_f16x2(b1 & 0xFFFFu), __ldg(x_hi + 0), acc_h2);
            acc_h2 = fma_f16x2(cvt_e4m3x2_to_f16x2(b1 >> 16),     __ldg(x_hi + 1), acc_h2);
        };
        acc_ks.template operator()<0>();
        acc_ks.template operator()<1>();
        acc_ks.template operator()<2>();
        acc_ks.template operator()<3>();
        half2 h2 = *reinterpret_cast<half2*>(&acc_h2);
        sum += __half2float(h2.x) + __half2float(h2.y);
    }
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
    if (t4 == 0) Y_out[g_row] = sum * __half2float(__ldg(row_scales + g_row));
}

extern "C" int launch_coop_bm128_hyb8k_d2(
    int k_step, const uint8_t* A_e4m3, const uint8_t* A_sfa, const uint32_t* W_codes,
    const half* row_scales, const uint16_t* lut1, float* C_out, int M, int N, int K, cudaStream_t stream
) {
    dim3 grid((N + 127) / 128, (M + 127) / 128, 1);
    if (k_step == 4)      coop_bm128_hyb8k_d2_kernel<4, 10><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M, N, K);
    else if (k_step == 5) coop_bm128_hyb8k_d2_kernel<5, 10><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M, N, K);
    else if (k_step == 6) coop_bm128_hyb8k_d2_kernel<6, 10><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M, N, K);
    else if (k_step == 8) coop_bm128_hyb8k_d2_kernel<8,  8><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M, N, K);
    else return -1;
    return (int)cudaGetLastError();
}

extern "C" int launch_gemv_m1_hyb8k_d2(
    int k_step, const half* X_f16, const uint32_t* W_codes, const half* row_scales,
    const uint16_t* lut1, float* Y_out, int N, int K, cudaStream_t stream
) {
    dim3 grid((N + 63) / 64, 1, 1);
    if (k_step == 4)      gemv_m1_hyb8k_d2_kernel<4, 10><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K);
    else if (k_step == 5) gemv_m1_hyb8k_d2_kernel<5, 10><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K);
    else if (k_step == 6) gemv_m1_hyb8k_d2_kernel<6, 10><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K);
    else if (k_step == 8) gemv_m1_hyb8k_d2_kernel<8,  8><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K);
    else return -1;
    return (int)cudaGetLastError();
}
