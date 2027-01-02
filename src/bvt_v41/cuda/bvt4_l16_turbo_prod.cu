// SPDX-License-Identifier: Apache-2.0
// BVT v4 Exact L=16 TURBO SM120 WAVA Encoder — CTA-Cooperative Precomputed-Error Fast Production Kernel
// ZERO MATH CHANGE: bit-exact parity (0.0e+00, 0 symbol mismatches) vs bvt4_l16_turbo_prod.cu
// across all rates R150..R400, MODE=0 (P1_4K_D4) & MODE=1 (P1_8K_D2), mode_halo=1 & mode_halo=2.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define HYB_HMUL 0x61C86A4Du
#define HYB_HADD 0x85EBCA6Bu

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint32_t e2) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"((uint16_t)e2));
    return out;
}

__device__ __forceinline__ uint32_t swz_h16(uint32_t idx) {
    return idx ^ ((idx >> 5) & 31u) ^ ((idx >> 10) & 31u);
}

template <int MODE>
__device__ __forceinline__ half2 decode_from_hash_gmem(uint32_t h, const uint16_t* __restrict__ g_lut_u16) {
    uint32_t h2_bits;
    if constexpr (MODE == 1) {
        h2_bits = cvt_e4m3x2_to_f16x2((uint32_t)g_lut_u16[(h >> 18) & 0xFFFu]);
        h2_bits ^= (((h & 0x40000000u) >> 15) | (h & 0x80000000u));
    } else {
        h2_bits = cvt_e4m3x2_to_f16x2((uint32_t)g_lut_u16[(h >> 18) & 0x7FFu]);
        if (h & 0x20000000u) {
            h2_bits = (h2_bits >> 16) | (h2_bits << 16);
        }
        h2_bits ^= (((h & 0x40000000u) >> 15) | (h & 0x80000000u));
    }
    return *reinterpret_cast<half2*>(&h2_bits);
}

template <int MODE, int CTA_THREADS>
__device__ __forceinline__ void build_err_table(
    __half* __restrict__ s_err,
    const uint16_t* __restrict__ g_lut_u16,
    const half2 neg_sh,
    const half2 hx,
    const int tid
) {
    const uint32_t* __restrict__ g_lut_u32 = reinterpret_cast<const uint32_t*>(g_lut_u16);
    half2* __restrict__ s_err_h2 = reinterpret_cast<half2*>(s_err);
    if constexpr (MODE == 1) {
        // Vectorized 2 LUT entries per iteration -> LDG.U32 + 4x STS.U32 (half the SMEM store ops!)
        for (int idx2 = tid; idx2 < 2048; idx2 += CTA_THREADS) {
            uint32_t pair2 = g_lut_u32[idx2];
            uint32_t b0 = cvt_e4m3x2_to_f16x2(pair2 & 0xFFFFu);
            uint32_t b1 = cvt_e4m3x2_to_f16x2(pair2 >> 16);
            uint32_t nb0 = b0 ^ 0x80008000u;
            uint32_t nb1 = b1 ^ 0x80008000u;
            half2 d0_pp = __hfma2(neg_sh, *reinterpret_cast<half2*>(&b0), hx);
            half2 d0_nn = __hfma2(neg_sh, *reinterpret_cast<half2*>(&nb0), hx);
            half2 d1_pp = __hfma2(neg_sh, *reinterpret_cast<half2*>(&b1), hx);
            half2 d1_nn = __hfma2(neg_sh, *reinterpret_cast<half2*>(&nb1), hx);
            d0_pp = __hmul2(d0_pp, d0_pp);
            d0_nn = __hmul2(d0_nn, d0_nn);
            d1_pp = __hmul2(d1_pp, d1_pp);
            d1_nn = __hmul2(d1_nn, d1_nn);
            // Bit-exact match to __hadd(d.x, d.y) packed as half2 for adjacent indices (2*idx2, 2*idx2+1)
            half2 dx_p = __halves2half2(d0_pp.x, d1_pp.x);
            half2 dx_n = __halves2half2(d0_nn.x, d1_nn.x);
            half2 dy_p = __halves2half2(d0_pp.y, d1_pp.y);
            half2 dy_n = __halves2half2(d0_nn.y, d1_nn.y);
            s_err_h2[idx2       ] = __hadd2(dx_p, dy_p);
            s_err_h2[idx2 + 2048] = __hadd2(dx_n, dy_p);
            s_err_h2[idx2 + 4096] = __hadd2(dx_p, dy_n);
            s_err_h2[idx2 + 6144] = __hadd2(dx_n, dy_n);
        }
    } else {
        for (int idx2 = tid; idx2 < 1024; idx2 += CTA_THREADS) {
            uint32_t pair2 = g_lut_u32[idx2];
            uint32_t b0 = cvt_e4m3x2_to_f16x2(pair2 & 0xFFFFu);
            uint32_t b1 = cvt_e4m3x2_to_f16x2(pair2 >> 16);
            // swap = 0
            {
                uint32_t nb0 = b0 ^ 0x80008000u, nb1 = b1 ^ 0x80008000u;
                half2 d0_pp = __hfma2(neg_sh, *reinterpret_cast<half2*>(&b0), hx);
                half2 d0_nn = __hfma2(neg_sh, *reinterpret_cast<half2*>(&nb0), hx);
                half2 d1_pp = __hfma2(neg_sh, *reinterpret_cast<half2*>(&b1), hx);
                half2 d1_nn = __hfma2(neg_sh, *reinterpret_cast<half2*>(&nb1), hx);
                d0_pp = __hmul2(d0_pp, d0_pp); d0_nn = __hmul2(d0_nn, d0_nn);
                d1_pp = __hmul2(d1_pp, d1_pp); d1_nn = __hmul2(d1_nn, d1_nn);
                half2 dx_p = __halves2half2(d0_pp.x, d1_pp.x), dx_n = __halves2half2(d0_nn.x, d1_nn.x);
                half2 dy_p = __halves2half2(d0_pp.y, d1_pp.y), dy_n = __halves2half2(d0_nn.y, d1_nn.y);
                s_err_h2[idx2       ] = __hadd2(dx_p, dy_p);
                s_err_h2[idx2 + 2048] = __hadd2(dx_n, dy_p);
                s_err_h2[idx2 + 4096] = __hadd2(dx_p, dy_n);
                s_err_h2[idx2 + 6144] = __hadd2(dx_n, dy_n);
            }
            // swap = 1 (bit 11 -> +1024 in half2)
            {
                uint32_t s0 = (b0 >> 16) | (b0 << 16), s1 = (b1 >> 16) | (b1 << 16);
                uint32_t ns0 = s0 ^ 0x80008000u, ns1 = s1 ^ 0x80008000u;
                half2 d0_pp = __hfma2(neg_sh, *reinterpret_cast<half2*>(&s0), hx);
                half2 d0_nn = __hfma2(neg_sh, *reinterpret_cast<half2*>(&ns0), hx);
                half2 d1_pp = __hfma2(neg_sh, *reinterpret_cast<half2*>(&s1), hx);
                half2 d1_nn = __hfma2(neg_sh, *reinterpret_cast<half2*>(&ns1), hx);
                d0_pp = __hmul2(d0_pp, d0_pp); d0_nn = __hmul2(d0_nn, d0_nn);
                d1_pp = __hmul2(d1_pp, d1_pp); d1_nn = __hmul2(d1_nn, d1_nn);
                half2 dx_p = __halves2half2(d0_pp.x, d1_pp.x), dx_n = __halves2half2(d0_nn.x, d1_nn.x);
                half2 dy_p = __halves2half2(d0_pp.y, d1_pp.y), dy_n = __halves2half2(d0_nn.y, d1_nn.y);
                s_err_h2[idx2 + 1024] = __hadd2(dx_p, dy_p);
                s_err_h2[idx2 + 3072] = __hadd2(dx_n, dy_p);
                s_err_h2[idx2 + 5120] = __hadd2(dx_p, dy_n);
                s_err_h2[idx2 + 7168] = __hadd2(dx_n, dy_n);
            }
        }
    }
}

template <int MODE, int K_STEP, int S_BITS, int CTA_THREADS, bool WRITE_BP, bool KEEP_BP_IDX>
__device__ __forceinline__ void dp_step_cta(
    const __half* __restrict__ dp_cur,
    __half* __restrict__ dp_nxt,
    __half* __restrict__ s_err,
    const uint16_t* __restrict__ g_lut_u16,
    uint8_t* __restrict__ bp_step,
    __half* __restrict__ s_red_h,
    const half2 neg_sh,
    const half2 hx,
    const int tid,
    const bool pinned_mode
) {
    constexpr int S = 1 << S_BITS;
    constexpr int B = 1 << K_STEP;
    constexpr int S_MASK = S - 1;
    constexpr uint32_t WIN_MASK = (1u << (S_BITS + K_STEP)) - 1u;
    constexpr int WARPS = CTA_THREADS >> 5;
    constexpr bool NO_BASE_SP = (K_STEP >= S_BITS);

    build_err_table<MODE, CTA_THREADS>(s_err, g_lut_u16, neg_sh, hx, tid);
    __syncthreads();

    constexpr int T_STRIDE = (((CTA_THREADS << K_STEP) & S_MASK) == 0) ? CTA_THREADS : (S >> K_STEP);
    constexpr int TILE_K = (S >= 4 * T_STRIDE) ? 4 : ((S >= 2 * T_STRIDE) ? 2 : 1);
    constexpr uint32_t H_STRIDE = (uint32_t)((T_STRIDE << K_STEP) & WIN_MASK) * HYB_HMUL;
    constexpr uint32_t H_STRIDE2 = H_STRIDE * 2u;
    constexpr uint32_t H_STRIDE3 = H_STRIDE * 3u;
    constexpr uint32_t INIT_KEY = (0x7B53u << 16);

    __half lane_min = __float2half(60000.0f);

    if constexpr (TILE_K == 4 && T_STRIDE == CTA_THREADS) {
        for (int blk = 0; blk < S; blk += 4 * CTA_THREADS) {
            const int s0 = blk + tid;
            const uint32_t base_win0 = ((uint32_t)s0 << K_STEP);
            const uint32_t base_sp   = base_win0 & (uint32_t)S_MASK;
            uint32_t h0_cur = (base_win0 & WIN_MASK) * HYB_HMUL + HYB_HADD;

            if constexpr (KEEP_BP_IDX) {
                uint32_t bk0 = INIT_KEY, bk1 = INIT_KEY, bk2 = INIT_KEY, bk3 = INIT_KEY;
                #pragma unroll 4
                for (uint32_t pidx = 0; pidx < (uint32_t)B; ++pidx) {
                    const half2 prev_c2 = __half2half2(NO_BASE_SP ? dp_cur[pidx] : dp_cur[swz_h16(base_sp | pidx)]);
                    const uint32_t h0 = h0_cur;
                    const uint32_t h1 = h0 + H_STRIDE;
                    const uint32_t h2 = h0 + H_STRIDE2;
                    const uint32_t h3 = h0 + H_STRIDE3;
                    h0_cur += HYB_HMUL;

                    half2 e01 = __halves2half2(s_err[h0 >> 18], s_err[h1 >> 18]);
                    half2 e23 = __halves2half2(s_err[h2 >> 18], s_err[h3 >> 18]);
                    half2 c01 = __hadd2(prev_c2, e01);
                    half2 c23 = __hadd2(prev_c2, e23);
                    uint32_t u01 = *reinterpret_cast<uint32_t*>(&c01);
                    uint32_t u23 = *reinterpret_cast<uint32_t*>(&c23);

                    bk0 = min(bk0, __byte_perm(u01, pidx, 0x1054));
                    bk1 = min(bk1, __byte_perm(u01, pidx, 0x3254));
                    bk2 = min(bk2, __byte_perm(u23, pidx, 0x1054));
                    bk3 = min(bk3, __byte_perm(u23, pidx, 0x3254));
                }
                __half bc0 = __ushort_as_half((uint16_t)(bk0 >> 16));
                __half bc1 = __ushort_as_half((uint16_t)(bk1 >> 16));
                __half bc2 = __ushort_as_half((uint16_t)(bk2 >> 16));
                __half bc3 = __ushort_as_half((uint16_t)(bk3 >> 16));
                dp_nxt[swz_h16((uint32_t)(s0                  ))] = bc0;
                dp_nxt[swz_h16((uint32_t)(s0 +     CTA_THREADS))] = bc1;
                dp_nxt[swz_h16((uint32_t)(s0 + 2 * CTA_THREADS))] = bc2;
                dp_nxt[swz_h16((uint32_t)(s0 + 3 * CTA_THREADS))] = bc3;
                if constexpr (WRITE_BP) {
                    bp_step[s0                  ] = (uint8_t)(bk0 & 0xFFu);
                    bp_step[s0 +     CTA_THREADS] = (uint8_t)(bk1 & 0xFFu);
                    bp_step[s0 + 2 * CTA_THREADS] = (uint8_t)(bk2 & 0xFFu);
                    bp_step[s0 + 3 * CTA_THREADS] = (uint8_t)(bk3 & 0xFFu);
                }
                lane_min = __hmin(lane_min, __hmin(__hmin(bc0, bc1), __hmin(bc2, bc3)));
            } else {
                half2 bc01 = __half2half2(__float2half(60000.0f));
                half2 bc23 = __half2half2(__float2half(60000.0f));
                #pragma unroll 4
                for (uint32_t pidx = 0; pidx < (uint32_t)B; ++pidx) {
                    const half2 prev_c2 = __half2half2(NO_BASE_SP ? dp_cur[pidx] : dp_cur[swz_h16(base_sp | pidx)]);
                    const uint32_t h0 = h0_cur;
                    const uint32_t h1 = h0 + H_STRIDE;
                    const uint32_t h2 = h0 + H_STRIDE2;
                    const uint32_t h3 = h0 + H_STRIDE3;
                    h0_cur += HYB_HMUL;
                    half2 e01 = __halves2half2(s_err[h0 >> 18], s_err[h1 >> 18]);
                    half2 e23 = __halves2half2(s_err[h2 >> 18], s_err[h3 >> 18]);
                    bc01 = __hmin2(bc01, __hadd2(prev_c2, e01));
                    bc23 = __hmin2(bc23, __hadd2(prev_c2, e23));
                }
                dp_nxt[swz_h16((uint32_t)(s0                  ))] = bc01.x;
                dp_nxt[swz_h16((uint32_t)(s0 +     CTA_THREADS))] = bc01.y;
                dp_nxt[swz_h16((uint32_t)(s0 + 2 * CTA_THREADS))] = bc23.x;
                dp_nxt[swz_h16((uint32_t)(s0 + 3 * CTA_THREADS))] = bc23.y;
                half2 m = __hmin2(bc01, bc23);
                lane_min = __hmin(lane_min, __hmin(m.x, m.y));
            }
        }
    } else if constexpr (TILE_K == 2 && T_STRIDE == CTA_THREADS) {
        for (int blk = 0; blk < S; blk += 2 * CTA_THREADS) {
            const int s0 = blk + tid;
            const uint32_t base_win0 = ((uint32_t)s0 << K_STEP);
            const uint32_t base_sp   = base_win0 & (uint32_t)S_MASK;
            uint32_t h0_cur = (base_win0 & WIN_MASK) * HYB_HMUL + HYB_HADD;

            if constexpr (KEEP_BP_IDX) {
                uint32_t bk0 = INIT_KEY, bk1 = INIT_KEY;
                if constexpr (NO_BASE_SP) {
                    const half2* __restrict__ dp_cur_h2 = reinterpret_cast<const half2*>(dp_cur);
                    #pragma unroll 4
                    for (uint32_t p2 = 0; p2 < (uint32_t)(B >> 1); ++p2) {
                        const half2 pv = dp_cur_h2[p2];
                        const uint32_t pidx0 = p2 << 1;
                        const uint32_t pidx1 = pidx0 | 1u;
                        const uint32_t h0a = h0_cur;
                        const uint32_t h1a = h0a + H_STRIDE;
                        const uint32_t h0b = h0a + HYB_HMUL;
                        const uint32_t h1b = h1a + HYB_HMUL;
                        h0_cur += 2u * HYB_HMUL;
                        half2 c01a = __hadd2(__low2half2(pv), __halves2half2(s_err[h0a >> 18], s_err[h1a >> 18]));
                        half2 c01b = __hadd2(__high2half2(pv), __halves2half2(s_err[h0b >> 18], s_err[h1b >> 18]));
                        uint32_t u01a = *reinterpret_cast<uint32_t*>(&c01a);
                        uint32_t u01b = *reinterpret_cast<uint32_t*>(&c01b);
                        bk0 = min(bk0, __byte_perm(u01a, pidx0, 0x1054));
                        bk1 = min(bk1, __byte_perm(u01a, pidx0, 0x3254));
                        bk0 = min(bk0, __byte_perm(u01b, pidx1, 0x1054));
                        bk1 = min(bk1, __byte_perm(u01b, pidx1, 0x3254));
                    }
                } else {
                    #pragma unroll 2
                    for (uint32_t pidx = 0; pidx < (uint32_t)B; ++pidx) {
                        const half2 prev_c2 = __half2half2(dp_cur[swz_h16(base_sp | pidx)]);
                        const uint32_t h0 = h0_cur;
                        const uint32_t h1 = h0 + H_STRIDE;
                        h0_cur += HYB_HMUL;
                        half2 e01 = __halves2half2(s_err[h0 >> 18], s_err[h1 >> 18]);
                        half2 c01 = __hadd2(prev_c2, e01);
                        uint32_t u01 = *reinterpret_cast<uint32_t*>(&c01);
                        bk0 = min(bk0, __byte_perm(u01, pidx, 0x1054));
                        bk1 = min(bk1, __byte_perm(u01, pidx, 0x3254));
                    }
                }
                __half bc0 = __ushort_as_half((uint16_t)(bk0 >> 16));
                __half bc1 = __ushort_as_half((uint16_t)(bk1 >> 16));
                if constexpr (NO_BASE_SP) {
                    dp_nxt[s0              ] = bc0;
                    dp_nxt[s0 + CTA_THREADS] = bc1;
                } else {
                    dp_nxt[swz_h16((uint32_t)(s0              ))] = bc0;
                    dp_nxt[swz_h16((uint32_t)(s0 + CTA_THREADS))] = bc1;
                }
                if constexpr (WRITE_BP) {
                    bp_step[s0              ] = (uint8_t)(bk0 & 0xFFu);
                    bp_step[s0 + CTA_THREADS] = (uint8_t)(bk1 & 0xFFu);
                }
                lane_min = __hmin(lane_min, __hmin(bc0, bc1));
            } else {
                half2 bc01 = __half2half2(__float2half(60000.0f));
                #pragma unroll 2
                for (uint32_t pidx = 0; pidx < (uint32_t)B; ++pidx) {
                    const half2 prev_c2 = __half2half2(NO_BASE_SP ? dp_cur[pidx] : dp_cur[swz_h16(base_sp | pidx)]);
                    const uint32_t h0 = h0_cur;
                    const uint32_t h1 = h0 + H_STRIDE;
                    h0_cur += HYB_HMUL;
                    half2 e01 = __halves2half2(s_err[h0 >> 18], s_err[h1 >> 18]);
                    bc01 = __hmin2(bc01, __hadd2(prev_c2, e01));
                }
                if constexpr (NO_BASE_SP) {
                    dp_nxt[s0              ] = bc01.x;
                    dp_nxt[s0 + CTA_THREADS] = bc01.y;
                } else {
                    dp_nxt[swz_h16((uint32_t)(s0              ))] = bc01.x;
                    dp_nxt[swz_h16((uint32_t)(s0 + CTA_THREADS))] = bc01.y;
                }
                lane_min = __hmin(lane_min, __hmin(bc01.x, bc01.y));
            }
        }
    } else {
        for (int s_next = tid; s_next < S; s_next += CTA_THREADS) {
            const uint32_t base_win = ((uint32_t)s_next << K_STEP);
            const uint32_t base_sp  = base_win & (uint32_t)S_MASK;
            uint32_t h_cur = (base_win & WIN_MASK) * HYB_HMUL + HYB_HADD;
            if constexpr (KEEP_BP_IDX) {
                uint32_t bk = INIT_KEY;
                #pragma unroll 4
                for (uint32_t pidx = 0; pidx < (uint32_t)B; ++pidx) {
                    __half c = __hadd(dp_cur[swz_h16(base_sp | pidx)], s_err[h_cur >> 18]);
                    h_cur += HYB_HMUL;
                    bk = min(bk, ((uint32_t)__half_as_ushort(c) << 16) | pidx);
                }
                __half bc = __ushort_as_half((uint16_t)(bk >> 16));
                dp_nxt[swz_h16((uint32_t)s_next)] = bc;
                if constexpr (WRITE_BP) bp_step[s_next] = (uint8_t)(bk & 0xFFu);
                lane_min = __hmin(lane_min, bc);
            } else {
                __half bc = __float2half(60000.0f);
                #pragma unroll 4
                for (uint32_t pidx = 0; pidx < (uint32_t)B; ++pidx) {
                    __half c = __hadd(dp_cur[swz_h16(base_sp | pidx)], s_err[h_cur >> 18]);
                    h_cur += HYB_HMUL;
                    bc = __hmin(bc, c);
                }
                dp_nxt[swz_h16((uint32_t)s_next)] = bc;
                lane_min = __hmin(lane_min, bc);
            }
        }
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lane_min = __hmin(lane_min, __shfl_xor_sync(0xFFFFFFFFu, lane_min, off));
    }
    if (lane == 0) s_red_h[warp] = lane_min;
    __syncthreads();
    if (warp == 0) {
        __half m = (lane < WARPS) ? s_red_h[lane] : __float2half(60000.0f);
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m = __hmin(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        }
        if (lane == 0) s_red_h[0] = m;
    }
    __syncthreads();
    const __half cta_min = s_red_h[0];

    if (pinned_mode) {
        const __half thresh = __float2half(25000.0f);
        for (int s = tid; s < S; s += CTA_THREADS) {
            uint32_t si = NO_BASE_SP ? (uint32_t)s : swz_h16((uint32_t)s);
            __half v = dp_nxt[si];
            if (__hlt(v, thresh)) dp_nxt[si] = __hsub(v, cta_min);
        }
    } else {
        for (int s = tid; s < S; s += CTA_THREADS) {
            uint32_t si = NO_BASE_SP ? (uint32_t)s : swz_h16((uint32_t)s);
            dp_nxt[si] = __hsub(dp_nxt[si], cta_min);
        }
    }
    __syncthreads();
}

template <int MODE, int K_STEP, int S_BITS, int CTA_THREADS, int MIN_BLOCKS>
__global__ __launch_bounds__(CTA_THREADS, MIN_BLOCKS)
void bvt4_l16_turbo_fast_kernel(
    const float* __restrict__ target,
    const float* __restrict__ h_diag,
    const uint16_t* __restrict__ g_lut_u16,
    uint8_t* __restrict__ g_bp_scratch,
    float* __restrict__ q_out,
    uint8_t* __restrict__ v_out,
    int* __restrict__ direct_closed_cnt,
    int N,
    int h_per_row,
    int mode_fast_pin,
    float lut_rms
) {
    constexpr int D_PAIRS = 64;
    constexpr int S = 1 << S_BITS;
    constexpr int S_MASK = S - 1;
    constexpr int SHIFT_HI = S_BITS - K_STEP;
    constexpr uint32_t WIN_MASK = (1u << (S_BITS + K_STEP)) - 1u;
    constexpr int WARPS = CTA_THREADS >> 5;
    constexpr bool NO_BASE_SP = (K_STEP >= S_BITS);

    extern __shared__ uint8_t smem_raw[];
    __half* s_err = reinterpret_cast<__half*>(smem_raw);
    __half* s_dp0 = s_err + 16384;
    __half* s_dp1 = s_dp0 + S;
    half2* s_neg_sh = reinterpret_cast<half2*>(s_dp1 + S);
    half2* s_hx = s_neg_sh + 64;
    float* s_red_f = reinterpret_cast<float*>(s_hx + 64);
    int* s_red_i = reinterpret_cast<int*>(s_red_f + 16);
    __half* s_red_h = reinterpret_cast<__half*>(s_red_i + 16);
    uint8_t* s_best_v = reinterpret_cast<uint8_t*>(s_red_h + 16);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    uint8_t* my_bp = g_bp_scratch + (size_t)blockIdx.x * D_PAIRS * S;
    const float inv_rms = 1.0f / lut_rms;

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        const float* t_row = target + (size_t)row * 128;
        const float* h_row = h_per_row ? (h_diag + (size_t)row * 128) : h_diag;

        float h_max = 1e-12f;
        for (int i = tid; i < 128; i += CTA_THREADS) {
            float hv = h_row[i];
            if (hv > h_max) h_max = hv;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float oh = __shfl_xor_sync(0xFFFFFFFFu, h_max, off);
            if (oh > h_max) h_max = oh;
        }
        if (lane == 0) s_red_f[warp] = h_max;
        __syncthreads();
        if (warp == 0) {
            float hm = (lane < WARPS) ? s_red_f[lane] : 1e-12f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float oh = __shfl_xor_sync(0xFFFFFFFFu, hm, off);
                if (oh > hm) hm = oh;
            }
            if (lane == 0) s_red_f[0] = hm;
        }
        __syncthreads();
        const float sqrt_h_scale = rsqrtf(s_red_f[0]) * inv_rms;

        if (tid < D_PAIRS) {
            float sh0 = sqrtf(h_row[2 * tid]) * sqrt_h_scale;
            float sh1 = sqrtf(h_row[2 * tid + 1]) * sqrt_h_scale;
            s_neg_sh[tid] = __floats2half2_rn(-sh0, -sh1);
            s_hx[tid] = __floats2half2_rn(t_row[2 * tid] * lut_rms * sh0, t_row[2 * tid + 1] * lut_rms * sh1);
        }

        __half* dp_cur = s_dp0;
        __half* dp_nxt = s_dp1;
        for (int s = tid; s < S; s += CTA_THREADS) dp_cur[NO_BASE_SP ? (uint32_t)s : swz_h16((uint32_t)s)] = __float2half(0.0f);
        __syncthreads();

        if (mode_fast_pin) {
            constexpr int HALF_W = 16;
            for (int st = 0; st < HALF_W; ++st) {
                int p = (D_PAIRS - HALF_W + st) & 63;
                dp_step_cta<MODE, K_STEP, S_BITS, CTA_THREADS, false, false>(
                    dp_cur, dp_nxt, s_err, g_lut_u16, nullptr, s_red_h,
                    s_neg_sh[p], s_hx[p], tid, false
                );
                __half* tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
            }
            for (int st = 0; st < HALF_W; ++st) {
                int p = st;
                dp_step_cta<MODE, K_STEP, S_BITS, CTA_THREADS, true, true>(
                    dp_cur, dp_nxt, s_err, g_lut_u16, my_bp + (size_t)st * S, s_red_h,
                    s_neg_sh[p], s_hx[p], tid, false
                );
                __half* tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
            }
            float best_val = 60000.0f;
            int best_s11 = 0;
            for (int s = tid; s < S; s += CTA_THREADS) {
                float v = __half2float(dp_cur[NO_BASE_SP ? (uint32_t)s : swz_h16((uint32_t)s)]);
                if (v < best_val) { best_val = v; best_s11 = s; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, off);
                int os = __shfl_xor_sync(0xFFFFFFFFu, best_s11, off);
                if (ov < best_val || (ov == best_val && os < best_s11)) { best_val = ov; best_s11 = os; }
            }
            if (lane == 0) { s_red_f[warp] = best_val; s_red_i[warp] = best_s11; }
            __syncthreads();
            if (tid == 0) {
                float bv = s_red_f[0]; int bs = s_red_i[0];
                for (int w = 1; w < WARPS; ++w) {
                    if (s_red_f[w] < bv || (s_red_f[w] == bv && s_red_i[w] < bs)) { bv = s_red_f[w]; bs = s_red_i[w]; }
                }
                int s = bs;
                for (int k = HALF_W - 1; k >= 0; --k) {
                    uint8_t pidx = my_bp[(size_t)k * S + s];
                    s = ((s << K_STEP) & S_MASK) | (int)pidx;
                }
                s_red_i[0] = s;
            }
            __syncthreads();
            const int s_anchor = s_red_i[0];
            for (int s = tid; s < S; s += CTA_THREADS) dp_cur[NO_BASE_SP ? (uint32_t)s : swz_h16((uint32_t)s)] = __float2half((s == s_anchor) ? 0.0f : 30000.0f);
            __syncthreads();
            for (int p = 0; p < D_PAIRS; ++p) {
                dp_step_cta<MODE, K_STEP, S_BITS, CTA_THREADS, true, true>(
                    dp_cur, dp_nxt, s_err, g_lut_u16, my_bp + (size_t)p * S, s_red_h,
                    s_neg_sh[p], s_hx[p], tid, true
                );
                __half* tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
            }
            if (tid == 0) {
                int s = s_anchor;
                for (int p = D_PAIRS - 1; p >= 0; --p) {
                    uint8_t pidx = my_bp[(size_t)p * S + s];
                    s_best_v[p] = (uint8_t)(s >> SHIFT_HI);
                    s = ((s << K_STEP) & S_MASK) | (int)pidx;
                }
                if (direct_closed_cnt) atomicAdd(direct_closed_cnt, 1);
            }
            __syncthreads();
        } else {
            for (int st = 0; st < 16; ++st) {
                int p = (D_PAIRS - 16 + st) & 63;
                dp_step_cta<MODE, K_STEP, S_BITS, CTA_THREADS, false, false>(
                    dp_cur, dp_nxt, s_err, g_lut_u16, nullptr, s_red_h,
                    s_neg_sh[p], s_hx[p], tid, false
                );
                __half* tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
            }
            for (int p = 0; p < D_PAIRS; ++p) {
                dp_step_cta<MODE, K_STEP, S_BITS, CTA_THREADS, true, true>(
                    dp_cur, dp_nxt, s_err, g_lut_u16, my_bp + (size_t)p * S, s_red_h,
                    s_neg_sh[p], s_hx[p], tid, false
                );
                __half* tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
            }
            float best_val = 60000.0f;
            int best_s = 0;
            for (int s = tid; s < S; s += CTA_THREADS) {
                float v = __half2float(dp_cur[NO_BASE_SP ? (uint32_t)s : swz_h16((uint32_t)s)]);
                if (v < best_val) { best_val = v; best_s = s; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, off);
                int os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
                if (ov < best_val || (ov == best_val && os < best_s)) { best_val = ov; best_s = os; }
            }
            if (lane == 0) { s_red_f[warp] = best_val; s_red_i[warp] = best_s; }
            __syncthreads();
            if (tid == 0) {
                float bv = s_red_f[0]; int bs = s_red_i[0];
                for (int w = 1; w < WARPS; ++w) {
                    if (s_red_f[w] < bv || (s_red_f[w] == bv && s_red_i[w] < bs)) { bv = s_red_f[w]; bs = s_red_i[w]; }
                }
                int s = bs;
                for (int p = D_PAIRS - 1; p >= 0; --p) {
                    uint8_t pidx = my_bp[(size_t)p * S + s];
                    s_best_v[p] = (uint8_t)(s >> SHIFT_HI);
                    s = ((s << K_STEP) & S_MASK) | (int)pidx;
                }
                int closed = (s == bs) ? 1 : 0;
                if (closed && direct_closed_cnt) atomicAdd(direct_closed_cnt, 1);
                int s_anchor = 0;
                if (!closed) {
                    uint32_t st_acc = 0u;
                    for (int k = 0; k < 8; ++k) {
                        int pp = (32 - 8 + k) & 63;
                        st_acc = (st_acc >> K_STEP) | ((uint32_t)s_best_v[pp] << SHIFT_HI);
                    }
                    s_anchor = (int)(st_acc & (uint32_t)S_MASK);
                }
                s_red_i[0] = closed;
                s_red_i[1] = s_anchor;
            }
            __syncthreads();
            if (!s_red_i[0]) {
                const int s_anchor = s_red_i[1];
                for (int s = tid; s < S; s += CTA_THREADS) dp_cur[NO_BASE_SP ? (uint32_t)s : swz_h16((uint32_t)s)] = __float2half((s == s_anchor) ? 0.0f : 30000.0f);
                __syncthreads();
                for (int st = 0; st < D_PAIRS; ++st) {
                    int p = (32 + st) & 63;
                    dp_step_cta<MODE, K_STEP, S_BITS, CTA_THREADS, true, true>(
                        dp_cur, dp_nxt, s_err, g_lut_u16, my_bp + (size_t)p * S, s_red_h,
                        s_neg_sh[p], s_hx[p], tid, true
                    );
                    __half* tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
                }
                if (tid == 0) {
                    int s = s_anchor;
                    for (int st = D_PAIRS - 1; st >= 0; --st) {
                        int p = (32 + st) & 63;
                        uint8_t pidx = my_bp[(size_t)p * S + s];
                        s_best_v[p] = (uint8_t)(s >> SHIFT_HI);
                        s = ((s << K_STEP) & S_MASK) | (int)pidx;
                    }
                }
                __syncthreads();
            }
        }

        if (tid < D_PAIRS) {
            int p = tid;
            uint32_t st_acc = 0u;
            for (int k = 0; k < 8; ++k) {
                int pp = (p - 8 + k) & 63;
                st_acc = (st_acc >> K_STEP) | ((uint32_t)s_best_v[pp] << SHIFT_HI);
            }
            uint32_t win = (st_acc & (uint32_t)S_MASK) | ((uint32_t)s_best_v[p] << S_BITS);
            uint32_t h = (win & WIN_MASK) * HYB_HMUL + HYB_HADD;
            half2 w = decode_from_hash_gmem<MODE>(h, g_lut_u16);
            float2 wf = __half22float2(w);
            q_out[(size_t)row * 128 + 2 * p]     = wf.x * inv_rms;
            q_out[(size_t)row * 128 + 2 * p + 1] = wf.y * inv_rms;
            if (v_out != nullptr) v_out[(size_t)row * 64 + p] = s_best_v[p];
        }
        __syncthreads();
    }
}

extern "C" int bvt4_ultra_encode_cuda(
    int mode, int k_step, int s_bits,
    const float* target, const float* h_diag, const uint16_t* g_lut_u16, uint8_t* g_bp_scratch,
    float* q_out, uint8_t* v_out, int* direct_closed_cnt,
    int N, int grid_ctas, int h_per_row, int mode_halo, int top_k_fallback, float lut_rms, cudaStream_t stream
) {
    int mode_fast_pin = (mode_halo == 2) ? 1 : 0;
    #define LAUNCH_FAST(M, KS, SB, TH, MB, GMULT) do { \
        constexpr size_t ERR_B = 16384 * 2; \
        constexpr size_t DP_B  = (size_t)2 * (1u << (SB)) * 2; \
        constexpr size_t SMEM  = ERR_B + DP_B + 768; \
        if (SMEM > 49152) cudaFuncSetAttribute(bvt4_l16_turbo_fast_kernel<M, KS, SB, TH, MB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM); \
        int target_g = (grid_ctas > 0) ? (grid_ctas * (GMULT)) : N; \
        int g = (target_g < N) ? target_g : N; \
        bvt4_l16_turbo_fast_kernel<M, KS, SB, TH, MB><<<g, TH, SMEM, stream>>>( \
            target, h_diag, g_lut_u16, g_bp_scratch, q_out, v_out, direct_closed_cnt, \
            N, h_per_row, mode_fast_pin, lut_rms); \
        return (cudaGetLastError() == cudaSuccess) ? 0 : -1; \
    } while (0)
    #define DISPATCH_FAST(M) do { \
        if (k_step == 3 && s_bits == 11)      LAUNCH_FAST(M, 3, 11, 256, 2, 2); \
        else if (k_step == 4 && s_bits == 11) LAUNCH_FAST(M, 4, 11, 256, 2, 2); \
        else if (k_step == 5 && s_bits == 11) LAUNCH_FAST(M, 5, 11, 256, 2, 2); \
        else if (k_step == 5 && s_bits == 10) LAUNCH_FAST(M, 5, 10, 256, 2, 2); \
        else if (k_step == 6 && s_bits == 10) LAUNCH_FAST(M, 6, 10, 256, 2, 2); \
        else if (k_step == 7 && s_bits == 9)  LAUNCH_FAST(M, 7,  9, 128, 2, 2); \
        else if (k_step == 8 && s_bits == 8)  LAUNCH_FAST(M, 8,  8, 128, 3, 3); \
        else return -2; \
    } while (0)
    if (mode == 1) DISPATCH_FAST(1);
    else if (mode == 0) DISPATCH_FAST(0);
    return -3;
}
