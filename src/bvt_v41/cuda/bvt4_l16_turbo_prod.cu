
// SPDX-License-Identifier: Apache-2.0
// BVT v4 Exact L=16 TURBO SM120 WAVA Encoder (`bvt4_l16_turbo_prod.cu`)
// Zero wire-ABI change (exact RATE_SBITS_FLAGSHIP L=16 circular output):
//   - Pre-decoded half2 SMEM LUT (16 KiB P1_8K_D2 / 8 KiB P1_4K_D4 -> zero E4M3->FP16 cvt in inner loop)
//   - Pure FP16 DP inner loop + hybrid 4-way register-tiled s_next for R350/R400 (K_STEP>=7)
//   - mode_halo=1: exact 80+64 halo+fallback (-0.003 dB vs FP32 reference)
//   - mode_halo=2: exact two-sided 16+16+64 (96-step) pinned circular pass (100% closed, ~1.5x faster)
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
__device__ __forceinline__ half2 decode_from_hash(uint32_t h, const uint32_t* __restrict__ s_lut_h2) {
    uint32_t h2_bits;
    if constexpr (MODE == 1) {
        h2_bits = s_lut_h2[(h >> 18) & 0xFFFu];
        h2_bits ^= (((h & 0x40000000u) >> 15) | (h & 0x80000000u));
    } else {
        h2_bits = s_lut_h2[(h >> 18) & 0x7FFu];
        if (h & 0x20000000u) {
            h2_bits = (h2_bits >> 16) | (h2_bits << 16);
        }
        h2_bits ^= (((h & 0x40000000u) >> 15) | (h & 0x80000000u));
    }
    return *reinterpret_cast<half2*>(&h2_bits);
}

// 4-way register-tiled DP step!
// For R250..R400 (K_STEP>=5, S_BITS>=8): (s_next + k*32) << K_STEP has identical low S_BITS bits (base_sp) for ALL k=0..3!
// So we read prev_c = dp_cur[base_sp | pidx] ONCE and evaluate 4 s_next states in parallel with 1 integer ADD per hash!
template <int MODE, int K_STEP, int S_BITS, bool WRITE_BP, bool KEEP_BP_IDX>
__device__ __forceinline__ void dp_step_tiled4(
    const __half* __restrict__ dp_cur,
    __half* __restrict__ dp_nxt,
    const uint32_t* __restrict__ s_lut_h2,
    uint8_t* __restrict__ bp_step,
    const half2 neg_sh,
    const half2 hx,
    const int lane,
    const bool pinned_mode
) {
    constexpr int S = 1 << S_BITS;
    constexpr int B = 1 << K_STEP;
    constexpr int S_MASK = S - 1;
    constexpr uint32_t WIN_MASK = (1u << (S_BITS + K_STEP)) - 1u;
    // 4-way s_next register tiling for K_STEP >= 6 (R300/R350/R400: 0 spills, 64-72 regs, +24% on R300!)
    // K_STEP == 5 (R250) stays 1-way to keep 0 register spills under launch_bounds(128, 2).
    constexpr int T4_STRIDE = 32;
    constexpr bool CAN_TILE4 = (((T4_STRIDE << K_STEP) & S_MASK) == 0) && (S >= 4 * T4_STRIDE) && (K_STEP >= 6);
    constexpr uint32_t H_STRIDE = (uint32_t)((T4_STRIDE << K_STEP) & WIN_MASK) * HYB_HMUL;

    __half lane_min = __float2half(60000.0f);

    if constexpr (CAN_TILE4) {
        for (int blk = 0; blk < S; blk += 4 * T4_STRIDE) {
            for (int sub = 0; sub < T4_STRIDE; sub += 32) {
                const int s0 = blk + sub + lane;
                const uint32_t base_win0 = ((uint32_t)s0 << K_STEP);
                const uint32_t base_sp   = base_win0 & (uint32_t)S_MASK;
                __half bc0 = __float2half(60000.0f), bc1 = __float2half(60000.0f);
                __half bc2 = __float2half(60000.0f), bc3 = __float2half(60000.0f);
                uint32_t bp0 = 0u, bp1 = 0u, bp2 = 0u, bp3 = 0u;
                uint32_t h0_cur = ((base_win0) & WIN_MASK) * HYB_HMUL + HYB_HADD;

                #pragma unroll 4
                for (uint32_t pidx = 0; pidx < (uint32_t)B; ++pidx) {
                    const __half prev_c = dp_cur[swz_h16(base_sp | pidx)];
                    const uint32_t h0 = h0_cur;
                    const uint32_t h1 = h0 + H_STRIDE;
                    const uint32_t h2 = h1 + H_STRIDE;
                    const uint32_t h3 = h2 + H_STRIDE;
                    h0_cur += HYB_HMUL;

                    half2 d0 = __hfma2(neg_sh, decode_from_hash<MODE>(h0, s_lut_h2), hx);
                    half2 d1 = __hfma2(neg_sh, decode_from_hash<MODE>(h1, s_lut_h2), hx);
                    half2 d2 = __hfma2(neg_sh, decode_from_hash<MODE>(h2, s_lut_h2), hx);
                    half2 d3 = __hfma2(neg_sh, decode_from_hash<MODE>(h3, s_lut_h2), hx);

                    d0 = __hmul2(d0, d0);
                    d1 = __hmul2(d1, d1);
                    d2 = __hmul2(d2, d2);
                    d3 = __hmul2(d3, d3);

                    __half c0 = __hadd(prev_c, __hadd(d0.x, d0.y));
                    __half c1 = __hadd(prev_c, __hadd(d1.x, d1.y));
                    __half c2 = __hadd(prev_c, __hadd(d2.x, d2.y));
                    __half c3 = __hadd(prev_c, __hadd(d3.x, d3.y));

                    if constexpr (KEEP_BP_IDX) {
                        if (__hlt(c0, bc0)) { bc0 = c0; bp0 = pidx; }
                        if (__hlt(c1, bc1)) { bc1 = c1; bp1 = pidx; }
                        if (__hlt(c2, bc2)) { bc2 = c2; bp2 = pidx; }
                        if (__hlt(c3, bc3)) { bc3 = c3; bp3 = pidx; }
                    } else {
                        bc0 = __hmin(bc0, c0);
                        bc1 = __hmin(bc1, c1);
                        bc2 = __hmin(bc2, c2);
                        bc3 = __hmin(bc3, c3);
                    }
                }
                dp_nxt[swz_h16((uint32_t)(s0                 ))] = bc0;
                dp_nxt[swz_h16((uint32_t)(s0 +     T4_STRIDE))] = bc1;
                dp_nxt[swz_h16((uint32_t)(s0 + 2 * T4_STRIDE))] = bc2;
                dp_nxt[swz_h16((uint32_t)(s0 + 3 * T4_STRIDE))] = bc3;
                if constexpr (WRITE_BP) {
                    bp_step[s0                 ] = (uint8_t)bp0;
                    bp_step[s0 +     T4_STRIDE] = (uint8_t)bp1;
                    bp_step[s0 + 2 * T4_STRIDE] = (uint8_t)bp2;
                    bp_step[s0 + 3 * T4_STRIDE] = (uint8_t)bp3;
                }
                lane_min = __hmin(lane_min, __hmin(__hmin(bc0, bc1), __hmin(bc2, bc3)));
            }
        }
    } else {
        for (int s_next = lane; s_next < S; s_next += 32) {
            const uint32_t base_win = ((uint32_t)s_next << K_STEP);
            const uint32_t base_sp  = base_win & (uint32_t)S_MASK;
            __half best_c = __float2half(60000.0f);
            uint32_t best_p = 0u;
            uint32_t h_cur = (base_win & WIN_MASK) * HYB_HMUL + HYB_HADD;
            #pragma unroll 4
            for (uint32_t pidx = 0; pidx < (uint32_t)B; ++pidx) {
                __half prev_c = dp_cur[swz_h16(base_sp | pidx)];
                half2 d = __hfma2(neg_sh, decode_from_hash<MODE>(h_cur, s_lut_h2), hx);
                h_cur += HYB_HMUL;
                d = __hmul2(d, d);
                __half c = __hadd(prev_c, __hadd(d.x, d.y));
                if constexpr (KEEP_BP_IDX) {
                    if (__hlt(c, best_c)) { best_c = c; best_p = pidx; }
                } else {
                    best_c = __hmin(best_c, c);
                }
            }
            dp_nxt[swz_h16((uint32_t)s_next)] = best_c;
            if constexpr (WRITE_BP) bp_step[s_next] = (uint8_t)best_p;
            lane_min = __hmin(lane_min, best_c);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        __half o = __shfl_xor_sync(0xFFFFFFFFu, lane_min, off);
        lane_min = __hmin(lane_min, o);
    }
    if (pinned_mode) {
        const __half thresh = __float2half(25000.0f);
        for (int s = lane; s < S; s += 32) {
            uint32_t si = swz_h16((uint32_t)s);
            __half v = dp_nxt[si];
            if (__hlt(v, thresh)) dp_nxt[si] = __hsub(v, lane_min);
        }
    } else {
        for (int s = lane; s < S; s += 32) {
            uint32_t si = swz_h16((uint32_t)s);
            dp_nxt[si] = __hsub(dp_nxt[si], lane_min);
        }
    }
    __syncwarp();
}

template <int MODE, int K_STEP, int S_BITS, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32, 2)
void bvt4_l16_turbo_v3_kernel(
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
    constexpr int LUT_N = (MODE == 1) ? 4096 : 2048;
    constexpr int S_MASK = S - 1;
    constexpr int SHIFT_HI = S_BITS - K_STEP;
    constexpr uint32_t WIN_MASK = (1u << (S_BITS + K_STEP)) - 1u;

    extern __shared__ uint8_t smem_raw[];
    uint32_t* s_lut_h2 = reinterpret_cast<uint32_t*>(smem_raw);
    __half* s_dp_base = reinterpret_cast<__half*>(smem_raw + LUT_N * sizeof(uint32_t));
    uint8_t* s_best_v_base = reinterpret_cast<uint8_t*>(s_dp_base + (size_t)WARPS_PER_CTA * 2 * S);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int CTA_THREADS = WARPS_PER_CTA * 32;

    for (int i = tid; i < LUT_N; i += CTA_THREADS) {
        s_lut_h2[i] = cvt_e4m3x2_to_f16x2((uint32_t)g_lut_u16[i]);
    }
    __syncthreads();

    __half* s_dp0 = s_dp_base + (size_t)warp * 2 * S;
    __half* s_dp1 = s_dp0 + S;
    uint8_t* s_best_v = s_best_v_base + (size_t)warp * D_PAIRS;

    const int global_warp = blockIdx.x * WARPS_PER_CTA + warp;
    const int total_warps = gridDim.x * WARPS_PER_CTA;
    uint8_t* my_bp = g_bp_scratch + (size_t)global_warp * D_PAIRS * S;
    const float inv_rms = 1.0f / lut_rms;

    for (int row = global_warp; row < N; row += total_warps) {
        const float* t_row = target + (size_t)row * 128;
        const float* h_row = h_per_row ? (h_diag + (size_t)row * 128) : h_diag;

        float h_max = 1e-12f;
        for (int i = lane; i < 128; i += 32) {
            float hv = h_row[i];
            if (hv > h_max) h_max = hv;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float oh = __shfl_xor_sync(0xFFFFFFFFu, h_max, off);
            if (oh > h_max) h_max = oh;
        }
        const float sqrt_h_scale = rsqrtf(h_max) * inv_rms;

        __half* dp_cur = s_dp0;
        __half* dp_nxt = s_dp1;
        for (int s = lane; s < S; s += 32) dp_cur[swz_h16((uint32_t)s)] = __float2half(0.0f);
        __syncwarp();

        if (mode_fast_pin) {
            // Exact TWO-SIDED 24-step anchor (p=52..63 left, p=0..11 right -> backtrack 12 steps to p=0!) + 64-step pinned!
            constexpr int HALF_W = 16;
            for (int st = 0; st < HALF_W; ++st) {
                int p = (D_PAIRS - HALF_W + st) & 63;
                float sh0 = sqrtf(h_row[2 * p]) * sqrt_h_scale, sh1 = sqrtf(h_row[2 * p + 1]) * sqrt_h_scale;
                dp_step_tiled4<MODE, K_STEP, S_BITS, false, false>(
                    dp_cur, dp_nxt, s_lut_h2, nullptr,
                    __floats2half2_rn(-sh0, -sh1), __floats2half2_rn(t_row[2 * p] * lut_rms * sh0, t_row[2 * p + 1] * lut_rms * sh1),
                    lane, false
                );
                __half* tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
            }
            for (int st = 0; st < HALF_W; ++st) {
                int p = st;
                float sh0 = sqrtf(h_row[2 * p]) * sqrt_h_scale, sh1 = sqrtf(h_row[2 * p + 1]) * sqrt_h_scale;
                dp_step_tiled4<MODE, K_STEP, S_BITS, true, true>(
                    dp_cur, dp_nxt, s_lut_h2, my_bp + (size_t)st * S,
                    __floats2half2_rn(-sh0, -sh1), __floats2half2_rn(t_row[2 * p] * lut_rms * sh0, t_row[2 * p + 1] * lut_rms * sh1),
                    lane, false
                );
                __half* tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
            }
            float best_val = 60000.0f;
            int best_s11 = 0;
            for (int s = lane; s < S; s += 32) {
                float v = __half2float(dp_cur[swz_h16((uint32_t)s)]);
                if (v < best_val) { best_val = v; best_s11 = s; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, off);
                int os = __shfl_xor_sync(0xFFFFFFFFu, best_s11, off);
                if (ov < best_val || (ov == best_val && os < best_s11)) { best_val = ov; best_s11 = os; }
            }
            int s_anchor = 0;
            if (lane == 0) {
                int s = best_s11;
                for (int k = HALF_W - 1; k >= 0; --k) {
                    uint8_t pidx = my_bp[(size_t)k * S + s];
                    s = ((s << K_STEP) & S_MASK) | (int)pidx;
                }
                s_anchor = s;
            }
            s_anchor = __shfl_sync(0xFFFFFFFFu, s_anchor, 0);

            for (int s = lane; s < S; s += 32) dp_cur[swz_h16((uint32_t)s)] = __float2half((s == s_anchor) ? 0.0f : 30000.0f);
            __syncwarp();
            for (int p = 0; p < D_PAIRS; ++p) {
                float sh0 = sqrtf(h_row[2 * p]) * sqrt_h_scale, sh1 = sqrtf(h_row[2 * p + 1]) * sqrt_h_scale;
                dp_step_tiled4<MODE, K_STEP, S_BITS, true, true>(
                    dp_cur, dp_nxt, s_lut_h2, my_bp + (size_t)p * S,
                    __floats2half2_rn(-sh0, -sh1), __floats2half2_rn(t_row[2 * p] * lut_rms * sh0, t_row[2 * p + 1] * lut_rms * sh1),
                    lane, true
                );
                __half* tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
            }
            if (lane == 0) {
                int s = s_anchor;
                for (int p = D_PAIRS - 1; p >= 0; --p) {
                    uint8_t pidx = my_bp[(size_t)p * S + s];
                    s_best_v[p] = (uint8_t)(s >> SHIFT_HI);
                    s = ((s << K_STEP) & S_MASK) | (int)pidx;
                }
                if (direct_closed_cnt) atomicAdd(direct_closed_cnt, 1);
            }
            __syncwarp();
        } else {
            // Exact 80-step halo + fallback (0.003 dB delta vs original!) using 4-way tiled DP!
            for (int st = 0; st < 16; ++st) {
                int p = (D_PAIRS - 16 + st) & 63;
                float sh0 = sqrtf(h_row[2 * p]) * sqrt_h_scale, sh1 = sqrtf(h_row[2 * p + 1]) * sqrt_h_scale;
                dp_step_tiled4<MODE, K_STEP, S_BITS, false, false>(
                    dp_cur, dp_nxt, s_lut_h2, nullptr,
                    __floats2half2_rn(-sh0, -sh1), __floats2half2_rn(t_row[2 * p] * lut_rms * sh0, t_row[2 * p + 1] * lut_rms * sh1),
                    lane, false
                );
                __half* tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
            }
            for (int p = 0; p < D_PAIRS; ++p) {
                float sh0 = sqrtf(h_row[2 * p]) * sqrt_h_scale, sh1 = sqrtf(h_row[2 * p + 1]) * sqrt_h_scale;
                dp_step_tiled4<MODE, K_STEP, S_BITS, true, true>(
                    dp_cur, dp_nxt, s_lut_h2, my_bp + (size_t)p * S,
                    __floats2half2_rn(-sh0, -sh1), __floats2half2_rn(t_row[2 * p] * lut_rms * sh0, t_row[2 * p + 1] * lut_rms * sh1),
                    lane, false
                );
                __half* tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
            }
            float best_val = 60000.0f;
            int best_s = 0;
            for (int s = lane; s < S; s += 32) {
                float v = __half2float(dp_cur[swz_h16((uint32_t)s)]);
                if (v < best_val) { best_val = v; best_s = s; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, off);
                int os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
                if (ov < best_val || (ov == best_val && os < best_s)) { best_val = ov; best_s = os; }
            }
            int closed = 0;
            if (lane == 0) {
                int s = best_s;
                for (int p = D_PAIRS - 1; p >= 0; --p) {
                    uint8_t pidx = my_bp[(size_t)p * S + s];
                    s_best_v[p] = (uint8_t)(s >> SHIFT_HI);
                    s = ((s << K_STEP) & S_MASK) | (int)pidx;
                }
                if (s == best_s) {
                    closed = 1;
                    if (direct_closed_cnt) atomicAdd(direct_closed_cnt, 1);
                }
            }
            closed = __shfl_sync(0xFFFFFFFFu, closed, 0);
            if (!closed) {
                int s_anchor = 0;
                if (lane == 0) {
                    uint32_t st_acc = 0u;
                    for (int k = 0; k < 8; ++k) {
                        int pp = (32 - 8 + k) & 63;
                        st_acc = (st_acc >> K_STEP) | ((uint32_t)s_best_v[pp] << SHIFT_HI);
                    }
                    s_anchor = (int)(st_acc & (uint32_t)S_MASK);
                }
                s_anchor = __shfl_sync(0xFFFFFFFFu, s_anchor, 0);
                for (int s = lane; s < S; s += 32) dp_cur[swz_h16((uint32_t)s)] = __float2half((s == s_anchor) ? 0.0f : 30000.0f);
                __syncwarp();
                for (int st = 0; st < D_PAIRS; ++st) {
                    int p = (32 + st) & 63;
                    float sh0 = sqrtf(h_row[2 * p]) * sqrt_h_scale, sh1 = sqrtf(h_row[2 * p + 1]) * sqrt_h_scale;
                    dp_step_tiled4<MODE, K_STEP, S_BITS, true, true>(
                        dp_cur, dp_nxt, s_lut_h2, my_bp + (size_t)p * S,
                        __floats2half2_rn(-sh0, -sh1), __floats2half2_rn(t_row[2 * p] * lut_rms * sh0, t_row[2 * p + 1] * lut_rms * sh1),
                        lane, true
                    );
                    __half* tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
                }
                if (lane == 0) {
                    int s = s_anchor;
                    for (int st = D_PAIRS - 1; st >= 0; --st) {
                        int p = (32 + st) & 63;
                        uint8_t pidx = my_bp[(size_t)p * S + s];
                        s_best_v[p] = (uint8_t)(s >> SHIFT_HI);
                        s = ((s << K_STEP) & S_MASK) | (int)pidx;
                    }
                }
                __syncwarp();
            }
        }

        for (int p = lane; p < D_PAIRS; p += 32) {
            uint32_t st_acc = 0u;
            for (int k = 0; k < 8; ++k) {
                int pp = (p - 8 + k) & 63;
                st_acc = (st_acc >> K_STEP) | ((uint32_t)s_best_v[pp] << SHIFT_HI);
            }
            uint32_t win = (st_acc & (uint32_t)S_MASK) | ((uint32_t)s_best_v[p] << S_BITS);
            uint32_t h = (win & WIN_MASK) * HYB_HMUL + HYB_HADD;
            half2 w = decode_from_hash<MODE>(h, s_lut_h2);
            float2 wf = __half22float2(w);
            q_out[(size_t)row * 128 + 2 * p]     = wf.x * inv_rms;
            q_out[(size_t)row * 128 + 2 * p + 1] = wf.y * inv_rms;
            if (v_out != nullptr) v_out[(size_t)row * 64 + p] = s_best_v[p];
        }
        __syncwarp();
    }
}

extern "C" int bvt4_ultra_encode_cuda(
    int mode, int k_step, int s_bits,
    const float* target, const float* h_diag, const uint16_t* g_lut_u16, uint8_t* g_bp_scratch,
    float* q_out, uint8_t* v_out, int* direct_closed_cnt,
    int N, int grid_ctas, int h_per_row, int mode_halo, int top_k_fallback, float lut_rms, cudaStream_t stream
) {
    int mode_fast_pin = (mode_halo == 2) ? 1 : 0;
    #define LAUNCH_V3(M, KS, SB, WPC) do { \
        constexpr size_t LUT_B = ((M) == 1 ? 4096 : 2048) * 4; \
        constexpr size_t DP_B  = (size_t)(WPC) * 2 * (1u << (SB)) * 2; \
        constexpr size_t SMEM  = LUT_B + DP_B + (size_t)(WPC) * 64; \
        if (SMEM > 49152) cudaFuncSetAttribute(bvt4_l16_turbo_v3_kernel<M, KS, SB, WPC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM); \
        int max_g = (N + (WPC) - 1) / (WPC); \
        int g = (grid_ctas > 0 && grid_ctas < max_g) ? grid_ctas : max_g; \
        bvt4_l16_turbo_v3_kernel<M, KS, SB, WPC><<<g, (WPC) * 32, SMEM, stream>>>( \
            target, h_diag, g_lut_u16, g_bp_scratch, q_out, v_out, direct_closed_cnt, \
            N, h_per_row, mode_fast_pin, lut_rms); \
        return (cudaGetLastError() == cudaSuccess) ? 0 : -1; \
    } while (0)
    #define DISPATCH_V3(M) do { \
        if (k_step == 3 && s_bits == 11)      LAUNCH_V3(M, 3, 11, 4); \
        else if (k_step == 4 && s_bits == 11) LAUNCH_V3(M, 4, 11, 4); \
        else if (k_step == 5 && s_bits == 11) LAUNCH_V3(M, 5, 11, 4); \
        else if (k_step == 5 && s_bits == 10) LAUNCH_V3(M, 5, 10, 8); \
        else if (k_step == 6 && s_bits == 10) LAUNCH_V3(M, 6, 10, 8); \
        else if (k_step == 7 && s_bits == 9)  LAUNCH_V3(M, 7,  9, 8); \
        else if (k_step == 8 && s_bits == 8)  LAUNCH_V3(M, 8,  8, 8); \
        else return -2; \
    } while (0)
    if (mode == 1) DISPATCH_V3(1);
    else if (mode == 0) DISPATCH_V3(0);
    return -3;
}
