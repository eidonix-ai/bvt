// SPDX-License-Identifier: Apache-2.0
// =============================================================================
// BVT v3.3 PAIR8K — O(S) Circular Tail-Biting WAVA Encoder & Unpacker Kernels
//   - Original PAIR8K codec & O(S) circular WAVA algorithm by Martin Vit (@voipmonitor)
//   - Hardened & LDS.128-vectorized for sm_120a (RTX PRO 6000) & sm_121a (DGX Spark GB10)
//   - Single-plane E4M3 x E4M3 8 KiB Pair-LUT (0 scale bytes, sfb = 127)
//   - 5 convex-hull rates {1=2.00, 3=2.50, 5=3.00, 6=3.50, 7=4.00 bpw}
//   - Super-block byte layout bit-identical to BVT v3.2 (512..1024 B / (N16, K128))
//   - O(S) Wrap-Around Viterbi (WAVA) + parallel all-S closure verification
//     + Top-K anchored exact cycle fallback (100% s_end == s_start guarantee)
//   - Supports shared h_diag[32] or per-row h_diag[N, 32] (QAD re-encoding),
//     configurable wava_revs, NaN-safe input sanitization, and hysteresis (prev_v)
//   - 0 B stack, 0 spills, 0 B gmem/.bss across all 10 kernels
// =============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define P8K_GLOBAL __global__
#define P8K_DEV    __device__
#define P8K_FINL   __forceinline__
#define P8K_SHMEM  __shared__
#define P8K_LB(...) __launch_bounds__(__VA_ARGS__)
#else
#define P8K_GLOBAL
#define P8K_DEV
#define P8K_FINL inline
#define P8K_SHMEM
#define P8K_LB(...)
#endif

namespace bvt_v33_pair8k {

// =============================================================================
// 1. O(S) Circular Tail-Biting WAVA Encoder Kernel (0 Stack, 0 Spills)
// =============================================================================

#if defined(__CUDACC__)

template <int SHIFT, int K_STEP, int S_BITS>
P8K_DEV P8K_FINL void trace_step_prev(int cur, uint32_t b, uint32_t& sp, uint32_t& v_sym) {
    constexpr uint32_t S_MASK = (1u << S_BITS) - 1u;
    if constexpr (SHIFT >= 0) {
        v_sym = static_cast<uint32_t>(cur) >> SHIFT;
        sp = ((static_cast<uint32_t>(cur) & ((1u << SHIFT) - 1u)) << K_STEP) | b;
    } else {
        v_sym = (static_cast<uint32_t>(cur) << (-SHIFT)) | (b >> S_BITS);
        sp = b & S_MASK;
    }
}

template <int K_STEP, int L_BITS, int S_BITS, int MIN_CTAS>
P8K_GLOBAL P8K_LB(1 << S_BITS, MIN_CTAS) void k_pair8k_wava_blk32(
    const float* __restrict__ target,     // [N, 32]
    const float* __restrict__ h_diag,     // [32] if h_per_row == 0 else [N, 32]
    const half2* __restrict__ g_pair4096, // [4096] exact E4M3 pairs stored in FP16x2
    const uint8_t* __restrict__ prev_v,   // optional [N, 16] or nullptr
    float hyst_bonus,
    float* __restrict__ q_out,            // [N, 32]
    uint8_t* __restrict__ v_out,          // optional [N, 16] or nullptr
    int N,
    int wava_revs,
    int top_k_fallback,
    int h_per_row
) {
    constexpr int S = 1 << S_BITS;
    constexpr int B = 1 << K_STEP;
    constexpr int SHIFT = S_BITS - K_STEP;

    P8K_SHMEM alignas(16) half2   s_pair[4096]; // 16 KiB (exact E4M3 pairs in half2)
    P8K_SHMEM alignas(16) float   s_x[32];
    P8K_SHMEM alignas(16) float   s_h[32];
    P8K_SHMEM alignas(16) float   s_dp0[S];
    P8K_SHMEM alignas(16) float   s_dp1[S];
    P8K_SHMEM uint8_t s_bp[16][S];        // <= 4 KiB
    P8K_SHMEM uint8_t s_pv[16];
    P8K_SHMEM uint8_t s_used[S];          // top-K selection scratch (0 stack!)
    P8K_SHMEM int     s_closed;
    P8K_SHMEM int     s_cand_states[32];
    P8K_SHMEM float   s_best_cyc_cost;
    P8K_SHMEM int     s_best_anchor;
    P8K_SHMEM uint8_t s_best_v[16];
    float* s_cyc_cost = s_dp1;            // reuse s_dp1 after Pass 1 (-1 KiB SMEM for 4 CTAs/SM!)

    const int tid = static_cast<int>(threadIdx.x);
    const uint4* g_p4 = reinterpret_cast<const uint4*>(g_pair4096);
    uint4* s_p4 = reinterpret_cast<uint4*>(s_pair);
    for (int i = tid; i < 1024; i += S) {
        s_p4[i] = g_p4[i];
    }
    if (!h_per_row && tid < 32) {
        const float hv = h_diag[tid];
        s_h[tid] = (isfinite(hv) && hv > 0.0f) ? hv : 0.0f;
    }
    __syncthreads();

    // Loop-invariant sign flip and base table index for SHIFT >= 0.
    // win = sp | (v_const << S_BITS), so bits 12..13 depend solely on tid.
    float sgn0_c = 1.0f, sgn1_c = 1.0f;
    uint32_t v_const_r = 0u, sp_hi_r = 0u, win_hi_r = 0u;
    if constexpr (SHIFT >= 0) {
        v_const_r = static_cast<uint32_t>(tid) >> SHIFT;
        sp_hi_r = (static_cast<uint32_t>(tid) & ((1u << SHIFT) - 1u)) << K_STEP;
        const uint32_t win_base = sp_hi_r | (v_const_r << S_BITS);
        win_hi_r = win_base & 0xFFFu;
        if constexpr (L_BITS == 13) {
            if ((win_base >> 12) & 1u) { sgn0_c = -1.0f; sgn1_c = -1.0f; }
        } else if constexpr (L_BITS == 14) {
            if ((win_base >> 12) & 1u) sgn0_c = -1.0f;
            if ((win_base >> 13) & 1u) sgn1_c = -1.0f;
        }
    }

    int n_revs = wava_revs;
    if (n_revs < 1) n_revs = 1;
    if (n_revs > 8) n_revs = 8;

    int K_eff = top_k_fallback;
    if (K_eff < 1) K_eff = 1;
    if (K_eff > S) K_eff = S;
    if (K_eff > 32) K_eff = 32;

    #pragma unroll 1
    for (int row = static_cast<int>(blockIdx.x); row < N; row += static_cast<int>(gridDim.x)) {
        if (tid < 32) {
            const float xv = target[static_cast<size_t>(row) * 32 + tid];
            s_x[tid] = isfinite(xv) ? xv : 0.0f;
            if (h_per_row) {
                const float hv = h_diag[static_cast<size_t>(row) * 32 + tid];
                s_h[tid] = (isfinite(hv) && hv > 0.0f) ? hv : 0.0f;
            }
        }
        if (tid < 16) {
            s_best_v[tid] = 0u;
            if (prev_v != nullptr) {
                s_pv[tid] = prev_v[static_cast<size_t>(row) * 16 + tid];
            }
        }
        s_dp0[tid] = 0.0f;
        __syncthreads();

        // Pass 1: n_revs-revolution O(S) Wrap-Around Viterbi (WAVA) with LDS.128 vectorization.
        #pragma unroll 1
        for (int rev = 0; rev < n_revs; ++rev) {
            const bool last_rev = (rev == n_revs - 1);
            #pragma unroll 1
            for (int t = 0; t < 16; ++t) {
                const float x0 = s_x[2 * t];
                const float x1 = s_x[2 * t + 1];
                const float h0 = s_h[2 * t];
                const float h1 = s_h[2 * t + 1];
                const float* dp_in = (t & 1) ? s_dp1 : s_dp0;
                float* dp_out = (t & 1) ? s_dp0 : s_dp1;
                const int pv_t = (prev_v != nullptr) ? static_cast<int>(s_pv[t]) : -1;

                float best_c = 1.0e30f;
                int best_b = 0;

                if constexpr (SHIFT >= 0) {
                    const float n2hx0 = -2.0f * h0 * (x0 * sgn0_c);
                    const float n2hx1 = -2.0f * h1 * (x1 * sgn1_c);
                    const float h_disc = (pv_t == static_cast<int>(v_const_r)) ? hyst_bonus : 0.0f;
                    const float4* dp4 = reinterpret_cast<const float4*>(dp_in + sp_hi_r);
                    const uint4*  pr4 = reinterpret_cast<const uint4*>(s_pair + win_hi_r);
                    #pragma unroll 2
                    for (int b4 = 0; b4 < (B >> 2); ++b4) {
                        const float4 d = dp4[b4];
                        const uint4  p = pr4[b4];
                        const int b0 = b4 << 2;
                        {
                            const float2 w = __half22float2(*reinterpret_cast<const half2*>(&p.x));
                            const float c = d.x + fmaf(w.x, fmaf(h0, w.x, n2hx0), w.y * fmaf(h1, w.y, n2hx1));
                            if (c < best_c) { best_c = c; best_b = b0; }
                        }
                        {
                            const float2 w = __half22float2(*reinterpret_cast<const half2*>(&p.y));
                            const float c = d.y + fmaf(w.x, fmaf(h0, w.x, n2hx0), w.y * fmaf(h1, w.y, n2hx1));
                            if (c < best_c) { best_c = c; best_b = b0 + 1; }
                        }
                        {
                            const float2 w = __half22float2(*reinterpret_cast<const half2*>(&p.z));
                            const float c = d.z + fmaf(w.x, fmaf(h0, w.x, n2hx0), w.y * fmaf(h1, w.y, n2hx1));
                            if (c < best_c) { best_c = c; best_b = b0 + 2; }
                        }
                        {
                            const float2 w = __half22float2(*reinterpret_cast<const half2*>(&p.w));
                            const float c = d.w + fmaf(w.x, fmaf(h0, w.x, n2hx0), w.y * fmaf(h1, w.y, n2hx1));
                            if (c < best_c) { best_c = c; best_b = b0 + 3; }
                        }
                    }
                    best_c -= h_disc;
                } else {
                    // R400: SHIFT = -2, S = 64, B = 256.
                    // win = sp | (q << 6) | (tid << 8), so sign bits 12..13 are loop-invariant in tid.
                    const float s0_f = ((tid >> 4) & 1) ? -1.0f : 1.0f;
                    const float s1_f = ((tid >> 5) & 1) ? -1.0f : 1.0f;
                    const float c0 = (-2.0f * h0 * x0) * s0_f;
                    const float c1 = (-2.0f * h1 * x1) * s1_f;
                    const uint32_t tid_hi = static_cast<uint32_t>(tid & 15) << 8;
                    const float4* dp4 = reinterpret_cast<const float4*>(dp_in);
                    #pragma unroll 1
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t v_sym = (static_cast<uint32_t>(tid) << 2) | static_cast<uint32_t>(q);
                        const float h_disc = (pv_t == static_cast<int>(v_sym)) ? hyst_bonus : 0.0f;
                        const uint4* pr4 = reinterpret_cast<const uint4*>(s_pair + (tid_hi | (static_cast<uint32_t>(q) << 6)));
                        #pragma unroll 2
                        for (int sp4 = 0; sp4 < 16; ++sp4) {
                            const float4 d = dp4[sp4];
                            const uint4  p = pr4[sp4];
                            const int sp0 = (q << 6) | (sp4 << 2);
                            {
                                const float2 w = __half22float2(*reinterpret_cast<const half2*>(&p.x));
                                const float c = d.x + fmaf(w.x, fmaf(h0, w.x, c0), w.y * fmaf(h1, w.y, c1)) - h_disc;
                                if (c < best_c) { best_c = c; best_b = sp0; }
                            }
                            {
                                const float2 w = __half22float2(*reinterpret_cast<const half2*>(&p.y));
                                const float c = d.y + fmaf(w.x, fmaf(h0, w.x, c0), w.y * fmaf(h1, w.y, c1)) - h_disc;
                                if (c < best_c) { best_c = c; best_b = sp0 + 1; }
                            }
                            {
                                const float2 w = __half22float2(*reinterpret_cast<const half2*>(&p.z));
                                const float c = d.z + fmaf(w.x, fmaf(h0, w.x, c0), w.y * fmaf(h1, w.y, c1)) - h_disc;
                                if (c < best_c) { best_c = c; best_b = sp0 + 2; }
                            }
                            {
                                const float2 w = __half22float2(*reinterpret_cast<const half2*>(&p.w));
                                const float c = d.w + fmaf(w.x, fmaf(h0, w.x, c0), w.y * fmaf(h1, w.y, c1)) - h_disc;
                                if (c < best_c) { best_c = c; best_b = sp0 + 3; }
                            }
                        }
                    }
                }
                dp_out[tid] = best_c;
                if (last_rev) s_bp[t][tid] = static_cast<uint8_t>(best_b);
                __syncthreads();
            }
            const float base = s_dp0[0];
            __syncthreads();
            s_dp0[tid] -= base;
            __syncthreads();
        }

        // Pass 2: Parallel all-S closure verification across all S states simultaneously.
        {
            int cur = tid;
            #pragma unroll 1
            for (int t = 15; t >= 0; --t) {
                uint32_t sp, v_sym;
                trace_step_prev<SHIFT, K_STEP, S_BITS>(cur, static_cast<uint32_t>(s_bp[t][cur]), sp, v_sym);
                cur = static_cast<int>(sp);
            }
            float cyc_c = 1.0e30f;
            if (cur == tid) {
                int c2 = tid;
                float acc = 0.0f;
                #pragma unroll 1
                for (int t = 15; t >= 0; --t) {
                    uint32_t sp, v_sym;
                    trace_step_prev<SHIFT, K_STEP, S_BITS>(c2, static_cast<uint32_t>(s_bp[t][c2]), sp, v_sym);
                    const uint32_t win = sp | (v_sym << S_BITS);
                    float2 w = __half22float2(s_pair[win & 0xFFFu]);
                    if constexpr (L_BITS == 13) {
                        if ((win >> 12) & 1u) { w.x = -w.x; w.y = -w.y; }
                    } else if constexpr (L_BITS == 14) {
                        if ((win >> 12) & 1u) w.x = -w.x;
                        if ((win >> 13) & 1u) w.y = -w.y;
                    }
                    const float d0 = w.x - s_x[2 * t];
                    const float d1 = w.y - s_x[2 * t + 1];
                    acc += s_h[2 * t] * d0 * d0 + s_h[2 * t + 1] * d1 * d1;
                    if (prev_v != nullptr && static_cast<uint32_t>(s_pv[t]) == v_sym) acc -= hyst_bonus;
                    c2 = static_cast<int>(sp);
                }
                cyc_c = acc;
            }
            s_cyc_cost[tid] = cyc_c;
        }
        __syncthreads();

        if (tid == 0) {
            int best_s = -1;
            float best_val = 1.0e29f;
            #pragma unroll 1
            for (int s = 0; s < S; ++s) {
                if (s_cyc_cost[s] < best_val) { best_val = s_cyc_cost[s]; best_s = s; }
            }
            if (best_s >= 0) {
                s_closed = 1;
                s_best_anchor = best_s;
                s_best_cyc_cost = best_val;
                int cur = best_s;
                #pragma unroll 1
                for (int t = 15; t >= 0; --t) {
                    uint32_t sp, v_sym;
                    trace_step_prev<SHIFT, K_STEP, S_BITS>(cur, static_cast<uint32_t>(s_bp[t][cur]), sp, v_sym);
                    s_best_v[t] = static_cast<uint8_t>(v_sym);
                    cur = static_cast<int>(sp);
                }
            } else {
                s_closed = 0;
                s_best_cyc_cost = 1.0e30f;
                s_best_anchor = 0;
                #pragma unroll 1
                for (int s = 0; s < S; ++s) s_used[s] = 0u;
                #pragma unroll 1
                for (int k = 0; k < K_eff; ++k) {
                    int bs = 0;
                    float bv = 1.0e30f;
                    #pragma unroll 1
                    for (int s = 0; s < S; ++s) {
                        if (!s_used[s] && s_dp0[s] < bv) { bv = s_dp0[s]; bs = s; }
                    }
                    s_used[bs] = 1u;
                    s_cand_states[k] = bs;
                }
            }
        }
        __syncthreads();

        // Pass 3 (rare): Top-K anchored exact cycle fallback ONLY when no state closed naturally.
        if (!s_closed) {
            #pragma unroll 1
            for (int kk = 0; kk < K_eff; ++kk) {
                const int s0 = s_cand_states[kk];
                s_dp0[tid] = (tid == s0) ? 0.0f : 1.0e30f;
                __syncthreads();

                #pragma unroll 1
                for (int t = 0; t < 16; ++t) {
                    const float x0 = s_x[2 * t];
                    const float x1 = s_x[2 * t + 1];
                    const float h0 = s_h[2 * t];
                    const float h1 = s_h[2 * t + 1];
                    const float* dp_in = (t & 1) ? s_dp1 : s_dp0;
                    float* dp_out = (t & 1) ? s_dp0 : s_dp1;
                    const int pv_t = (prev_v != nullptr) ? static_cast<int>(s_pv[t]) : -1;

                    float best_c = 1.0e30f;
                    int best_b = 0;
                    if constexpr (SHIFT >= 0) {
                        const float n2hx0 = -2.0f * h0 * (x0 * sgn0_c);
                        const float n2hx1 = -2.0f * h1 * (x1 * sgn1_c);
                        const float h_disc = (pv_t == static_cast<int>(v_const_r)) ? hyst_bonus : 0.0f;
                        const float4* dp4 = reinterpret_cast<const float4*>(dp_in + sp_hi_r);
                        const uint4*  pr4 = reinterpret_cast<const uint4*>(s_pair + win_hi_r);
                        #pragma unroll 2
                        for (int b4 = 0; b4 < (B >> 2); ++b4) {
                            const float4 d = dp4[b4];
                            const uint4  p = pr4[b4];
                            const int b0 = b4 << 2;
                            {
                                const float2 w = __half22float2(*reinterpret_cast<const half2*>(&p.x));
                                const float c = d.x + fmaf(w.x, fmaf(h0, w.x, n2hx0), w.y * fmaf(h1, w.y, n2hx1));
                                if (c < best_c) { best_c = c; best_b = b0; }
                            }
                            {
                                const float2 w = __half22float2(*reinterpret_cast<const half2*>(&p.y));
                                const float c = d.y + fmaf(w.x, fmaf(h0, w.x, n2hx0), w.y * fmaf(h1, w.y, n2hx1));
                                if (c < best_c) { best_c = c; best_b = b0 + 1; }
                            }
                            {
                                const float2 w = __half22float2(*reinterpret_cast<const half2*>(&p.z));
                                const float c = d.z + fmaf(w.x, fmaf(h0, w.x, n2hx0), w.y * fmaf(h1, w.y, n2hx1));
                                if (c < best_c) { best_c = c; best_b = b0 + 2; }
                            }
                            {
                                const float2 w = __half22float2(*reinterpret_cast<const half2*>(&p.w));
                                const float c = d.w + fmaf(w.x, fmaf(h0, w.x, n2hx0), w.y * fmaf(h1, w.y, n2hx1));
                                if (c < best_c) { best_c = c; best_b = b0 + 3; }
                            }
                        }
                        if (best_c < 1.0e29f) best_c -= h_disc;
                    } else {
                        const float s0_f = ((tid >> 4) & 1) ? -1.0f : 1.0f;
                        const float s1_f = ((tid >> 5) & 1) ? -1.0f : 1.0f;
                        const float c0 = (-2.0f * h0 * x0) * s0_f;
                        const float c1 = (-2.0f * h1 * x1) * s1_f;
                        const uint32_t tid_hi = static_cast<uint32_t>(tid & 15) << 8;
                        const float4* dp4 = reinterpret_cast<const float4*>(dp_in);
                        #pragma unroll 1
                        for (int q = 0; q < 4; ++q) {
                            const uint32_t v_sym = (static_cast<uint32_t>(tid) << 2) | static_cast<uint32_t>(q);
                            const float h_disc = (pv_t == static_cast<int>(v_sym)) ? hyst_bonus : 0.0f;
                            const uint4* pr4 = reinterpret_cast<const uint4*>(s_pair + (tid_hi | (static_cast<uint32_t>(q) << 6)));
                            #pragma unroll 2
                            for (int sp4 = 0; sp4 < 16; ++sp4) {
                                const float4 d = dp4[sp4];
                                const uint4  p = pr4[sp4];
                                const int sp0 = (q << 6) | (sp4 << 2);
                                {
                                    const float2 w = __half22float2(*reinterpret_cast<const half2*>(&p.x));
                                    const float c = d.x + fmaf(w.x, fmaf(h0, w.x, c0), w.y * fmaf(h1, w.y, c1)) - h_disc;
                                    if (c < best_c) { best_c = c; best_b = sp0; }
                                }
                                {
                                    const float2 w = __half22float2(*reinterpret_cast<const half2*>(&p.y));
                                    const float c = d.y + fmaf(w.x, fmaf(h0, w.x, c0), w.y * fmaf(h1, w.y, c1)) - h_disc;
                                    if (c < best_c) { best_c = c; best_b = sp0 + 1; }
                                }
                                {
                                    const float2 w = __half22float2(*reinterpret_cast<const half2*>(&p.z));
                                    const float c = d.z + fmaf(w.x, fmaf(h0, w.x, c0), w.y * fmaf(h1, w.y, c1)) - h_disc;
                                    if (c < best_c) { best_c = c; best_b = sp0 + 2; }
                                }
                                {
                                    const float2 w = __half22float2(*reinterpret_cast<const half2*>(&p.w));
                                    const float c = d.w + fmaf(w.x, fmaf(h0, w.x, c0), w.y * fmaf(h1, w.y, c1)) - h_disc;
                                    if (c < best_c) { best_c = c; best_b = sp0 + 3; }
                                }
                            }
                        }
                    }
                    dp_out[tid] = best_c;
                    s_bp[t][tid] = static_cast<uint8_t>(best_b);
                    __syncthreads();
                }

                if (tid == 0) {
                    const float cyc_c = s_dp0[s0];
                    if (cyc_c < s_best_cyc_cost) {
                        s_best_cyc_cost = cyc_c;
                        s_best_anchor = s0;
                        int cur = s0;
                        #pragma unroll 1
                        for (int t = 15; t >= 0; --t) {
                            uint32_t sp, v_sym;
                            trace_step_prev<SHIFT, K_STEP, S_BITS>(cur, static_cast<uint32_t>(s_bp[t][cur]), sp, v_sym);
                            s_best_v[t] = static_cast<uint8_t>(v_sym);
                            cur = static_cast<int>(sp);
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            uint32_t st = static_cast<uint32_t>(s_best_anchor);
            #pragma unroll 1
            for (int t = 0; t < 16; ++t) {
                const uint32_t v_sym = static_cast<uint32_t>(s_best_v[t]);
                const uint32_t win = st | (v_sym << S_BITS);
                float2 w = __half22float2(s_pair[win & 0xFFFu]);
                if constexpr (L_BITS == 13) {
                    if ((win >> 12) & 1u) { w.x = -w.x; w.y = -w.y; }
                } else if constexpr (L_BITS == 14) {
                    if ((win >> 12) & 1u) w.x = -w.x;
                    if ((win >> 13) & 1u) w.y = -w.y;
                }
                q_out[static_cast<size_t>(row) * 32 + 2 * t]     = w.x;
                q_out[static_cast<size_t>(row) * 32 + 2 * t + 1] = w.y;
                if (v_out != nullptr) v_out[static_cast<size_t>(row) * 16 + t] = static_cast<uint8_t>(v_sym);
                st = win >> K_STEP;
            }
        }
        __syncthreads();
    }
}

// =============================================================================
// 2. Fast GPU Super-Block Unpacker (N16, K128) -> FP32 [N, K] in K32_PERM order
// =============================================================================

P8K_DEV P8K_FINL float2 pair8k_lookup_dev(const half2* __restrict__ s_pair, uint32_t win, int L) {
    float2 f = __half22float2(s_pair[win & 0xFFFu]);
    if (L == 13) {
        if ((win >> 12) & 1u) { f.x = -f.x; f.y = -f.y; }
    } else if (L == 14) {
        if ((win >> 12) & 1u) f.x = -f.x;
        if ((win >> 13) & 1u) f.y = -f.y;
    }
    return f;
}

P8K_DEV P8K_FINL uint32_t extract_l_bits_circular_dev(
    const uint32_t w[4], int bit_pos, int L, int total_bits
) {
    const uint32_t l_mask = (1u << L) - 1u;
    if (bit_pos + L <= total_bits) {
        const int wi = bit_pos >> 5;
        const int bo = bit_pos & 31;
        uint32_t v = w[wi] >> bo;
        if (bo + L > 32) v |= (w[wi + 1] << (32 - bo));
        return v & l_mask;
    }
    const int n_lo = total_bits - bit_pos;
    const int wi = bit_pos >> 5;
    const int bo = bit_pos & 31;
    uint32_t lo = w[wi] >> bo;
    if (bo + n_lo > 32) lo |= (w[wi + 1] << (32 - bo));
    lo &= ((1u << n_lo) - 1u);
    const uint32_t hi = w[0] & ((1u << (L - n_lo)) - 1u);
    return lo | (hi << n_lo);
}

template <int RATE_ID>
P8K_GLOBAL P8K_LB(256, 2) void k_pair8k_unpack_k32(
    const uint8_t* __restrict__ codes,
    const half2* __restrict__ g_pair4096,
    const half* __restrict__ row_scale_fp16, // optional [N] or nullptr (unit scale)
    float* __restrict__ out_f32,
    int N,
    int K
) {
    constexpr int B = (RATE_ID == 0) ? 12 : (RATE_ID == 1) ? 16 : (RATE_ID == 3) ? 20 : (RATE_ID == 5) ? 24 : (RATE_ID == 6) ? 28 : 32;
    constexpr int K_STEP = B / 4;
    constexpr int L = (RATE_ID == 0) ? 11 : (RATE_ID == 1) ? 12 : (RATE_ID == 3) ? 13 : 14;
    constexpr int TOTAL_BITS = 4 * B;
    constexpr int SB_BYTES = 32 * B;

    P8K_SHMEM half2 s_pair[4096];
    for (int i = static_cast<int>(threadIdx.x); i < 4096; i += static_cast<int>(blockDim.x)) {
        s_pair[i] = g_pair4096[i];
    }
    __syncthreads();

    const int n_n16 = N >> 4;
    const int n_k128 = K >> 7;
    const int total_sbs = n_n16 * n_k128;
    const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r8 = lane >> 2;
    const int t_col = lane & 3;

    #pragma unroll 1
    for (int sb_idx = static_cast<int>(blockIdx.x) * warps_per_cta + warp_id;
         sb_idx < total_sbs;
         sb_idx += static_cast<int>(gridDim.x) * warps_per_cta) {
        const int n16 = sb_idx / n_k128;
        const int k128 = sb_idx - n16 * n_k128;
        const uint8_t* sb = codes + static_cast<size_t>(sb_idx) * SB_BYTES;

        uint32_t a[4] = {0u, 0u, 0u, 0u};
        uint32_t b[4] = {0u, 0u, 0u, 0u};
        if constexpr (B == 12) {
            const uint2 v0 = reinterpret_cast<const uint2*>(sb)[lane];
            const uint32_t m16 = reinterpret_cast<const uint32_t*>(sb + 256)[lane];
            a[0] = v0.x; b[0] = v0.y;
            a[1] = m16 & 0xFFFFu; b[1] = m16 >> 16;
        } else {
            const uint4 v0 = reinterpret_cast<const uint4*>(sb)[lane];
            a[0] = v0.x; a[1] = v0.y; b[0] = v0.z; b[1] = v0.w;
        }
        if constexpr (B == 20) {
            const uint32_t e16 = reinterpret_cast<const uint32_t*>(sb + 512)[lane];
            a[2] = e16 & 0xFFFFu; b[2] = e16 >> 16;
        } else if constexpr (B == 24) {
            const uint2 v1 = reinterpret_cast<const uint2*>(sb + 512)[lane];
            a[2] = v1.x; b[2] = v1.y;
        } else if constexpr (B == 28) {
            const uint2 v1 = reinterpret_cast<const uint2*>(sb + 512)[lane];
            a[2] = v1.x; b[2] = v1.y;
            const uint32_t h16 = reinterpret_cast<const uint32_t*>(sb + 768)[lane];
            a[3] = h16 & 0xFFFFu; b[3] = h16 >> 16;
        } else if constexpr (B == 32) {
            const uint4 v1 = reinterpret_cast<const uint4*>(sb + 512)[lane];
            a[2] = v1.x; a[3] = v1.y; b[2] = v1.z; b[3] = v1.w;
        }

        const int row0 = (n16 << 4) + r8;
        const int row1 = row0 + 8;
        const float rs0 = (row_scale_fp16 != nullptr) ? __half2float(row_scale_fp16[row0]) : 1.0f;
        const float rs1 = (row_scale_fp16 != nullptr) ? __half2float(row_scale_fp16[row1]) : 1.0f;
        float* dst0 = out_f32 + static_cast<size_t>(row0) * K + (k128 << 7);
        float* dst1 = out_f32 + static_cast<size_t>(row1) * K + (k128 << 7);

        #pragma unroll 1
        for (int step = 0; step < 16; ++step) {
            const int ks = step >> 2;
            const int half_i = (step >> 1) & 1;
            const int j2 = (step & 1) << 1;
            const int col_off = (ks << 5) + (half_i << 4) + (t_col << 2) + j2;
            const uint32_t wa = extract_l_bits_circular_dev(a, step * K_STEP, L, TOTAL_BITS);
            const uint32_t wb = extract_l_bits_circular_dev(b, step * K_STEP, L, TOTAL_BITS);
            const float2 fa = pair8k_lookup_dev(s_pair, wa, L);
            const float2 fb = pair8k_lookup_dev(s_pair, wb, L);
            dst0[col_off + 0] = fa.x * rs0;
            dst0[col_off + 1] = fa.y * rs0;
            dst1[col_off + 0] = fb.x * rs1;
            dst1[col_off + 1] = fb.y * rs1;
        }
    }
}

#endif // __CUDACC__

// =============================================================================
// 3. Bit-Exact Host/CPU Super-Block Decoder (Matches bvt_v32_decode_host ABI)
// =============================================================================

static inline float host_fp16_to_f32(uint16_t h) {
    const uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t e = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t m = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t f32;
    if (e == 0u) {
        if (m == 0u) {
            f32 = s;
        } else {
            uint32_t mm = m, ee = 127u - 14u;
            while ((mm & 0x400u) == 0u) { mm <<= 1; --ee; }
            f32 = s | (ee << 23) | ((mm & 0x3FFu) << 13);
        }
    } else if (e == 31u) {
        f32 = s | 0x7F800000u | (m << 13);
    } else {
        f32 = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f32, 4);
    return out;
}

static inline float host_e4m3_to_f32(uint8_t code) {
    const uint32_t s = (static_cast<uint32_t>(code) >> 7) & 1u;
    const uint32_t e = (static_cast<uint32_t>(code) >> 3) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(code) & 7u;
    float mag;
    if (e == 0u) {
        mag = (static_cast<float>(m) * 0.125f) * (1.0f / 64.0f);
    } else {
        mag = (1.0f + static_cast<float>(m) * 0.125f) * std::ldexp(1.0f, static_cast<int>(e) - 7);
    }
    return s ? -mag : mag;
}

static inline uint32_t host_extract_l_bits_circular(
    const uint32_t w[4], int bit_pos, int L, int total_bits
) {
    const uint32_t l_mask = (1u << L) - 1u;
    if (bit_pos + L <= total_bits) {
        const int wi = bit_pos >> 5;
        const int bo = bit_pos & 31;
        uint32_t v = w[wi] >> bo;
        if (bo + L > 32) v |= (w[wi + 1] << (32 - bo));
        return v & l_mask;
    }
    const int n_lo = total_bits - bit_pos;
    const int wi = bit_pos >> 5;
    const int bo = bit_pos & 31;
    uint32_t lo = w[wi] >> bo;
    if (bo + n_lo > 32) lo |= (w[wi + 1] << (32 - bo));
    lo &= ((1u << n_lo) - 1u);
    const uint32_t hi = w[0] & ((1u << (L - n_lo)) - 1u);
    return lo | (hi << n_lo);
}

static inline bool host_rate_params(int rate_id, int& B, int& k_step, int& L) {
    switch (rate_id) {
        case 0: B = 12; k_step = 3; L = 11; return true;
        case 1: B = 16; k_step = 4; L = 12; return true;
        case 3: B = 20; k_step = 5; L = 13; return true;
        case 5: B = 24; k_step = 6; L = 14; return true;
        case 6: B = 28; k_step = 7; L = 14; return true;
        case 7: B = 32; k_step = 8; L = 14; return true;
        default: return false;
    }
}

} // namespace bvt_v33_pair8k

// =============================================================================
// 4. C ABI Exports
// =============================================================================

extern "C" {

int bvt_v33_pair8k_encode_blk32_device(
    int rate_id,
    const float* target,
    const float* h_diag,
    const uint16_t* g_pair4096_h2,
    const uint8_t* prev_v,
    float hyst_bonus,
    float* q_out,
    uint8_t* v_out,
    int N,
    int wava_revs,
    int top_k_fallback,
    int h_per_row,
    void* stream_vp
) {
#if defined(__CUDACC__)
    if (N < 0) return -1;
    if (N == 0) return 0;
    if (target == nullptr || h_diag == nullptr || g_pair4096_h2 == nullptr || q_out == nullptr) return -4;
    const half2* p = reinterpret_cast<const half2*>(g_pair4096_h2);
    cudaStream_t stream = static_cast<cudaStream_t>(stream_vp);
    // Unlock max SMEM carveout (100 KiB on sm_120a/sm_121a) so 4 CTAs/SM fit at ~18-23 KiB/CTA.
    static bool s_carveout_init = false;
    if (!s_carveout_init) {
        (void)cudaFuncSetAttribute(bvt_v33_pair8k::k_pair8k_wava_blk32<3, 11, 8, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(bvt_v33_pair8k::k_pair8k_wava_blk32<4, 12, 8, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(bvt_v33_pair8k::k_pair8k_wava_blk32<5, 13, 8, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(bvt_v33_pair8k::k_pair8k_wava_blk32<6, 14, 8, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(bvt_v33_pair8k::k_pair8k_wava_blk32<7, 14, 7, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(bvt_v33_pair8k::k_pair8k_wava_blk32<8, 14, 6, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        s_carveout_init = true;
    }
    const int grid = (N < 1504) ? N : 1504;
    switch (rate_id) {
        case 0:
            bvt_v33_pair8k::k_pair8k_wava_blk32<3, 11, 8, 4><<<grid, 256, 0, stream>>>(
                target, h_diag, p, prev_v, hyst_bonus, q_out, v_out, N, wava_revs, top_k_fallback, h_per_row);
            break;
        case 1:
            bvt_v33_pair8k::k_pair8k_wava_blk32<4, 12, 8, 4><<<grid, 256, 0, stream>>>(
                target, h_diag, p, prev_v, hyst_bonus, q_out, v_out, N, wava_revs, top_k_fallback, h_per_row);
            break;
        case 3:
            bvt_v33_pair8k::k_pair8k_wava_blk32<5, 13, 8, 4><<<grid, 256, 0, stream>>>(
                target, h_diag, p, prev_v, hyst_bonus, q_out, v_out, N, wava_revs, top_k_fallback, h_per_row);
            break;
        case 5:
            bvt_v33_pair8k::k_pair8k_wava_blk32<6, 14, 8, 4><<<grid, 256, 0, stream>>>(
                target, h_diag, p, prev_v, hyst_bonus, q_out, v_out, N, wava_revs, top_k_fallback, h_per_row);
            break;
        case 6:
            bvt_v33_pair8k::k_pair8k_wava_blk32<7, 14, 7, 4><<<grid, 128, 0, stream>>>(
                target, h_diag, p, prev_v, hyst_bonus, q_out, v_out, N, wava_revs, top_k_fallback, h_per_row);
            break;
        case 7:
            bvt_v33_pair8k::k_pair8k_wava_blk32<8, 14, 6, 4><<<grid, 64, 0, stream>>>(
                target, h_diag, p, prev_v, hyst_bonus, q_out, v_out, N, wava_revs, top_k_fallback, h_per_row);
            break;
        default:
            return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
#else
    (void)rate_id; (void)target; (void)h_diag; (void)g_pair4096_h2; (void)prev_v;
    (void)hyst_bonus; (void)q_out; (void)v_out; (void)N; (void)wava_revs; (void)top_k_fallback;
    (void)h_per_row; (void)stream_vp;
    return -1;
#endif
}

int bvt_v33_pair8k_unpack_device(
    const uint8_t* codes,
    int rate_id,
    const uint16_t* g_pair4096_h2,
    const uint16_t* row_scale_fp16,
    float* out_f32,
    int N,
    int K,
    void* stream_vp
) {
#if defined(__CUDACC__)
    if (N <= 0 || K <= 0 || (N % 16) != 0 || (K % 128) != 0) return -1;
    const half2* p = reinterpret_cast<const half2*>(g_pair4096_h2);
    const half* rs = reinterpret_cast<const half*>(row_scale_fp16);
    cudaStream_t stream = static_cast<cudaStream_t>(stream_vp);
    const int total_sbs = (N >> 4) * (K >> 7);
    const int warps_per_cta = 8;
    int grid = (total_sbs + warps_per_cta - 1) / warps_per_cta;
    if (grid > 752) grid = 752;
    switch (rate_id) {
        case 0:
            bvt_v33_pair8k::k_pair8k_unpack_k32<0><<<grid, 256, 0, stream>>>(codes, p, rs, out_f32, N, K);
            break;
        case 1:
            bvt_v33_pair8k::k_pair8k_unpack_k32<1><<<grid, 256, 0, stream>>>(codes, p, rs, out_f32, N, K);
            break;
        case 3:
            bvt_v33_pair8k::k_pair8k_unpack_k32<3><<<grid, 256, 0, stream>>>(codes, p, rs, out_f32, N, K);
            break;
        case 5:
            bvt_v33_pair8k::k_pair8k_unpack_k32<5><<<grid, 256, 0, stream>>>(codes, p, rs, out_f32, N, K);
            break;
        case 6:
            bvt_v33_pair8k::k_pair8k_unpack_k32<6><<<grid, 256, 0, stream>>>(codes, p, rs, out_f32, N, K);
            break;
        case 7:
            bvt_v33_pair8k::k_pair8k_unpack_k32<7><<<grid, 256, 0, stream>>>(codes, p, rs, out_f32, N, K);
            break;
        default:
            return -2;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
#else
    (void)codes; (void)rate_id; (void)g_pair4096_h2; (void)row_scale_fp16;
    (void)out_f32; (void)N; (void)K; (void)stream_vp;
    return -1;
#endif
}

int bvt_v33_pair8k_decode_host(
    const uint8_t* codes,
    int rate_id,
    const uint16_t* pair4096_u16,
    const uint16_t* row_scale_fp16,
    float* out_f32,
    int N,
    int K
) {
    int B = 0, k_step = 0, L = 0;
    if (N <= 0 || K <= 0 || (N % 16) != 0 || (K % 128) != 0) return -1;
    if (!bvt_v33_pair8k::host_rate_params(rate_id, B, k_step, L)) return -2;
    const int total_bits = 4 * B;
    const int sb_bytes = 32 * B;
    const int n_n16 = N >> 4;
    const int n_k128 = K >> 7;

    float lut0[4096], lut1[4096];
    for (int i = 0; i < 4096; ++i) {
        const uint16_t packed = pair4096_u16[i];
        lut0[i] = bvt_v33_pair8k::host_e4m3_to_f32(static_cast<uint8_t>(packed & 0xFFu));
        lut1[i] = bvt_v33_pair8k::host_e4m3_to_f32(static_cast<uint8_t>(packed >> 8));
    }

    for (int n16 = 0; n16 < n_n16; ++n16) {
        for (int k128 = 0; k128 < n_k128; ++k128) {
            const uint8_t* sb = codes + static_cast<size_t>(n16 * n_k128 + k128) * sb_bytes;
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t a[4] = {0u, 0u, 0u, 0u};
                uint32_t b[4] = {0u, 0u, 0u, 0u};
                if (B == 12) {
                    uint32_t v0[2] = {0u, 0u};
                    uint32_t m16 = 0u;
                    std::memcpy(v0, sb + lane * 8, 8);
                    std::memcpy(&m16, sb + 256 + lane * 4, 4);
                    a[0] = v0[0]; b[0] = v0[1];
                    a[1] = m16 & 0xFFFFu; b[1] = m16 >> 16;
                } else {
                    uint32_t v0[4] = {0u, 0u, 0u, 0u};
                    std::memcpy(v0, sb + lane * 16, 16);
                    a[0] = v0[0]; a[1] = v0[1]; b[0] = v0[2]; b[1] = v0[3];
                }
                if (B == 20) {
                    uint32_t e16 = 0u;
                    std::memcpy(&e16, sb + 512 + lane * 4, 4);
                    a[2] = e16 & 0xFFFFu; b[2] = e16 >> 16;
                } else if (B == 24) {
                    uint32_t v1[2] = {0u, 0u};
                    std::memcpy(v1, sb + 512 + lane * 8, 8);
                    a[2] = v1[0]; b[2] = v1[1];
                } else if (B == 28) {
                    uint32_t v1[2] = {0u, 0u};
                    uint32_t h16 = 0u;
                    std::memcpy(v1, sb + 512 + lane * 8, 8);
                    std::memcpy(&h16, sb + 768 + lane * 4, 4);
                    a[2] = v1[0]; b[2] = v1[1];
                    a[3] = h16 & 0xFFFFu; b[3] = h16 >> 16;
                } else if (B == 32) {
                    uint32_t v1[4] = {0u, 0u, 0u, 0u};
                    std::memcpy(v1, sb + 512 + lane * 16, 16);
                    a[2] = v1[0]; a[3] = v1[1]; b[2] = v1[2]; b[3] = v1[3];
                }

                const int r8 = lane >> 2;
                const int t_col = lane & 3;
                const int row0 = (n16 << 4) + r8;
                const int row1 = row0 + 8;
                const float rs0 = (row_scale_fp16 != nullptr) ? bvt_v33_pair8k::host_fp16_to_f32(row_scale_fp16[row0]) : 1.0f;
                const float rs1 = (row_scale_fp16 != nullptr) ? bvt_v33_pair8k::host_fp16_to_f32(row_scale_fp16[row1]) : 1.0f;
                float* dst0 = out_f32 + static_cast<size_t>(row0) * K + (k128 << 7);
                float* dst1 = out_f32 + static_cast<size_t>(row1) * K + (k128 << 7);

                for (int step = 0; step < 16; ++step) {
                    const int ks = step >> 2;
                    const int half_i = (step >> 1) & 1;
                    const int j2 = (step & 1) << 1;
                    const int col_off = (ks << 5) + (half_i << 4) + (t_col << 2) + j2;

                    const uint32_t wa = bvt_v33_pair8k::host_extract_l_bits_circular(a, step * k_step, L, total_bits);
                    const uint32_t wb = bvt_v33_pair8k::host_extract_l_bits_circular(b, step * k_step, L, total_bits);

                    float fa0 = lut0[wa & 0xFFFu], fa1 = lut1[wa & 0xFFFu];
                    float fb0 = lut0[wb & 0xFFFu], fb1 = lut1[wb & 0xFFFu];
                    if (L == 13) {
                        if ((wa >> 12) & 1u) { fa0 = -fa0; fa1 = -fa1; }
                        if ((wb >> 12) & 1u) { fb0 = -fb0; fb1 = -fb1; }
                    } else if (L == 14) {
                        if ((wa >> 12) & 1u) fa0 = -fa0;
                        if ((wa >> 13) & 1u) fa1 = -fa1;
                        if ((wb >> 12) & 1u) fb0 = -fb0;
                        if ((wb >> 13) & 1u) fb1 = -fb1;
                    }
                    dst0[col_off + 0] = fa0 * rs0;
                    dst0[col_off + 1] = fa1 * rs0;
                    dst1[col_off + 0] = fb0 * rs1;
                    dst1[col_off + 1] = fb1 * rs1;
                }
            }
        }
    }
    return 0;
}

} // extern "C"
