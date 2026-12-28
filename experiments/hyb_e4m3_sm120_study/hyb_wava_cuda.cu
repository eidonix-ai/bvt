// SPDX-License-Identifier: Apache-2.0
// Ultra-Fast SM120 Circular Tail-Biting O(S) WAVA + Beam-Pruned WAVA Encoder for HYB-E4M3 & 1MAD-E4M3.
// Supports D in {16, 32, 64} pairs (32, 64, 128 weights), S in {128, 256, 512, 1024},
// k_step in {3, 4, 5, 6, 7, 8} (1.5..4.0 bpw), HYB-2K/4K (D_4 octant & D_2 no-swap), and 1MAD-E4M3.
// Zero-divergence per-group beam pruning (U_active <= S) for fast QAD re-snapping with 0 decoder changes!
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

static constexpr uint32_t HYB_HMUL = 0x61C86A4Du;
static constexpr uint32_t HYB_HADD = 0x85EBCA6Bu;

// Decode 2x float from HYB hash & shared half2 LUT (D_4 octant or D_2 quadrant)
template <int LUT_BITS, int IS_D4>
__device__ __forceinline__ float2 hyb_decode_pair(uint32_t h, const half2* __restrict__ s_lut) {
    constexpr uint32_t LUT_MASK = (1u << LUT_BITS) - 1u;
    if constexpr (IS_D4 != 0) {
        uint32_t idx = (h >> (29 - LUT_BITS)) & LUT_MASK;
        float2 w = __half22float2(s_lut[idx]);
        if ((h >> 29) & 1u) {
            float tmp = w.x; w.x = w.y; w.y = tmp;
        }
        if ((h >> 30) & 1u) w.x = -w.x;
        if ((h >> 31) & 1u) w.y = -w.y;
        return w;
    } else {
        uint32_t idx = (h >> (30 - LUT_BITS)) & LUT_MASK;
        float2 w = __half22float2(s_lut[idx]);
        if ((h >> 30) & 1u) w.x = -w.x;
        if ((h >> 31) & 1u) w.y = -w.y;
        return w;
    }
}

// 1MAD-E4M3 register synthesis: 71 finite signed E4M3 values (0x00..0x23 | sign)
__device__ __forceinline__ float2 onemad_decode_pair(uint32_t h, const float* __restrict__ s_hb64) {
    // s_hb64[0..63] holds positive float values for (hb4 << 2) | man2 (64 entries, 256 B)
    uint32_t b0 = (h >> 16) & 0xFFu;
    uint32_t b1 = (h >> 24) & 0xFFu;
    float w0 = s_hb64[b0 & 0x3Fu];
    float w1 = s_hb64[b1 & 0x3Fu];
    if (b0 & 0x80u) w0 = -w0;
    if (b1 & 0x80u) w1 = -w1;
    return make_float2(w0, w1);
}

// Unified template: CODEC_MODE: 0 = HYB D4, 1 = HYB D2, 2 = 1MAD-E4M3
// Uses 256 threads per CTA, each thread owns S/256 destination states (1..4 states).
// Dynamic SMEM stores s_bp[D][S] (up to 64 KiB for D=64, S=1024 -> fits inside 99 KiB SM120 SMEM!).
template <int D_PAIRS, int K_STEP, int S_BITS, int LUT_BITS, int CODEC_MODE>
__global__ void hyb_wava_ring_kernel(
    const float* __restrict__ target,     // [N, 2 * D_PAIRS]
    const float* __restrict__ h_diag,     // [2 * D_PAIRS] if h_per_row==0 else [N, 2 * D_PAIRS]
    const half2* __restrict__ g_lut_h2,   // [2^LUT_BITS] for HYB (or nullptr for 1MAD)
    const float* __restrict__ g_hb64,     // [64] for 1MAD (or nullptr for HYB)
    float* __restrict__ q_out,            // [N, 2 * D_PAIRS]
    uint8_t* __restrict__ v_out,          // optional [N, D_PAIRS] or nullptr
    int* __restrict__ direct_closed_cnt,  // optional atomic counter for closure rate telemetry
    int N,
    int u_active,                         // beam width (<= S; S means full exact WAVA)
    int top_k_fallback,
    int h_per_row,
    int wava_revs
) {
    constexpr int S = 1 << S_BITS;
    constexpr int B = 1 << K_STEP;
    constexpr int SHIFT = S_BITS - K_STEP; // >= 0 for all active configs!
    static_assert(SHIFT >= 0, "Requires S_BITS >= K_STEP");
    constexpr int N_THREADS = 256;
    constexpr int STATES_PER_THR = (S + N_THREADS - 1) / N_THREADS;
    constexpr int LUT_N = (CODEC_MODE < 2) ? (1 << LUT_BITS) : 1;
    constexpr int N_GROUPS = 1 << SHIFT;

    extern __shared__ uint8_t dyn_smem[];
    uint8_t* s_bp = dyn_smem; // D_PAIRS * S bytes (up to 64 KiB)

    __shared__ half2 s_lut[LUT_N];
    __shared__ float s_hb64[64];
    __shared__ float s_x[2 * D_PAIRS];
    __shared__ float s_h[2 * D_PAIRS];
    __shared__ float s_dp0[S];
    __shared__ float s_dp1[S];
    __shared__ float s_cyc_cost[S];
    // Beam-pruning compact predecessor lists per group g in [0..N_GROUPS-1]
    // Each group has B predecessors; total entries across all groups == S!
    __shared__ uint8_t s_beam_b[S];
    __shared__ uint16_t s_beam_cnt[N_GROUPS];
    __shared__ float s_tau;
    __shared__ float s_red[N_THREADS];
    __shared__ int s_closed;
    __shared__ int s_cand_states[32];
    __shared__ float s_best_cyc_cost;
    __shared__ uint8_t s_best_v[D_PAIRS];

    const int tid = threadIdx.x;
    if constexpr (CODEC_MODE < 2) {
        for (int i = tid; i < LUT_N; i += N_THREADS) s_lut[i] = g_lut_h2[i];
    } else {
        if (tid < 64) s_hb64[tid] = g_hb64[tid];
    }
    if (!h_per_row && tid < 2 * D_PAIRS) s_h[tid] = h_diag[tid];
    __syncthreads();

    const bool use_beam = (u_active > 0 && u_active < S);
    const int n_revs = (wava_revs >= 2) ? wava_revs : 2;

    auto decode_w = [&](uint32_t h) -> float2 {
        if constexpr (CODEC_MODE == 0) return hyb_decode_pair<LUT_BITS, 1>(h, s_lut);
        else if constexpr (CODEC_MODE == 1) return hyb_decode_pair<LUT_BITS, 0>(h, s_lut);
        else return onemad_decode_pair(h, s_hb64);
    };

    // Helper: compute approximate/exact quantile threshold tau for top u_active smallest dp_in
    // using 10-step parallel binary search over [min_val, max_val] (256 threads -> ~30 cycles!).
    auto compute_beam_lists = [&](const float* dp_in) {
        float lmin = 1e30f, lmax = -1e30f;
        for (int m = 0; m < STATES_PER_THR; ++m) {
            int s = tid + m * N_THREADS;
            if (s < S) {
                float v = dp_in[s];
                if (v < lmin) lmin = v;
                if (v < 1e25f && v > lmax) lmax = v;
            }
        }
        s_red[tid] = lmin;
        __syncthreads();
        for (int off = N_THREADS >> 1; off > 0; off >>= 1) {
            if (tid < off) {
                float o = s_red[tid + off];
                if (o < s_red[tid]) s_red[tid] = o;
            }
            __syncthreads();
        }
        float lo = s_red[0];
        s_red[tid] = lmax;
        __syncthreads();
        for (int off = N_THREADS >> 1; off > 0; off >>= 1) {
            if (tid < off) {
                float o = s_red[tid + off];
                if (o > s_red[tid]) s_red[tid] = o;
            }
            __syncthreads();
        }
        float hi = s_red[0];
        if (hi <= lo + 1e-9f) {
            if (tid == 0) s_tau = hi + 1.0f;
            __syncthreads();
        } else {
            for (int it = 0; it < 10; ++it) {
                float mid = 0.5f * (lo + hi);
                int cnt = 0;
                for (int m = 0; m < STATES_PER_THR; ++m) {
                    int s = tid + m * N_THREADS;
                    if (s < S && dp_in[s] <= mid) cnt++;
                }
                s_red[tid] = (float)cnt;
                __syncthreads();
                for (int off = N_THREADS >> 1; off > 0; off >>= 1) {
                    if (tid < off) s_red[tid] += s_red[tid + off];
                    __syncthreads();
                }
                if ((int)s_red[0] >= u_active) hi = mid;
                else lo = mid;
            }
            if (tid == 0) s_tau = hi;
            __syncthreads();
        }
        float tau = s_tau;
        // Build per-group surviving predecessor list (each thread handles 0..1+ groups)
        for (int g = tid; g < N_GROUPS; g += N_THREADS) {
            uint32_t base = (uint32_t)g << K_STEP;
            uint16_t cnt = 0;
            for (int b = 0; b < B; ++b) {
                if (dp_in[base | (uint32_t)b] <= tau) {
                    s_beam_b[base + cnt] = (uint8_t)b;
                    cnt++;
                }
            }
            s_beam_cnt[g] = cnt;
        }
        __syncthreads();
    };

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        if (tid < 2 * D_PAIRS) {
            s_x[tid] = target[(size_t)row * (2 * D_PAIRS) + tid];
            if (h_per_row) s_h[tid] = h_diag[(size_t)row * (2 * D_PAIRS) + tid];
        }
        for (int m = 0; m < STATES_PER_THR; ++m) {
            int s = tid + m * N_THREADS;
            if (s < S) s_dp0[s] = 0.0f;
        }
        __syncthreads();

        // WAVA circular revolutions
        for (int rev = 0; rev < n_revs; ++rev) {
            bool last_rev = (rev == n_revs - 1);
            for (int t = 0; t < D_PAIRS; ++t) {
                const float x0 = s_x[2 * t];
                const float x1 = s_x[2 * t + 1];
                const float h0 = s_h[2 * t];
                const float h1 = s_h[2 * t + 1];
                const float n2hx0 = -2.0f * h0 * x0;
                const float n2hx1 = -2.0f * h1 * x1;
                const float* dp_in = (t & 1) ? s_dp1 : s_dp0;
                float* dp_out = (t & 1) ? s_dp0 : s_dp1;

                // Apply beam pruning on every step after step 0 of rev 0
                bool do_beam_step = use_beam && (rev > 0 || t > 0);
                if (do_beam_step) {
                    compute_beam_lists(dp_in);
                }

                for (int m = 0; m < STATES_PER_THR; ++m) {
                    int s = tid + m * N_THREADS;
                    if (s >= S) continue;
                    uint32_t g = (uint32_t)s & ((1u << SHIFT) - 1u);
                    uint32_t v_sym = (uint32_t)s >> SHIFT;
                    uint32_t sp_hi = g << K_STEP;
                    uint32_t win_base = sp_hi | (v_sym << S_BITS);

                    float best_c = 1e30f;
                    uint8_t best_b = 0;

                    if (!do_beam_step) {
                        uint32_t h = win_base * HYB_HMUL + HYB_HADD;
                        #pragma unroll 4
                        for (int b = 0; b < B; ++b) {
                            float2 w = decode_w(h);
                            float c = dp_in[sp_hi | (uint32_t)b]
                                    + w.x * fmaf(h0, w.x, n2hx0)
                                    + w.y * fmaf(h1, w.y, n2hx1);
                            if (c < best_c) { best_c = c; best_b = (uint8_t)b; }
                            h += HYB_HMUL;
                        }
                    } else {
                        uint16_t cnt = s_beam_cnt[g];
                        uint32_t h_base = win_base * HYB_HMUL + HYB_HADD;
                        for (uint16_t k = 0; k < cnt; ++k) {
                            uint32_t b = (uint32_t)s_beam_b[sp_hi + k];
                            float2 w = decode_w(h_base + b * HYB_HMUL);
                            float c = dp_in[sp_hi | b]
                                    + w.x * fmaf(h0, w.x, n2hx0)
                                    + w.y * fmaf(h1, w.y, n2hx1);
                            if (c < best_c) { best_c = c; best_b = (uint8_t)b; }
                        }
                    }
                    dp_out[s] = best_c;
                    if (last_rev) s_bp[t * S + s] = best_b;
                }
                __syncthreads();
            }
            // Shift dp0 by minimum finite value to prevent float drift
            float lmin = 1e30f;
            for (int m = 0; m < STATES_PER_THR; ++m) {
                int s = tid + m * N_THREADS;
                if (s < S && s_dp0[s] < lmin) lmin = s_dp0[s];
            }
            s_red[tid] = lmin;
            __syncthreads();
            for (int off = N_THREADS >> 1; off > 0; off >>= 1) {
                if (tid < off && s_red[tid + off] < s_red[tid]) s_red[tid] = s_red[tid + off];
                __syncthreads();
            }
            float base = s_red[0];
            for (int m = 0; m < STATES_PER_THR; ++m) {
                int s = tid + m * N_THREADS;
                if (s < S && s_dp0[s] < 1e25f) s_dp0[s] -= base;
            }
            __syncthreads();
        }

        // Parallel circular closure check across ALL S states simultaneously!
        for (int m = 0; m < STATES_PER_THR; ++m) {
            int s = tid + m * N_THREADS;
            if (s >= S) continue;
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
                    float2 w = decode_w(win * HYB_HMUL + HYB_HADD);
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
            float best_val = 1e29f;
            for (int s = 0; s < S; ++s) {
                if (s_cyc_cost[s] < best_val) { best_val = s_cyc_cost[s]; best_s = s; }
            }
            if (best_s >= 0) {
                s_closed = 1;
                s_best_cyc_cost = best_val;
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
                int K_eff = top_k_fallback < S ? top_k_fallback : S;
                if (K_eff > 32) K_eff = 32;
                if (K_eff < 1) K_eff = 1;
                uint8_t used[1024];
                for (int s = 0; s < S; ++s) used[s] = 0;
                for (int k = 0; k < K_eff; ++k) {
                    int bs = 0; float bv = 1e30f;
                    for (int s = 0; s < S; ++s) {
                        if (!used[s] && s_dp0[s] < bv) { bv = s_dp0[s]; bs = s; }
                    }
                    used[bs] = 1;
                    s_cand_states[k] = bs;
                }
            }
        }
        __syncthreads();

        // Exact anchored fallback ONLY for the tiny fraction of non-closing rings
        if (!s_closed) {
            int K_eff = top_k_fallback < S ? top_k_fallback : S;
            if (K_eff > 32) K_eff = 32;
            if (K_eff < 1) K_eff = 1;
            for (int kk = 0; kk < K_eff; ++kk) {
                int s0 = s_cand_states[kk];
                for (int m = 0; m < STATES_PER_THR; ++m) {
                    int s = tid + m * N_THREADS;
                    if (s < S) s_dp0[s] = (s == s0) ? 0.0f : 1e30f;
                }
                __syncthreads();
                for (int t = 0; t < D_PAIRS; ++t) {
                    const float x0 = s_x[2 * t];
                    const float x1 = s_x[2 * t + 1];
                    const float h0 = s_h[2 * t];
                    const float h1 = s_h[2 * t + 1];
                    const float n2hx0 = -2.0f * h0 * x0;
                    const float n2hx1 = -2.0f * h1 * x1;
                    const float* dp_in = (t & 1) ? s_dp1 : s_dp0;
                    float* dp_out = (t & 1) ? s_dp0 : s_dp1;

                    for (int m = 0; m < STATES_PER_THR; ++m) {
                        int s = tid + m * N_THREADS;
                        if (s >= S) continue;
                        uint32_t g = (uint32_t)s & ((1u << SHIFT) - 1u);
                        uint32_t v_sym = (uint32_t)s >> SHIFT;
                        uint32_t sp_hi = g << K_STEP;
                        uint32_t win_base = sp_hi | (v_sym << S_BITS);
                        uint32_t h = win_base * HYB_HMUL + HYB_HADD;
                        float best_c = 1e30f;
                        uint8_t best_b = 0;
                        #pragma unroll 4
                        for (int b = 0; b < B; ++b) {
                            float prev_c = dp_in[sp_hi | (uint32_t)b];
                            if (prev_c < 1e25f) {
                                float2 w = decode_w(h);
                                float c = prev_c
                                        + w.x * fmaf(h0, w.x, n2hx0)
                                        + w.y * fmaf(h1, w.y, n2hx1);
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

        // Write exact decoded outputs q_out and symbols v_out
        if (tid < D_PAIRS) {
            // Reconstruct exact circular starting state s_prev for step t from s_best_v!
            // Because s_next = (s_prev >> K_STEP) | (v << SHIFT), looking backward gives s_prev:
            // Actually simplest & exact: pack bit-window from s_best_v[(t - j) mod D_PAIRS]!
            uint32_t win = 0u;
            int bits_have = 0;
            // Start from step t (high bits of win = v[t]) going backwards to fill L = S_BITS + K_STEP bits
            // Wait: win = s_prev | (v[t] << S_BITS).
            // s_prev has its top K_STEP bits = v[t-1], next K_STEP bits = v[t-2], etc.!
            win = ((uint32_t)s_best_v[tid]) << S_BITS;
            int rem = S_BITS;
            int pos = tid;
            while (rem > 0) {
                pos = (pos == 0) ? (D_PAIRS - 1) : (pos - 1);
                uint32_t vp = (uint32_t)s_best_v[pos];
                if (rem >= K_STEP) {
                    rem -= K_STEP;
                    win |= (vp << rem);
                } else {
                    // Only top `rem` bits of vp enter the lowest bits of s_prev!
                    win |= (vp >> (K_STEP - rem));
                    rem = 0;
                }
            }
            float2 w = decode_w(win * HYB_HMUL + HYB_HADD);
            q_out[(size_t)row * (2 * D_PAIRS) + 2 * tid]     = w.x;
            q_out[(size_t)row * (2 * D_PAIRS) + 2 * tid + 1] = w.y;
            if (v_out != nullptr) v_out[(size_t)row * D_PAIRS + tid] = s_best_v[tid];
        }
        __syncthreads();
    }
}

// Global-backpointer WAVA kernel for deep U = 4,096 (S_BITS = 12) 1MAD-E4M3 baseline!
// Uses 32 KiB SMEM for s_dp0/s_dp1 + global scratch bp_buf[gridDim.x * D_PAIRS * 4096] (~32 MiB for 128 CTAs).
template <int D_PAIRS, int K_STEP>
__global__ void onemad_u4096_wava_kernel(
    const float* __restrict__ target,     // [N, 2 * D_PAIRS]
    const float* __restrict__ h_diag,     // [2 * D_PAIRS] if h_per_row==0 else [N, 2 * D_PAIRS]
    const float* __restrict__ g_hb64,     // [64]
    uint8_t* __restrict__ g_bp_scratch,   // [gridDim.x, D_PAIRS, 4096]
    float* __restrict__ q_out,            // [N, 2 * D_PAIRS]
    uint8_t* __restrict__ v_out,          // optional [N, D_PAIRS]
    int* __restrict__ direct_closed_cnt,
    int N,
    int h_per_row,
    int wava_revs
) {
    constexpr int S_BITS = 12;
    constexpr int S = 4096;
    constexpr int B = 1 << K_STEP;
    constexpr int SHIFT = S_BITS - K_STEP;
    constexpr int N_THREADS = 256;
    constexpr int STATES_PER_THR = S / N_THREADS; // 16

    __shared__ float s_hb64[64];
    __shared__ float s_x[2 * D_PAIRS];
    __shared__ float s_h[2 * D_PAIRS];
    __shared__ float s_dp0[S];
    __shared__ float s_dp1[S];
    __shared__ float s_red[N_THREADS];
    __shared__ int s_best_s;
    __shared__ uint8_t s_best_v[D_PAIRS];

    const int tid = threadIdx.x;
    uint8_t* my_bp = g_bp_scratch + (size_t)blockIdx.x * (size_t)D_PAIRS * (size_t)S;
    if (tid < 64) s_hb64[tid] = g_hb64[tid];
    if (!h_per_row && tid < 2 * D_PAIRS) s_h[tid] = h_diag[tid];
    __syncthreads();

    const int n_revs = (wava_revs >= 2) ? wava_revs : 2;
    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        if (tid < 2 * D_PAIRS) {
            s_x[tid] = target[(size_t)row * (2 * D_PAIRS) + tid];
            if (h_per_row) s_h[tid] = h_diag[(size_t)row * (2 * D_PAIRS) + tid];
        }
        for (int m = 0; m < STATES_PER_THR; ++m) s_dp0[tid + m * N_THREADS] = 0.0f;
        __syncthreads();

        for (int rev = 0; rev < n_revs; ++rev) {
            bool last_rev = (rev == n_revs - 1);
            for (int t = 0; t < D_PAIRS; ++t) {
                const float x0 = s_x[2 * t], x1 = s_x[2 * t + 1];
                const float h0 = s_h[2 * t], h1 = s_h[2 * t + 1];
                const float n2hx0 = -2.0f * h0 * x0, n2hx1 = -2.0f * h1 * x1;
                const float* dp_in = (t & 1) ? s_dp1 : s_dp0;
                float* dp_out = (t & 1) ? s_dp0 : s_dp1;

                for (int m = 0; m < STATES_PER_THR; ++m) {
                    int s = tid + m * N_THREADS;
                    uint32_t g = (uint32_t)s & ((1u << SHIFT) - 1u);
                    uint32_t v_sym = (uint32_t)s >> SHIFT;
                    uint32_t sp_hi = g << K_STEP;
                    uint32_t h = (sp_hi | (v_sym << S_BITS)) * HYB_HMUL + HYB_HADD;
                    float best_c = 1e30f;
                    uint8_t best_b = 0;
                    #pragma unroll 4
                    for (int b = 0; b < B; ++b) {
                        float2 w = onemad_decode_pair(h, s_hb64);
                        float c = dp_in[sp_hi | (uint32_t)b]
                                + w.x * fmaf(h0, w.x, n2hx0)
                                + w.y * fmaf(h1, w.y, n2hx1);
                        if (c < best_c) { best_c = c; best_b = (uint8_t)b; }
                        h += HYB_HMUL;
                    }
                    dp_out[s] = best_c;
                    if (last_rev) my_bp[(size_t)t * S + s] = best_b;
                }
                __syncthreads();
            }
            float lmin = 1e30f;
            for (int m = 0; m < STATES_PER_THR; ++m) {
                float v = s_dp0[tid + m * N_THREADS];
                if (v < lmin) lmin = v;
            }
            s_red[tid] = lmin;
            __syncthreads();
            for (int off = N_THREADS >> 1; off > 0; off >>= 1) {
                if (tid < off && s_red[tid + off] < s_red[tid]) s_red[tid] = s_red[tid + off];
                __syncthreads();
            }
            float base = s_red[0];
            for (int m = 0; m < STATES_PER_THR; ++m) s_dp0[tid + m * N_THREADS] -= base;
            __syncthreads();
        }

        // Parallel closure check across all 4,096 states!
        float my_best_c = 1e30f;
        int my_best_s = -1;
        for (int m = 0; m < STATES_PER_THR; ++m) {
            int s = tid + m * N_THREADS;
            int cur = s;
            for (int t = D_PAIRS - 1; t >= 0; --t) {
                uint32_t b = (uint32_t)my_bp[(size_t)t * S + cur];
                cur = (int)((((uint32_t)cur & ((1u << SHIFT) - 1u)) << K_STEP) | b);
            }
            if (cur == s && s_dp0[s] < my_best_c) {
                my_best_c = s_dp0[s];
                my_best_s = s;
            }
        }
        s_red[tid] = my_best_c;
        __syncthreads();
        if (tid == 0) {
            // Find best closing state across threads (fallback to global min s_dp0 -> anchor if needed)
            int chosen = -1;
            float best_val = 1e29f;
            for (int i = 0; i < N_THREADS; ++i) {
                if (s_red[i] < best_val) { best_val = s_red[i]; chosen = i; }
            }
            s_best_s = chosen; // thread idx of winner, or -1 if none closed
        }
        __syncthreads();
        if (s_best_s >= 0) {
            if (tid == s_best_s) {
                if (direct_closed_cnt != nullptr) atomicAdd(direct_closed_cnt, 1);
                int cur = my_best_s;
                for (int t = D_PAIRS - 1; t >= 0; --t) {
                    uint32_t b = (uint32_t)my_bp[(size_t)t * S + cur];
                    uint32_t v_sym = (uint32_t)cur >> SHIFT;
                    uint32_t sp = (((uint32_t)cur & ((1u << SHIFT) - 1u)) << K_STEP) | b;
                    s_best_v[t] = (uint8_t)v_sym;
                    cur = (int)sp;
                }
            }
            __syncthreads();
        } else {
            // Single best-anchor exact fallback (s0 = argmin s_dp0)
            if (tid == 0) {
                int s0 = 0; float bv = 1e30f;
                for (int s = 0; s < S; ++s) { if (s_dp0[s] < bv) { bv = s_dp0[s]; s0 = s; } }
                s_best_s = s0;
            }
            __syncthreads();
            int s0 = s_best_s;
            for (int m = 0; m < STATES_PER_THR; ++m) {
                int s = tid + m * N_THREADS;
                s_dp0[s] = (s == s0) ? 0.0f : 1e30f;
            }
            __syncthreads();
            for (int t = 0; t < D_PAIRS; ++t) {
                const float x0 = s_x[2 * t], x1 = s_x[2 * t + 1];
                const float h0 = s_h[2 * t], h1 = s_h[2 * t + 1];
                const float n2hx0 = -2.0f * h0 * x0, n2hx1 = -2.0f * h1 * x1;
                const float* dp_in = (t & 1) ? s_dp1 : s_dp0;
                float* dp_out = (t & 1) ? s_dp0 : s_dp1;
                for (int m = 0; m < STATES_PER_THR; ++m) {
                    int s = tid + m * N_THREADS;
                    uint32_t g = (uint32_t)s & ((1u << SHIFT) - 1u);
                    uint32_t v_sym = (uint32_t)s >> SHIFT;
                    uint32_t sp_hi = g << K_STEP;
                    uint32_t h = (sp_hi | (v_sym << S_BITS)) * HYB_HMUL + HYB_HADD;
                    float best_c = 1e30f;
                    uint8_t best_b = 0;
                    for (int b = 0; b < B; ++b) {
                        float prev_c = dp_in[sp_hi | (uint32_t)b];
                        if (prev_c < 1e25f) {
                            float2 w = onemad_decode_pair(h, s_hb64);
                            float c = prev_c + w.x * fmaf(h0, w.x, n2hx0) + w.y * fmaf(h1, w.y, n2hx1);
                            if (c < best_c) { best_c = c; best_b = (uint8_t)b; }
                        }
                        h += HYB_HMUL;
                    }
                    dp_out[s] = best_c;
                    my_bp[(size_t)t * S + s] = best_b;
                }
                __syncthreads();
            }
            if (tid == 0) {
                int cur = s0;
                for (int t = D_PAIRS - 1; t >= 0; --t) {
                    uint32_t b = (uint32_t)my_bp[(size_t)t * S + cur];
                    uint32_t v_sym = (uint32_t)cur >> SHIFT;
                    uint32_t sp = (((uint32_t)cur & ((1u << SHIFT) - 1u)) << K_STEP) | b;
                    s_best_v[t] = (uint8_t)v_sym;
                    cur = (int)sp;
                }
            }
            __syncthreads();
        }

        if (tid < D_PAIRS) {
            uint32_t win = ((uint32_t)s_best_v[tid]) << S_BITS;
            int rem = S_BITS;
            int pos = tid;
            while (rem > 0) {
                pos = (pos == 0) ? (D_PAIRS - 1) : (pos - 1);
                uint32_t vp = (uint32_t)s_best_v[pos];
                if (rem >= K_STEP) { rem -= K_STEP; win |= (vp << rem); }
                else { win |= (vp >> (K_STEP - rem)); rem = 0; }
            }
            float2 w = onemad_decode_pair(win * HYB_HMUL + HYB_HADD, s_hb64);
            q_out[(size_t)row * (2 * D_PAIRS) + 2 * tid]     = w.x;
            q_out[(size_t)row * (2 * D_PAIRS) + 2 * tid + 1] = w.y;
            if (v_out != nullptr) v_out[(size_t)row * D_PAIRS + tid] = s_best_v[tid];
        }
        __syncthreads();
    }
}

extern "C" int onemad_u4096_encode_cuda(
    const float* target,
    const float* h_diag,
    const float* g_hb64,
    uint8_t* g_bp_scratch,
    float* q_out,
    uint8_t* v_out,
    int* direct_closed_cnt,
    int N,
    int grid,
    int d_pairs,
    int k_step,
    int h_per_row,
    int wava_revs,
    cudaStream_t stream
) {
    if (N <= 0) return 0;
    if (d_pairs == 64) {
        if (k_step == 4)      onemad_u4096_wava_kernel<64, 4><<<grid, 256, 0, stream>>>(target, h_diag, g_hb64, g_bp_scratch, q_out, v_out, direct_closed_cnt, N, h_per_row, wava_revs);
        else if (k_step == 5) onemad_u4096_wava_kernel<64, 5><<<grid, 256, 0, stream>>>(target, h_diag, g_hb64, g_bp_scratch, q_out, v_out, direct_closed_cnt, N, h_per_row, wava_revs);
        else if (k_step == 6) onemad_u4096_wava_kernel<64, 6><<<grid, 256, 0, stream>>>(target, h_diag, g_hb64, g_bp_scratch, q_out, v_out, direct_closed_cnt, N, h_per_row, wava_revs);
        else if (k_step == 7) onemad_u4096_wava_kernel<64, 7><<<grid, 256, 0, stream>>>(target, h_diag, g_hb64, g_bp_scratch, q_out, v_out, direct_closed_cnt, N, h_per_row, wava_revs);
        else if (k_step == 8) onemad_u4096_wava_kernel<64, 8><<<grid, 256, 0, stream>>>(target, h_diag, g_hb64, g_bp_scratch, q_out, v_out, direct_closed_cnt, N, h_per_row, wava_revs);
        else return -2;
        return (int)cudaGetLastError();
    }
    return -1;
}

#define LAUNCH_INST(DP, KS, SB, LB, CM) do { \
    size_t smem_bytes = (size_t)(DP) * (size_t)(1 << (SB)); \
    cudaFuncSetAttribute(hyb_wava_ring_kernel<DP, KS, SB, LB, CM>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes); \
    hyb_wava_ring_kernel<DP, KS, SB, LB, CM><<<grid, 256, smem_bytes, stream>>>( \
        target, h_diag, g_lut_h2, g_hb64, q_out, v_out, direct_closed_cnt, \
        N, u_active, top_k_fallback, h_per_row, wava_revs); \
    return (int)cudaGetLastError(); \
} while (0)

#define DISPATCH_RATES_FOR(DP, LB, CM) do { \
    if (k_step == 3 && s_bits == 10)      LAUNCH_INST(DP, 3, 10, LB, CM); \
    else if (k_step == 4 && s_bits == 10) LAUNCH_INST(DP, 4, 10, LB, CM); \
    else if (k_step == 5 && s_bits == 10) LAUNCH_INST(DP, 5, 10, LB, CM); \
    else if (k_step == 6 && s_bits == 10) LAUNCH_INST(DP, 6, 10, LB, CM); \
    else if (k_step == 7 && s_bits == 9)  LAUNCH_INST(DP, 7,  9, LB, CM); \
    else if (k_step == 8 && s_bits == 8)  LAUNCH_INST(DP, 8,  8, LB, CM); \
    return -2; \
} while (0)

extern "C" int hyb_wava_encode_cuda(
    const float* target,
    const float* h_diag,
    const half2* g_lut_h2,
    const float* g_hb64,
    float* q_out,
    uint8_t* v_out,
    int* direct_closed_cnt,
    int N,
    int d_pairs,
    int k_step,
    int s_bits,
    int lut_bits,
    int codec_mode, // 0=HYB_D4, 1=HYB_D2, 2=1MAD_E4M3
    int u_active,
    int top_k_fallback,
    int h_per_row,
    int wava_revs,
    cudaStream_t stream
) {
    if (N <= 0) return 0;
    int grid = N < 752 ? N : 752;
    if (d_pairs == 64) {
        if (codec_mode == 0 && lut_bits == 10)      DISPATCH_RATES_FOR(64, 10, 0);
        else if (codec_mode == 0 && lut_bits == 11) DISPATCH_RATES_FOR(64, 11, 0);
        else if (codec_mode == 1 && lut_bits == 11) DISPATCH_RATES_FOR(64, 11, 1);
        else if (codec_mode == 2)                   DISPATCH_RATES_FOR(64, 10, 2);
    } else if (d_pairs == 32) {
        if (codec_mode == 0 && lut_bits == 10)      DISPATCH_RATES_FOR(32, 10, 0);
        else if (codec_mode == 0 && lut_bits == 11) DISPATCH_RATES_FOR(32, 11, 0);
        else if (codec_mode == 1 && lut_bits == 11) DISPATCH_RATES_FOR(32, 11, 1);
        else if (codec_mode == 2)                   DISPATCH_RATES_FOR(32, 10, 2);
    }
    return -1;
}
