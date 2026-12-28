// SPDX-License-Identifier: Apache-2.0
// BVT v4 Fast Bank-Conflict-Free 1-Warp Lockstep WAVA & Halo-Wrap Encoder (SM120)
//
// 100% Bit-Exact with pack_circular_ring_u32 / sm120_bvt4_ldg128_abi.cu:
//   - LSB-first circular window convention:
//       win[p] = s_prev | (v[p] << S_BITS),   s_next = win[p] >> K_STEP
//   - Gather view for fixed s_next:
//       s_prev = ((s_next << K_STEP) & S_MASK) | pidx   (pidx in 0..B-1)
//       win    = (s_next << K_STEP) | pidx
//   - With swz_idx(idx) = idx ^ ((idx >> 5) & 31) ^ ((idx >> 10) & 31):
//       PROVABLY 0 SMEM bank conflicts across ALL rates R150..R400 AND S in {256..4096}!
//   - Uses hardware E4M3 uint16_t LUT directly in SMEM (8 KiB max -> 40.25 KiB total SMEM <= 48 KiB
//     -> GUARANTEED 2 CTAs/SM without dynamic SMEM opt-in, 100% bit-exact with SM120 decoder LUT!).
//   - Supports BOTH:
//       mode_halo == 0: exact 2-revolution WAVA + direct-closed fast exit + midpoint-anchor fallback
//       mode_halo == 1: single-pass Halo-Wrap (W_halo=16 warm-up + 64 body + midpoint-anchor fallback)
//   - Supports HYB-8K-D2 (MODE=1, 4096 LUT, 0 swap), HYB-4K-D4 (MODE=0, 2048 LUT, D4 swap),
//     AND locked 3.33-sigma 1MAD-E4M3 (MODE=2, 0 B LUT)!
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

static constexpr uint32_t HYB_HMUL = 0x61C86A4Du;
static constexpr uint32_t HYB_HADD = 0x85EBCA6Bu;

// Locked 3.33-sigma PAL_HB16 (bytes 0..15)
static constexpr uint32_t PAL_B0_3   = 0x08040400u;
static constexpr uint32_t PAL_B4_7   = 0x10100C0Cu;
static constexpr uint32_t PAL_B8_11  = 0x18181414u;
static constexpr uint32_t PAL_B12_15 = 0x201C1C18u;

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint32_t e2) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"((uint16_t)e2));
    return out;
}

__device__ __forceinline__ uint32_t ptx_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

// Decode 2 float weights directly from exact uint16_t E4M3 LUT (or 0 B 1MAD PAL_HB16) via SM120 cvt!
template <int MODE>
__device__ __forceinline__ float2 decode_pair_e4m3(uint32_t win, const uint16_t* __restrict__ s_lut) {
    uint32_t h = win * HYB_HMUL + HYB_HADD;
    uint32_t p;
    if constexpr (MODE == 1) {
        // HYB-8K-D2: bits [18..29] -> 12-bit idx (0..4095), bit 30 -> s0, bit 31 -> s1
        p = (uint32_t)s_lut[(h >> 18) & 0xFFFu];
        p ^= (((h & 0x40000000u) >> 23) | ((h & 0x80000000u) >> 16));
    } else if constexpr (MODE == 0) {
        // HYB-4K-D4: bits [18..28] -> 11-bit idx (0..2047), bit 29 -> swap, bit 30 -> s0, bit 31 -> s1
        p = (uint32_t)s_lut[(h >> 18) & 0x7FFu];
        uint32_t sw = ptx_prmt(p, 0u, 0x3201u);
        p = (h & 0x20000000u) ? sw : p;
        p ^= (((h & 0x40000000u) >> 23) | ((h & 0x80000000u) >> 16));
    } else {
        // MODE == 2: Locked 3.33-sigma 1MAD-E4M3 (0 B SMEM, exact packed prmt.b32)
        uint32_t raw2 = (h >> 16) & 0xFFFFu;
        uint32_t man_sgn = raw2 & 0x8383u;
        uint32_t idx2 = (raw2 >> 2) & 0x0F0Fu;
        uint32_t sel_lo = (idx2 & 0x07u) | ((idx2 & 0x0700u) >> 4);
        uint32_t lo_p = ptx_prmt(PAL_B0_3, PAL_B4_7, sel_lo);
        uint32_t hi_p = ptx_prmt(PAL_B8_11, PAL_B12_15, sel_lo);
        uint32_t b3 = (idx2 >> 3) & 0x0101u;
        uint32_t mask_hi = b3 * 0xFFu;
        p = (((lo_p & ~mask_hi) | (hi_p & mask_hi)) | man_sgn) & 0xFFFFu;
    }
    uint32_t h2_bits = cvt_e4m3x2_to_f16x2(p);
    half2 h2 = *reinterpret_cast<half2*>(&h2_bits);
    return __half22float2(h2);
}

// Bank-conflict-free SMEM indexing across ALL K_STEP in {3..8} and ALL S in {256..4096}!
__device__ __forceinline__ uint32_t swz_idx(uint32_t idx) {
    return idx ^ ((idx >> 5) & 31u) ^ ((idx >> 10) & 31u);
}

template <int MODE, int K_STEP, int S_BITS, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32, 2)
void bvt4_fast_wava_kernel(
    const float* __restrict__ target,        // [N, 128] FP32 (unit-RMS scale!)
    const float* __restrict__ h_diag,        // [128] or [N, 128] FP32
    const uint16_t* __restrict__ g_lut_u16,  // [4096] or [2048] exact hardware E4M3 LUT (unused for MODE=2)
    uint8_t* __restrict__ g_bp_scratch,      // [total_warps_grid, 64, S] uint8
    float* __restrict__ q_out,               // [N, 128] FP32 (unit-RMS normalized: raw_e4m3 * inv_rms)
    uint8_t* __restrict__ v_out,             // [N, 64] uint8 (exact step symbols for pack_circular_ring_u32!)
    int* __restrict__ direct_closed_cnt,
    int N,
    int h_per_row,
    int mode_halo,                           // 0 = 2-rev WAVA, 1 = single-pass Halo-Wrap (W_halo=16)
    int top_k_fallback,
    float lut_rms                            // exact RMS of decoded E4M3 codebook (e.g. 16.0 or 0.0566)
) {
    constexpr int D_PAIRS = 64;
    constexpr int S = 1 << S_BITS;
    constexpr int B = 1 << K_STEP;
    constexpr int LUT_N = (MODE == 1) ? 4096 : ((MODE == 0) ? 2048 : 1);
    constexpr int S_MASK = S - 1;
    constexpr int SHIFT_HI = S_BITS - K_STEP;
    constexpr uint32_t WIN_MASK = (1u << (S_BITS + K_STEP)) - 1u;

    // SMEM: max 8 KiB LUT + 32 KiB s_dp + 256 B s_best_v = 40.25 KiB <= 48 KiB -> GUARANTEED 2 CTAs/SM!
    __shared__ __align__(16) uint16_t s_lut[LUT_N];
    __shared__ __align__(16) float s_dp[WARPS_PER_CTA][2][S];
    __shared__ __align__(16) uint8_t s_best_v[WARPS_PER_CTA][D_PAIRS];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int CTA_THREADS = WARPS_PER_CTA * 32;

    if constexpr (MODE != 2) {
        for (int i = tid; i < LUT_N; i += CTA_THREADS) {
            s_lut[i] = g_lut_u16[i];
        }
        __syncthreads();
    }

    const int global_warp = blockIdx.x * WARPS_PER_CTA + warp;
    const int total_warps = gridDim.x * WARPS_PER_CTA;
    uint8_t* my_bp = g_bp_scratch + (size_t)global_warp * D_PAIRS * S;
    const float inv_rms = 1.0f / lut_rms;

    for (int row = global_warp; row < N; row += total_warps) {
        const float* t_row = target + (size_t)row * 128;
        const float* h_row = h_per_row ? (h_diag + (size_t)row * 128) : h_diag;

        for (int s = lane; s < S; s += 32) {
            s_dp[warp][0][swz_idx((uint32_t)s)] = 0.0f;
        }
        __syncwarp();

        int cur = 0;
        const int total_steps = mode_halo ? (16 + D_PAIRS) : (2 * D_PAIRS);
        const int bp_start_step = total_steps - D_PAIRS;

        for (int st = 0; st < total_steps; ++st) {
            int p = (mode_halo ? (st + (D_PAIRS - 16)) : st) & 63;
            int nxt = cur ^ 1;
            // Scale target into raw E4M3 domain once per step -> ZERO inner-loop RMS multiply!
            const float x0 = t_row[2 * p]     * lut_rms;
            const float x1 = t_row[2 * p + 1] * lut_rms;
            const float h0 = h_row[2 * p];
            const float h1 = h_row[2 * p + 1];
            const bool write_bp = (st >= bp_start_step);
            uint8_t* bp_step = my_bp + (size_t)p * S;

            float lane_min = 1e30f;
            for (int s_next = lane; s_next < S; s_next += 32) {
                const uint32_t base_win = ((uint32_t)s_next << K_STEP);
                const uint32_t base_sp  = base_win & (uint32_t)S_MASK;
                float best_c = 1e30f;
                uint32_t best_p = 0u;
                #pragma unroll 4
                for (uint32_t pidx = 0; pidx < (uint32_t)B; ++pidx) {
                    float prev_c = s_dp[warp][cur][swz_idx(base_sp | pidx)];
                    float2 w = decode_pair_e4m3<MODE>((base_win | pidx) & WIN_MASK, s_lut);
                    float d0 = x0 - w.x;
                    float d1 = x1 - w.y;
                    float c = prev_c + h0 * d0 * d0 + h1 * d1 * d1;
                    if (c < best_c) { best_c = c; best_p = pidx; }
                }
                s_dp[warp][nxt][swz_idx((uint32_t)s_next)] = best_c;
                if (write_bp) bp_step[s_next] = (uint8_t)best_p;
                if (best_c < lane_min) lane_min = best_c;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float other = __shfl_xor_sync(0xFFFFFFFFu, lane_min, off);
                if (other < lane_min) lane_min = other;
            }
            for (int s = lane; s < S; s += 32) {
                s_dp[warp][nxt][swz_idx((uint32_t)s)] -= lane_min;
            }
            __syncwarp();
            cur = nxt;
        }

        // Best end state s_end on lane 0
        float best_val = 1e30f;
        int best_s = 0;
        for (int s = lane; s < S; s += 32) {
            float v = s_dp[warp][cur][swz_idx((uint32_t)s)];
            if (v < best_val) { best_val = v; best_s = s; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, off);
            int os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
            if (ov < best_val || (ov == best_val && os < best_s)) { best_val = ov; best_s = os; }
        }

        // Backtrack on lane 0 (LSB-first: v[p] = s >> (S_BITS - K_STEP), s_prev = ((s << K_STEP) & S_MASK) | pidx)
        int closed = 0;
        if (lane == 0) {
            int s = best_s;
            uint8_t cand_v[D_PAIRS];
            for (int p = D_PAIRS - 1; p >= 0; --p) {
                uint8_t pidx = my_bp[(size_t)p * S + s];
                cand_v[p] = (uint8_t)(s >> SHIFT_HI);
                s = ((s << K_STEP) & S_MASK) | (int)pidx;
            }
            if (s == best_s) {
                closed = 1;
                if (direct_closed_cnt) atomicAdd(direct_closed_cnt, 1);
            }
            for (int p = 0; p < D_PAIRS; ++p) s_best_v[warp][p] = cand_v[p];
        }
        closed = __shfl_sync(0xFFFFFFFFu, closed, 0);

        // If not directly closed AND top_k_fallback > 0: 1 fast midpoint-anchored exact closure pass!
        if (!closed && top_k_fallback > 0) {
            int s_anchor = 0;
            if (lane == 0) {
                uint32_t st_acc = 0u;
                for (int k = 0; k < 8; ++k) {
                    int pp = (32 - 8 + k) & 63;
                    st_acc = (st_acc >> K_STEP) | ((uint32_t)s_best_v[warp][pp] << SHIFT_HI);
                }
                s_anchor = (int)(st_acc & (uint32_t)S_MASK);
            }
            s_anchor = __shfl_sync(0xFFFFFFFFu, s_anchor, 0);

            for (int s = lane; s < S; s += 32) {
                s_dp[warp][0][swz_idx((uint32_t)s)] = (s == s_anchor) ? 0.0f : 1e20f;
            }
            __syncwarp();
            cur = 0;
            for (int st = 0; st < D_PAIRS; ++st) {
                int p = (32 + st) & 63;
                int nxt = cur ^ 1;
                const float x0 = t_row[2 * p]     * lut_rms;
                const float x1 = t_row[2 * p + 1] * lut_rms;
                const float h0 = h_row[2 * p];
                const float h1 = h_row[2 * p + 1];
                uint8_t* bp_step = my_bp + (size_t)p * S;
                for (int s_next = lane; s_next < S; s_next += 32) {
                    const uint32_t base_win = ((uint32_t)s_next << K_STEP);
                    const uint32_t base_sp  = base_win & (uint32_t)S_MASK;
                    float best_c = 1e30f;
                    uint32_t best_p = 0u;
                    #pragma unroll 4
                    for (uint32_t pidx = 0; pidx < (uint32_t)B; ++pidx) {
                        float prev_c = s_dp[warp][cur][swz_idx(base_sp | pidx)];
                        if (prev_c >= 1e19f) continue;
                        float2 w = decode_pair_e4m3<MODE>((base_win | pidx) & WIN_MASK, s_lut);
                        float d0 = x0 - w.x, d1 = x1 - w.y;
                        float c = prev_c + h0 * d0 * d0 + h1 * d1 * d1;
                        if (c < best_c) { best_c = c; best_p = pidx; }
                    }
                    s_dp[warp][nxt][swz_idx((uint32_t)s_next)] = best_c;
                    bp_step[s_next] = (uint8_t)best_p;
                }
                __syncwarp();
                cur = nxt;
            }
            if (lane == 0) {
                int s = s_anchor;
                for (int st = D_PAIRS - 1; st >= 0; --st) {
                    int p = (32 + st) & 63;
                    uint8_t pidx = my_bp[(size_t)p * S + s];
                    s_best_v[warp][p] = (uint8_t)(s >> SHIFT_HI);
                    s = ((s << K_STEP) & S_MASK) | (int)pidx;
                }
            }
            __syncwarp();
        }

        // Exact circular decode matching pack_circular_ring_u32 bit-for-bit!
        for (int p = lane; p < D_PAIRS; p += 32) {
            uint32_t st_acc = 0u;
            for (int k = 0; k < 8; ++k) {
                int pp = (p - 8 + k) & 63;
                st_acc = (st_acc >> K_STEP) | ((uint32_t)s_best_v[warp][pp] << SHIFT_HI);
            }
            uint32_t win = (st_acc & (uint32_t)S_MASK) | ((uint32_t)s_best_v[warp][p] << S_BITS);
            float2 w = decode_pair_e4m3<MODE>(win & WIN_MASK, s_lut);
            q_out[(size_t)row * 128 + 2 * p]     = w.x * inv_rms;
            q_out[(size_t)row * 128 + 2 * p + 1] = w.y * inv_rms;
            if (v_out != nullptr) v_out[(size_t)row * 64 + p] = s_best_v[warp][p];
        }
        __syncwarp();
    }
}

extern "C" int bvt4_fast_encode_cuda(
    int mode,            // 0 = HYB_4K_D4, 1 = HYB_8K_D2, 2 = 1MAD_E4M3 (locked 3.33-sigma PAL_HB16)
    int k_step,          // 3, 4, 5, 6, 7, 8
    int s_bits,          // 8, 9, 10, 11 (S=2048), 12 (S=4096)
    const float* target,
    const float* h_diag,
    const uint16_t* g_lut_u16,
    uint8_t* g_bp_scratch,
    float* q_out,
    uint8_t* v_out,
    int* direct_closed_cnt,
    int N,
    int grid_ctas,
    int h_per_row,
    int mode_halo,
    int top_k_fallback,
    float lut_rms,
    cudaStream_t stream
) {
    if (N <= 0) return 0;
    #define LAUNCH_FAST(M, KS, SB, WPC) do { \
        int g = grid_ctas; \
        int max_g = (N + (WPC) - 1) / (WPC); \
        if (g > max_g) g = max_g; \
        bvt4_fast_wava_kernel<M, KS, SB, WPC><<<g, (WPC) * 32, 0, stream>>>( \
            target, h_diag, g_lut_u16, g_bp_scratch, q_out, v_out, direct_closed_cnt, \
            N, h_per_row, mode_halo, top_k_fallback, lut_rms); \
        return (int)cudaGetLastError(); \
    } while (0)

    #define DISPATCH_MODE(M) do { \
        if (k_step == 3 && s_bits == 10)      LAUNCH_FAST(M, 3, 10, 4); \
        else if (k_step == 3 && s_bits == 11) LAUNCH_FAST(M, 3, 11, 2); \
        else if (k_step == 3 && s_bits == 12) LAUNCH_FAST(M, 3, 12, 1); \
        else if (k_step == 4 && s_bits == 10) LAUNCH_FAST(M, 4, 10, 4); \
        else if (k_step == 4 && s_bits == 11) LAUNCH_FAST(M, 4, 11, 2); \
        else if (k_step == 4 && s_bits == 12) LAUNCH_FAST(M, 4, 12, 1); \
        else if (k_step == 5 && s_bits == 10) LAUNCH_FAST(M, 5, 10, 4); \
        else if (k_step == 5 && s_bits == 11) LAUNCH_FAST(M, 5, 11, 2); \
        else if (k_step == 6 && s_bits == 10) LAUNCH_FAST(M, 6, 10, 4); \
        else if (k_step == 7 && s_bits == 9)  LAUNCH_FAST(M, 7,  9, 8); \
        else if (k_step == 8 && s_bits == 8)  LAUNCH_FAST(M, 8,  8, 8); \
        else return -2; \
    } while (0)

    if (mode == 1)      DISPATCH_MODE(1);
    else if (mode == 0) DISPATCH_MODE(0);
    else if (mode == 2) DISPATCH_MODE(2);
    return -1;
}
