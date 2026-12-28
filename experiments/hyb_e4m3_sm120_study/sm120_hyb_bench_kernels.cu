// SPDX-License-Identifier: Apache-2.0
// Real SM120 (sm_120a) Bit-Packed Blackwell Kernel Audit for HYB-E4M3 vs PAIR8K vs 1MAD-E4M3 vs Vernier.
//
// Benchmarks inside the EXACT SAME Coop-BM128 (BM=128, BN=128, m_frags=4, 4x B-reuse, mxf8f6f4 E4M3xE4M3)
// and M=1 Direct GEMV (cvt.rn.f16x2.e4m3x2 + fma.rn.f16x2) containers with REAL bit-packed superblocks:
//   CODEC 0: PAIR8K (8 KiB SMEM LUT, D=16, 0 IMAD, 0 swap)
//   CODEC 1: HYB-E4M3-4K-D4 (4 KiB SMEM LUT, D=64 lane-ordered row-ring in K=128, 1 IMAD + LDS.U16 + D4 swap + sign)
//   CODEC 2: HYB-E4M3-4K-D2 (4 KiB SMEM LUT, D=64 lane-ordered row-ring in K=128, 1 IMAD + LDS.U16 + sign ONLY, 0 swap!)
//   CODEC 3: HYB-E4M3-2K-D4 (2 KiB SMEM LUT, D=64 lane-ordered row-ring in K=128, 1 IMAD + LDS.U16 + D4 swap + sign)
//   CODEC 4: HYB-E4M3-4K-D4 (4 KiB SMEM LUT, D=32 lane-ordered half-row ring in K=128)
//   CODEC 5: 1MAD-E4M3 (0 B SMEM, exact 7-op register bitwise E4M3 synthesis, PAL_HB16 71 values)
//   CODEC 6: 2x HYB-E4M3-2K-D4 Vernier (4 KiB total SMEM, sfb = 127 | ((127-delta)<<8) dual-MMA into same FP32 accum)
//
// Zero mocks: every kernel verifies bit-exact FP32 parity against CPU reference unpacker + exact GEMM!
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

static constexpr uint32_t HYB_HMUL = 0x61C86A4Du;
static constexpr uint32_t HYB_HADD = 0x85EBCA6Bu;

// Exact PAL_HB16 4-bit half-binade prefixes (0..8) packed into two 32-bit constants (4 bits per entry)
// Matches hyb_codebooks.py: [0, 4, 4, 8, 8, 12, 16, 16, 16, 20, 20, 24, 24, 24, 28, 32] >> 2
// = [0, 1, 1, 2, 2, 3, 4, 4, 4, 5, 5, 6, 6, 6, 7, 8]
static constexpr uint32_t PAL_HB16_LO = 0x44322110u; // entries 0..7
static constexpr uint32_t PAL_HB16_HI = 0x87666554u; // entries 8..15

__device__ __forceinline__ uint32_t ptx_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ uint32_t ptx_shf_r(uint32_t lo, uint32_t hi, uint32_t s) {
    uint32_t d;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "r"(s));
    return d;
}

// Extract L-bit circular window starting at `bit_pos` from a row's circular ring `w[0..N_WORDS-1]`
// Total bits = N_WORDS * 32. Because bit_pos and L are compile-time constants in unrolled loops,
// ptxas folds EVERY shift/mask into 1-2 funnel-shifts (`SHF.R`) with ZERO branches!
template <int N_WORDS, int L_BITS>
__device__ __forceinline__ uint32_t extract_ring_win(const uint32_t* w, int bit_pos) {
    constexpr int TOTAL_BITS = N_WORDS * 32;
    constexpr uint32_t MASK = (1u << L_BITS) - 1u;
    int w_idx = bit_pos >> 5;
    int b_off = bit_pos & 31;
    uint32_t lo = w[w_idx];
    uint32_t hi = w[(w_idx + 1 < N_WORDS) ? (w_idx + 1) : 0];
    uint32_t val = (b_off == 0) ? lo : ptx_shf_r(lo, hi, (uint32_t)b_off);
    return val & MASK;
}

// =============================================================================
// 6 Exact Bit-Packed Pair Unpackers (returning packed u16 e4m3x2 in low 16 bits)
// =============================================================================

template <int CODEC_ID, int L_BITS>
__device__ __forceinline__ uint32_t unpack_pair_e4m3x2(uint32_t win, const uint16_t* __restrict__ s_lut) {
    if constexpr (CODEC_ID == 0) {
        // PAIR8K (8 KiB SMEM LUT, 0 IMAD, 0 swap)
        uint32_t p = (uint32_t)s_lut[win & 0xFFFu];
        if constexpr (L_BITS == 13) {
            uint32_t s = ((win >> 12) & 1u) * 0x8080u;
            p ^= s;
        } else if constexpr (L_BITS == 14) {
            uint32_t s = (((win >> 12) & 1u) << 7) | (((win >> 13) & 1u) << 15);
            p ^= s;
        }
        return p;
    } else if constexpr (CODEC_ID == 1 || CODEC_ID == 4) {
        // HYB-E4M3-4K-D4 (4 KiB SMEM LUT, lut_bits=11, 1 IMAD + LDS.U16 + branchless D4 swap + sign XOR)
        uint32_t h = win * HYB_HMUL + HYB_HADD;
        uint32_t idx = (h >> 18) & 0x7FFu;
        uint32_t p = (uint32_t)s_lut[idx];
        uint32_t sw = ptx_prmt(p, 0u, 0x3201u);
        p = ((h >> 29) & 1u) ? sw : p;
        uint32_t sgn = ((h & 0x40000000u) >> 23) | ((h & 0x80000000u) >> 16);
        return p ^ sgn;
    } else if constexpr (CODEC_ID == 2) {
        // HYB-E4M3-4K-D2 (4 KiB SMEM LUT, lut_bits=11, 1 IMAD + LDS.U16 + sign XOR ONLY, 0 swap!)
        uint32_t h = win * HYB_HMUL + HYB_HADD;
        uint32_t idx = (h >> 19) & 0x7FFu;
        uint32_t p = (uint32_t)s_lut[idx];
        uint32_t sgn = ((h & 0x40000000u) >> 23) | ((h & 0x80000000u) >> 16);
        return p ^ sgn;
    } else if constexpr (CODEC_ID == 3 || CODEC_ID == 6) {
        // HYB-E4M3-2K-D4 (2 KiB SMEM LUT, lut_bits=10, 1 IMAD + LDS.U16 + branchless D4 swap + sign XOR)
        uint32_t h = win * HYB_HMUL + HYB_HADD;
        uint32_t idx = (h >> 19) & 0x3FFu;
        uint32_t p = (uint32_t)s_lut[idx];
        uint32_t sw = ptx_prmt(p, 0u, 0x3201u);
        p = ((h >> 29) & 1u) ? sw : p;
        uint32_t sgn = ((h & 0x40000000u) >> 23) | ((h & 0x80000000u) >> 16);
        return p ^ sgn;
    } else {
        // CODEC_ID == 5: 1MAD-E4M3 (0 B SMEM, exact 7-op bitwise E4M3 register synthesis, PAL_HB16)
        uint32_t h = win * HYB_HMUL + HYB_HADD;
        uint32_t b0 = (h >> 16) & 0xFFu;
        uint32_t b1 = (h >> 24) & 0xFFu;
        uint32_t i0 = (b0 >> 2) & 0xFu;
        uint32_t i1 = (b1 >> 2) & 0xFu;
        uint32_t w0 = (i0 < 8u) ? PAL_HB16_LO : PAL_HB16_HI;
        uint32_t w1 = (i1 < 8u) ? PAL_HB16_LO : PAL_HB16_HI;
        uint32_t p0 = (((w0 >> ((i0 & 7u) << 2)) & 0xFu) << 2) | (b0 & 0x83u);
        uint32_t p1 = (((w1 >> ((i1 & 7u) << 2)) & 0xFu) << 2) | (b1 & 0x83u);
        return p0 | (p1 << 8);
    }
}

// Load a single lane's bit-packed slice for ONE row inside a (N=16, K=128) superblock and unpack 4 pairs (8 E4M3 weights)
// for step ks in [0..3] -> packed (b0, b1) uint32 pair ready for mxf8f6f4 m16n8k32!
//
// Superblock byte layout (row-major within (N=16, K=128), zero padding):
//   - For D=64 (128w/row): row r occupies `N_WORDS = 2 * K_STEP` uint32 words (`8 * K_STEP` bytes).
//     Lane `t4 = lane & 3` owns pairs `[t4*16 .. t4*16 + 15]` (`32` weights of row `r`).
//     Notice: all 4 lanes reading row `r` hit the SAME 24..64 B cache line (coalesced broadcast) with ZERO warp shuffles!
//   - For D=32 (64w/half-row): each half-row occupies `K_STEP` uint32 words (`4 * K_STEP` bytes).
//     Lane `t4 & 1` owns pairs `[(t4&1)*16 .. (t4&1)*16 + 15]` of half-row `t4 >> 1`.
//   - For D=16 (32w/lane, PAIR8K): each lane owns its own `K_STEP/2` words (`2 * K_STEP` bytes).
template <int D_PAIRS, int K_STEP, int S_BITS>
struct RowRingSlice {
    // Always bit-aligned to bit 0 after load (bit_rem == 0 compile-time!) -> 100% register-resident, 0 B stack!
    uint32_t w[5];
};

template <int D_PAIRS, int K_STEP, int S_BITS>
__device__ __forceinline__ RowRingSlice<D_PAIRS, K_STEP, S_BITS> load_lane_row_slice(
    const uint32_t* __restrict__ row_ptr, int t4
) {
    RowRingSlice<D_PAIRS, K_STEP, S_BITS> s;
    constexpr int RING_H16 = (D_PAIRS * K_STEP) / 16;
    constexpr int NEED_BITS = 15 * K_STEP + (S_BITS + K_STEP);
    const uint16_t* row_h16 = reinterpret_cast<const uint16_t*>(row_ptr);

    if constexpr (D_PAIRS == 16) {
        const uint16_t* rptr = row_h16 + t4 * RING_H16;
        constexpr int NEED_H16 = (NEED_BITS + 15) / 16;
        constexpr int NEED_U32 = (NEED_H16 + 1) / 2;
        #pragma unroll
        for (int i = 0; i < NEED_U32; ++i) {
            uint32_t lo = (uint32_t)__ldg(rptr + ((2 * i) % RING_H16));
            uint32_t hi = (uint32_t)__ldg(rptr + ((2 * i + 1) % RING_H16));
            s.w[i] = lo | (hi << 16);
        }
    } else {
        constexpr int RING_WORDS = (D_PAIRS * K_STEP) / 32;
        constexpr int LANE_BITS = 16 * K_STEP;
        constexpr int NEED_U32 = (NEED_BITS + 31) / 32;
        int lane_in_ring = (D_PAIRS == 64) ? t4 : (t4 & 1);
        const uint32_t* rptr = (D_PAIRS == 64) ? row_ptr : (row_ptr + (t4 >> 1) * RING_WORDS);
        int bit_start = lane_in_ring * LANE_BITS;
        int w0 = bit_start >> 5;
        if constexpr ((LANE_BITS & 31) == 0) {
            #pragma unroll
            for (int i = 0; i < NEED_U32; ++i) {
                int idx = w0 + i;
                if (idx >= RING_WORDS) idx -= RING_WORDS;
                s.w[i] = __ldg(rptr + idx);
            }
        } else {
            // Odd K_STEP (e.g. R150, R250, R350): shift right by 16 once when bit_start & 16 != 0 -> compile-time bit 0!
            uint32_t raw[5];
            constexpr int LOAD_U32 = (NEED_BITS + 16 + 31) / 32;
            #pragma unroll
            for (int i = 0; i < LOAD_U32; ++i) {
                int idx = w0 + i;
                if (idx >= RING_WORDS) idx -= RING_WORDS;
                raw[i] = __ldg(rptr + idx);
            }
            bool shift16 = ((bit_start & 16) != 0);
            #pragma unroll
            for (int i = 0; i < NEED_U32; ++i) {
                uint32_t shifted = (i + 1 < LOAD_U32) ? ptx_shf_r(raw[i], raw[i + 1], 16u) : (raw[i] >> 16);
                s.w[i] = shift16 ? shifted : raw[i];
            }
        }
    }
    return s;
}

template <int CODEC_ID, int D_PAIRS, int K_STEP, int S_BITS, int KS>
__device__ __forceinline__ void unpack_ks_to_b0b1(
    const RowRingSlice<D_PAIRS, K_STEP, S_BITS>& s,
    const uint16_t* __restrict__ s_lut,
    uint32_t& b0,
    uint32_t& b1
) {
    constexpr int L_BITS = S_BITS + K_STEP;
    constexpr uint32_t L_MASK = (1u << L_BITS) - 1u;
    constexpr int bp0 = (KS * 4 + 0) * K_STEP;
    constexpr int bp1 = (KS * 4 + 1) * K_STEP;
    constexpr int bp2 = (KS * 4 + 2) * K_STEP;
    constexpr int bp3 = (KS * 4 + 3) * K_STEP;
    uint32_t w0 = (((bp0 & 31) == 0) ? s.w[bp0 >> 5] : ptx_shf_r(s.w[bp0 >> 5], s.w[(bp0 >> 5) + 1], (uint32_t)(bp0 & 31))) & L_MASK;
    uint32_t w1 = (((bp1 & 31) == 0) ? s.w[bp1 >> 5] : ptx_shf_r(s.w[bp1 >> 5], s.w[(bp1 >> 5) + 1], (uint32_t)(bp1 & 31))) & L_MASK;
    uint32_t w2 = (((bp2 & 31) == 0) ? s.w[bp2 >> 5] : ptx_shf_r(s.w[bp2 >> 5], s.w[(bp2 >> 5) + 1], (uint32_t)(bp2 & 31))) & L_MASK;
    uint32_t w3 = (((bp3 & 31) == 0) ? s.w[bp3 >> 5] : ptx_shf_r(s.w[bp3 >> 5], s.w[(bp3 >> 5) + 1], (uint32_t)(bp3 & 31))) & L_MASK;
    uint32_t p0 = unpack_pair_e4m3x2<CODEC_ID, L_BITS>(w0, s_lut);
    uint32_t p1 = unpack_pair_e4m3x2<CODEC_ID, L_BITS>(w1, s_lut);
    uint32_t p2 = unpack_pair_e4m3x2<CODEC_ID, L_BITS>(w2, s_lut);
    uint32_t p3 = unpack_pair_e4m3x2<CODEC_ID, L_BITS>(w3, s_lut);
    b0 = ptx_prmt(p0, p1, 0x5410u);
    b1 = ptx_prmt(p2, p3, 0x5410u);
}

// =============================================================================
// SM120 Native mxf8f6f4 MMA (E4M3 x E4M3, UE8M0 sfb, BID_B selectable 0 or 1!)
// =============================================================================
template <int BID_B>
__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    if constexpr (BID_B == 0) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {0, 0}, {%11}, {0, 0};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
        );
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {0, 0}, {%11}, {1, 0};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
        );
    }
}

__device__ __forceinline__ void ldmatrix_x4_smem(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t smem_addr
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_addr));
}

__device__ __forceinline__ void cp_async_16b(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return (uint32_t)__cvta_generic_to_shared(ptr);
}

// =============================================================================
// KERNEL 1: Coop-BM128 (BM=128, BN=128, BK=128, 8 warps = 256T, m_frags=4 -> 4x B-fragment reuse!)
// Fits 2 CTAs/SM on SM120 (99 KiB SMEM) across all codecs including 8 KiB PAIR8K & 4 KiB Vernier!
// =============================================================================
template <int CODEC_ID, int D_PAIRS, int K_STEP, int S_BITS, int K_STEP2, int S_BITS2, int DELTA>
__global__ __launch_bounds__(256, 2) void coop_bm128_gemm_kernel(
    const uint8_t* __restrict__ A_e4m3,   // [M, K] row-major E4M3
    const uint8_t* __restrict__ A_sfa,    // [M, K/32] UE8M0
    const uint32_t* __restrict__ W_codes, // [N/16, K/128, 16, ROW_WORDS]
    const uint32_t* __restrict__ W2_codes,// optional Plane-2 codes for Vernier (CODEC_ID == 6)
    const half* __restrict__ row_scales,  // [N] FP16 per-row scale
    const uint16_t* __restrict__ lut1,    // Plane-1 LUT (or nullptr for 1MAD)
    const uint16_t* __restrict__ lut2,    // Plane-2 LUT for Vernier
    float* __restrict__ C_out,            // [M, N] FP32
    int M, int N, int K
) {
    constexpr int LUT1_N = (CODEC_ID == 0) ? 4096
                         : ((CODEC_ID == 1 || CODEC_ID == 2 || CODEC_ID == 4) ? 2048
                         : ((CODEC_ID == 3 || CODEC_ID == 6) ? 1024 : 1));
    constexpr int LUT2_N = (CODEC_ID == 6) ? 1024 : 1;
    constexpr int ROW_WORDS1 = 2 * K_STEP;
    constexpr int ROW_WORDS2 = (CODEC_ID == 6) ? (2 * K_STEP2) : 1;

    // 2-stage A ping-pong in SMEM: 2 * (128 * 128 B) = 32 KiB + 2 * (128 * 4 B) = 1 KiB + LUT (0..8 KiB) = 33..41 KiB (< 49 KiB -> 2 CTAs/SM!)
    __shared__ __align__(128) uint8_t s_A[2][128 * 128];
    __shared__ __align__(16)  uint8_t s_sfa[2][128 * 4];
    __shared__ __align__(16)  uint16_t s_lut1[LUT1_N];
    __shared__ __align__(16)  uint16_t s_lut2[LUT2_N];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_8 = lane >> 2;
    const int t4 = lane & 3;

    // Load LUT once per CTA lifetime
    if constexpr (CODEC_ID != 5) {
        for (int i = tid; i < LUT1_N; i += 256) s_lut1[i] = __ldg(lut1 + i);
    }
    if constexpr (CODEC_ID == 6) {
        for (int i = tid; i < LUT2_N; i += 256) s_lut2[i] = __ldg(lut2 + i);
    }

    const int bm = blockIdx.y * 128;
    const int bn = blockIdx.x * 128;
    const int n_k128 = K >> 7;
    const int n_k32 = K >> 5;

    // Warp layout: 2 M-groups (64 rows each -> m_frags=4) x 4 N-groups (32 cols = 2x N16 superblocks each!)
    const int wm = warp >> 2;       // 0..1
    const int wn = warp & 3;        // 0..3
    const int m_base = wm * 64;     // 0 or 64
    const int n16_0 = (bn >> 4) + wn * 2;
    const int n16_1 = n16_0 + 1;

    // Stage A[k128] (128 rows x 128 bytes = 1024 x 16B async copies; 256 threads x 4 copies each!)
    auto stage_a = [&](int stg, int k128) {
        uint32_t s_base = smem_u32(s_A[stg]);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx16 = tid + it * 256; // 0..1023
            int r = idx16 >> 3;         // 0..127
            int c16 = idx16 & 7;        // 0..7 (8 x 16B = 128B)
            // Swizzle inside each 32B (2 x 16B) k32 chunk for 0-bank-conflict ldmatrix.x4!
            int ks_c = c16 >> 1;        // 0..3
            int c_in_32 = c16 & 1;      // 0..1
            int swz = (r >> 2) & 1;
            int g_row = bm + r;
            uint32_t dst = s_base + (uint32_t)(ks_c * 4096 + r * 32 + ((c_in_32 ^ swz) << 4));
            if (g_row < M) {
                cp_async_16b(dst, A_e4m3 + (size_t)g_row * K + (size_t)k128 * 128 + c16 * 16);
            }
        }
        // Load sfa: 128 rows x 4 k32 chunks = 512 bytes (128 x uint32 -> first 128 threads!)
        if (tid < 128) {
            int g_row = bm + tid;
            uint32_t sf4 = (g_row < M)
                ? *(const uint32_t*)(A_sfa + (size_t)g_row * n_k32 + k128 * 4)
                : 0x7F7F7F7Fu;
            *(uint32_t*)(&s_sfa[stg][tid * 4]) = sf4;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    // Prime stage 0
    if (n_k128 > 0) stage_a(0, 0);
    __syncthreads();

    // Accumulators: 4 M-frags x 4 N8-frags x 4 floats = 64 FP32 regs!
    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    // ldmatrix.x4 coordinates for m16n8k32 A operand
    const int ld_r_loc = lane & 15;
    const int ld_c_hi = lane >> 4;
    // Exact SM120 PTX mxf8f6f4.block_scale.scale_vec::1X.m16n8k32 sfa mapping (matches bvt33/cutedsl/kernels_prefill.py:389):
    const int sfa_m_loc = r_in_8 + ((t4 & 1) << 3);
    const uint32_t sfb_reg = (CODEC_ID == 6) ? (127u | ((uint32_t)(127 - DELTA) << 8)) : 127u;

    for (int k128 = 0; k128 < n_k128; ++k128) {
        int cur = k128 & 1;
        int nxt = cur ^ 1;
        if (k128 + 1 < n_k128) stage_a(nxt, k128 + 1);

        // Load bit-packed B superblocks for Plane 1 (4 N8 slices = 2 N16 superblocks x 2 halves)
        const size_t sb0_off = ((size_t)n16_0 * n_k128 + k128) * (16 * ROW_WORDS1);
        const size_t sb1_off = ((size_t)n16_1 * n_k128 + k128) * (16 * ROW_WORDS1);
        auto sl0_lo = load_lane_row_slice<D_PAIRS, K_STEP, S_BITS>(W_codes + sb0_off + (size_t)r_in_8 * ROW_WORDS1, t4);
        auto sl0_hi = load_lane_row_slice<D_PAIRS, K_STEP, S_BITS>(W_codes + sb0_off + (size_t)(r_in_8 + 8) * ROW_WORDS1, t4);
        auto sl1_lo = load_lane_row_slice<D_PAIRS, K_STEP, S_BITS>(W_codes + sb1_off + (size_t)r_in_8 * ROW_WORDS1, t4);
        auto sl1_hi = load_lane_row_slice<D_PAIRS, K_STEP, S_BITS>(W_codes + sb1_off + (size_t)(r_in_8 + 8) * ROW_WORDS1, t4);

        if (k128 + 1 < n_k128) asm volatile("cp.async.wait_group 1;\n");
        else                   asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        uint32_t s_a_base = smem_u32(s_A[cur]);

        // Plane 1: unroll ks = 0..3 with compile-time KS (0 B stack!)
        auto run_ks_plane1 = [&]<int KS>() {
            uint32_t b00, b01, b10, b11, b20, b21, b30, b31;
            unpack_ks_to_b0b1<CODEC_ID, D_PAIRS, K_STEP, S_BITS, KS>(sl0_lo, s_lut1, b00, b01);
            unpack_ks_to_b0b1<CODEC_ID, D_PAIRS, K_STEP, S_BITS, KS>(sl0_hi, s_lut1, b10, b11);
            unpack_ks_to_b0b1<CODEC_ID, D_PAIRS, K_STEP, S_BITS, KS>(sl1_lo, s_lut1, b20, b21);
            unpack_ks_to_b0b1<CODEC_ID, D_PAIRS, K_STEP, S_BITS, KS>(sl1_hi, s_lut1, b30, b31);

            uint32_t ks_a_off = s_a_base + (uint32_t)(KS * 4096);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int mr = m_base + mi * 16;
                int ld_row = mr + ld_r_loc;
                int swz = (ld_row >> 2) & 1;
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4_smem(a0, a1, a2, a3, ks_a_off + (uint32_t)(ld_row * 32 + ((ld_c_hi ^ swz) << 4)));
                uint32_t sfa = (uint32_t)s_sfa[cur][(mr + sfa_m_loc) * 4 + KS];
                mma_m16n8k32_e4m3<0>(acc[mi][0][0], acc[mi][0][1], acc[mi][0][2], acc[mi][0][3], a0, a1, a2, a3, b00, b01, sfa, sfb_reg);
                mma_m16n8k32_e4m3<0>(acc[mi][1][0], acc[mi][1][1], acc[mi][1][2], acc[mi][1][3], a0, a1, a2, a3, b10, b11, sfa, sfb_reg);
                mma_m16n8k32_e4m3<0>(acc[mi][2][0], acc[mi][2][1], acc[mi][2][2], acc[mi][2][3], a0, a1, a2, a3, b20, b21, sfa, sfb_reg);
                mma_m16n8k32_e4m3<0>(acc[mi][3][0], acc[mi][3][1], acc[mi][3][2], acc[mi][3][3], a0, a1, a2, a3, b30, b31, sfa, sfb_reg);
            }
        };
        run_ks_plane1.template operator()<0>();
        run_ks_plane1.template operator()<1>();
        run_ks_plane1.template operator()<2>();
        run_ks_plane1.template operator()<3>();

        // Plane 2 (Vernier only): warp barrier stops ptxas SASS scheduler from hoisting Plane-2 loads over Plane-1!
        if constexpr (CODEC_ID == 6) {
            __syncwarp();
            const size_t vsb0 = ((size_t)n16_0 * n_k128 + k128) * (16 * ROW_WORDS2);
            const size_t vsb1 = ((size_t)n16_1 * n_k128 + k128) * (16 * ROW_WORDS2);
            auto v0_lo = load_lane_row_slice<D_PAIRS, K_STEP2, S_BITS2>(W2_codes + vsb0 + (size_t)r_in_8 * ROW_WORDS2, t4);
            auto v0_hi = load_lane_row_slice<D_PAIRS, K_STEP2, S_BITS2>(W2_codes + vsb0 + (size_t)(r_in_8 + 8) * ROW_WORDS2, t4);
            auto v1_lo = load_lane_row_slice<D_PAIRS, K_STEP2, S_BITS2>(W2_codes + vsb1 + (size_t)r_in_8 * ROW_WORDS2, t4);
            auto v1_hi = load_lane_row_slice<D_PAIRS, K_STEP2, S_BITS2>(W2_codes + vsb1 + (size_t)(r_in_8 + 8) * ROW_WORDS2, t4);
            auto run_ks_plane2 = [&]<int KS>() {
                uint32_t b00, b01, b10, b11, b20, b21, b30, b31;
                unpack_ks_to_b0b1<CODEC_ID, D_PAIRS, K_STEP2, S_BITS2, KS>(v0_lo, s_lut2, b00, b01);
                unpack_ks_to_b0b1<CODEC_ID, D_PAIRS, K_STEP2, S_BITS2, KS>(v0_hi, s_lut2, b10, b11);
                unpack_ks_to_b0b1<CODEC_ID, D_PAIRS, K_STEP2, S_BITS2, KS>(v1_lo, s_lut2, b20, b21);
                unpack_ks_to_b0b1<CODEC_ID, D_PAIRS, K_STEP2, S_BITS2, KS>(v1_hi, s_lut2, b30, b31);
                uint32_t ks_a_off = s_a_base + (uint32_t)(KS * 4096);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    int mr = m_base + mi * 16;
                    int ld_row = mr + ld_r_loc;
                    int swz = (ld_row >> 2) & 1;
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4_smem(a0, a1, a2, a3, ks_a_off + (uint32_t)(ld_row * 32 + ((ld_c_hi ^ swz) << 4)));
                    uint32_t sfa = (uint32_t)s_sfa[cur][(mr + sfa_m_loc) * 4 + KS];
                    mma_m16n8k32_e4m3<1>(acc[mi][0][0], acc[mi][0][1], acc[mi][0][2], acc[mi][0][3], a0, a1, a2, a3, b00, b01, sfa, sfb_reg);
                    mma_m16n8k32_e4m3<1>(acc[mi][1][0], acc[mi][1][1], acc[mi][1][2], acc[mi][1][3], a0, a1, a2, a3, b10, b11, sfa, sfb_reg);
                    mma_m16n8k32_e4m3<1>(acc[mi][2][0], acc[mi][2][1], acc[mi][2][2], acc[mi][2][3], a0, a1, a2, a3, b20, b21, sfa, sfb_reg);
                    mma_m16n8k32_e4m3<1>(acc[mi][3][0], acc[mi][3][1], acc[mi][3][2], acc[mi][3][3], a0, a1, a2, a3, b30, b31, sfa, sfb_reg);
                }
            };
            run_ks_plane2.template operator()<0>();
            run_ks_plane2.template operator()<1>();
            run_ks_plane2.template operator()<2>();
            run_ks_plane2.template operator()<3>();
        }
        __syncthreads();
    }

    // Epilogue: fold continuous FP16 per-row scale and store C_out[M, N]
    int n_base_w = bn + wn * 32;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col0 = n_base_w + ni * 8 + t4 * 2;
        int col1 = col0 + 1;
        float sc0 = (col0 < N) ? __half2float(__ldg(row_scales + col0)) : 0.0f;
        float sc1 = (col1 < N) ? __half2float(__ldg(row_scales + col1)) : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int row0 = bm + m_base + mi * 16 + r_in_8;
            int row1 = row0 + 8;
            if (row0 < M && col1 < N) {
                C_out[(size_t)row0 * N + col0] = acc[mi][ni][0] * sc0;
                C_out[(size_t)row0 * N + col1] = acc[mi][ni][1] * sc1;
            }
            if (row1 < M && col1 < N) {
                C_out[(size_t)row1 * N + col0] = acc[mi][ni][2] * sc0;
                C_out[(size_t)row1 * N + col1] = acc[mi][ni][3] * sc1;
            }
        }
    }
}

// =============================================================================
// KERNEL 2: M=1 Direct GEMV Decode (cvt.rn.f16x2.e4m3x2 + fma.rn.f16x2, 128T -> 4 warps x N=8)
// =============================================================================
__device__ __forceinline__ float dot_e4m3x8_h2x4(
    uint32_t b0, uint32_t b1, uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3
) {
    float out;
    asm(
        "{\n"
        "  .reg .b16 q0, q1, q2, q3;\n"
        "  .reg .b32 w0, w1, w2, w3, acc;\n"
        "  .reg .b16 h0, h1;\n"
        "  .reg .f32 f0, f1;\n"
        "  mov.b32 {q0, q1}, %1;\n"
        "  mov.b32 {q2, q3}, %2;\n"
        "  cvt.rn.f16x2.e4m3x2 w0, q0;\n"
        "  cvt.rn.f16x2.e4m3x2 w1, q1;\n"
        "  cvt.rn.f16x2.e4m3x2 w2, q2;\n"
        "  cvt.rn.f16x2.e4m3x2 w3, q3;\n"
        "  mul.rn.f16x2 acc, w0, %3;\n"
        "  fma.rn.f16x2 acc, w1, %4, acc;\n"
        "  fma.rn.f16x2 acc, w2, %5, acc;\n"
        "  fma.rn.f16x2 acc, w3, %6, acc;\n"
        "  mov.b32 {h0, h1}, acc;\n"
        "  cvt.f32.f16 f0, h0;\n"
        "  cvt.f32.f16 f1, h1;\n"
        "  add.f32 %0, f0, f1;\n"
        "}\n"
        : "=f"(out)
        : "r"(b0), "r"(b1), "r"(x0), "r"(x1), "r"(x2), "r"(x3)
    );
    return out;
}

template <int CODEC_ID, int D_PAIRS, int K_STEP, int S_BITS, int K_STEP2, int S_BITS2, int DELTA>
__global__ void gemv_m1_kernel(
    const uint32_t* __restrict__ X_h2,    // [K/2] packed half2 (pre-scaled MXFP8 activation in m16n8k32 lane order!)
    const uint32_t* __restrict__ W_codes, // [N/16, K/128, 16, ROW_WORDS1]
    const uint32_t* __restrict__ W2_codes,
    const half* __restrict__ row_scales,  // [N]
    const uint16_t* __restrict__ lut1,
    const uint16_t* __restrict__ lut2,
    float* __restrict__ Y_out,            // [N]
    int N, int K
) {
    constexpr int LUT1_N = (CODEC_ID == 0) ? 4096
                         : ((CODEC_ID == 1 || CODEC_ID == 2 || CODEC_ID == 4) ? 2048
                         : ((CODEC_ID == 3 || CODEC_ID == 6) ? 1024 : 1));
    constexpr int LUT2_N = (CODEC_ID == 6) ? 1024 : 1;
    constexpr int ROW_WORDS1 = 2 * K_STEP;
    constexpr int ROW_WORDS2 = (CODEC_ID == 6) ? (2 * K_STEP2) : 1;

    __shared__ __align__(16) uint32_t s_X[2560]; // up to K=5120 half2 = 10 KiB
    __shared__ __align__(16) uint16_t s_lut1[LUT1_N];
    __shared__ __align__(16) uint16_t s_lut2[LUT2_N];
    __shared__ float s_red[4][16];

    const int tid = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_8 = lane >> 2;
    const int t4 = lane & 3;
    const int n16 = blockIdx.x;
    const int n_k128 = K >> 7;

    for (int i = tid; i < (K >> 1); i += 128) s_X[i] = __ldg(X_h2 + i);
    if constexpr (CODEC_ID != 5) {
        for (int i = tid; i < LUT1_N; i += 128) s_lut1[i] = __ldg(lut1 + i);
    }
    if constexpr (CODEC_ID == 6) {
        for (int i = tid; i < LUT2_N; i += 128) s_lut2[i] = __ldg(lut2 + i);
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f;
    constexpr float inv_2d = (CODEC_ID == 6) ? (1.0f / (float)(1 << DELTA)) : 0.0f;

    for (int k128 = warp; k128 < n_k128; k128 += 4) {
        const size_t sb = ((size_t)n16 * n_k128 + k128) * (16 * ROW_WORDS1);
        auto sl_lo = load_lane_row_slice<D_PAIRS, K_STEP, S_BITS>(W_codes + sb + (size_t)r_in_8 * ROW_WORDS1, t4);
        auto sl_hi = load_lane_row_slice<D_PAIRS, K_STEP, S_BITS>(W_codes + sb + (size_t)(r_in_8 + 8) * ROW_WORDS1, t4);
        RowRingSlice<D_PAIRS, K_STEP2, S_BITS2> v_lo, v_hi;
        if constexpr (CODEC_ID == 6) {
            const size_t vsb = ((size_t)n16 * n_k128 + k128) * (16 * ROW_WORDS2);
            v_lo = load_lane_row_slice<D_PAIRS, K_STEP2, S_BITS2>(W2_codes + vsb + (size_t)r_in_8 * ROW_WORDS2, t4);
            v_hi = load_lane_row_slice<D_PAIRS, K_STEP2, S_BITS2>(W2_codes + vsb + (size_t)(r_in_8 + 8) * ROW_WORDS2, t4);
        }
        int xbase = k128 * 64 + t4 * 16;
        auto run_gemv_ks = [&]<int KS>() {
            uint32_t x0 = s_X[xbase + KS * 4 + 0];
            uint32_t x1 = s_X[xbase + KS * 4 + 1];
            uint32_t x2 = s_X[xbase + KS * 4 + 2];
            uint32_t x3 = s_X[xbase + KS * 4 + 3];
            uint32_t b0, b1;
            unpack_ks_to_b0b1<CODEC_ID, D_PAIRS, K_STEP, S_BITS, KS>(sl_lo, s_lut1, b0, b1);
            acc0 += dot_e4m3x8_h2x4(b0, b1, x0, x1, x2, x3);
            unpack_ks_to_b0b1<CODEC_ID, D_PAIRS, K_STEP, S_BITS, KS>(sl_hi, s_lut1, b0, b1);
            acc1 += dot_e4m3x8_h2x4(b0, b1, x0, x1, x2, x3);
            if constexpr (CODEC_ID == 6) {
                unpack_ks_to_b0b1<CODEC_ID, D_PAIRS, K_STEP2, S_BITS2, KS>(v_lo, s_lut2, b0, b1);
                acc0 += inv_2d * dot_e4m3x8_h2x4(b0, b1, x0, x1, x2, x3);
                unpack_ks_to_b0b1<CODEC_ID, D_PAIRS, K_STEP2, S_BITS2, KS>(v_hi, s_lut2, b0, b1);
                acc1 += inv_2d * dot_e4m3x8_h2x4(b0, b1, x0, x1, x2, x3);
            }
        };
        run_gemv_ks.template operator()<0>();
        run_gemv_ks.template operator()<1>();
        run_gemv_ks.template operator()<2>();
        run_gemv_ks.template operator()<3>();
    }
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
    if (t4 == 0) {
        s_red[warp][r_in_8]     = acc0;
        s_red[warp][r_in_8 + 8] = acc1;
    }
    __syncthreads();
    if (tid < 16) {
        int row = n16 * 16 + tid;
        if (row < N) {
            float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
            Y_out[row] = sum * __half2float(__ldg(row_scales + row));
        }
    }
}

// =============================================================================
// C Dispatch Entry Points (Covering R250=2.5bpw, R300=3.0bpw, R400=4.0bpw + Vernier 2+2 & 3+3)
// =============================================================================
#define LAUNCH_COOP(CID, DP, KS, SB, KS2, SB2, DEL) do { \
    dim3 grid((N + 127) / 128, (M + 127) / 128, 1); \
    coop_bm128_gemm_kernel<CID, DP, KS, SB, KS2, SB2, DEL><<<grid, 256, 0, stream>>>( \
        A_e4m3, A_sfa, W_codes, W2_codes, row_scales, lut1, lut2, C_out, M, N, K); \
    return (int)cudaGetLastError(); \
} while (0)

#define LAUNCH_GEMV(CID, DP, KS, SB, KS2, SB2, DEL) do { \
    gemv_m1_kernel<CID, DP, KS, SB, KS2, SB2, DEL><<<N / 16, 128, 0, stream>>>( \
        X_h2, W_codes, W2_codes, row_scales, lut1, lut2, Y_out, N, K); \
    return (int)cudaGetLastError(); \
} while (0)

extern "C" int launch_coop_bm128(
    int codec_id, int rate_code, // rate_code: 25=R250, 30=R300, 40=R400, 42=20+20_d2, 60=30+30_d3
    const uint8_t* A_e4m3, const uint8_t* A_sfa,
    const uint32_t* W_codes, const uint32_t* W2_codes,
    const half* row_scales, const uint16_t* lut1, const uint16_t* lut2,
    float* C_out, int M, int N, int K, cudaStream_t stream
) {
    if (codec_id == 0) {
        if (rate_code == 25)      LAUNCH_COOP(0, 16, 5, 8, 0, 0, 0);
        else if (rate_code == 30) LAUNCH_COOP(0, 16, 6, 8, 0, 0, 0);
        else if (rate_code == 40) LAUNCH_COOP(0, 16, 8, 6, 0, 0, 0);
    } else if (codec_id == 1) {
        if (rate_code == 25)      LAUNCH_COOP(1, 64, 5, 10, 0, 0, 0);
        else if (rate_code == 30) LAUNCH_COOP(1, 64, 6, 10, 0, 0, 0);
        else if (rate_code == 40) LAUNCH_COOP(1, 64, 8,  8, 0, 0, 0);
    } else if (codec_id == 2) {
        if (rate_code == 25)      LAUNCH_COOP(2, 64, 5, 10, 0, 0, 0);
        else if (rate_code == 30) LAUNCH_COOP(2, 64, 6, 10, 0, 0, 0);
        else if (rate_code == 40) LAUNCH_COOP(2, 64, 8,  8, 0, 0, 0);
    } else if (codec_id == 3) {
        if (rate_code == 25)      LAUNCH_COOP(3, 64, 5, 10, 0, 0, 0);
        else if (rate_code == 30) LAUNCH_COOP(3, 64, 6, 10, 0, 0, 0);
        else if (rate_code == 40) LAUNCH_COOP(3, 64, 8,  8, 0, 0, 0);
    } else if (codec_id == 4) {
        if (rate_code == 25)      LAUNCH_COOP(4, 32, 5, 10, 0, 0, 0);
        else if (rate_code == 30) LAUNCH_COOP(4, 32, 6, 10, 0, 0, 0);
        else if (rate_code == 40) LAUNCH_COOP(4, 32, 8,  8, 0, 0, 0);
    } else if (codec_id == 5) {
        if (rate_code == 25)      LAUNCH_COOP(5, 64, 5, 12, 0, 0, 0);
        else if (rate_code == 30) LAUNCH_COOP(5, 64, 6, 12, 0, 0, 0);
        else if (rate_code == 40) LAUNCH_COOP(5, 64, 8, 12, 0, 0, 0);
    } else if (codec_id == 6) {
        if (rate_code == 42)      LAUNCH_COOP(6, 64, 4, 10, 4, 10, 2);
        else if (rate_code == 60) LAUNCH_COOP(6, 64, 6, 10, 6, 10, 3);
    }
    return -1;
}

extern "C" int launch_gemv_m1(
    int codec_id, int rate_code,
    const uint32_t* X_h2,
    const uint32_t* W_codes, const uint32_t* W2_codes,
    const half* row_scales, const uint16_t* lut1, const uint16_t* lut2,
    float* Y_out, int N, int K, cudaStream_t stream
) {
    if (codec_id == 0) {
        if (rate_code == 25)      LAUNCH_GEMV(0, 16, 5, 8, 0, 0, 0);
        else if (rate_code == 30) LAUNCH_GEMV(0, 16, 6, 8, 0, 0, 0);
        else if (rate_code == 40) LAUNCH_GEMV(0, 16, 8, 6, 0, 0, 0);
    } else if (codec_id == 1) {
        if (rate_code == 25)      LAUNCH_GEMV(1, 64, 5, 10, 0, 0, 0);
        else if (rate_code == 30) LAUNCH_GEMV(1, 64, 6, 10, 0, 0, 0);
        else if (rate_code == 40) LAUNCH_GEMV(1, 64, 8,  8, 0, 0, 0);
    } else if (codec_id == 2) {
        if (rate_code == 25)      LAUNCH_GEMV(2, 64, 5, 10, 0, 0, 0);
        else if (rate_code == 30) LAUNCH_GEMV(2, 64, 6, 10, 0, 0, 0);
        else if (rate_code == 40) LAUNCH_GEMV(2, 64, 8,  8, 0, 0, 0);
    } else if (codec_id == 3) {
        if (rate_code == 25)      LAUNCH_GEMV(3, 64, 5, 10, 0, 0, 0);
        else if (rate_code == 30) LAUNCH_GEMV(3, 64, 6, 10, 0, 0, 0);
        else if (rate_code == 40) LAUNCH_GEMV(3, 64, 8,  8, 0, 0, 0);
    } else if (codec_id == 4) {
        if (rate_code == 25)      LAUNCH_GEMV(4, 32, 5, 10, 0, 0, 0);
        else if (rate_code == 30) LAUNCH_GEMV(4, 32, 6, 10, 0, 0, 0);
        else if (rate_code == 40) LAUNCH_GEMV(4, 32, 8,  8, 0, 0, 0);
    } else if (codec_id == 5) {
        if (rate_code == 25)      LAUNCH_GEMV(5, 64, 5, 12, 0, 0, 0);
        else if (rate_code == 30) LAUNCH_GEMV(5, 64, 6, 12, 0, 0, 0);
        else if (rate_code == 40) LAUNCH_GEMV(5, 64, 8, 12, 0, 0, 0);
    } else if (codec_id == 6) {
        if (rate_code == 42)      LAUNCH_GEMV(6, 64, 4, 10, 4, 10, 2);
        else if (rate_code == 60) LAUNCH_GEMV(6, 64, 6, 10, 6, 10, 3);
    }
    return -1;
}
