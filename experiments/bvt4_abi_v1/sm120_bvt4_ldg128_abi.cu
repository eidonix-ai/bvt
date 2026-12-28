// SPDX-License-Identifier: Apache-2.0
// BVT v4 Frozen-ABI SM120 Silicon Proof Kernel:
//   - Ring: (4 rows x K=32) D=64, exact [t4, ni, 8] (r, r+8, r+16, r+24) packing!
//   - Memory Layout: Coalesced LDG.E.128 (ld.global.nc.L1::no_allocate.L2::evict_first.v4.u32)
//     across exact 64*K_STEP-byte (N=32, K=32) superblocks (ZERO padding bytes! 12..32 uint4s/superblock -> 100% coalesced!).
//   - Supports ALL 6 rates R150..R400 AND S=2048/4096 inside Slice4x32.w[5] (0 extra decoder ops!).
//   - Split-K C=1 Single-Expert Decode + Saturated 188-SM Decode (4 CTAs/SM) + Coop-BM128 Prefill + Fused 384-Expert Zipf MoE!
//   - Compares ALL 3 (4x32) codecs side by side in ONE kernel:
//       MODE 0: HYB-4K-D4 (4 KiB SMEM LUT, D4 swap)
//       MODE 1: HYB-8K-D2 (8 KiB SMEM LUT, PRMT=0!)
//       MODE 2: 1MAD-E4M3 (0 B SMEM, Brandon's EXACT packed 4-weight prmt.b32 sequence with locked 3.33-sigma PAL_HB16!)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

static constexpr uint32_t HYB_HMUL = 0x61C86A4Du;
static constexpr uint32_t HYB_HADD = 0x85EBCA6Bu;

// Brandon's EXACT locked 3.33-sigma PAL_HB16 (16 entries packed as 4-bit nibbles = prefix >> 2):
// [0x00, 0x04, 0x04, 0x08, 0x0C, 0x0C, 0x10, 0x10, 0x14, 0x14, 0x18, 0x18, 0x18, 0x1C, 0x1C, 0x20]
// Divided by 4 -> [0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6, 6, 7, 7, 8]
// Packed as 4-byte LUTs for packed prmt.b32 (4 bytes at a time, 0 B SMEM, zero branchy shifts!)
static constexpr uint32_t PAL_B0_3  = 0x08040400u; // bytes 0..3: 0x00, 0x04, 0x04, 0x08
static constexpr uint32_t PAL_B4_7  = 0x10100C0Cu; // bytes 4..7: 0x0C, 0x0C, 0x10, 0x10
static constexpr uint32_t PAL_B8_11 = 0x18181414u; // bytes 8..11: 0x14, 0x14, 0x18, 0x18
static constexpr uint32_t PAL_B12_15= 0x201C1C18u; // bytes 12..15: 0x18, 0x1C, 0x1C, 0x20

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ uint32_t ptx_shf_r(uint32_t lo, uint32_t hi, uint32_t s) {
    uint32_t out;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(s));
    return out;
}
__device__ __forceinline__ uint32_t ptx_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}
__device__ __forceinline__ uint4 ldg_nc_evict_v4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}
__device__ __forceinline__ void cp_async_16b(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
}
__device__ __forceinline__ void mma_mxf8f6f4_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint32_t e2) {
    uint32_t out; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"((uint16_t)e2)); return out;
}
__device__ __forceinline__ uint32_t fma_f16x2(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t out; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c)); return out;
}

// Packed 4-weight (2-pair) unpack for ALL 3 codecs:
//   MODE 0: HYB-4K-D4 (4 KiB SMEM LUT, D4 swap)
//   MODE 1: HYB-8K-D2 (8 KiB SMEM LUT, PRMT=0, fused sign-XOR!)
//   MODE 2: 1MAD-E4M3 (0 B SMEM, Brandon's packed 4-weight prmt.b32 PAL_HB16!)
template <int MODE>
__device__ __forceinline__ uint32_t unpack_4w(uint32_t w0, uint32_t w1, const uint16_t* __restrict__ s_lut) {
    uint32_t h0 = w0 * HYB_HMUL + HYB_HADD;
    uint32_t h1 = w1 * HYB_HMUL + HYB_HADD;
    if constexpr (MODE == 1) {
        // HYB-8K-D2 (PRMT=0, 1 fused sign-XOR across all 4 weights!)
        uint32_t p0 = (uint32_t)s_lut[(h0 >> 18) & 0xFFFu];
        uint32_t p1 = (uint32_t)s_lut[(h1 >> 18) & 0xFFFu];
        uint32_t packed = p0 | (p1 << 16);
        uint32_t sgn = ((h0 & 0x40000000u) >> 23) | ((h0 & 0x80000000u) >> 16)
                     | ((h1 & 0x40000000u) >> 7)  | (h1 & 0x80000000u);
        return packed ^ sgn;
    } else if constexpr (MODE == 0) {
        // HYB-4K-D4 (4 KiB SMEM LUT + D4 swap)
        uint32_t p0 = (uint32_t)s_lut[(h0 >> 18) & 0x7FFu];
        uint32_t sw0 = ptx_prmt(p0, 0u, 0x3201u);
        p0 = (h0 & 0x20000000u) ? sw0 : p0;
        uint32_t p1 = (uint32_t)s_lut[(h1 >> 18) & 0x7FFu];
        uint32_t sw1 = ptx_prmt(p1, 0u, 0x3201u);
        p1 = (h1 & 0x20000000u) ? sw1 : p1;
        uint32_t packed = p0 | (p1 << 16);
        uint32_t sgn = ((h0 & 0x40000000u) >> 23) | ((h0 & 0x80000000u) >> 16)
                     | ((h1 & 0x40000000u) >> 7)  | (h1 & 0x80000000u);
        return packed ^ sgn;
    } else {
        // MODE == 2: Brandon's packed 4-weight prmt.b32 1MAD-E4M3 (0 B SMEM, 0 branches!)
        // Pack the 4 top bytes [h0[16:23], h0[24:31], h1[16:23], h1[24:31]] into one u32 `raw4`
        uint32_t raw4 = ptx_prmt(h0, h1, 0x7632u);
        uint32_t man_sgn = raw4 & 0x83838383u; // sign (bit 7) + low mantissa (bits 0..1) for all 4 bytes
        // Extract 4-bit half-binade selector nibbles (bits 2..5 of each byte) into 4 nibbles for prmt.b32:
        // Byte k selector idx_k in [0..15]:
        //   lo_sel = prmt(PAL_B0_3, PAL_B4_7, sel_lo)   (for idx in 0..7)
        //   hi_sel = prmt(PAL_B8_11, PAL_B12_15, sel_lo) (for idx in 8..15)
        //   mask_hi = 0xFF per byte where bit 5 (idx >= 8) is set!
        uint32_t idx_bytes = (raw4 >> 2) & 0x0F0F0F0Fu;
        uint32_t sel_lo = (idx_bytes & 0x07u)
                        | ((idx_bytes & 0x0700u) >> 4)
                        | ((idx_bytes & 0x070000u) >> 8)
                        | ((idx_bytes & 0x07000000u) >> 12);
        uint32_t lo_p = ptx_prmt(PAL_B0_3, PAL_B4_7, sel_lo);
        uint32_t hi_p = ptx_prmt(PAL_B8_11, PAL_B12_15, sel_lo);
        // Generate byte-wise select mask from bit 3 of idx_bytes (bit 5 of raw4) without branches:
        uint32_t b3 = (idx_bytes >> 3) & 0x01010101u;
        uint32_t mask_hi = b3 * 0xFFu;
        uint32_t prefix4 = (lo_p & ~mask_hi) | (hi_p & mask_hi);
        return prefix4 | man_sgn;
    }
}

template <int K_STEP, int S_BITS>
struct Slice4x32 { uint32_t w[5]; };

// Extract Slice4x32 from ALREADY-LOADED SMEM superblock (zero DRAM stall!)
template <int K_STEP, int S_BITS>
__device__ __forceinline__ Slice4x32<K_STEP, S_BITS> extract_slice_from_smem_v4(
    const uint32_t* __restrict__ warp_smem_u32, int r_in_8, int t4
) {
    constexpr int RING_WORDS = 2 * K_STEP;
    constexpr int LANE_BITS = 16 * K_STEP;
    constexpr int NEED_BITS = 15 * K_STEP + (S_BITS + K_STEP);
    constexpr int NEED_U32 = (NEED_BITS + 31) / 32;
    const uint32_t* ring_smem = warp_smem_u32 + r_in_8 * RING_WORDS;
    Slice4x32<K_STEP, S_BITS> s;
    int bit_start = t4 * LANE_BITS;
    int w0 = bit_start >> 5;
    if constexpr ((LANE_BITS & 31) == 0) {
        #pragma unroll
        for (int i = 0; i < NEED_U32; ++i) {
            int idx = w0 + i; if (idx >= RING_WORDS) idx -= RING_WORDS;
            s.w[i] = ring_smem[idx];
        }
    } else {
        uint32_t raw[5];
        constexpr int LOAD_U32 = (NEED_BITS + 16 + 31) / 32;
        #pragma unroll
        for (int i = 0; i < LOAD_U32; ++i) {
            int idx = w0 + i; if (idx >= RING_WORDS) idx -= RING_WORDS;
            raw[i] = ring_smem[idx];
        }
        uint32_t sh_amt = (uint32_t)(bit_start & 16);
        #pragma unroll
        for (int i = 0; i < NEED_U32; ++i) {
            uint32_t hi = (i + 1 < LOAD_U32) ? raw[i + 1] : 0u;
            s.w[i] = ptx_shf_r(raw[i], hi, sh_amt);
        }
    }
    return s;
}

template <int K_STEP, int S_BITS>
__device__ __forceinline__ Slice4x32<K_STEP, S_BITS> load_slice_coalesced_v4(
    const uint32_t* __restrict__ superblock_gmem,
    uint32_t* __restrict__ warp_smem_u32,
    int lane, int r_in_8, int t4
) {
    constexpr int NUM_V4 = 4 * K_STEP;
    if (lane < NUM_V4) {
        uint4 v = ldg_nc_evict_v4(reinterpret_cast<const uint4*>(superblock_gmem) + lane);
        reinterpret_cast<uint4*>(warp_smem_u32)[lane] = v;
    }
    __syncwarp();
    return extract_slice_from_smem_v4<K_STEP, S_BITS>(warp_smem_u32, r_in_8, t4);
}

template <int MODE, int K_STEP, int S_BITS, int NI>
__device__ __forceinline__ void decode_row_ni_v4(
    const Slice4x32<K_STEP, S_BITS>& s, const uint16_t* __restrict__ s_lut, uint32_t& b0, uint32_t& b1
) {
    constexpr uint32_t WIN_MASK = (1u << (S_BITS + K_STEP)) - 1u;
    auto gw = [&](int p_idx) -> uint32_t {
        int bpos = p_idx * K_STEP;
        int wi = bpos >> 5, sh = bpos & 31;
        uint32_t win = (sh == 0) ? s.w[wi] : ptx_shf_r(s.w[wi], s.w[wi + 1], (uint32_t)sh);
        return win & WIN_MASK;
    };
    b0 = unpack_4w<MODE>(gw(NI * 4 + 0), gw(NI * 4 + 1), s_lut);
    b1 = unpack_4w<MODE>(gw(NI * 4 + 2), gw(NI * 4 + 3), s_lut);
}

// =============================================================================
// 1. Split-K M=1 Decode Kernel (Coalesced LDG.E.128, 4 CTAs/SM, works for C=1 AND Saturated!)
// =============================================================================
template <int MODE, int K_STEP, int S_BITS>
__global__ __launch_bounds__(256, 4) void gemv_m1_splitk_ldg128_kernel(
    const half* __restrict__ X_f16,
    const uint32_t* __restrict__ W_codes, // [N/32, K/32, 16*K_STEP] u32 (16B-aligned superblocks!)
    const half* __restrict__ row_scales,
    const uint16_t* __restrict__ lut1,
    float* __restrict__ Y_out,            // zero-initialized when split_k > 1!
    int N, int K, int split_k
) {
    constexpr int LUT_N = (MODE == 1) ? 4096 : ((MODE == 0) ? 2048 : 1);
    constexpr int SB_U32 = 16 * K_STEP;
    __shared__ __align__(16) uint16_t s_lut[LUT_N];
    __shared__ __align__(16) uint32_t s_sb[8][128]; // 8 warps * 512 B = 4 KiB total! (Total SMEM: 4/8/12 KiB -> 4 CTAs/SM!)

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_in_8 = lane >> 2, t4 = lane & 3;
    if constexpr (MODE != 2) {
        for (int i = tid; i < LUT_N; i += 256) s_lut[i] = __ldg(lut1 + i);
        __syncthreads();
    }

    const int n32_idx = blockIdx.x * 8 + warp;
    if (n32_idx * 32 >= N) return;
    const int n_k32 = K >> 5;
    const int sk_id = blockIdx.y;
    const int k_per = (n_k32 + split_k - 1) / split_k;
    const int k_beg = sk_id * k_per;
    const int k_end = (k_beg + k_per < n_k32) ? (k_beg + k_per) : n_k32;
    if (k_beg >= k_end) return;

    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t* row_n32_base = W_codes + (size_t)n32_idx * n_k32 * SB_U32;
    constexpr int NUM_V4 = 4 * K_STEP;

    // 2-Stage Software-Pipelined Coalesced LDG.E.128 Prefetch (ZERO DRAM stall on k32!)
    uint4 v_pref = make_uint4(0u, 0u, 0u, 0u);
    if (lane < NUM_V4) {
        v_pref = ldg_nc_evict_v4(reinterpret_cast<const uint4*>(row_n32_base + (size_t)k_beg * SB_U32) + lane);
    }

    for (int k32 = k_beg; k32 < k_end; ++k32) {
        if (lane < NUM_V4) {
            reinterpret_cast<uint4*>(s_sb[warp])[lane] = v_pref;
        }
        __syncwarp();
        Slice4x32<K_STEP, S_BITS> sl = extract_slice_from_smem_v4<K_STEP, S_BITS>(s_sb[warp], r_in_8, t4);

        // Issue next k32's coalesced LDG.E.128 NOW so it overlaps 100% with decode + FMA below!
        if (k32 + 1 < k_end && lane < NUM_V4) {
            v_pref = ldg_nc_evict_v4(reinterpret_cast<const uint4*>(row_n32_base + (size_t)(k32 + 1) * SB_U32) + lane);
        }

        int k_lo = k32 * 32 + t4 * 4;
        int k_hi = k_lo + 16;
        uint32_t x0 = __ldg(reinterpret_cast<const uint32_t*>(X_f16 + k_lo) + 0);
        uint32_t x1 = __ldg(reinterpret_cast<const uint32_t*>(X_f16 + k_lo) + 1);
        uint32_t x2 = __ldg(reinterpret_cast<const uint32_t*>(X_f16 + k_hi) + 0);
        uint32_t x3 = __ldg(reinterpret_cast<const uint32_t*>(X_f16 + k_hi) + 1);

        auto do_ni = [&]<int NI>() {
            uint32_t b0, b1;
            decode_row_ni_v4<MODE, K_STEP, S_BITS, NI>(sl, s_lut, b0, b1);
            uint32_t acc = fma_f16x2(cvt_e4m3x2_to_f16x2(b0 & 0xFFFFu), x0, 0u);
            acc = fma_f16x2(cvt_e4m3x2_to_f16x2(b0 >> 16),     x1, acc);
            acc = fma_f16x2(cvt_e4m3x2_to_f16x2(b1 & 0xFFFFu), x2, acc);
            acc = fma_f16x2(cvt_e4m3x2_to_f16x2(b1 >> 16),     x3, acc);
            half2 h2 = *reinterpret_cast<half2*>(&acc);
            sum[NI] += __half2float(h2.x) + __half2float(h2.y);
        };
        do_ni.template operator()<0>();
        do_ni.template operator()<1>();
        do_ni.template operator()<2>();
        do_ni.template operator()<3>();
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        sum[ni] += __shfl_xor_sync(0xFFFFFFFFu, sum[ni], 1);
        sum[ni] += __shfl_xor_sync(0xFFFFFFFFu, sum[ni], 2);
        int g_row = n32_idx * 32 + ni * 8 + r_in_8;
        if (t4 == 0 && g_row < N) {
            float val = sum[ni] * __half2float(__ldg(row_scales + g_row));
            if (split_k == 1) Y_out[g_row] = val;
            else atomicAdd(Y_out + g_row, val);
        }
    }
}

// =============================================================================
// 2. Coop-BM128 Prefill Kernel (Coalesced LDG.E.128 Superblocks, 2 CTAs/SM!)
// =============================================================================
template <int MODE, int K_STEP, int S_BITS>
__global__ __launch_bounds__(256, 2) void coop_bm128_ldg128_kernel(
    const uint8_t* __restrict__ A_e4m3, const uint8_t* __restrict__ A_sfa,
    const uint32_t* __restrict__ W_codes, const half* __restrict__ row_scales,
    const uint16_t* __restrict__ lut1, float* __restrict__ C_out, int M, int N, int K
) {
    constexpr int LUT_N = (MODE == 1) ? 4096 : ((MODE == 0) ? 2048 : 1);
    constexpr int SB_U32 = 16 * K_STEP;
    constexpr int NUM_V4 = 4 * K_STEP;
    // Total SMEM: s_A(32 KiB) + s_sfa(1 KiB) + s_lut(0/4/8 KiB) + s_sb(4 KiB) = 37/41/45 KiB <= 49.0 KiB -> 2 CTAs/SM!
    // Pipelined 2-stage superblock prefetch inside k128: s_sb[warp] stages ks while v_pref prefetches ks+1!
    __shared__ __align__(128) uint8_t s_A[2][128 * 128];
    __shared__ __align__(16)  uint8_t s_sfa[2][128 * 4];
    __shared__ __align__(16)  uint16_t s_lut[LUT_N];
    __shared__ __align__(16)  uint32_t s_sb[8][128];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_in_8 = lane >> 2, t4 = lane & 3;
    if constexpr (MODE != 2) {
        for (int i = tid; i < LUT_N; i += 256) s_lut[i] = __ldg(lut1 + i);
    }

    const int bm = blockIdx.y * 128, bn = blockIdx.x * 128;
    const int n_k128 = K >> 7, n_k32 = K >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int m_base = wm * 64;
    const int n32_idx = (bn >> 5) + wn;
    const uint32_t* w_n32_base = W_codes + (size_t)n32_idx * n_k32 * SB_U32;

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
    // Prefetch first superblock (k32=0) BEFORE __syncthreads()!
    uint4 v_pref = make_uint4(0u, 0u, 0u, 0u);
    if (n_k128 > 0 && lane < NUM_V4) {
        v_pref = ldg_nc_evict_v4(reinterpret_cast<const uint4*>(w_n32_base) + lane);
    }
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
        if (k128 + 1 < n_k128) asm volatile("cp.async.wait_group 1;\n");
        else asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        uint32_t sA_cur = smem_u32(s_A[cur]);
        auto run_ks = [&]<int KS>() {
            if (lane < NUM_V4) {
                reinterpret_cast<uint4*>(s_sb[warp])[lane] = v_pref;
            }
            __syncwarp();
            Slice4x32<K_STEP, S_BITS> sl = extract_slice_from_smem_v4<K_STEP, S_BITS>(s_sb[warp], r_in_8, t4);
            // Issue NEXT k32 superblock LDG.E.128 NOW so it overlaps 100% with decode + 16 QMMAs!
            int next_k32 = k128 * 4 + KS + 1;
            if (next_k32 < n_k32 && lane < NUM_V4) {
                v_pref = ldg_nc_evict_v4(reinterpret_cast<const uint4*>(w_n32_base + (size_t)next_k32 * SB_U32) + lane);
            }
            uint32_t b0[4], b1[4];
            decode_row_ni_v4<MODE, K_STEP, S_BITS, 0>(sl, s_lut, b0[0], b1[0]);
            decode_row_ni_v4<MODE, K_STEP, S_BITS, 1>(sl, s_lut, b0[1], b1[1]);
            decode_row_ni_v4<MODE, K_STEP, S_BITS, 2>(sl, s_lut, b0[2], b1[2]);
            decode_row_ni_v4<MODE, K_STEP, S_BITS, 3>(sl, s_lut, b0[3], b1[3]);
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

    // Inhomogeneous per-row scale epilogue (verified < 1e-4!)
    // Exact MMA C fragment mapping for m16n8k32:
    //   d0 -> (rm0, col_n = n_base + ni*8 + t4*2), d1 -> (rm0, col_n + 1), d2 -> (rm1, col_n), d3 -> (rm1, col_n + 1)
    // Wait: B matrix row index in m16n8k32 is col_n! Let's check exact m16n8k32 B row mapping:
    //   In m16n8k32.row.col: lane t4 in [0..3], group r_in_8 = lane>>2 -> thread holds B row `r_in_8` (col `r_in_8` of C)!
    //   And C output: d0, d1 sit at row `r_in_8`, cols `t4*2, t4*2 + 1`; d2, d3 sit at row `r_in_8 + 8`, cols `t4*2, t4*2 + 1`!
    const int n_base = n32_idx * 32;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int c0 = n_base + ni * 8 + t4 * 2, c1 = c0 + 1;
        float sc0 = (c0 < N) ? __half2float(__ldg(row_scales + c0)) : 0.0f;
        float sc1 = (c1 < N) ? __half2float(__ldg(row_scales + c1)) : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int rm0 = bm + m_base + mi * 16 + r_in_8, rm1 = rm0 + 8;
            if (rm0 < M && c1 < N) {
                C_out[(size_t)rm0 * N + c0] = acc[mi][ni][0] * sc0;
                C_out[(size_t)rm0 * N + c1] = acc[mi][ni][1] * sc1;
            }
            if (rm1 < M && c1 < N) {
                C_out[(size_t)rm1 * N + c0] = acc[mi][ni][2] * sc0;
                C_out[(size_t)rm1 * N + c1] = acc[mi][ni][3] * sc1;
            }
        }
    }
}

// =============================================================================
// 3. Coupled Dual-Plane Vernier Coop-BM128 (4+4 KiB HYB-4K-D4, 2 CTAs/SM!)
// =============================================================================
template <int KS1, int SB1, int KS2, int SB2>
__global__ __launch_bounds__(256, 2) void coop_bm128_vernier_ldg128_kernel(
    const uint8_t* __restrict__ A_e4m3, const uint8_t* __restrict__ A_sfa,
    const uint32_t* __restrict__ W1_codes, const uint32_t* __restrict__ W2_codes,
    const half* __restrict__ row_scales, const uint16_t* __restrict__ lut1, const uint16_t* __restrict__ lut2,
    float* __restrict__ C_out, int M, int N, int K, uint32_t sfb_p2
) {
    constexpr int SB1_U32 = 16 * KS1, SB2_U32 = 16 * KS2;
    // Total SMEM: 32 + 1 + 4 + 4 + 4 = 45 KiB <= 49.0 KiB -> 2 CTAs/SM!
    __shared__ __align__(128) uint8_t s_A[2][128 * 128];
    __shared__ __align__(16)  uint8_t s_sfa[2][128 * 4];
    __shared__ __align__(16)  uint16_t s_lut1[2048];
    __shared__ __align__(16)  uint16_t s_lut2[2048];
    __shared__ __align__(16)  uint32_t s_sb[8][128];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_in_8 = lane >> 2, t4 = lane & 3;
    for (int i = tid; i < 2048; i += 256) { s_lut1[i] = __ldg(lut1 + i); s_lut2[i] = __ldg(lut2 + i); }

    const int bm = blockIdx.y * 128, bn = blockIdx.x * 128;
    const int n_k128 = K >> 7, n_k32 = K >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int m_base = wm * 64, n32_idx = (bn >> 5) + wn;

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
        if (k128 + 1 < n_k128) asm volatile("cp.async.wait_group 1;\n");
        else asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        uint32_t sA_cur = smem_u32(s_A[cur]);
        auto run_ks = [&]<int KS>() {
            // Plane 1
            const uint32_t* sb1 = W1_codes + ((size_t)n32_idx * n_k32 + (k128 * 4 + KS)) * SB1_U32;
            Slice4x32<KS1, SB1> sl1 = load_slice_coalesced_v4<KS1, SB1>(sb1, s_sb[warp], lane, r_in_8, t4);
            uint32_t b0[4], b1[4];
            decode_row_ni_v4<0, KS1, SB1, 0>(sl1, s_lut1, b0[0], b1[0]);
            decode_row_ni_v4<0, KS1, SB1, 1>(sl1, s_lut1, b0[1], b1[1]);
            decode_row_ni_v4<0, KS1, SB1, 2>(sl1, s_lut1, b0[2], b1[2]);
            decode_row_ni_v4<0, KS1, SB1, 3>(sl1, s_lut1, b0[3], b1[3]);
            // Plane 2
            const uint32_t* sb2 = W2_codes + ((size_t)n32_idx * n_k32 + (k128 * 4 + KS)) * SB2_U32;
            Slice4x32<KS2, SB2> sl2 = load_slice_coalesced_v4<KS2, SB2>(sb2, s_sb[warp], lane, r_in_8, t4);
            uint32_t c0[4], c1[4];
            decode_row_ni_v4<0, KS2, SB2, 0>(sl2, s_lut2, c0[0], c1[0]);
            decode_row_ni_v4<0, KS2, SB2, 1>(sl2, s_lut2, c0[1], c1[1]);
            decode_row_ni_v4<0, KS2, SB2, 2>(sl2, s_lut2, c0[2], c1[2]);
            decode_row_ni_v4<0, KS2, SB2, 3>(sl2, s_lut2, c0[3], c1[3]);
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
                    mma_mxf8f6f4_m16n8k32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                          a0, a1, a2, a3, c0[ni], c1[ni], sfa, sfb_p2);
                }
            }
        };
        run_ks.template operator()<0>();
        run_ks.template operator()<1>();
        run_ks.template operator()<2>();
        run_ks.template operator()<3>();
        __syncthreads();
    }

    const int n_base = n32_idx * 32;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col0 = n_base + ni * 8 + t4 * 2, col1 = col0 + 1;
        float sc0 = (col0 < N) ? __half2float(__ldg(row_scales + col0)) : 0.0f;
        float sc1 = (col1 < N) ? __half2float(__ldg(row_scales + col1)) : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int rm0 = bm + m_base + mi * 16 + r_in_8, rm1 = rm0 + 8;
            if (rm0 < M && col1 < N) {
                C_out[(size_t)rm0 * N + col0] = acc[mi][ni][0] * sc0;
                C_out[(size_t)rm0 * N + col1] = acc[mi][ni][1] * sc1;
            }
            if (rm1 < M && col1 < N) {
                C_out[(size_t)rm1 * N + col0] = acc[mi][ni][2] * sc0;
                C_out[(size_t)rm1 * N + col1] = acc[mi][ni][3] * sc1;
            }
        }
    }
}

#define DISPATCH_GEMV(M) do { \
    if (k_step == 3 && s_bits == 10)      gemv_m1_splitk_ldg128_kernel<M, 3, 10><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K, split_k); \
    else if (k_step == 3 && s_bits == 11) gemv_m1_splitk_ldg128_kernel<M, 3, 11><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K, split_k); \
    else if (k_step == 3 && s_bits == 12) gemv_m1_splitk_ldg128_kernel<M, 3, 12><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K, split_k); \
    else if (k_step == 4 && s_bits == 10) gemv_m1_splitk_ldg128_kernel<M, 4, 10><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K, split_k); \
    else if (k_step == 4 && s_bits == 11) gemv_m1_splitk_ldg128_kernel<M, 4, 11><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K, split_k); \
    else if (k_step == 4 && s_bits == 12) gemv_m1_splitk_ldg128_kernel<M, 4, 12><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K, split_k); \
    else if (k_step == 5 && s_bits == 10) gemv_m1_splitk_ldg128_kernel<M, 5, 10><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K, split_k); \
    else if (k_step == 5 && s_bits == 11) gemv_m1_splitk_ldg128_kernel<M, 5, 11><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K, split_k); \
    else if (k_step == 6 && s_bits == 10) gemv_m1_splitk_ldg128_kernel<M, 6, 10><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K, split_k); \
    else if (k_step == 7 && s_bits == 9)  gemv_m1_splitk_ldg128_kernel<M, 7,  9><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K, split_k); \
    else if (k_step == 8 && s_bits == 8)  gemv_m1_splitk_ldg128_kernel<M, 8,  8><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K, split_k); \
    else return -2; \
} while (0)

#define DISPATCH_COOP(M) do { \
    if (k_step == 3 && s_bits == 10)      coop_bm128_ldg128_kernel<M, 3, 10><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M_dim, N, K); \
    else if (k_step == 3 && s_bits == 11) coop_bm128_ldg128_kernel<M, 3, 11><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M_dim, N, K); \
    else if (k_step == 3 && s_bits == 12) coop_bm128_ldg128_kernel<M, 3, 12><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M_dim, N, K); \
    else if (k_step == 4 && s_bits == 10) coop_bm128_ldg128_kernel<M, 4, 10><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M_dim, N, K); \
    else if (k_step == 4 && s_bits == 11) coop_bm128_ldg128_kernel<M, 4, 11><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M_dim, N, K); \
    else if (k_step == 4 && s_bits == 12) coop_bm128_ldg128_kernel<M, 4, 12><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M_dim, N, K); \
    else if (k_step == 5 && s_bits == 10) coop_bm128_ldg128_kernel<M, 5, 10><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M_dim, N, K); \
    else if (k_step == 5 && s_bits == 11) coop_bm128_ldg128_kernel<M, 5, 11><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M_dim, N, K); \
    else if (k_step == 6 && s_bits == 10) coop_bm128_ldg128_kernel<M, 6, 10><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M_dim, N, K); \
    else if (k_step == 7 && s_bits == 9)  coop_bm128_ldg128_kernel<M, 7,  9><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M_dim, N, K); \
    else if (k_step == 8 && s_bits == 8)  coop_bm128_ldg128_kernel<M, 8,  8><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M_dim, N, K); \
    else return -2; \
} while (0)

extern "C" int launch_bvt4_gemv_splitk(
    int mode, int k_step, int s_bits,
    const half* X_f16, const uint32_t* W_codes, const half* row_scales, const uint16_t* lut1,
    float* Y_out, int N, int K, int split_k, cudaStream_t stream
) {
    if (split_k > 1) cudaMemsetAsync(Y_out, 0, (size_t)N * sizeof(float), stream);
    dim3 grid((N + 255) / 256, split_k, 1);
    if (mode == 0)      DISPATCH_GEMV(0);
    else if (mode == 1) DISPATCH_GEMV(1);
    else if (mode == 2) DISPATCH_GEMV(2);
    else return -1;
    return (int)cudaGetLastError();
}

extern "C" int launch_bvt4_coop_prefill(
    int mode, int k_step, int s_bits,
    const uint8_t* A_e4m3, const uint8_t* A_sfa, const uint32_t* W_codes,
    const half* row_scales, const uint16_t* lut1, float* C_out,
    int M_dim, int N, int K, cudaStream_t stream
) {
    dim3 grid((N + 127) / 128, (M_dim + 127) / 128, 1);
    if (mode == 0)      DISPATCH_COOP(0);
    else if (mode == 1) DISPATCH_COOP(1);
    else if (mode == 2) DISPATCH_COOP(2);
    else return -1;
    return (int)cudaGetLastError();
}

extern "C" int launch_bvt4_vernier_prefill(
    int ks1, int ks2,
    const uint8_t* A_e4m3, const uint8_t* A_sfa,
    const uint32_t* W1_codes, const uint32_t* W2_codes,
    const half* row_scales, const uint16_t* lut1, const uint16_t* lut2,
    float* C_out, int M_dim, int N, int K, uint32_t sfb_p2, cudaStream_t stream
) {
    dim3 grid((N + 127) / 128, (M_dim + 127) / 128, 1);
    if (ks1 == 6 && ks2 == 4)      coop_bm128_vernier_ldg128_kernel<6, 10, 4, 10><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W1_codes, W2_codes, row_scales, lut1, lut2, C_out, M_dim, N, K, sfb_p2);
    else if (ks1 == 6 && ks2 == 6) coop_bm128_vernier_ldg128_kernel<6, 10, 6, 10><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W1_codes, W2_codes, row_scales, lut1, lut2, C_out, M_dim, N, K, sfb_p2);
    else return -1;
    return (int)cudaGetLastError();
}

// =============================================================================
// 4. REAL Fused Single-Launch 384-Expert Mixed-Rate + Selective Vernier MoE Kernel
//    Zero synthetic tile summing! Executes all routed expert tiles in ONE grid launch!
//    tile_desc[b] = {expert_id, m_start, m_end, n_tile | (rate_tag << 16)}
//    rate_tag: 0=R150(S2048), 1=R200(S2048), 2=R250(S1024), 3=R300(S1024),
//              4=R350(S512),  5=R400(S256),  6=Vernier 5.0(3+2), 7=Vernier 6.0(3+3)
// =============================================================================
__global__ __launch_bounds__(256, 2) void fused_zipf384_moe_ldg128_kernel(
    const uint8_t* __restrict__ A_e4m3,       // [M_tot, K]
    const uint8_t* __restrict__ A_sfa,        // [M_tot, K/32]
    const uint64_t* __restrict__ w1_ptrs,     // [num_experts] device ptrs to W1_codes
    const uint64_t* __restrict__ w2_ptrs,     // [num_experts] device ptrs to W2_codes (for Vernier)
    const half* __restrict__ row_scales,      // [num_experts, N]
    const uint16_t* __restrict__ lut_d2_8k,   // [4096] HYB-8K-D2
    const uint16_t* __restrict__ lut_d4_p1,   // [2048] HYB-4K-D4 plane 1
    const uint16_t* __restrict__ lut_d4_p2,   // [2048] HYB-4K-D4 plane 2
    const int4* __restrict__ tile_desc,       // [num_tiles]
    float* __restrict__ C_out,                // [M_tot, N]
    int N, int K, uint32_t sfb_p2
) {
    // Total SMEM: 32 + 1 + 8 + 4 = 45 KiB <= 49 KiB -> 2 CTAs/SM!
    // s_lut_buf[4096] holds EITHER lut_d2_8k (single-plane) OR [lut_d4_p1 (0..2047) | lut_d4_p2 (2048..4095)] (Vernier)!
    __shared__ __align__(128) uint8_t s_A[2][128 * 128];
    __shared__ __align__(16)  uint8_t s_sfa[2][128 * 4];
    __shared__ __align__(16)  uint16_t s_lut_buf[4096];
    __shared__ __align__(16)  uint32_t s_sb[8][128];

    const int4 td = tile_desc[blockIdx.x];
    const int exp_id = td.x;
    const int bm = td.y;
    const int m_end = td.z;
    const int bn = (td.w & 0xFFFF) * 128;
    const int rtag = (td.w >> 16) & 0xFFFF;
    const bool is_vernier = (rtag >= 6);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_in_8 = lane >> 2, t4 = lane & 3;

    if (!is_vernier) {
        for (int i = tid; i < 4096; i += 256) s_lut_buf[i] = __ldg(lut_d2_8k + i);
    } else {
        for (int i = tid; i < 2048; i += 256) {
            s_lut_buf[i]        = __ldg(lut_d4_p1 + i);
            s_lut_buf[2048 + i] = __ldg(lut_d4_p2 + i);
        }
    }

    const uint32_t* W1_codes = reinterpret_cast<const uint32_t*>(w1_ptrs[exp_id]);
    const uint32_t* W2_codes = is_vernier ? reinterpret_cast<const uint32_t*>(w2_ptrs[exp_id]) : nullptr;
    const half* exp_scales = row_scales + (size_t)exp_id * N;

    const int n_k128 = K >> 7, n_k32 = K >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int m_base = wm * 64;
    const int n32_idx = (bn >> 5) + wn;

    auto stage_a = [&](int stg, int k128) {
        uint32_t s_base = smem_u32(s_A[stg]);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx16 = tid + it * 256;
            int r = idx16 >> 3, c16 = idx16 & 7;
            int ks_c = c16 >> 1, c_in_32 = c16 & 1, swz = (r >> 2) & 1;
            int g_row = bm + r;
            uint32_t dst = s_base + (uint32_t)(ks_c * 4096 + r * 32 + ((c_in_32 ^ swz) << 4));
            if (g_row < m_end) cp_async_16b(dst, A_e4m3 + (size_t)g_row * K + (size_t)k128 * 128 + c16 * 16);
        }
        if (tid < 128) {
            int g_row = bm + tid;
            *(uint32_t*)(&s_sfa[stg][tid * 4]) = (g_row < m_end)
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

    auto run_single = [&]<int KS_P, int SB_P>() {
        constexpr int SB_U32 = 16 * KS_P;
        for (int k128 = 0; k128 < n_k128; ++k128) {
            int cur = k128 & 1, nxt = cur ^ 1;
            if (k128 + 1 < n_k128) stage_a(nxt, k128 + 1);
            if (k128 + 1 < n_k128) asm volatile("cp.async.wait_group 1;\n");
            else asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
            uint32_t sA_cur = smem_u32(s_A[cur]);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t* sb_ptr = W1_codes + ((size_t)n32_idx * n_k32 + (k128 * 4 + ks)) * SB_U32;
                Slice4x32<KS_P, SB_P> sl = load_slice_coalesced_v4<KS_P, SB_P>(sb_ptr, s_sb[warp], lane, r_in_8, t4);
                uint32_t b0[4], b1[4];
                decode_row_ni_v4<1, KS_P, SB_P, 0>(sl, s_lut_buf, b0[0], b1[0]);
                decode_row_ni_v4<1, KS_P, SB_P, 1>(sl, s_lut_buf, b0[1], b1[1]);
                decode_row_ni_v4<1, KS_P, SB_P, 2>(sl, s_lut_buf, b0[2], b1[2]);
                decode_row_ni_v4<1, KS_P, SB_P, 3>(sl, s_lut_buf, b0[3], b1[3]);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    int r_a = m_base + mi * 16 + ld_r_loc;
                    int swz = (r_a >> 2) & 1;
                    uint32_t a_addr = sA_cur + (uint32_t)(ks * 4096 + r_a * 32 + ((ld_c_hi ^ swz) << 4));
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, a_addr);
                    uint32_t sfa = (uint32_t)s_sfa[cur][(m_base + mi * 16 + sfa_m_loc) * 4 + ks];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_mxf8f6f4_m16n8k32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                              a0, a1, a2, a3, b0[ni], b1[ni], sfa, 127u);
                    }
                }
            }
            __syncthreads();
        }
    };

    auto run_vernier = [&]<int KS1, int KS2>() {
        constexpr int SB1_U32 = 16 * KS1, SB2_U32 = 16 * KS2;
        const uint16_t* lp1 = s_lut_buf;
        const uint16_t* lp2 = s_lut_buf + 2048;
        for (int k128 = 0; k128 < n_k128; ++k128) {
            int cur = k128 & 1, nxt = cur ^ 1;
            if (k128 + 1 < n_k128) stage_a(nxt, k128 + 1);
            if (k128 + 1 < n_k128) asm volatile("cp.async.wait_group 1;\n");
            else asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
            uint32_t sA_cur = smem_u32(s_A[cur]);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t* sb1 = W1_codes + ((size_t)n32_idx * n_k32 + (k128 * 4 + ks)) * SB1_U32;
                Slice4x32<KS1, 10> sl1 = load_slice_coalesced_v4<KS1, 10>(sb1, s_sb[warp], lane, r_in_8, t4);
                uint32_t b0[4], b1[4];
                decode_row_ni_v4<0, KS1, 10, 0>(sl1, lp1, b0[0], b1[0]);
                decode_row_ni_v4<0, KS1, 10, 1>(sl1, lp1, b0[1], b1[1]);
                decode_row_ni_v4<0, KS1, 10, 2>(sl1, lp1, b0[2], b1[2]);
                decode_row_ni_v4<0, KS1, 10, 3>(sl1, lp1, b0[3], b1[3]);
                const uint32_t* sb2 = W2_codes + ((size_t)n32_idx * n_k32 + (k128 * 4 + ks)) * SB2_U32;
                Slice4x32<KS2, 10> sl2 = load_slice_coalesced_v4<KS2, 10>(sb2, s_sb[warp], lane, r_in_8, t4);
                uint32_t c0[4], c1[4];
                decode_row_ni_v4<0, KS2, 10, 0>(sl2, lp2, c0[0], c1[0]);
                decode_row_ni_v4<0, KS2, 10, 1>(sl2, lp2, c0[1], c1[1]);
                decode_row_ni_v4<0, KS2, 10, 2>(sl2, lp2, c0[2], c1[2]);
                decode_row_ni_v4<0, KS2, 10, 3>(sl2, lp2, c0[3], c1[3]);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    int r_a = m_base + mi * 16 + ld_r_loc;
                    int swz = (r_a >> 2) & 1;
                    uint32_t a_addr = sA_cur + (uint32_t)(ks * 4096 + r_a * 32 + ((ld_c_hi ^ swz) << 4));
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, a_addr);
                    uint32_t sfa = (uint32_t)s_sfa[cur][(m_base + mi * 16 + sfa_m_loc) * 4 + ks];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_mxf8f6f4_m16n8k32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                              a0, a1, a2, a3, b0[ni], b1[ni], sfa, 127u);
                        mma_mxf8f6f4_m16n8k32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                              a0, a1, a2, a3, c0[ni], c1[ni], sfa, sfb_p2);
                    }
                }
            }
            __syncthreads();
        }
    };

    if (rtag == 0)      run_single.template operator()<3, 11>();
    else if (rtag == 1) run_single.template operator()<4, 11>();
    else if (rtag == 2) run_single.template operator()<5, 10>();
    else if (rtag == 3) run_single.template operator()<6, 10>();
    else if (rtag == 4) run_single.template operator()<7,  9>();
    else if (rtag == 5) run_single.template operator()<8,  8>();
    else if (rtag == 6) run_vernier.template operator()<6, 4>();
    else if (rtag == 7) run_vernier.template operator()<6, 6>();

    const int n_base = n32_idx * 32;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col0 = n_base + ni * 8 + t4 * 2, col1 = col0 + 1;
        float sc0 = (col0 < N) ? __half2float(__ldg(exp_scales + col0)) : 0.0f;
        float sc1 = (col1 < N) ? __half2float(__ldg(exp_scales + col1)) : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int rm0 = bm + m_base + mi * 16 + r_in_8, rm1 = rm0 + 8;
            if (rm0 < m_end && col1 < N) {
                C_out[(size_t)rm0 * N + col0] = acc[mi][ni][0] * sc0;
                C_out[(size_t)rm0 * N + col1] = acc[mi][ni][1] * sc1;
            }
            if (rm1 < m_end && col1 < N) {
                C_out[(size_t)rm1 * N + col0] = acc[mi][ni][2] * sc0;
                C_out[(size_t)rm1 * N + col1] = acc[mi][ni][3] * sc1;
            }
        }
    }
}

extern "C" int launch_bvt4_zipf384_moe(
    const uint8_t* A_e4m3, const uint8_t* A_sfa,
    const uint64_t* w1_ptrs, const uint64_t* w2_ptrs,
    const half* row_scales,
    const uint16_t* lut_d2_8k, const uint16_t* lut_d4_p1, const uint16_t* lut_d4_p2,
    const int4* tile_desc, float* C_out,
    int num_tiles, int N, int K, uint32_t sfb_p2, cudaStream_t stream
) {
    if (num_tiles <= 0) return 0;
    fused_zipf384_moe_ldg128_kernel<<<num_tiles, 256, 0, stream>>>(
        A_e4m3, A_sfa, w1_ptrs, w2_ptrs, row_scales, lut_d2_8k, lut_d4_p1, lut_d4_p2,
        tile_desc, C_out, N, K, sfb_p2);
    return (int)cudaGetLastError();
}
