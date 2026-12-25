// SPDX-License-Identifier: Apache-2.0
// =============================================================================
// BVT v3.2 — Zero-SMEM Blackwell-Native Korobov-Weyl Viterbi Trellis MoE Kernels
//   + Feature 1: Coalesced 2-bit delta-UE8M0 per-32 `sfb` (+0.0625 bpw, 0 B SMEM,
//                0 base_ue8m0 array: row base folded into FP16 `row_scale`, so
//                sfb = 127 + delta2 -> exact {1, 2, 4, 8}x per-k32 block scaling!)
//   + Feature 2: Hybrid `R400_DUAL2` (RATE=8: 2x R200_S32 dual-plane, shift=2,
//                4.00 bpw payload + 0.0625 bpw shared delta2, 0 extra scale bits,
//                sfb_lo = 125 + delta2 -> exact 0.25x in same FP32 accumulator!)
//   + Feature 3: Baked-in PDL barrier fixes, Uniform W4A8 across all regimes
//                (inline MXFP8 in dec_w2), all 24 kernels, 0 spills, 0 .bss!
// Targets: sm_120a (RTX PRO 6000) & sm_121a (DGX Spark GB10)
// =============================================================================
// Rate Menu (`rate_id 0..8`, exact 64B-aligned `32 * B` code bytes per (N16, K128) SB
//            + 16 B coalesced `sfb_delta` per (N16, K128) SB = +0.0625 bpw, 0 B pad):
//   0: BVT32_175       (B=14, 1.75 + 0.0625 bpw,  448 B/SB, k= 7, L=12, S=32)
//   1: BVT32_200       (B=16, 2.00 + 0.0625 bpw,  512 B/SB, k= 8, L=13, S=32)
//   2: BVT32_225       (B=18, 2.25 + 0.0625 bpw,  576 B/SB, k= 9, L=13, S=16)
//   3: BVT32_250       (B=20, 2.50 + 0.0625 bpw,  640 B/SB, k=10, L=14, S=16)
//   4: BVT32_275       (B=22, 2.75 + 0.0625 bpw,  704 B/SB, k=11, L=15, S=16)
//   5: BVT32_300       (B=24, 3.00 + 0.0625 bpw,  768 B/SB, k=12, L=16, S=16)
//   6: BVT32_350       (B=28, 3.50 + 0.0625 bpw,  896 B/SB, k=14, L=16, S= 4)
//   7: BVT32_400_RAW   (B=32, 4.00 + 0.0625 bpw, 1024 B/SB, native 4b e2m1 raw)
//   8: BVT32_400_DUAL2 (B=32, 4.00 + 0.0625 bpw, 1024 B/SB, 2x R200_S32, shift=2)
// =============================================================================

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#define B32_HOST_DEV __host__ __device__
#define B32_DEV      __device__
#define B32_GLOBAL   __global__
#define B32_FINL     __forceinline__
#define B32_SHMEM    __shared__
#define B32_LB(...)  __launch_bounds__(__VA_ARGS__)
#define B32_LDG(p)   __ldg(p)
#define B32_LDCS(p)  __ldcs(p)
#else
#define B32_HOST_DEV
#define B32_DEV
#define B32_GLOBAL
#define B32_FINL inline
#define B32_SHMEM
#define B32_LB(...)
#define B32_LDG(p)   (*(p))
#define B32_LDCS(p)  (*(p))
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define B32_PDL_WAIT()   asm volatile("griddepcontrol.wait;\n" ::: "memory")
#define B32_PDL_LAUNCH() asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory")
#else
#define B32_PDL_WAIT()   do {} while (0)
#define B32_PDL_LAUNCH() do {} while (0)
#endif

namespace bvt_v32 {

// =============================================================================
// 1. Compile-Time Constants & Zero-SMEM Korobov-Weyl 2-IMAD + 2-PRMT Hash
// =============================================================================

static constexpr int kNumRates   = 9;
static constexpr int kRateDual2  = 8;
static constexpr int kMaxExperts = 512;

static constexpr uint32_t kMix         = 0x9E3779B1u;
static constexpr uint32_t kAdd         = 0x85EBCA6Bu;
static constexpr uint32_t kSignScatter = 0x04081020u;

static constexpr uint32_t kP00 = 0x00u, kP05 = 0x04u, kP10 = 0x08u, kP15 = 0x0Cu;
static constexpr uint32_t kP20 = 0x10u, kP30 = 0x14u, kP40 = 0x18u, kP60 = 0x1Cu;

B32_HOST_DEV static constexpr uint32_t pk4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return a | (b << 8) | (c << 16) | (d << 24);
}

static constexpr uint32_t kPal0Lo = pk4(kP00, kP05, kP05, kP10);
static constexpr uint32_t kPal0Hi = pk4(kP10, kP10, kP15, kP15);
static constexpr uint32_t kPal1Lo = pk4(kP20, kP20, kP20, kP30);
static constexpr uint32_t kPal1Hi = pk4(kP30, kP40, kP40, kP60);

static constexpr uint32_t kPal0LoN0      = pk4(0u, 1u, 1u, 2u);
static constexpr uint32_t kPal0HiN0      = pk4(2u, 2u, 3u, 3u);
static constexpr uint32_t kPal1LoN0      = pk4(4u, 4u, 4u, 5u);
static constexpr uint32_t kPal1HiN0      = pk4(5u, 6u, 6u, 7u);
static constexpr uint32_t kSignScatterN0 = 0x01020408u;

static constexpr uint32_t kPal0LoN4      = pk4(0x00u, 0x10u, 0x10u, 0x20u);
static constexpr uint32_t kPal0HiN4      = pk4(0x20u, 0x20u, 0x30u, 0x30u);
static constexpr uint32_t kPal1LoN4      = pk4(0x40u, 0x40u, 0x40u, 0x50u);
static constexpr uint32_t kPal1HiN4      = pk4(0x50u, 0x60u, 0x60u, 0x70u);
static constexpr uint32_t kSignScatterN4 = 0x10204080u;

static constexpr int kRateB[kNumRates]     = {14, 16, 18, 20, 22, 24, 28, 32, 32};
static constexpr int kRateKStep[kNumRates] = { 7,  8,  9, 10, 11, 12, 14,  0,  8};
static constexpr int kRateL[kNumRates]     = {12, 13, 13, 14, 15, 16, 16,  0, 13};

B32_HOST_DEV B32_FINL int b32_rate_B(int r) {
    switch (r) {
        case 0: return 14; case 1: return 16; case 2: return 18; case 3: return 20;
        case 4: return 22; case 5: return 24; case 6: return 28; case 7: return 32;
        case 8: return 32;
        default: return 16;
    }
}

B32_HOST_DEV B32_FINL int b32_sb_bytes(int r) { return b32_rate_B(r) << 5; }

// Expand packed 4 x 2-bit delta2 byte [d3:d2:d1:d0] -> 4 UE8M0 bytes [127+d3 : 127+d2 : 127+d1 : 127+d0].
// Each byte is in {127, 128, 129, 130} <= 130 < 256, so addition is strictly carry-free across bytes!
B32_HOST_DEV B32_FINL uint32_t b32_delta2_to_sfb4(uint8_t b) {
    const uint32_t x = static_cast<uint32_t>(b);
    const uint32_t d4 = (x & 0x03u)
                      | ((x & 0x0Cu) << 6)
                      | ((x & 0x30u) << 12)
                      | ((x & 0xC0u) << 18);
    return 0x7F7F7F7Fu + d4;
}

// Convert single 2-bit delta2 in {0,1,2,3} -> exact FP32 multiplier 2^delta2 in {1.0, 2.0, 4.0, 8.0}.
B32_HOST_DEV B32_FINL float b32_delta2_mult_f32(uint32_t d2) {
    const uint32_t bits = (127u + (d2 & 3u)) << 23;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float out = 1.0f;
    std::memcpy(&out, &bits, 4);
    return out;
#endif
}

B32_HOST_DEV B32_FINL float b32_e2m1_nib_f32(uint32_t nib) {
    float mag = 0.0f;
    switch (nib & 7u) {
        case 0u: mag = 0.0f; break;
        case 1u: mag = 0.5f; break;
        case 2u: mag = 1.0f; break;
        case 3u: mag = 1.5f; break;
        case 4u: mag = 2.0f; break;
        case 5u: mag = 3.0f; break;
        case 6u: mag = 4.0f; break;
        default: mag = 6.0f; break;
    }
    return (nib & 8u) ? -mag : mag;
}

B32_HOST_DEV B32_FINL uint32_t b32_prmt(uint32_t lo, uint32_t hi, uint32_t sel) {
#if defined(__CUDA_ARCH__)
    return __byte_perm(lo, hi, sel);
#else
    const uint8_t b[8] = {
        static_cast<uint8_t>(lo & 0xFFu), static_cast<uint8_t>((lo >> 8) & 0xFFu),
        static_cast<uint8_t>((lo >> 16) & 0xFFu), static_cast<uint8_t>((lo >> 24) & 0xFFu),
        static_cast<uint8_t>(hi & 0xFFu), static_cast<uint8_t>((hi >> 8) & 0xFFu),
        static_cast<uint8_t>((hi >> 16) & 0xFFu), static_cast<uint8_t>((hi >> 24) & 0xFFu),
    };
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) out |= static_cast<uint32_t>(b[(sel >> (4 * i)) & 7u]) << (8 * i);
    return out;
#endif
}

B32_HOST_DEV B32_FINL uint32_t b32_prmt_sext(uint32_t lo, uint32_t hi, uint32_t sel) {
#if defined(__CUDA_ARCH__)
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(sel));
    return out;
#else
    const uint8_t b[8] = {
        static_cast<uint8_t>(lo & 0xFFu), static_cast<uint8_t>((lo >> 8) & 0xFFu),
        static_cast<uint8_t>((lo >> 16) & 0xFFu), static_cast<uint8_t>((lo >> 24) & 0xFFu),
        static_cast<uint8_t>(hi & 0xFFu), static_cast<uint8_t>((hi >> 8) & 0xFFu),
        static_cast<uint8_t>((hi >> 16) & 0xFFu), static_cast<uint8_t>((hi >> 24) & 0xFFu),
    };
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t n = (sel >> (4 * i)) & 0xFu;
        const uint8_t v = b[n & 7u];
        const uint8_t r = (n & 8u) ? ((v & 0x80u) ? 0xFFu : 0x00u) : v;
        out |= static_cast<uint32_t>(r) << (8 * i);
    }
    return out;
#endif
}

B32_HOST_DEV B32_FINL uint32_t b32_pin_r(uint32_t v, int lane) {
#if defined(__CUDA_ARCH__)
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, 0, 0xf0;" : "=r"(out) : "r"(v), "r"(lane));
    return out;
#else
    (void)lane;
    return v;
#endif
}

B32_HOST_DEV B32_FINL uint32_t b32_shf_r(uint32_t lo, uint32_t hi, unsigned int sh) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, sh);
#else
    const unsigned int s = sh & 31u;
    return (s == 0u) ? lo : ((lo >> s) | (hi << (32u - s)));
#endif
}

B32_HOST_DEV B32_FINL uint32_t bvt32_unpack4_p16_pinned(uint32_t s_win, uint32_t pal0_lo, uint32_t pal1_lo) {
    const uint32_t h   = s_win * kMix + kAdd;
    const uint32_t sel = h >> 16;
    const uint32_t p0  = b32_prmt_sext(pal0_lo, kPal0Hi, sel);
    const uint32_t p1  = b32_prmt_sext(pal1_lo, kPal1Hi, sel ^ 0x8888u);
    const uint32_t sgn = ((h >> 12) & 0xFu) * kSignScatter;
    return (p0 | p1) | (sgn & 0x20202020u);
}

B32_HOST_DEV B32_FINL uint32_t bvt32_unpack4_p16(uint32_t s_win) {
    return bvt32_unpack4_p16_pinned(s_win, kPal0Lo, kPal1Lo);
}

template <int RATE>
B32_HOST_DEV B32_FINL void bvt32_unpack_qmma_pinned_r(
    uint32_t word, uint32_t pal0_lo, uint32_t pal1_lo, uint32_t& b0, uint32_t& b1
) {
    if constexpr (RATE == 7) {
        (void)pal0_lo; (void)pal1_lo;
        const uint32_t lo16 = word & 0xFFFFu;
        const uint32_t hi16 = word >> 16;
        const uint32_t t0 = b32_prmt(lo16, 0u, 0x4140u);
        const uint32_t t1 = b32_prmt(hi16, 0u, 0x4140u);
        b0 = ((t0 << 2) & 0x003C003Cu) | ((t0 << 6) & 0x3C003C00u);
        b1 = ((t1 << 2) & 0x003C003Cu) | ((t1 << 6) & 0x3C003C00u);
    } else {
        constexpr int kStep = kRateKStep[RATE];
        constexpr uint32_t kMask = (1u << kRateL[RATE]) - 1u;
        b0 = bvt32_unpack4_p16_pinned(word & kMask, pal0_lo, pal1_lo);
        b1 = bvt32_unpack4_p16_pinned((word >> kStep) & kMask, pal0_lo, pal1_lo);
    }
}

template <int RATE>
B32_HOST_DEV B32_FINL void bvt32_unpack_qmma_r(uint32_t word, uint32_t& b0, uint32_t& b1) {
    bvt32_unpack_qmma_pinned_r<RATE>(word, kPal0Lo, kPal1Lo, b0, b1);
}

B32_HOST_DEV B32_FINL void bvt32_unpack_qmma_generic(uint32_t word, int rate, uint32_t& b0, uint32_t& b1) {
    switch (rate) {
        case 0: bvt32_unpack_qmma_r<0>(word, b0, b1); return;
        case 1: bvt32_unpack_qmma_r<1>(word, b0, b1); return;
        case 2: bvt32_unpack_qmma_r<2>(word, b0, b1); return;
        case 3: bvt32_unpack_qmma_r<3>(word, b0, b1); return;
        case 4: bvt32_unpack_qmma_r<4>(word, b0, b1); return;
        case 5: bvt32_unpack_qmma_r<5>(word, b0, b1); return;
        case 6: bvt32_unpack_qmma_r<6>(word, b0, b1); return;
        case 7: bvt32_unpack_qmma_r<7>(word, b0, b1); return;
        default: bvt32_unpack_qmma_r<1>(word, b0, b1); return;
    }
}

B32_HOST_DEV B32_FINL uint32_t qmma_pair_to_presplit(uint32_t b0, uint32_t b1) {
    return ((b0 >> 2) & 0x0F0F0F0Fu) | ((b1 << 2) & 0xF0F0F0F0u);
}

template <int RATE>
B32_HOST_DEV B32_FINL uint32_t bvt32_unpack_presplit_pinned_r(
    uint32_t word, uint32_t p0_n0, uint32_t p1_n0, uint32_t p0_n4, uint32_t p1_n4
) {
    if constexpr (RATE == 7) {
        (void)p0_n0; (void)p1_n0; (void)p0_n4; (void)p1_n4;
        uint32_t b0, b1;
        bvt32_unpack_qmma_r<7>(word, b0, b1);
        return qmma_pair_to_presplit(b0, b1);
    } else {
        constexpr int kStep = kRateKStep[RATE];
        constexpr uint32_t kMask = (1u << kRateL[RATE]) - 1u;
        const uint32_t h0 = (word & kMask) * kMix + kAdd;
        const uint32_t h1 = ((word >> kStep) & kMask) * kMix + kAdd;
        const uint32_t sel0 = h0 >> 16;
        const uint32_t sel1 = h1 >> 16;
        const uint32_t a0 = b32_prmt_sext(p0_n0, kPal0HiN0, sel0);
        const uint32_t a1 = b32_prmt_sext(p1_n0, kPal1HiN0, sel0 ^ 0x8888u);
        const uint32_t b0 = b32_prmt_sext(p0_n4, kPal0HiN4, sel1);
        const uint32_t b1 = b32_prmt_sext(p1_n4, kPal1HiN4, sel1 ^ 0x8888u);
        const uint32_t sgn0 = ((h0 >> 12) & 0xFu) * kSignScatterN0;
        const uint32_t sgn1 = ((h1 >> 12) & 0xFu) * kSignScatterN4;
        const uint32_t mag = (a0 | a1 | b0) | b1;
        return (mag | (sgn0 & 0x08080808u)) | (sgn1 & 0x80808080u);
    }
}

template <int RATE>
B32_HOST_DEV B32_FINL uint32_t bvt32_unpack_seq_nib8_pinned_r(
    uint32_t word, uint32_t p0_n0, uint32_t p1_n0
) {
    if constexpr (RATE == 7) {
        (void)p0_n0; (void)p1_n0;
        return word;
    } else {
        constexpr int kStep = kRateKStep[RATE];
        constexpr uint32_t kMask = (1u << kRateL[RATE]) - 1u;
        const uint32_t h0 = (word & kMask) * kMix + kAdd;
        const uint32_t h1 = ((word >> kStep) & kMask) * kMix + kAdd;
        const uint32_t sel0 = h0 >> 16;
        const uint32_t sel1 = h1 >> 16;
        const uint32_t b0 = (b32_prmt_sext(p0_n0, kPal0HiN0, sel0)
                           | b32_prmt_sext(p1_n0, kPal1HiN0, sel0 ^ 0x8888u))
                           | ((((h0 >> 12) & 0xFu) * kSignScatterN0) & 0x08080808u);
        const uint32_t b1 = (b32_prmt_sext(p0_n0, kPal0HiN0, sel1)
                           | b32_prmt_sext(p1_n0, kPal1HiN0, sel1 ^ 0x8888u))
                           | ((((h1 >> 12) & 0xFu) * kSignScatterN0) & 0x08080808u);
        return b32_prmt(b0 | (b0 >> 4), b1 | (b1 >> 4), 0x6420u);
    }
}

// Coalesced Super-Block Circular Bitstream Loader (for single-plane rates 0..7;
// RATE=8 R400_DUAL2 loads plane hi via <1>(sbp) and plane lo via <1>(sbp + 512)!)
template <int RATE>
B32_DEV B32_FINL void bvt32_load_lane_r(
    const uint8_t* sbp, int lane, uint32_t c0[4], uint32_t c1[4]
) {
    if constexpr (RATE == 0) {
        const uint2 p = B32_LDCS(reinterpret_cast<const uint2*>(sbp) + lane);
        const uint32_t m = B32_LDCS(reinterpret_cast<const uint32_t*>(sbp + 256) + lane);
        const uint32_t h = static_cast<uint32_t>(B32_LDCS(reinterpret_cast<const uint16_t*>(sbp + 384) + lane));
        const uint32_t a0 = p.x;
        const uint32_t a1 = (m & 0xFFFFu) | ((h & 0xFFu) << 16) | (a0 << 24);
        c0[0] = a0; c0[1] = b32_shf_r(a0, a1, 14u); c0[2] = b32_shf_r(a0, a1, 28u); c0[3] = b32_shf_r(a1, a0 >> 8, 10u);
        const uint32_t b0 = p.y;
        const uint32_t b1 = (m >> 16) | ((h >> 8) << 16) | (b0 << 24);
        c1[0] = b0; c1[1] = b32_shf_r(b0, b1, 14u); c1[2] = b32_shf_r(b0, b1, 28u); c1[3] = b32_shf_r(b1, b0 >> 8, 10u);
    } else if constexpr (RATE == 1 || RATE == 8) {
        const uint4 p = B32_LDCS(reinterpret_cast<const uint4*>(sbp) + lane);
        c0[0] = p.x; c0[1] = b32_shf_r(p.x, p.y, 16u); c0[2] = p.y; c0[3] = b32_shf_r(p.y, p.x, 16u);
        c1[0] = p.z; c1[1] = b32_shf_r(p.z, p.w, 16u); c1[2] = p.w; c1[3] = b32_shf_r(p.w, p.z, 16u);
    } else if constexpr (RATE == 2) {
        const uint4 p = B32_LDCS(reinterpret_cast<const uint4*>(sbp) + lane);
        const uint32_t e = static_cast<uint32_t>(B32_LDCS(reinterpret_cast<const uint16_t*>(sbp + 512) + lane));
        const uint32_t a2 = (e & 0xFFu) | (p.x << 8);
        c0[0] = p.x; c0[1] = b32_shf_r(p.x, p.y, 18u); c0[2] = b32_shf_r(p.y, a2, 4u); c0[3] = b32_shf_r(p.y, a2, 22u);
        const uint32_t b2 = (e >> 8) | (p.z << 8);
        c1[0] = p.z; c1[1] = b32_shf_r(p.z, p.w, 18u); c1[2] = b32_shf_r(p.w, b2, 4u); c1[3] = b32_shf_r(p.w, b2, 22u);
    } else if constexpr (RATE == 3) {
        const uint4 p = B32_LDCS(reinterpret_cast<const uint4*>(sbp) + lane);
        const uint32_t e = B32_LDCS(reinterpret_cast<const uint32_t*>(sbp + 512) + lane);
        const uint32_t a2 = (e & 0xFFFFu) | (p.x << 16);
        c0[0] = p.x; c0[1] = b32_shf_r(p.x, p.y, 20u); c0[2] = b32_shf_r(p.y, a2, 8u); c0[3] = b32_shf_r(p.y, a2, 28u);
        const uint32_t b2 = (e >> 16) | (p.z << 16);
        c1[0] = p.z; c1[1] = b32_shf_r(p.z, p.w, 20u); c1[2] = b32_shf_r(p.w, b2, 8u); c1[3] = b32_shf_r(p.w, b2, 28u);
    } else if constexpr (RATE == 4) {
        const uint4 p = B32_LDCS(reinterpret_cast<const uint4*>(sbp) + lane);
        const uint32_t e16 = B32_LDCS(reinterpret_cast<const uint32_t*>(sbp + 512) + lane);
        const uint32_t e8  = static_cast<uint32_t>(B32_LDCS(reinterpret_cast<const uint16_t*>(sbp + 640) + lane));
        const uint32_t a2 = (e16 & 0xFFFFu) | ((e8 & 0xFFu) << 16) | (p.x << 24);
        c0[0] = p.x; c0[1] = b32_shf_r(p.x, p.y, 22u); c0[2] = b32_shf_r(p.y, a2, 12u); c0[3] = b32_shf_r(a2, p.x >> 8, 2u);
        const uint32_t b2 = (e16 >> 16) | ((e8 >> 8) << 16) | (p.z << 24);
        c1[0] = p.z; c1[1] = b32_shf_r(p.z, p.w, 22u); c1[2] = b32_shf_r(p.w, b2, 12u); c1[3] = b32_shf_r(b2, p.z >> 8, 2u);
    } else if constexpr (RATE == 5) {
        const uint4 p = B32_LDCS(reinterpret_cast<const uint4*>(sbp) + lane);
        const uint2 e = B32_LDCS(reinterpret_cast<const uint2*>(sbp + 512) + lane);
        c0[0] = p.x; c0[1] = b32_shf_r(p.x, p.y, 24u); c0[2] = b32_shf_r(p.y, e.x, 16u); c0[3] = b32_shf_r(e.x, p.x, 8u);
        c1[0] = p.z; c1[1] = b32_shf_r(p.z, p.w, 24u); c1[2] = b32_shf_r(p.w, e.y, 16u); c1[3] = b32_shf_r(e.y, p.z, 8u);
    } else if constexpr (RATE == 6) {
        const uint4 p = B32_LDCS(reinterpret_cast<const uint4*>(sbp) + lane);
        const uint2 e = B32_LDCS(reinterpret_cast<const uint2*>(sbp + 512) + lane);
        const uint32_t h = B32_LDCS(reinterpret_cast<const uint32_t*>(sbp + 768) + lane);
        const uint32_t a3 = (h & 0xFFFFu) | (p.x << 16);
        c0[0] = p.x; c0[1] = b32_shf_r(p.x, p.y, 28u); c0[2] = b32_shf_r(p.y, e.x, 24u); c0[3] = b32_shf_r(e.x, a3, 20u);
        const uint32_t b3 = (h >> 16) | (p.z << 16);
        c1[0] = p.z; c1[1] = b32_shf_r(p.z, p.w, 28u); c1[2] = b32_shf_r(p.w, e.y, 24u); c1[3] = b32_shf_r(e.y, b3, 20u);
    } else {
        const uint4 p = B32_LDCS(reinterpret_cast<const uint4*>(sbp) + lane);
        const uint4 q = B32_LDCS(reinterpret_cast<const uint4*>(sbp + 512) + lane);
        c0[0] = p.x; c0[1] = p.y; c0[2] = q.x; c0[3] = q.y;
        c1[0] = p.z; c1[1] = p.w; c1[2] = q.z; c1[3] = q.w;
    }
}

B32_DEV B32_FINL void bvt32_load_lane_generic(
    const uint8_t* sbp, int rate, int lane, uint32_t c0[4], uint32_t c1[4]
) {
    switch (rate) {
        case 0: bvt32_load_lane_r<0>(sbp, lane, c0, c1); return;
        case 1: bvt32_load_lane_r<1>(sbp, lane, c0, c1); return;
        case 2: bvt32_load_lane_r<2>(sbp, lane, c0, c1); return;
        case 3: bvt32_load_lane_r<3>(sbp, lane, c0, c1); return;
        case 4: bvt32_load_lane_r<4>(sbp, lane, c0, c1); return;
        case 5: bvt32_load_lane_r<5>(sbp, lane, c0, c1); return;
        case 6: bvt32_load_lane_r<6>(sbp, lane, c0, c1); return;
        case 7: bvt32_load_lane_r<7>(sbp, lane, c0, c1); return;
        default: bvt32_load_lane_r<1>(sbp, lane, c0, c1); return;
    }
}

// =============================================================================
// 2. Blackwell PTX Intrinsics (ldmatrix.x4, QMMA e2m1 with exact sfb4, cp.async, PDL)
// =============================================================================

B32_DEV B32_FINL uint32_t b32_smem_ptr(const void* p) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#else
    (void)p; return 0u;
#endif
}

B32_DEV B32_FINL void b32_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_p) {
#if defined(__CUDA_ARCH__)
    uint32_t addr = b32_smem_ptr(smem_p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)smem_p; r0 = r1 = r2 = r3 = 0u;
#endif
}

B32_DEV B32_FINL void b32_cp_async_16b_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__)
    uint32_t d = b32_smem_ptr(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
#else
    (void)dst; (void)src;
#endif
}

B32_DEV B32_FINL void b32_cp_async_16b_cg_zfill(void* dst, const void* src, int valid_bytes) {
#if defined(__CUDA_ARCH__)
    uint32_t d = b32_smem_ptr(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(valid_bytes));
#else
    (void)dst; (void)src; (void)valid_bytes;
#endif
}

B32_DEV B32_FINL void b32_cp_async_commit() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.commit_group;\n");
#endif
}

template <int N_WAIT>
B32_DEV B32_FINL void b32_cp_async_wait() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
#endif
}

template <int BAR_ID, int COUNT>
B32_DEV B32_FINL void b32_bar_sync() {
#if defined(__CUDA_ARCH__)
    asm volatile("bar.sync %0, %1;\n" :: "n"(BAR_ID), "n"(COUNT) : "memory");
#endif
}

template <int BAR_ID, int COUNT>
B32_DEV B32_FINL void b32_bar_arrive() {
#if defined(__CUDA_ARCH__)
    asm volatile("bar.arrive %0, %1;\n" :: "n"(BAR_ID), "n"(COUNT) : "memory");
#endif
}

B32_DEV B32_FINL void b32_warp_sched_fence() {
#if defined(__CUDA_ARCH__)
    asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
#endif
}

B32_DEV B32_FINL void b32_presplit_to_qmma(uint32_t packed, uint32_t& b0, uint32_t& b1) {
#if defined(__CUDA_ARCH__)
    asm(
        "shl.b32 %0, %2, 2;\n\t"
        "shr.u32 %1, %2, 2;\n\t"
        "and.b32 %0, %0, 0x3C3C3C3C;\n\t"
        "and.b32 %1, %1, 0x3C3C3C3C;\n"
        : "=&r"(b0), "=r"(b1) : "r"(packed)
    );
#else
    b0 = (packed << 2) & 0x3C3C3C3Cu;
    b1 = (packed >> 2) & 0x3C3C3C3Cu;
#endif
}

B32_DEV B32_FINL void b32_e2m1x8_to_f16x2x4(uint32_t nib8, half2& h0, half2& h1, half2& h2, half2& h3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t r0, r1, r2, r3;
    asm(
        "{\n\t"
        ".reg .b8 q0, q1, q2, q3;\n\t"
        "mov.b32 {q0, q1, q2, q3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, q0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, q1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, q2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, q3;\n\t"
        "}\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(nib8)
    );
    h0 = *reinterpret_cast<const half2*>(&r0);
    h1 = *reinterpret_cast<const half2*>(&r1);
    h2 = *reinterpret_cast<const half2*>(&r2);
    h3 = *reinterpret_cast<const half2*>(&r3);
#else
    (void)nib8;
    h0 = __floats2half2_rn(0.0f, 0.0f); h1 = h0; h2 = h0; h3 = h0;
#endif
}

B32_DEV B32_FINL void b32_e4m3x4_to_f16x2x2(uint32_t u4, half2& h0, half2& h1) {
#if defined(__CUDA_ARCH__)
    uint32_t r0, r1;
    uint16_t lo = static_cast<uint16_t>(u4 & 0xFFFFu);
    uint16_t hi = static_cast<uint16_t>(u4 >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r0) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r1) : "h"(hi));
    h0 = *reinterpret_cast<const half2*>(&r0);
    h1 = *reinterpret_cast<const half2*>(&r1);
#else
    (void)u4; h0 = __floats2half2_rn(0.0f, 0.0f); h1 = h0;
#endif
}

B32_DEV B32_FINL uint32_t b32_f32x4_to_e4m3x4(float a0, float a1, float a2, float a3) {
#if defined(__CUDA_ARCH__)
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(a0), "f"(a1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(a2), "f"(a3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    (void)a0; (void)a1; (void)a2; (void)a3; return 0u;
#endif
}

B32_DEV B32_FINL void b32_pow2_ceil_ue8m0(float max_abs, uint8_t& ue8m0, float& inv_scale) {
    float scaled = max_abs * (1.0f / 448.0f);
    if (scaled <= 0.0f) { ue8m0 = 127u; inv_scale = 1.0f; return; }
    uint32_t bits = __float_as_uint(scaled);
    uint32_t exp = (bits + 0x007FFFFFu) >> 23;
    if (exp < 1u) exp = 1u;
    if (exp > 254u) exp = 254u;
    ue8m0 = static_cast<uint8_t>(exp);
    inv_scale = (exp == 254u) ? __uint_as_float(0x00400000u) : __uint_as_float((254u - exp) << 23);
}

B32_DEV B32_FINL float b32_ue8m0_to_f32(uint32_t e) {
    e &= 0xFFu;
    return (e == 0u) ? 0.0f : __uint_as_float(e << 23);
}

// Verified Blackwell sm_120a 4x m16n8k32 QMMA with exact per-(row, ks) UE8M0 sfb!
// Lane (g_id = lane>>2, t_id = lane&3) holds ONE uint32_t sfb4 = [sfb_ks3 : sfb_ks2 : sfb_ks1 : sfb_ks0]
// for row (n8_group = t_id, r8 = g_id). Compile-time BID in {0, 1, 2, 3} selects byte BID,
// while {BID, 0/1/2/3} selects n8_group 0/1/2/3 across the 4 threads with ZERO shifts & ZERO shuffles!
template <int BID>
B32_DEV B32_FINL void b32_mma_4x_sfb(
    float d0[4], float d1[4], float d2[4], float d3[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b00, uint32_t b01, uint32_t b10, uint32_t b11,
    uint32_t b20, uint32_t b21, uint32_t b30, uint32_t b31,
    uint32_t sfa, uint32_t sfb4
) {
#if defined(__CUDA_ARCH__)
    if constexpr (BID == 0) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%16, %17, %18, %19}, {%20, %21}, {%0, %1, %2, %3}, {%28}, {0, 0}, {%29}, {0, 0};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%4, %5, %6, %7}, {%16, %17, %18, %19}, {%22, %23}, {%4, %5, %6, %7}, {%28}, {0, 0}, {%29}, {0, 1};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%8, %9, %10, %11}, {%16, %17, %18, %19}, {%24, %25}, {%8, %9, %10, %11}, {%28}, {0, 0}, {%29}, {0, 2};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%12, %13, %14, %15}, {%16, %17, %18, %19}, {%26, %27}, {%12, %13, %14, %15}, {%28}, {0, 0}, {%29}, {0, 3};\n"
            : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
              "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]),
              "+f"(d2[0]), "+f"(d2[1]), "+f"(d2[2]), "+f"(d2[3]),
              "+f"(d3[0]), "+f"(d3[1]), "+f"(d3[2]), "+f"(d3[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b00), "r"(b01), "r"(b10), "r"(b11),
              "r"(b20), "r"(b21), "r"(b30), "r"(b31),
              "r"(sfa), "r"(sfb4)
        );
    } else if constexpr (BID == 1) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%16, %17, %18, %19}, {%20, %21}, {%0, %1, %2, %3}, {%28}, {0, 0}, {%29}, {1, 0};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%4, %5, %6, %7}, {%16, %17, %18, %19}, {%22, %23}, {%4, %5, %6, %7}, {%28}, {0, 0}, {%29}, {1, 1};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%8, %9, %10, %11}, {%16, %17, %18, %19}, {%24, %25}, {%8, %9, %10, %11}, {%28}, {0, 0}, {%29}, {1, 2};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%12, %13, %14, %15}, {%16, %17, %18, %19}, {%26, %27}, {%12, %13, %14, %15}, {%28}, {0, 0}, {%29}, {1, 3};\n"
            : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
              "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]),
              "+f"(d2[0]), "+f"(d2[1]), "+f"(d2[2]), "+f"(d2[3]),
              "+f"(d3[0]), "+f"(d3[1]), "+f"(d3[2]), "+f"(d3[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b00), "r"(b01), "r"(b10), "r"(b11),
              "r"(b20), "r"(b21), "r"(b30), "r"(b31),
              "r"(sfa), "r"(sfb4)
        );
    } else if constexpr (BID == 2) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%16, %17, %18, %19}, {%20, %21}, {%0, %1, %2, %3}, {%28}, {0, 0}, {%29}, {2, 0};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%4, %5, %6, %7}, {%16, %17, %18, %19}, {%22, %23}, {%4, %5, %6, %7}, {%28}, {0, 0}, {%29}, {2, 1};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%8, %9, %10, %11}, {%16, %17, %18, %19}, {%24, %25}, {%8, %9, %10, %11}, {%28}, {0, 0}, {%29}, {2, 2};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%12, %13, %14, %15}, {%16, %17, %18, %19}, {%26, %27}, {%12, %13, %14, %15}, {%28}, {0, 0}, {%29}, {2, 3};\n"
            : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
              "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]),
              "+f"(d2[0]), "+f"(d2[1]), "+f"(d2[2]), "+f"(d2[3]),
              "+f"(d3[0]), "+f"(d3[1]), "+f"(d3[2]), "+f"(d3[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b00), "r"(b01), "r"(b10), "r"(b11),
              "r"(b20), "r"(b21), "r"(b30), "r"(b31),
              "r"(sfa), "r"(sfb4)
        );
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%16, %17, %18, %19}, {%20, %21}, {%0, %1, %2, %3}, {%28}, {0, 0}, {%29}, {3, 0};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%4, %5, %6, %7}, {%16, %17, %18, %19}, {%22, %23}, {%4, %5, %6, %7}, {%28}, {0, 0}, {%29}, {3, 1};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%8, %9, %10, %11}, {%16, %17, %18, %19}, {%24, %25}, {%8, %9, %10, %11}, {%28}, {0, 0}, {%29}, {3, 2};\n\t"
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%12, %13, %14, %15}, {%16, %17, %18, %19}, {%26, %27}, {%12, %13, %14, %15}, {%28}, {0, 0}, {%29}, {3, 3};\n"
            : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
              "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]),
              "+f"(d2[0]), "+f"(d2[1]), "+f"(d2[2]), "+f"(d2[3]),
              "+f"(d3[0]), "+f"(d3[1]), "+f"(d3[2]), "+f"(d3[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b00), "r"(b01), "r"(b10), "r"(b11),
              "r"(b20), "r"(b21), "r"(b30), "r"(b31),
              "r"(sfa), "r"(sfb4)
        );
    }
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b00; (void)b01; (void)b10; (void)b11;
    (void)b20; (void)b21; (void)b30; (void)b31; (void)sfa; (void)sfb4;
#endif
}

// Helper: load lane's 1-byte delta2 for a 32-row tile (w_n16_0, w_n16_0 + 1) at block k128
// Layout of sfb_delta: [E, n_n16, n_k128, 16] uint8_t (16 B per (N16, K128) SB).
B32_DEV B32_FINL uint32_t b32_load_sfb4_n32(
    const uint8_t* sfb_expert_base, int w_n16_0, int k128, int n_k128, int g_id, int t_id
) {
    if (sfb_expert_base == nullptr) return 0x7F7F7F7Fu;
    const int n16 = w_n16_0 + (t_id >> 1);
    const int row_in_16 = ((t_id & 1) << 3) + g_id;
    const uint8_t b = B32_LDG(sfb_expert_base + (static_cast<size_t>(n16) * n_k128 + k128) * 16 + row_in_16);
    return b32_delta2_to_sfb4(b);
}

B32_DEV B32_FINL void b32_had128_warp4(float& v0, float& v1, float& v2, float& v3, int lane) {
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        const bool hi = (lane & mask) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
}

B32_DEV B32_FINL void b32_k32_perm_warp4(float& p0, float& p1, float& p2, float& p3, int lane) {
    const int block = lane >> 3, word = lane & 7;
    const int src_lo = (block << 3) | (word & 4) | ((word & 1) ^ ((word >> 2) & 1));
    const int src_hi = src_lo | 2;
    const float u0 = __shfl_sync(0xFFFFFFFFu, p0, src_lo);
    const float u1 = __shfl_sync(0xFFFFFFFFu, p1, src_lo);
    const float u2 = __shfl_sync(0xFFFFFFFFu, p2, src_lo);
    const float u3 = __shfl_sync(0xFFFFFFFFu, p3, src_lo);
    const float v0 = __shfl_sync(0xFFFFFFFFu, p0, src_hi);
    const float v1 = __shfl_sync(0xFFFFFFFFu, p1, src_hi);
    const float v2 = __shfl_sync(0xFFFFFFFFu, p2, src_hi);
    const float v3 = __shfl_sync(0xFFFFFFFFu, p3, src_hi);
    if ((word & 2) == 0) { p0 = u0; p1 = u1; p2 = v0; p3 = v1; }
    else                 { p0 = u2; p1 = u3; p2 = v2; p3 = v3; }
}

B32_DEV B32_FINL float b32_swiglu_cap10(float g, float u) {
    float gc = fminf(g, 10.0f);
    float uc = fminf(fmaxf(u, -10.0f), 10.0f);
    return __fdividef(gc, 1.0f + __expf(-gc)) * uc;
}

B32_DEV B32_FINL float b32_clamped_relu2(float x) {
    float r = 16.0f * tanhf(x * 0.0625f);
    r = (r > 0.0f) ? r : 0.0f;
    return r * r;
}

// =============================================================================
// 3. Input Prep (PDL-fixed!), Route Grouper (PDL-fixed!), & Device Unpack
// =============================================================================

B32_GLOBAL B32_LB(256, 4) void k_bvt32_prep_a_mxfp8(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint8_t* __restrict__ packed_a,
    uint8_t* __restrict__ scale_flat,
    int M, int H, int apply_h128
) {
    B32_PDL_WAIT();
    const int warp_g = (static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) >> 5);
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int n_h128 = H >> 7;
    if (warp_g >= M * n_h128) return;

    const int tok = warp_g / n_h128;
    const int blk = warp_g - tok * n_h128;
    const int col = (blk << 7) + (lane << 2);

    const uint2 raw = *reinterpret_cast<const uint2*>(x_bf16 + static_cast<size_t>(tok) * H + col);
    const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v0 = __bfloat162float(bf2[0].x), v1 = __bfloat162float(bf2[0].y);
    float v2 = __bfloat162float(bf2[1].x), v3 = __bfloat162float(bf2[1].y);

    if (apply_h128) b32_had128_warp4(v0, v1, v2, v3, lane);
    b32_k32_perm_warp4(v0, v1, v2, v3, lane);

    float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));

    uint8_t ue = 127u; float inv_s = 1.0f;
    b32_pow2_ceil_ue8m0(bmax, ue, inv_s);
    uint32_t q4 = b32_f32x4_to_e4m3x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s);

    B32_PDL_LAUNCH();
    *reinterpret_cast<uint32_t*>(packed_a + static_cast<size_t>(tok) * H + col) = q4;
    if ((lane & 7) == 0) scale_flat[static_cast<size_t>(tok) * (H >> 5) + (blk << 2) + (lane >> 3)] = ue;
}

B32_GLOBAL B32_LB(256, 1) void k_bvt32_route_group(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ d_e_cnt,
    int32_t* __restrict__ d_e_off,
    int32_t* __restrict__ d_e_cur,
    int32_t* __restrict__ d_sorted_tok,
    int32_t* __restrict__ d_sorted_route,
    int32_t* __restrict__ d_tile_eid,
    int32_t* __restrict__ d_tile_off,
    int32_t* __restrict__ d_tile_cnt,
    int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_work_ctr0,
    int32_t* __restrict__ d_work_ctr1,
    void* __restrict__ routes_out_opt,
    int route_is_fp16,
    int H,
    int M, int top_k, int E, int tile_m_shift
) {
    B32_PDL_WAIT();
    B32_SHMEM uint32_t s_wcnt2[4][kMaxExperts];
    B32_SHMEM int32_t s_cnt[kMaxExperts];
    B32_SHMEM int32_t s_off[kMaxExperts];
    B32_SHMEM int32_t s_toff[kMaxExperts];
    B32_SHMEM int32_t s_wsum_r[16];
    B32_SHMEM int32_t s_wsum_t[16];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int R = M * top_k;
    const int tile_m = 1 << tile_m_shift;

    {
        uint32_t* wcnt_u32 = &s_wcnt2[0][0];
        constexpr int n_u32 = 4 * kMaxExperts;
        #pragma unroll 4
        for (int idx = tid; idx < n_u32; idx += 256) wcnt_u32[idx] = 0u;
    }
    if (tid == 0) { d_work_ctr0[0] = 0; d_work_ctr1[0] = 0; }
    __syncthreads();

    const int chunk = (((R + 7) >> 3) + 31) & ~31;
    const int r_beg = (warp * chunk < R) ? (warp * chunk) : R;
    const int r_end = ((warp + 1) * chunk < R) ? ((warp + 1) * chunk) : R;
    const int w_pair = warp >> 1;
    const int w_hi   = warp & 1;
    const uint32_t w_inc = w_hi ? 0x00010000u : 1u;

    for (int r = r_beg + lane; r < r_end; r += 32) {
        const int32_t eid = B32_LDG(topk_ids + r);
        if (eid >= 0 && eid < E) atomicAdd(&s_wcnt2[w_pair][eid], w_inc);
    }
    __syncthreads();

    for (int e = tid; e < kMaxExperts; e += 256) {
        if (e < E) {
            int32_t acc = 0;
            #pragma unroll
            for (int wp = 0; wp < 4; ++wp) {
                const uint32_t packed = s_wcnt2[wp][e];
                const int32_t c_lo = static_cast<int32_t>(packed & 0xFFFFu);
                const int32_t c_hi = static_cast<int32_t>(packed >> 16);
                const uint32_t off_lo = static_cast<uint32_t>(acc) & 0xFFFFu;
                acc += c_lo;
                const uint32_t off_hi = static_cast<uint32_t>(acc) & 0xFFFFu;
                acc += c_hi;
                s_wcnt2[wp][e] = off_lo | (off_hi << 16);
            }
            s_cnt[e] = acc;
        } else {
            s_cnt[e] = 0;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int e = pass * 256 + tid;
        int32_t c = (e < E) ? s_cnt[e] : 0;
        int32_t t = (c > 0) ? ((c + tile_m - 1) >> tile_m_shift) : 0;
        int32_t sr = c, st = t;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int32_t nr = __shfl_up_sync(0xFFFFFFFFu, sr, off);
            int32_t nt = __shfl_up_sync(0xFFFFFFFFu, st, off);
            if (lane >= off) { sr += nr; st += nt; }
        }
        s_off[e]  = sr - c;
        s_toff[e] = st - t;
        if (lane == 31) {
            s_wsum_r[pass * 8 + warp] = sr;
            s_wsum_t[pass * 8 + warp] = st;
        }
    }
    __syncthreads();

    if (tid < 16) {
        int32_t wr = s_wsum_r[tid], wt = s_wsum_t[tid];
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int32_t nr = __shfl_up_sync(0x0000FFFFu, wr, off);
            int32_t nt = __shfl_up_sync(0x0000FFFFu, wt, off);
            if (tid >= off) { wr += nr; wt += nt; }
        }
        s_wsum_r[tid] = wr;
        s_wsum_t[tid] = wt;
        if (tid == 15) {
            d_e_off[E] = wr;
            d_num_tiles[0] = wt;
        }
    }
    __syncthreads();

    for (int e = tid; e < E; e += 256) {
        const int wg = e >> 5;
        const int32_t br = (wg > 0) ? s_wsum_r[wg - 1] : 0;
        const int32_t bt = (wg > 0) ? s_wsum_t[wg - 1] : 0;
        const int32_t c  = s_cnt[e];
        const int32_t ob = s_off[e] + br;
        const int32_t tb = s_toff[e] + bt;
        s_off[e] = ob;
        s_toff[e] = tb;
        d_e_cnt[e] = c;
        d_e_off[e] = ob;
        d_e_cur[e] = ob;
        if (c > 0) {
            const int32_t nt = (c + tile_m - 1) >> tile_m_shift;
            for (int t = 0; t < nt; ++t) {
                const int32_t m_off = t << tile_m_shift;
                d_tile_eid[tb + t] = e;
                d_tile_off[tb + t] = ob + m_off;
                d_tile_cnt[tb + t] = (c - m_off < tile_m) ? (c - m_off) : tile_m;
            }
        }
    }
    __syncthreads();

    for (int r = r_beg + lane; r < r_end; r += 32) {
        const int32_t eid = B32_LDG(topk_ids + r);
        const bool valid = (eid >= 0 && eid < E);
        if (valid) {
            const uint32_t old = atomicAdd(&s_wcnt2[w_pair][eid], w_inc);
            const int32_t rel = static_cast<int32_t>(w_hi ? (old >> 16) : (old & 0xFFFFu));
            const int32_t dst = s_off[eid] + rel;
            int32_t tok;
            if (top_k == 6)      tok = static_cast<int32_t>((static_cast<uint64_t>(static_cast<uint32_t>(r)) * 0x2AAAAAABull) >> 32);
            else if (top_k == 8) tok = r >> 3;
            else if (top_k == 4) tok = r >> 2;
            else                 tok = r / top_k;
            d_sorted_tok[dst] = tok;
            d_sorted_route[dst] = r;
        } else if (routes_out_opt != nullptr) {
            const uint4 z4{0u, 0u, 0u, 0u};
            if (route_is_fp16) {
                uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<half*>(routes_out_opt) + static_cast<size_t>(r) * H);
                for (int i = 0; i < (H >> 3); ++i) dst[i] = z4;
            } else {
                uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<float*>(routes_out_opt) + static_cast<size_t>(r) * H);
                for (int i = 0; i < (H >> 2); ++i) dst[i] = z4;
            }
        }
    }
    __syncthreads();
    B32_PDL_LAUNCH();
}

B32_GLOBAL B32_LB(128, 4) void k_bvt32_unpack_device(
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ sfb_delta,
    int rate,
    const half* __restrict__ row_scale,
    float* __restrict__ out_nk,
    int N, int K
) {
    const int n_n16 = N >> 4, n_k128 = K >> 7;
    const int sb_idx = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    if (sb_idx >= n_n16 * n_k128) return;

    const int n16  = sb_idx / n_k128;
    const int k128 = sb_idx - n16 * n_k128;
    const int r8 = lane >> 2, t = lane & 3;
    const uint8_t* sbp = codes + static_cast<int64_t>(sb_idx) * b32_sb_bytes(rate);
    const uint8_t* d2p = (sfb_delta != nullptr) ? (sfb_delta + static_cast<int64_t>(sb_idx) * 16) : nullptr;

    const float rs0 = __half2float(B32_LDG(row_scale + n16 * 16 + r8));
    const float rs1 = __half2float(B32_LDG(row_scale + n16 * 16 + 8 + r8));
    const uint8_t d0_byte = (d2p != nullptr) ? B32_LDG(d2p + r8) : 0u;
    const uint8_t d1_byte = (d2p != nullptr) ? B32_LDG(d2p + 8 + r8) : 0u;

    if (rate == kRateDual2) {
        uint32_t c0_hi[4], c1_hi[4], c0_lo[4], c1_lo[4];
        bvt32_load_lane_r<1>(sbp,       lane, c0_hi, c1_hi);
        bvt32_load_lane_r<1>(sbp + 512, lane, c0_lo, c1_lo);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const float sc0 = rs0 * b32_delta2_mult_f32((d0_byte >> (2 * ks)) & 3u);
            const float sc1 = rs1 * b32_delta2_mult_f32((d1_byte >> (2 * ks)) & 3u);
            const int kb = (k128 * 4 + ks) * 32;
            uint32_t bh0, bh1, bl0, bl1;
            bvt32_unpack_qmma_r<1>(c0_hi[ks], bh0, bh1);
            bvt32_unpack_qmma_r<1>(c0_lo[ks], bl0, bl1);
            for (int j = 0; j < 4; ++j) {
                const float v0 = b32_e2m1_nib_f32((bh0 >> (8 * j + 2)) & 0xFu) + 0.25f * b32_e2m1_nib_f32((bl0 >> (8 * j + 2)) & 0xFu);
                const float v1 = b32_e2m1_nib_f32((bh1 >> (8 * j + 2)) & 0xFu) + 0.25f * b32_e2m1_nib_f32((bl1 >> (8 * j + 2)) & 0xFu);
                out_nk[static_cast<size_t>(n16 * 16 + r8) * K + kb + t * 4 + j]      = v0 * sc0;
                out_nk[static_cast<size_t>(n16 * 16 + r8) * K + kb + 16 + t * 4 + j] = v1 * sc0;
            }
            bvt32_unpack_qmma_r<1>(c1_hi[ks], bh0, bh1);
            bvt32_unpack_qmma_r<1>(c1_lo[ks], bl0, bl1);
            for (int j = 0; j < 4; ++j) {
                const float v0 = b32_e2m1_nib_f32((bh0 >> (8 * j + 2)) & 0xFu) + 0.25f * b32_e2m1_nib_f32((bl0 >> (8 * j + 2)) & 0xFu);
                const float v1 = b32_e2m1_nib_f32((bh1 >> (8 * j + 2)) & 0xFu) + 0.25f * b32_e2m1_nib_f32((bl1 >> (8 * j + 2)) & 0xFu);
                out_nk[static_cast<size_t>(n16 * 16 + 8 + r8) * K + kb + t * 4 + j]      = v0 * sc1;
                out_nk[static_cast<size_t>(n16 * 16 + 8 + r8) * K + kb + 16 + t * 4 + j] = v1 * sc1;
            }
        }
    } else {
        uint32_t c0[4], c1[4];
        bvt32_load_lane_generic(sbp, rate, lane, c0, c1);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const float sc0 = rs0 * b32_delta2_mult_f32((d0_byte >> (2 * ks)) & 3u);
            const float sc1 = rs1 * b32_delta2_mult_f32((d1_byte >> (2 * ks)) & 3u);
            uint32_t b0, b1;
            const int kb = (k128 * 4 + ks) * 32;
            bvt32_unpack_qmma_generic(c0[ks], rate, b0, b1);
            for (int j = 0; j < 4; ++j) {
                out_nk[static_cast<size_t>(n16 * 16 + r8) * K + kb + t * 4 + j]      = b32_e2m1_nib_f32((b0 >> (8 * j + 2)) & 0xFu) * sc0;
                out_nk[static_cast<size_t>(n16 * 16 + r8) * K + kb + 16 + t * 4 + j] = b32_e2m1_nib_f32((b1 >> (8 * j + 2)) & 0xFu) * sc0;
            }
            bvt32_unpack_qmma_generic(c1[ks], rate, b0, b1);
            for (int j = 0; j < 4; ++j) {
                out_nk[static_cast<size_t>(n16 * 16 + 8 + r8) * K + kb + t * 4 + j]      = b32_e2m1_nib_f32((b0 >> (8 * j + 2)) & 0xFu) * sc1;
                out_nk[static_cast<size_t>(n16 * 16 + 8 + r8) * K + kb + 16 + t * 4 + j] = b32_e2m1_nib_f32((b1 >> (8 * j + 2)) & 0xFu) * sc1;
            }
        }
    }
}

// =============================================================================
// 4. REGIME 0 (R <= 24): 6 CTAs/SM Zero-SMEM Uniform W4A8 Decode + delta2 + R400_DUAL2
// =============================================================================

template <int RATE>
B32_DEV B32_FINL void bvt32_dec_k128_loop_r(
    const uint8_t* base_sb, const uint8_t* base_d2, const half2* s_x_h2,
    int k_start, int k_step, int n_k128, int lane, float& acc0, float& acc1
) {
    const int r8 = lane >> 2, t_in_4 = lane & 3;
    constexpr int kSb = kRateB[RATE] * 32;
    const uint32_t p0_n0 = b32_pin_r(kPal0LoN0, lane);
    const uint32_t p1_n0 = b32_pin_r(kPal1LoN0, lane);
    #pragma unroll 1
    for (int k128 = k_start; k128 < n_k128; k128 += k_step) {
        const uint8_t* sbp = base_sb + static_cast<int64_t>(k128) * kSb;
        const uint8_t* d2p = (base_d2 != nullptr) ? (base_d2 + static_cast<int64_t>(k128) * 16) : nullptr;

        if constexpr (RATE == kRateDual2) {
            const uint4 ph = B32_LDCS(reinterpret_cast<const uint4*>(sbp) + lane);
            const uint4 pl = B32_LDCS(reinterpret_cast<const uint4*>(sbp + 512) + lane);
            const uint32_t d0 = (d2p != nullptr) ? static_cast<uint32_t>(B32_LDG(d2p + r8)) : 0u;
            const uint32_t d1 = (d2p != nullptr) ? static_cast<uint32_t>(B32_LDG(d2p + 8 + r8)) : 0u;
            uint32_t c0h[4] = {ph.x, b32_shf_r(ph.x, ph.y, 16u), ph.y, b32_shf_r(ph.y, ph.x, 16u)};
            uint32_t c1h[4] = {ph.z, b32_shf_r(ph.z, ph.w, 16u), ph.w, b32_shf_r(ph.w, ph.z, 16u)};
            uint32_t c0l[4] = {pl.x, b32_shf_r(pl.x, pl.y, 16u), pl.y, b32_shf_r(pl.y, pl.x, 16u)};
            uint32_t c1l[4] = {pl.z, b32_shf_r(pl.z, pl.w, 16u), pl.w, b32_shf_r(pl.w, pl.z, 16u)};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int xb0 = (((k128 << 2) + ks) << 4) + (t_in_4 << 1), xb1 = xb0 + 8;
                const half2 x0 = s_x_h2[xb0 + 0], x1 = s_x_h2[xb0 + 1];
                const half2 x2 = s_x_h2[xb1 + 0], x3 = s_x_h2[xb1 + 1];
                half2 w0, w1, w2, w3;
                const float sc0 = b32_delta2_mult_f32((d0 >> (2 * ks)) & 3u);
                const float sc1 = b32_delta2_mult_f32((d1 >> (2 * ks)) & 3u);

                b32_e2m1x8_to_f16x2x4(bvt32_unpack_seq_nib8_pinned_r<1>(c0h[ks], p0_n0, p1_n0), w0, w1, w2, w3);
                float2 fh0 = __half22float2(__hfma2(w3, x3, __hfma2(w2, x2, __hfma2(w1, x1, __hmul2(w0, x0)))));
                acc0 = fmaf(fh0.x + fh0.y, sc0, acc0);
                b32_e2m1x8_to_f16x2x4(bvt32_unpack_seq_nib8_pinned_r<1>(c0l[ks], p0_n0, p1_n0), w0, w1, w2, w3);
                float2 fl0 = __half22float2(__hfma2(w3, x3, __hfma2(w2, x2, __hfma2(w1, x1, __hmul2(w0, x0)))));
                acc0 = fmaf(fl0.x + fl0.y, 0.25f * sc0, acc0);

                b32_e2m1x8_to_f16x2x4(bvt32_unpack_seq_nib8_pinned_r<1>(c1h[ks], p0_n0, p1_n0), w0, w1, w2, w3);
                float2 fh1 = __half22float2(__hfma2(w3, x3, __hfma2(w2, x2, __hfma2(w1, x1, __hmul2(w0, x0)))));
                acc1 = fmaf(fh1.x + fh1.y, sc1, acc1);
                b32_e2m1x8_to_f16x2x4(bvt32_unpack_seq_nib8_pinned_r<1>(c1l[ks], p0_n0, p1_n0), w0, w1, w2, w3);
                float2 fl1 = __half22float2(__hfma2(w3, x3, __hfma2(w2, x2, __hfma2(w1, x1, __hmul2(w0, x0)))));
                acc1 = fmaf(fl1.x + fl1.y, 0.25f * sc1, acc1);
            }
        } else {
            uint32_t c0[4], c1[4];
            bvt32_load_lane_r<RATE>(sbp, lane, c0, c1);
            const uint32_t d0 = (d2p != nullptr) ? static_cast<uint32_t>(B32_LDG(d2p + r8)) : 0u;
            const uint32_t d1 = (d2p != nullptr) ? static_cast<uint32_t>(B32_LDG(d2p + 8 + r8)) : 0u;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int xb0 = (((k128 << 2) + ks) << 4) + (t_in_4 << 1), xb1 = xb0 + 8;
                const half2 x0 = s_x_h2[xb0 + 0], x1 = s_x_h2[xb0 + 1];
                const half2 x2 = s_x_h2[xb1 + 0], x3 = s_x_h2[xb1 + 1];
                half2 w0, w1, w2, w3;
                const float sc0 = b32_delta2_mult_f32((d0 >> (2 * ks)) & 3u);
                const float sc1 = b32_delta2_mult_f32((d1 >> (2 * ks)) & 3u);

                b32_e2m1x8_to_f16x2x4(bvt32_unpack_seq_nib8_pinned_r<RATE>(c0[ks], p0_n0, p1_n0), w0, w1, w2, w3);
                float2 f0 = __half22float2(__hfma2(w3, x3, __hfma2(w2, x2, __hfma2(w1, x1, __hmul2(w0, x0)))));
                acc0 = fmaf(f0.x + f0.y, sc0, acc0);

                b32_e2m1x8_to_f16x2x4(bvt32_unpack_seq_nib8_pinned_r<RATE>(c1[ks], p0_n0, p1_n0), w0, w1, w2, w3);
                float2 f1 = __half22float2(__hfma2(w3, x3, __hfma2(w2, x2, __hfma2(w1, x1, __hmul2(w0, x0)))));
                acc1 = fmaf(f1.x + f1.y, sc1, acc1);
            }
        }
    }
}

B32_GLOBAL B32_LB(128, 6) void k_bvt32_dec_w1_fused_silu(
    const uint8_t* __restrict__ w1_codes,
    const int64_t* __restrict__ w1_offs,
    const uint8_t* __restrict__ w1_rates,
    const half* __restrict__ w1_row_scale,
    const uint8_t* __restrict__ w1_sfb_delta,
    const uint8_t* __restrict__ packed_a,
    const uint8_t* __restrict__ scale_flat,
    const int32_t* __restrict__ topk_ids,
    half* __restrict__ d_act_raw,
    int M, int top_k, int E, int H, int I
) {
    B32_PDL_WAIT();
    (void)M;
    const int n16_idx = static_cast<int>(blockIdx.x), route = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int r_in_8 = lane >> 2, t_in_4 = lane & 3;

    const int32_t eid = B32_LDG(topk_ids + route);
    const int tok = route / top_k;
    if (eid < 0 || eid >= E) {
        if (tid < 16) d_act_raw[static_cast<size_t>(route) * I + n16_idx * 16 + tid] = __float2half_rn(0.0f);
        return;
    }

    union DecW1Smem {
        half2 x_h2[2560];
        float part[4][16];
    };
    alignas(16) B32_SHMEM DecW1Smem sm;
    half2* s_x_h2 = sm.x_h2;

    const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(packed_a + static_cast<size_t>(tok) * H);
    const uint8_t* sf_ptr = scale_flat + static_cast<size_t>(tok) * (H >> 5);
    const int n_u32 = H >> 2;
    for (int i = tid; i < n_u32; i += 128) {
        uint32_t u4 = B32_LDG(a_u32 + i);
        float sa = b32_ue8m0_to_f32(B32_LDG(sf_ptr + (i >> 3)));
        half2 h0, h1;
        b32_e4m3x4_to_f16x2x2(u4, h0, h1);
        half2 hs = __floats2half2_rn(sa, sa);
        s_x_h2[2 * i + 0] = __hmul2(h0, hs);
        s_x_h2[2 * i + 1] = __hmul2(h1, hs);
    }
    __syncthreads();

    const int rate    = static_cast<int>(B32_LDG(w1_rates + eid));
    const int is_up   = warp >> 1, k_half = warp & 1;
    const int n16_tot = is_up ? ((I >> 4) + n16_idx) : n16_idx;
    const int n_k128  = H >> 7;
    const int64_t e_off = B32_LDG(w1_offs + eid);
    const uint8_t* base_sb = w1_codes + e_off + static_cast<int64_t>(n16_tot) * n_k128 * b32_sb_bytes(rate);
    const size_t e_d2_stride = static_cast<size_t>(2 * I >> 4) * n_k128 * 16;
    const uint8_t* base_d2 = (w1_sfb_delta != nullptr)
        ? (w1_sfb_delta + static_cast<size_t>(eid) * e_d2_stride + static_cast<size_t>(n16_tot) * n_k128 * 16)
        : nullptr;

    float acc0 = 0.0f, acc1 = 0.0f;
    switch (rate) {
        case 0: bvt32_dec_k128_loop_r<0>(base_sb, base_d2, s_x_h2, k_half, 2, n_k128, lane, acc0, acc1); break;
        case 2: bvt32_dec_k128_loop_r<2>(base_sb, base_d2, s_x_h2, k_half, 2, n_k128, lane, acc0, acc1); break;
        case 3: bvt32_dec_k128_loop_r<3>(base_sb, base_d2, s_x_h2, k_half, 2, n_k128, lane, acc0, acc1); break;
        case 4: bvt32_dec_k128_loop_r<4>(base_sb, base_d2, s_x_h2, k_half, 2, n_k128, lane, acc0, acc1); break;
        case 5: bvt32_dec_k128_loop_r<5>(base_sb, base_d2, s_x_h2, k_half, 2, n_k128, lane, acc0, acc1); break;
        case 6: bvt32_dec_k128_loop_r<6>(base_sb, base_d2, s_x_h2, k_half, 2, n_k128, lane, acc0, acc1); break;
        case 7: bvt32_dec_k128_loop_r<7>(base_sb, base_d2, s_x_h2, k_half, 2, n_k128, lane, acc0, acc1); break;
        case 8: bvt32_dec_k128_loop_r<8>(base_sb, base_d2, s_x_h2, k_half, 2, n_k128, lane, acc0, acc1); break;
        default: bvt32_dec_k128_loop_r<1>(base_sb, base_d2, s_x_h2, k_half, 2, n_k128, lane, acc0, acc1); break;
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1); acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1); acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
    __syncthreads();
    if (t_in_4 == 0) { sm.part[warp][r_in_8] = acc0; sm.part[warp][r_in_8 + 8] = acc1; }
    __syncthreads();

    if (tid < 16) {
        const size_t rs_base = static_cast<size_t>(eid) * (2 * I);
        const float rsg = __half2float(B32_LDG(w1_row_scale + rs_base + n16_idx * 16 + tid));
        const float rsu = __half2float(B32_LDG(w1_row_scale + rs_base + I + n16_idx * 16 + tid));
        const float g = (sm.part[0][tid] + sm.part[1][tid]) * rsg;
        const float u = (sm.part[2][tid] + sm.part[3][tid]) * rsu;
        B32_PDL_LAUNCH();
        d_act_raw[static_cast<size_t>(route) * I + n16_idx * 16 + tid] = __float2half_rn(b32_swiglu_cap10(g, u));
    }
}

B32_GLOBAL B32_LB(128, 6) void k_bvt32_dec_w1_fused_relu2(
    const uint8_t* __restrict__ w1_codes,
    const int64_t* __restrict__ w1_offs,
    const uint8_t* __restrict__ w1_rates,
    const half* __restrict__ w1_row_scale,
    const uint8_t* __restrict__ w1_sfb_delta,
    const uint8_t* __restrict__ packed_a,
    const uint8_t* __restrict__ scale_flat,
    const int32_t* __restrict__ topk_ids,
    half* __restrict__ d_act_raw,
    int M, int top_k, int E, int H, int I
) {
    B32_PDL_WAIT();
    (void)M;
    const int n64_idx = static_cast<int>(blockIdx.x), route = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int r_in_8 = lane >> 2, t_in_4 = lane & 3;

    const int32_t eid = B32_LDG(topk_ids + route);
    const int tok = route / top_k;
    if (eid < 0 || eid >= E) {
        if (tid < 64) d_act_raw[static_cast<size_t>(route) * I + n64_idx * 64 + tid] = __float2half_rn(0.0f);
        return;
    }

    alignas(16) B32_SHMEM half2 s_x_h2[2560];
    const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(packed_a + static_cast<size_t>(tok) * H);
    const uint8_t* sf_ptr = scale_flat + static_cast<size_t>(tok) * (H >> 5);
    const int n_u32 = H >> 2;
    for (int i = tid; i < n_u32; i += 128) {
        uint32_t u4 = B32_LDG(a_u32 + i);
        float sa = b32_ue8m0_to_f32(B32_LDG(sf_ptr + (i >> 3)));
        half2 h0, h1;
        b32_e4m3x4_to_f16x2x2(u4, h0, h1);
        half2 hs = __floats2half2_rn(sa, sa);
        s_x_h2[2 * i + 0] = __hmul2(h0, hs);
        s_x_h2[2 * i + 1] = __hmul2(h1, hs);
    }
    __syncthreads();

    const int rate    = static_cast<int>(B32_LDG(w1_rates + eid));
    const int n16_tot = n64_idx * 4 + warp;
    const int n_k128  = H >> 7;
    const int64_t e_off = B32_LDG(w1_offs + eid);
    const uint8_t* base_sb = w1_codes + e_off + static_cast<int64_t>(n16_tot) * n_k128 * b32_sb_bytes(rate);
    const size_t e_d2_stride = static_cast<size_t>(I >> 4) * n_k128 * 16;
    const uint8_t* base_d2 = (w1_sfb_delta != nullptr)
        ? (w1_sfb_delta + static_cast<size_t>(eid) * e_d2_stride + static_cast<size_t>(n16_tot) * n_k128 * 16)
        : nullptr;

    float acc0 = 0.0f, acc1 = 0.0f;
    switch (rate) {
        case 0: bvt32_dec_k128_loop_r<0>(base_sb, base_d2, s_x_h2, 0, 1, n_k128, lane, acc0, acc1); break;
        case 2: bvt32_dec_k128_loop_r<2>(base_sb, base_d2, s_x_h2, 0, 1, n_k128, lane, acc0, acc1); break;
        case 3: bvt32_dec_k128_loop_r<3>(base_sb, base_d2, s_x_h2, 0, 1, n_k128, lane, acc0, acc1); break;
        case 4: bvt32_dec_k128_loop_r<4>(base_sb, base_d2, s_x_h2, 0, 1, n_k128, lane, acc0, acc1); break;
        case 5: bvt32_dec_k128_loop_r<5>(base_sb, base_d2, s_x_h2, 0, 1, n_k128, lane, acc0, acc1); break;
        case 6: bvt32_dec_k128_loop_r<6>(base_sb, base_d2, s_x_h2, 0, 1, n_k128, lane, acc0, acc1); break;
        case 7: bvt32_dec_k128_loop_r<7>(base_sb, base_d2, s_x_h2, 0, 1, n_k128, lane, acc0, acc1); break;
        case 8: bvt32_dec_k128_loop_r<8>(base_sb, base_d2, s_x_h2, 0, 1, n_k128, lane, acc0, acc1); break;
        default: bvt32_dec_k128_loop_r<1>(base_sb, base_d2, s_x_h2, 0, 1, n_k128, lane, acc0, acc1); break;
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1); acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1); acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
    if (t_in_4 == 0) {
        const size_t rs_base = static_cast<size_t>(eid) * I + n16_tot * 16;
        acc0 = b32_clamped_relu2(acc0 * __half2float(B32_LDG(w1_row_scale + rs_base + r_in_8)));
        acc1 = b32_clamped_relu2(acc1 * __half2float(B32_LDG(w1_row_scale + rs_base + r_in_8 + 8)));
        B32_PDL_LAUNCH();
        const size_t base = static_cast<size_t>(route) * I + n16_tot * 16;
        d_act_raw[base + r_in_8]     = __float2half_rn(acc0);
        d_act_raw[base + r_in_8 + 8] = __float2half_rn(acc1);
    }
}

template <int N_TILE>
B32_GLOBAL B32_LB(128, 6) void k_bvt32_dec_w2_fused_h128(
    const uint8_t* __restrict__ w2_codes,
    const int64_t* __restrict__ w2_offs,
    const uint8_t* __restrict__ w2_rates,
    const half* __restrict__ w2_row_scale,
    const uint8_t* __restrict__ w2_sfb_delta,
    const half* __restrict__ d_act_raw,
    const int32_t* __restrict__ topk_ids,
    void* __restrict__ routes_out,
    int out_is_fp16,
    int apply_h128,
    int M, int top_k, int E, int H, int I
) {
    B32_PDL_WAIT();
    (void)M; (void)top_k;
    const int n_blk = static_cast<int>(blockIdx.x), route = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int r_in_8 = lane >> 2, t_in_4 = lane & 3;

    const int32_t eid = B32_LDG(topk_ids + route);
    if (eid < 0 || eid >= E) {
        if (tid < N_TILE) {
            const size_t oidx = static_cast<size_t>(route) * H + n_blk * N_TILE + tid;
            if (out_is_fp16) reinterpret_cast<half*>(routes_out)[oidx] = __float2half_rn(0.0f);
            else             reinterpret_cast<float*>(routes_out)[oidx] = 0.0f;
        }
        return;
    }

    union DecW2Smem {
        half2 x_h2[2048];
        float part[4][16];
    };
    alignas(16) B32_SHMEM DecW2Smem sm;
    half2* s_x_h2 = sm.x_h2;
    const int n_i128 = I >> 7;
    const half* act_ptr = d_act_raw + static_cast<size_t>(route) * I;
    for (int blk = warp; blk < n_i128; blk += 4) {
        const int col = (blk << 7) + (lane << 2);
        const uint2 raw = *reinterpret_cast<const uint2*>(act_ptr + col);
        const half2* h2p = reinterpret_cast<const half2*>(&raw);
        float2 f01 = __half22float2(h2p[0]), f23 = __half22float2(h2p[1]);
        float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
        if (apply_h128) b32_had128_warp4(v0, v1, v2, v3, lane);
        b32_k32_perm_warp4(v0, v1, v2, v3, lane);
        // Uniform W4A8 (ProtoA): inline MXFP8 (e4m3 + k32 UE8M0) round-trip matching m16/m128 bit-format
        float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));
        uint8_t ue = 127u; float inv_s = 1.0f;
        b32_pow2_ceil_ue8m0(bmax, ue, inv_s);
        const uint32_t q4 = b32_f32x4_to_e4m3x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s);
        half2 h0, h1;
        b32_e4m3x4_to_f16x2x2(q4, h0, h1);
        const float sa = b32_ue8m0_to_f32(ue);
        const half2 hs = __floats2half2_rn(sa, sa);
        s_x_h2[(col >> 1) + 0] = __hmul2(h0, hs);
        s_x_h2[(col >> 1) + 1] = __hmul2(h1, hs);
    }
    __syncthreads();

    const int rate    = static_cast<int>(B32_LDG(w2_rates + eid));
    const int n_k128  = I >> 7;
    const int n16_tot = (N_TILE == 32) ? (n_blk * 2 + (warp >> 1)) : (n_blk * 4 + warp);
    const int k_start = (N_TILE == 32) ? (warp & 1) : 0;
    const int k_step  = (N_TILE == 32) ? 2 : 1;
    const int64_t e_off = B32_LDG(w2_offs + eid);
    const uint8_t* base_sb = w2_codes + e_off + static_cast<int64_t>(n16_tot) * n_k128 * b32_sb_bytes(rate);
    const size_t e_d2_stride = static_cast<size_t>(H >> 4) * n_k128 * 16;
    const uint8_t* base_d2 = (w2_sfb_delta != nullptr)
        ? (w2_sfb_delta + static_cast<size_t>(eid) * e_d2_stride + static_cast<size_t>(n16_tot) * n_k128 * 16)
        : nullptr;

    float acc0 = 0.0f, acc1 = 0.0f;
    switch (rate) {
        case 0: bvt32_dec_k128_loop_r<0>(base_sb, base_d2, s_x_h2, k_start, k_step, n_k128, lane, acc0, acc1); break;
        case 2: bvt32_dec_k128_loop_r<2>(base_sb, base_d2, s_x_h2, k_start, k_step, n_k128, lane, acc0, acc1); break;
        case 3: bvt32_dec_k128_loop_r<3>(base_sb, base_d2, s_x_h2, k_start, k_step, n_k128, lane, acc0, acc1); break;
        case 4: bvt32_dec_k128_loop_r<4>(base_sb, base_d2, s_x_h2, k_start, k_step, n_k128, lane, acc0, acc1); break;
        case 5: bvt32_dec_k128_loop_r<5>(base_sb, base_d2, s_x_h2, k_start, k_step, n_k128, lane, acc0, acc1); break;
        case 6: bvt32_dec_k128_loop_r<6>(base_sb, base_d2, s_x_h2, k_start, k_step, n_k128, lane, acc0, acc1); break;
        case 7: bvt32_dec_k128_loop_r<7>(base_sb, base_d2, s_x_h2, k_start, k_step, n_k128, lane, acc0, acc1); break;
        case 8: bvt32_dec_k128_loop_r<8>(base_sb, base_d2, s_x_h2, k_start, k_step, n_k128, lane, acc0, acc1); break;
        default: bvt32_dec_k128_loop_r<1>(base_sb, base_d2, s_x_h2, k_start, k_step, n_k128, lane, acc0, acc1); break;
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1); acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1); acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

    if constexpr (N_TILE == 32) {
        __syncthreads();
        if (t_in_4 == 0) { sm.part[warp][r_in_8] = acc0; sm.part[warp][r_in_8 + 8] = acc1; }
        __syncthreads();
        if (tid < 32) {
            const int half_n = tid >> 4;
            const int r_loc  = tid & 15;
            const int col    = n_blk * 32 + tid;
            const float val  = (sm.part[half_n * 2][r_loc] + sm.part[half_n * 2 + 1][r_loc])
                             * __half2float(B32_LDG(w2_row_scale + static_cast<size_t>(eid) * H + col));
            B32_PDL_LAUNCH();
            const size_t oidx = static_cast<size_t>(route) * H + col;
            if (out_is_fp16) reinterpret_cast<half*>(routes_out)[oidx] = __float2half_rn(val);
            else             reinterpret_cast<float*>(routes_out)[oidx] = val;
        }
    } else {
        if (t_in_4 == 0) {
            const size_t rs_base = static_cast<size_t>(eid) * H + n16_tot * 16;
            acc0 *= __half2float(B32_LDG(w2_row_scale + rs_base + r_in_8));
            acc1 *= __half2float(B32_LDG(w2_row_scale + rs_base + r_in_8 + 8));
            B32_PDL_LAUNCH();
            const size_t base = static_cast<size_t>(route) * H + n16_tot * 16;
            if (out_is_fp16) {
                reinterpret_cast<half*>(routes_out)[base + r_in_8]     = __float2half_rn(acc0);
                reinterpret_cast<half*>(routes_out)[base + r_in_8 + 8] = __float2half_rn(acc1);
            } else {
                reinterpret_cast<float*>(routes_out)[base + r_in_8]     = acc0;
                reinterpret_cast<float*>(routes_out)[base + r_in_8 + 8] = acc1;
            }
        }
    }
}

// =============================================================================
// 5. REGIME 1 (M = 8..128): 4 CTAs/SM K128-Pipelined M16 QMMA + delta2 + DUAL2
// =============================================================================

template <int ACT_TYPE>
B32_GLOBAL B32_LB(128, 4) void k_bvt32_m16_w1_fused(
    const uint8_t* __restrict__ w1_codes,
    const int64_t* __restrict__ w1_offs,
    const uint8_t* __restrict__ w1_rates,
    const half* __restrict__ w1_row_scale,
    const uint8_t* __restrict__ w1_sfb_delta,
    const uint8_t* __restrict__ packed_a,
    const uint8_t* __restrict__ scale_flat,
    const int32_t* __restrict__ d_sorted_tok,
    const int32_t* __restrict__ d_tile_eid,
    const int32_t* __restrict__ d_tile_off,
    const int32_t* __restrict__ d_tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_work_ctr,
    uint8_t* __restrict__ d_inter_a,
    uint8_t* __restrict__ d_inter_sf,
    int apply_h128,
    int H, int I
) {
    B32_PDL_WAIT();
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g_id = lane >> 2, t_id = lane & 3;
    const int ld_r = lane & 15, ld_c_hi = lane >> 4, ld_swz = ld_r & 7;

    union M16Union {
        struct {
            uint8_t A[3][16][128];
            uint8_t SFA[3][16][4];
        } pipe;
        half epi[16][128];
    };
    alignas(16) B32_SHMEM M16Union sm;
    B32_SHMEM int32_t s_tok[16];
    B32_SHMEM int32_t s_task;

    const int n_n128 = I >> 7, n_tiles = B32_LDG(d_num_tiles), total_tasks = n_tiles * n_n128;
    const int n_k32 = H >> 5, n_k128 = H >> 7, i_n16 = I >> 4;
    const int sfa_row_lane = g_id + ((lane & 1) << 3);
    const size_t e_d2_stride = static_cast<size_t>((ACT_TYPE == 1) ? (2 * i_n16) : i_n16) * n_k128 * 16;

    while (true) {
        if (tid == 0) s_task = atomicAdd(d_work_ctr, 1);
        __syncthreads();
        const int task = s_task;
        if (task >= total_tasks) break;

        const int t_idx = task / n_n128, n128_i = task - t_idx * n_n128;
        const int eid   = B32_LDG(d_tile_eid + t_idx);
        const int t_off = B32_LDG(d_tile_off + t_idx);
        const int t_cnt = B32_LDG(d_tile_cnt + t_idx);
        const int rate  = static_cast<int>(B32_LDG(w1_rates + eid));
        const int64_t e_off = B32_LDG(w1_offs + eid);
        const uint8_t* sfb_e = (w1_sfb_delta != nullptr) ? (w1_sfb_delta + static_cast<size_t>(eid) * e_d2_stride) : nullptr;

        if (tid < 16) s_tok[tid] = (tid < t_cnt) ? B32_LDG(d_sorted_tok + t_off + tid) : -1;
        __syncthreads();

        float g0[4] = {0,0,0,0}, g1[4] = {0,0,0,0}, g2[4] = {0,0,0,0}, g3[4] = {0,0,0,0};
        float u0[4] = {0,0,0,0}, u1[4] = {0,0,0,0}, u2[4] = {0,0,0,0}, u3[4] = {0,0,0,0};

        auto load_a_k128 = [&](int stg, int k128) {
            const int r = tid >> 3, c = tid & 7, c_swz = (c ^ (r & 7)) << 4;
            const int tok = s_tok[r];
            if (tok >= 0) b32_cp_async_16b_cg(&sm.pipe.A[stg][r][c_swz], packed_a + static_cast<size_t>(tok) * H + (k128 << 7) + (c << 4));
            else          b32_cp_async_16b_cg_zfill(&sm.pipe.A[stg][r][c_swz], packed_a, 0);
            if (tid < 16) {
                const int tk = s_tok[tid];
                *reinterpret_cast<uint32_t*>(sm.pipe.SFA[stg][tid]) =
                    (tk >= 0) ? B32_LDG(reinterpret_cast<const uint32_t*>(scale_flat + static_cast<size_t>(tk) * n_k32) + k128) : 0x7F7F7F7Fu;
            }
            b32_cp_async_commit();
        };

        load_a_k128(0, 0);
        const int w_n16_g0 = n128_i * 8 + warp * 2, w_n16_g1 = w_n16_g0 + 1;
        const int w_n16_u0 = i_n16 + w_n16_g0,     w_n16_u1 = w_n16_u0 + 1;

        auto run_rate = [&](auto rate_tag) {
            constexpr int R = decltype(rate_tag)::value;
            constexpr int kSb = kRateB[R] * 32;
            const uint32_t pal0_lo = b32_pin_r(kPal0Lo, lane);
            const uint32_t pal1_lo = b32_pin_r(kPal1Lo, lane);
            int stg = 0;
            #pragma unroll 1
            for (int k128 = 0; k128 < n_k128; ++k128) {
                const int nxt = (stg == 2) ? 0 : (stg + 1);
                if (k128 + 1 < n_k128) load_a_k128(nxt, k128 + 1);

                const uint8_t* pg0 = w1_codes + e_off + (static_cast<int64_t>(w_n16_g0) * n_k128 + k128) * kSb;
                const uint8_t* pg1 = w1_codes + e_off + (static_cast<int64_t>(w_n16_g1) * n_k128 + k128) * kSb;
                const uint8_t* pu0 = w1_codes + e_off + (static_cast<int64_t>(w_n16_u0) * n_k128 + k128) * kSb;
                const uint8_t* pu1 = w1_codes + e_off + (static_cast<int64_t>(w_n16_u1) * n_k128 + k128) * kSb;

                auto exec_plane = [&](int plane_off, uint32_t sg, uint32_t su, bool wait_a) {
                    uint32_t cg0_0[4], cg0_1[4], cg1_0[4], cg1_1[4];
                    bvt32_load_lane_r<R>(pg0 + plane_off, lane, cg0_0, cg0_1);
                    bvt32_load_lane_r<R>(pg1 + plane_off, lane, cg1_0, cg1_1);
                    uint32_t cu0_0[4], cu0_1[4], cu1_0[4], cu1_1[4];
                    if constexpr (ACT_TYPE == 1) {
                        bvt32_load_lane_r<R>(pu0 + plane_off, lane, cu0_0, cu0_1);
                        bvt32_load_lane_r<R>(pu1 + plane_off, lane, cu1_0, cu1_1);
                    } else {
                        (void)pu0; (void)pu1;
                        (void)cu0_0; (void)cu0_1; (void)cu1_0; (void)cu1_1;
                    }
                    if (wait_a) {
                        if (k128 + 1 < n_k128) b32_cp_async_wait<1>();
                        else                   b32_cp_async_wait<0>();
                        __syncthreads();
                    }
                    const uint32_t sfa4 = *reinterpret_cast<const uint32_t*>(sm.pipe.SFA[stg][sfa_row_lane]);
                    auto step_ks = [&](auto ks_tag) {
                        constexpr int KS = decltype(ks_tag)::value;
                        uint32_t a0, a1, a2, a3;
                        b32_ldmatrix_x4(a0, a1, a2, a3, &sm.pipe.A[stg][ld_r][(((KS << 1) + ld_c_hi) ^ ld_swz) << 4]);
                        const uint32_t sfa = sfa4 >> (KS * 8);
                        uint32_t b00, b01, b10, b11, b20, b21, b30, b31;
                        bvt32_unpack_qmma_pinned_r<R>(cg0_0[KS], pal0_lo, pal1_lo, b00, b01);
                        bvt32_unpack_qmma_pinned_r<R>(cg0_1[KS], pal0_lo, pal1_lo, b10, b11);
                        bvt32_unpack_qmma_pinned_r<R>(cg1_0[KS], pal0_lo, pal1_lo, b20, b21);
                        bvt32_unpack_qmma_pinned_r<R>(cg1_1[KS], pal0_lo, pal1_lo, b30, b31);
                        b32_mma_4x_sfb<KS>(g0, g1, g2, g3, a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31, sfa, sg);
                        if constexpr (ACT_TYPE == 1) {
                            bvt32_unpack_qmma_pinned_r<R>(cu0_0[KS], pal0_lo, pal1_lo, b00, b01);
                            bvt32_unpack_qmma_pinned_r<R>(cu0_1[KS], pal0_lo, pal1_lo, b10, b11);
                            bvt32_unpack_qmma_pinned_r<R>(cu1_0[KS], pal0_lo, pal1_lo, b20, b21);
                            bvt32_unpack_qmma_pinned_r<R>(cu1_1[KS], pal0_lo, pal1_lo, b30, b31);
                            b32_mma_4x_sfb<KS>(u0, u1, u2, u3, a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31, sfa, su);
                        }
                    };
                    step_ks(std::integral_constant<int, 0>{});
                    step_ks(std::integral_constant<int, 1>{});
                    step_ks(std::integral_constant<int, 2>{});
                    step_ks(std::integral_constant<int, 3>{});
                };

                const uint32_t sfb4_g = b32_load_sfb4_n32(sfb_e, w_n16_g0, k128, n_k128, g_id, t_id);
                uint32_t sfb4_u = 0x7F7F7F7Fu;
                if constexpr (ACT_TYPE == 1) {
                    sfb4_u = b32_load_sfb4_n32(sfb_e, w_n16_u0, k128, n_k128, g_id, t_id);
                }
                exec_plane(0, sfb4_g, sfb4_u, true);
                if constexpr (R == kRateDual2) {
                    exec_plane(512, sfb4_g - 0x02020202u, sfb4_u - 0x02020202u, false);
                }
                stg = nxt;
            }
        };

        switch (rate) {
            case 0: run_rate(std::integral_constant<int, 0>{}); break;
            case 2: run_rate(std::integral_constant<int, 2>{}); break;
            case 3: run_rate(std::integral_constant<int, 3>{}); break;
            case 4: run_rate(std::integral_constant<int, 4>{}); break;
            case 5: run_rate(std::integral_constant<int, 5>{}); break;
            case 6: run_rate(std::integral_constant<int, 6>{}); break;
            case 7: run_rate(std::integral_constant<int, 7>{}); break;
            case 8: run_rate(std::integral_constant<int, 8>{}); break;
            default: run_rate(std::integral_constant<int, 1>{}); break;
        }
        __syncthreads();

        const int c_base = warp * 32 + t_id * 2, r0 = g_id, r1 = g_id + 8;
        if constexpr (ACT_TYPE == 1) {
            const size_t rsg_base = static_cast<size_t>(eid) * (2 * I) + (n128_i << 7);
            const size_t rsu_base = rsg_base + I;
            auto emit_gu = [&](int col_off, const float g[4], const float u[4]) {
                const int c = c_base + col_off;
                const float sg0 = __half2float(B32_LDG(w1_row_scale + rsg_base + c + 0));
                const float sg1 = __half2float(B32_LDG(w1_row_scale + rsg_base + c + 1));
                const float su0 = __half2float(B32_LDG(w1_row_scale + rsu_base + c + 0));
                const float su1 = __half2float(B32_LDG(w1_row_scale + rsu_base + c + 1));
                *reinterpret_cast<half2*>(&sm.epi[r0][c]) = __floats2half2_rn(b32_swiglu_cap10(g[0] * sg0, u[0] * su0), b32_swiglu_cap10(g[1] * sg1, u[1] * su1));
                *reinterpret_cast<half2*>(&sm.epi[r1][c]) = __floats2half2_rn(b32_swiglu_cap10(g[2] * sg0, u[2] * su0), b32_swiglu_cap10(g[3] * sg1, u[3] * su1));
            };
            emit_gu(0, g0, u0); emit_gu(8, g1, u1); emit_gu(16, g2, u2); emit_gu(24, g3, u3);
        } else {
            const size_t rs_base = static_cast<size_t>(eid) * I + (n128_i << 7);
            auto emit_r2 = [&](int col_off, const float g[4]) {
                const int c = c_base + col_off;
                const float s0 = __half2float(B32_LDG(w1_row_scale + rs_base + c + 0));
                const float s1 = __half2float(B32_LDG(w1_row_scale + rs_base + c + 1));
                *reinterpret_cast<half2*>(&sm.epi[r0][c]) = __floats2half2_rn(b32_clamped_relu2(g[0] * s0), b32_clamped_relu2(g[1] * s1));
                *reinterpret_cast<half2*>(&sm.epi[r1][c]) = __floats2half2_rn(b32_clamped_relu2(g[2] * s0), b32_clamped_relu2(g[3] * s1));
            };
            emit_r2(0, g0); emit_r2(8, g1); emit_r2(16, g2); emit_r2(24, g3);
        }
        __syncthreads();

        for (int rr = warp; rr < t_cnt; rr += 4) {
            const size_t srow = static_cast<size_t>(t_off + rr);
            const int col = lane << 2;
            const uint2 raw = *reinterpret_cast<const uint2*>(&sm.epi[rr][col]);
            const half2* h2p = reinterpret_cast<const half2*>(&raw);
            float2 f01 = __half22float2(h2p[0]), f23 = __half22float2(h2p[1]);
            float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
            if (apply_h128) b32_had128_warp4(v0, v1, v2, v3, lane);
            b32_k32_perm_warp4(v0, v1, v2, v3, lane);
            float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));
            uint8_t ue = 127u; float inv_s = 1.0f;
            b32_pow2_ceil_ue8m0(bmax, ue, inv_s);
            *reinterpret_cast<uint32_t*>(d_inter_a + srow * I + (n128_i << 7) + col) =
                b32_f32x4_to_e4m3x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s);
            if ((lane & 7) == 0) d_inter_sf[srow * (I >> 5) + (n128_i << 2) + (lane >> 3)] = ue;
        }
        __syncthreads();
    }
    B32_PDL_LAUNCH();
}

B32_GLOBAL B32_LB(128, 4) void k_bvt32_m16_w2(
    const uint8_t* __restrict__ w2_codes,
    const int64_t* __restrict__ w2_offs,
    const uint8_t* __restrict__ w2_rates,
    const half* __restrict__ w2_row_scale,
    const uint8_t* __restrict__ w2_sfb_delta,
    const uint8_t* __restrict__ d_inter_a,
    const uint8_t* __restrict__ d_inter_sf,
    const int32_t* __restrict__ d_sorted_route,
    const int32_t* __restrict__ d_tile_eid,
    const int32_t* __restrict__ d_tile_off,
    const int32_t* __restrict__ d_tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_work_ctr,
    void* __restrict__ routes_out,
    int out_is_fp16,
    int H, int I
) {
    B32_PDL_WAIT();
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g_id = lane >> 2, t_id = lane & 3;
    const int ld_r = lane & 15, ld_c_hi = lane >> 4, ld_swz = ld_r & 7;

    union M16W2Union {
        struct {
            uint8_t A[3][16][128];
            uint8_t SFA[3][16][4];
        } pipe;
        half epi_h[16][128];
    };
    alignas(16) B32_SHMEM M16W2Union sm;
    B32_SHMEM int32_t s_route[16];
    B32_SHMEM int32_t s_task;

    const int n_n128 = H >> 7, n_tiles = B32_LDG(d_num_tiles), total_tasks = n_tiles * n_n128;
    const int n_k32 = I >> 5, n_k128 = I >> 7;
    const int sfa_row_lane = g_id + ((lane & 1) << 3);
    const size_t e_d2_stride = static_cast<size_t>(H >> 4) * n_k128 * 16;

    while (true) {
        if (tid == 0) s_task = atomicAdd(d_work_ctr, 1);
        __syncthreads();
        const int task = s_task;
        if (task >= total_tasks) break;

        const int t_idx = task / n_n128, n128_i = task - t_idx * n_n128;
        const int eid   = B32_LDG(d_tile_eid + t_idx);
        const int t_off = B32_LDG(d_tile_off + t_idx);
        const int t_cnt = B32_LDG(d_tile_cnt + t_idx);
        const int rate  = static_cast<int>(B32_LDG(w2_rates + eid));
        const int64_t e_off = B32_LDG(w2_offs + eid);
        const uint8_t* sfb_e = (w2_sfb_delta != nullptr) ? (w2_sfb_delta + static_cast<size_t>(eid) * e_d2_stride) : nullptr;

        if (tid < 16) s_route[tid] = (tid < t_cnt) ? B32_LDG(d_sorted_route + t_off + tid) : -1;
        __syncthreads();

        float d0[4] = {0,0,0,0}, d1[4] = {0,0,0,0}, d2[4] = {0,0,0,0}, d3[4] = {0,0,0,0};

        auto load_a_k128 = [&](int stg, int k128) {
            const int r = tid >> 3, c = tid & 7, c_swz = (c ^ (r & 7)) << 4;
            if (r < t_cnt) b32_cp_async_16b_cg(&sm.pipe.A[stg][r][c_swz], d_inter_a + static_cast<size_t>(t_off + r) * I + (k128 << 7) + (c << 4));
            else           b32_cp_async_16b_cg_zfill(&sm.pipe.A[stg][r][c_swz], d_inter_a, 0);
            if (tid < 16) {
                *reinterpret_cast<uint32_t*>(sm.pipe.SFA[stg][tid]) =
                    (tid < t_cnt) ? B32_LDG(reinterpret_cast<const uint32_t*>(d_inter_sf + static_cast<size_t>(t_off + tid) * n_k32) + k128) : 0x7F7F7F7Fu;
            }
            b32_cp_async_commit();
        };

        load_a_k128(0, 0);
        const int w_n16_0 = n128_i * 8 + warp * 2, w_n16_1 = w_n16_0 + 1;

        auto run_rate = [&](auto rate_tag) {
            constexpr int R = decltype(rate_tag)::value;
            constexpr int kSb = kRateB[R] * 32;
            const uint32_t pal0_lo = b32_pin_r(kPal0Lo, lane);
            const uint32_t pal1_lo = b32_pin_r(kPal1Lo, lane);
            int stg = 0;
            #pragma unroll 1
            for (int k128 = 0; k128 < n_k128; ++k128) {
                const int nxt = (stg == 2) ? 0 : (stg + 1);
                if (k128 + 1 < n_k128) load_a_k128(nxt, k128 + 1);
                const uint32_t sfb4 = b32_load_sfb4_n32(sfb_e, w_n16_0, k128, n_k128, g_id, t_id);
                const uint8_t* p0 = w2_codes + e_off + (static_cast<int64_t>(w_n16_0) * n_k128 + k128) * kSb;
                const uint8_t* p1 = w2_codes + e_off + (static_cast<int64_t>(w_n16_1) * n_k128 + k128) * kSb;

                auto exec_plane = [&](int plane_off, uint32_t sf, bool wait_a) {
                    uint32_t c0_0[4], c0_1[4], c1_0[4], c1_1[4];
                    bvt32_load_lane_r<R>(p0 + plane_off, lane, c0_0, c0_1);
                    bvt32_load_lane_r<R>(p1 + plane_off, lane, c1_0, c1_1);
                    if (wait_a) {
                        if (k128 + 1 < n_k128) b32_cp_async_wait<1>();
                        else                   b32_cp_async_wait<0>();
                        __syncthreads();
                    }
                    const uint32_t sfa4 = *reinterpret_cast<const uint32_t*>(sm.pipe.SFA[stg][sfa_row_lane]);
                    auto step_ks = [&](auto ks_tag) {
                        constexpr int KS = decltype(ks_tag)::value;
                        uint32_t a0, a1, a2, a3;
                        b32_ldmatrix_x4(a0, a1, a2, a3, &sm.pipe.A[stg][ld_r][(((KS << 1) + ld_c_hi) ^ ld_swz) << 4]);
                        const uint32_t sfa = sfa4 >> (KS * 8);
                        uint32_t b00, b01, b10, b11, b20, b21, b30, b31;
                        bvt32_unpack_qmma_pinned_r<R>(c0_0[KS], pal0_lo, pal1_lo, b00, b01);
                        bvt32_unpack_qmma_pinned_r<R>(c0_1[KS], pal0_lo, pal1_lo, b10, b11);
                        bvt32_unpack_qmma_pinned_r<R>(c1_0[KS], pal0_lo, pal1_lo, b20, b21);
                        bvt32_unpack_qmma_pinned_r<R>(c1_1[KS], pal0_lo, pal1_lo, b30, b31);
                        b32_mma_4x_sfb<KS>(d0, d1, d2, d3, a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31, sfa, sf);
                    };
                    step_ks(std::integral_constant<int, 0>{});
                    step_ks(std::integral_constant<int, 1>{});
                    step_ks(std::integral_constant<int, 2>{});
                    step_ks(std::integral_constant<int, 3>{});
                };

                exec_plane(0, sfb4, true);
                if constexpr (R == kRateDual2) {
                    exec_plane(512, sfb4 - 0x02020202u, false);
                }
                stg = nxt;
            }
        };

        switch (rate) {
            case 0: run_rate(std::integral_constant<int, 0>{}); break;
            case 2: run_rate(std::integral_constant<int, 2>{}); break;
            case 3: run_rate(std::integral_constant<int, 3>{}); break;
            case 4: run_rate(std::integral_constant<int, 4>{}); break;
            case 5: run_rate(std::integral_constant<int, 5>{}); break;
            case 6: run_rate(std::integral_constant<int, 6>{}); break;
            case 7: run_rate(std::integral_constant<int, 7>{}); break;
            case 8: run_rate(std::integral_constant<int, 8>{}); break;
            default: run_rate(std::integral_constant<int, 1>{}); break;
        }
        __syncthreads();

        const size_t rs_base = static_cast<size_t>(eid) * H + (n128_i << 7);
        const int cb = warp * 32 + t_id * 2;
        const float s00 = __half2float(B32_LDG(w2_row_scale + rs_base + cb + 0));
        const float s01 = __half2float(B32_LDG(w2_row_scale + rs_base + cb + 1));
        const float s10 = __half2float(B32_LDG(w2_row_scale + rs_base + cb + 8));
        const float s11 = __half2float(B32_LDG(w2_row_scale + rs_base + cb + 9));
        const float s20 = __half2float(B32_LDG(w2_row_scale + rs_base + cb + 16));
        const float s21 = __half2float(B32_LDG(w2_row_scale + rs_base + cb + 17));
        const float s30 = __half2float(B32_LDG(w2_row_scale + rs_base + cb + 24));
        const float s31 = __half2float(B32_LDG(w2_row_scale + rs_base + cb + 25));

        if (out_is_fp16) {
            const int r0 = g_id, r1 = g_id + 8;
            *reinterpret_cast<half2*>(&sm.epi_h[r0][cb + 0])  = __floats2half2_rn(d0[0] * s00, d0[1] * s01);
            *reinterpret_cast<half2*>(&sm.epi_h[r1][cb + 0])  = __floats2half2_rn(d0[2] * s00, d0[3] * s01);
            *reinterpret_cast<half2*>(&sm.epi_h[r0][cb + 8])  = __floats2half2_rn(d1[0] * s10, d1[1] * s11);
            *reinterpret_cast<half2*>(&sm.epi_h[r1][cb + 8])  = __floats2half2_rn(d1[2] * s10, d1[3] * s11);
            *reinterpret_cast<half2*>(&sm.epi_h[r0][cb + 16]) = __floats2half2_rn(d2[0] * s20, d2[1] * s21);
            *reinterpret_cast<half2*>(&sm.epi_h[r1][cb + 16]) = __floats2half2_rn(d2[2] * s20, d2[3] * s21);
            *reinterpret_cast<half2*>(&sm.epi_h[r0][cb + 24]) = __floats2half2_rn(d3[0] * s30, d3[1] * s31);
            *reinterpret_cast<half2*>(&sm.epi_h[r1][cb + 24]) = __floats2half2_rn(d3[2] * s30, d3[3] * s31);
            __syncthreads();
            for (int rr = warp; rr < t_cnt; rr += 4) {
                const int rt = s_route[rr];
                *reinterpret_cast<uint2*>(reinterpret_cast<half*>(routes_out) + static_cast<size_t>(rt) * H + (n128_i << 7) + (lane << 2)) =
                    *reinterpret_cast<const uint2*>(&sm.epi_h[rr][lane << 2]);
            }
        } else {
            const int col0 = (n128_i << 7) + cb;
            const int route0 = s_route[g_id], route1 = s_route[g_id + 8];
            auto emit_f = [&](int rt, int col, float v0, float v1) {
                if (rt >= 0) *reinterpret_cast<float2*>(reinterpret_cast<float*>(routes_out) + static_cast<size_t>(rt) * H + col) = make_float2(v0, v1);
            };
            emit_f(route0, col0 + 0,  d0[0] * s00, d0[1] * s01); emit_f(route1, col0 + 0,  d0[2] * s00, d0[3] * s01);
            emit_f(route0, col0 + 8,  d1[0] * s10, d1[1] * s11); emit_f(route1, col0 + 8,  d1[2] * s10, d1[3] * s11);
            emit_f(route0, col0 + 16, d2[0] * s20, d2[1] * s21); emit_f(route1, col0 + 16, d2[2] * s20, d2[3] * s21);
            emit_f(route0, col0 + 24, d3[0] * s30, d3[1] * s31); emit_f(route1, col0 + 24, d3[2] * s30, d3[3] * s31);
        }
        __syncthreads();
    }
    B32_PDL_LAUNCH();
}

// =============================================================================
// 6. REGIME 2 (M >= 256): Warp-Specialized 4P+8C FC1 & 2P+4C FC2 + delta2 + DUAL2
//    ZERO extra SMEM! Consumers load their own 1-byte delta2 (100% L1 hit).
//    For RATE=8 (R400_DUAL2), producer emits 2 stages (hi, lo) per k64 reusing A!
// =============================================================================

B32_GLOBAL B32_LB(384, 1) void k_bvt32_ws_fc1_fused_m128_silu(
    const uint8_t* __restrict__ w1_codes,
    const int64_t* __restrict__ w1_offs,
    const uint8_t* __restrict__ w1_rates,
    const half* __restrict__ w1_row_scale,
    const uint8_t* __restrict__ w1_sfb_delta,
    const uint8_t* __restrict__ packed_a,
    const uint8_t* __restrict__ scale_flat,
    const int32_t* __restrict__ d_sorted_tok,
    const int32_t* __restrict__ d_tile_eid,
    const int32_t* __restrict__ d_tile_off,
    const int32_t* __restrict__ d_tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_work_ctr,
    uint8_t* __restrict__ d_inter_a,
    uint8_t* __restrict__ d_inter_sf,
    int apply_h128,
    int H, int I
) {
    B32_PDL_WAIT();
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g_id = lane >> 2, t_id = lane & 3;
    const int ld_r_loc = lane & 15, ld_c_hi = lane >> 4;

    union SharedUnion {
        struct {
            uint8_t  A[3][128][64];
            uint8_t  SFA[3][128][2];
            uint32_t B_gate[2][2][16][32];
            uint32_t B_up[2][2][16][32];
        } pipe;
        half epi[128][128];
        struct {
            half  epi_h[64][128];
            float g_f32[32][128];
        } m64;
    };
    alignas(16) B32_SHMEM SharedUnion sm;
    B32_SHMEM int32_t s_tok[128];
    B32_SHMEM int32_t s_meta[7];
    B32_SHMEM int64_t s_eoff[1];

    if (tid == 0) s_meta[6] = B32_LDG(d_num_tiles) * (I >> 7);
    __syncthreads();
    const int n_k32 = H >> 5, n_k64 = H >> 6, n_k128 = H >> 7, i_n16 = I >> 4;
    const size_t e_d2_stride = static_cast<size_t>(2 * i_n16) * n_k128 * 16;

    while (true) {
        if (tid == 0) {
            int tk = atomicAdd(d_work_ctr, 1);
            s_meta[0] = tk;
            if (tk < s_meta[6]) {
                int nn = I >> 7;
                int ti = tk / nn;
                int e  = B32_LDG(d_tile_eid + ti);
                s_meta[3] = tk - ti * nn;
                s_meta[1] = B32_LDG(d_tile_off + ti);
                s_meta[2] = B32_LDG(d_tile_cnt + ti);
                s_meta[4] = e;
                s_meta[5] = static_cast<int>(B32_LDG(w1_rates + e));
                s_eoff[0] = B32_LDG(w1_offs + e);
            }
        }
        __syncthreads();
        if (s_meta[0] >= s_meta[6]) break;

        const bool is_m64 = (s_meta[2] <= 64);
        const bool is_dual = (s_meta[5] == kRateDual2);
        if (tid < 128) {
            const int tc = s_meta[2], to = s_meta[1];
            s_tok[tid] = (tid < tc) ? B32_LDG(d_sorted_tok + to + tid) : -1;
        }
        __syncthreads();

        if (warp >= 8) {
            const int ptid = tid - 256, pwarp = warp - 8;
            const int rate = s_meta[5];
            const int64_t e_off = s_eoff[0];
            const int n16_g_base = s_meta[3] * 8, n16_u_base = i_n16 + n16_g_base;

            auto stage_a = [&](int a_stg, int k64) {
                if (is_m64) {
                    const int r = ptid >> 1, c_h = (ptid & 1) << 1, swz = r & 3;
                    const int tok = s_tok[r];
                    if (tok >= 0) {
                        const uint8_t* a_src = packed_a + static_cast<size_t>(tok) * H + (k64 << 6);
                        b32_cp_async_16b_cg(&sm.pipe.A[a_stg][r][((c_h + 0) ^ swz) << 4], a_src + ((c_h + 0) << 4));
                        b32_cp_async_16b_cg(&sm.pipe.A[a_stg][r][((c_h + 1) ^ swz) << 4], a_src + ((c_h + 1) << 4));
                        if ((ptid & 1) == 0) {
                            const uint8_t* sfp = scale_flat + static_cast<size_t>(tok) * n_k32 + (k64 << 1);
                            sm.pipe.SFA[a_stg][r][0] = B32_LDG(sfp + 0);
                            sm.pipe.SFA[a_stg][r][1] = B32_LDG(sfp + 1);
                        }
                    } else {
                        b32_cp_async_16b_cg_zfill(&sm.pipe.A[a_stg][r][((c_h + 0) ^ swz) << 4], packed_a, 0);
                        b32_cp_async_16b_cg_zfill(&sm.pipe.A[a_stg][r][((c_h + 1) ^ swz) << 4], packed_a, 0);
                        if ((ptid & 1) == 0) { sm.pipe.SFA[a_stg][r][0] = 127u; sm.pipe.SFA[a_stg][r][1] = 127u; }
                    }
                } else {
                    const int tok = s_tok[ptid], swz = ptid & 3;
                    if (tok >= 0) {
                        const uint8_t* a_src = packed_a + static_cast<size_t>(tok) * H + (k64 << 6);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) b32_cp_async_16b_cg(&sm.pipe.A[a_stg][ptid][(c ^ swz) << 4], a_src + (c << 4));
                        const uint8_t* sfp = scale_flat + static_cast<size_t>(tok) * n_k32 + (k64 << 1);
                        sm.pipe.SFA[a_stg][ptid][0] = B32_LDG(sfp + 0);
                        sm.pipe.SFA[a_stg][ptid][1] = B32_LDG(sfp + 1);
                    } else {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) b32_cp_async_16b_cg_zfill(&sm.pipe.A[a_stg][ptid][(c ^ swz) << 4], packed_a, 0);
                        sm.pipe.SFA[a_stg][ptid][0] = 127u; sm.pipe.SFA[a_stg][ptid][1] = 127u;
                    }
                }
                b32_cp_async_commit();
            };

            stage_a(0, 0);
            const int n0 = pwarp * 2, n1 = n0 + 1, n8_0 = pwarp * 4;

            auto run_prod = [&](auto rate_tag) {
                constexpr int R = decltype(rate_tag)::value;
                constexpr int kSb = kRateB[R] * 32;
                const uint32_t p0_n0 = b32_pin_r(kPal0LoN0, lane);
                const uint32_t p1_n0 = b32_pin_r(kPal1LoN0, lane);
                const uint32_t p0_n4 = b32_pin_r(kPal0LoN4, lane);
                const uint32_t p1_n4 = b32_pin_r(kPal1LoN4, lane);
                int a_cur = 0;
                if constexpr (R == kRateDual2) {
                    int step = 0;
                    #pragma unroll 1
                    for (int k128 = 0; k128 < n_k128; ++k128) {
                        const uint8_t* pg0 = w1_codes + e_off + (static_cast<int64_t>(n16_g_base + n0) * n_k128 + k128) * kSb;
                        const uint8_t* pg1 = w1_codes + e_off + (static_cast<int64_t>(n16_g_base + n1) * n_k128 + k128) * kSb;
                        const uint8_t* pu0 = w1_codes + e_off + (static_cast<int64_t>(n16_u_base + n0) * n_k128 + k128) * kSb;
                        const uint8_t* pu1 = w1_codes + e_off + (static_cast<int64_t>(n16_u_base + n1) * n_k128 + k128) * kSb;
                        const uint4 hg0 = B32_LDCS(reinterpret_cast<const uint4*>(pg0) + lane);
                        const uint4 hg1 = B32_LDCS(reinterpret_cast<const uint4*>(pg1) + lane);
                        const uint4 hu0 = B32_LDCS(reinterpret_cast<const uint4*>(pu0) + lane);
                        const uint4 hu1 = B32_LDCS(reinterpret_cast<const uint4*>(pu1) + lane);
                        const uint4 lg0 = B32_LDCS(reinterpret_cast<const uint4*>(pg0 + 512) + lane);
                        const uint4 lg1 = B32_LDCS(reinterpret_cast<const uint4*>(pg1 + 512) + lane);
                        const uint4 lu0 = B32_LDCS(reinterpret_cast<const uint4*>(pu0 + 512) + lane);
                        const uint4 lu1 = B32_LDCS(reinterpret_cast<const uint4*>(pu1 + 512) + lane);
                        auto emit_r1 = [&](int dst_stg, int kh, const uint4& qg0, const uint4& qg1, const uint4& qu0, const uint4& qu1) {
                            auto w_pair = [&](const uint4& q, int sub, uint32_t& w0, uint32_t& w1) {
                                if (kh == 0) {
                                    w0 = (sub == 0) ? q.x : b32_shf_r(q.x, q.y, 16u);
                                    w1 = (sub == 0) ? q.z : b32_shf_r(q.z, q.w, 16u);
                                } else {
                                    w0 = (sub == 0) ? q.y : b32_shf_r(q.y, q.x, 16u);
                                    w1 = (sub == 0) ? q.w : b32_shf_r(q.w, q.z, 16u);
                                }
                            };
                            #pragma unroll
                            for (int ksub = 0; ksub < 2; ++ksub) {
                                uint32_t a, b;
                                w_pair(qg0, ksub, a, b);
                                sm.pipe.B_gate[dst_stg][ksub][n8_0 + 0][lane] = bvt32_unpack_presplit_pinned_r<1>(a, p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B_gate[dst_stg][ksub][n8_0 + 1][lane] = bvt32_unpack_presplit_pinned_r<1>(b, p0_n0, p1_n0, p0_n4, p1_n4);
                                w_pair(qg1, ksub, a, b);
                                sm.pipe.B_gate[dst_stg][ksub][n8_0 + 2][lane] = bvt32_unpack_presplit_pinned_r<1>(a, p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B_gate[dst_stg][ksub][n8_0 + 3][lane] = bvt32_unpack_presplit_pinned_r<1>(b, p0_n0, p1_n0, p0_n4, p1_n4);
                                w_pair(qu0, ksub, a, b);
                                sm.pipe.B_up[dst_stg][ksub][n8_0 + 0][lane]   = bvt32_unpack_presplit_pinned_r<1>(a, p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B_up[dst_stg][ksub][n8_0 + 1][lane]   = bvt32_unpack_presplit_pinned_r<1>(b, p0_n0, p1_n0, p0_n4, p1_n4);
                                w_pair(qu1, ksub, a, b);
                                sm.pipe.B_up[dst_stg][ksub][n8_0 + 2][lane]   = bvt32_unpack_presplit_pinned_r<1>(a, p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B_up[dst_stg][ksub][n8_0 + 3][lane]   = bvt32_unpack_presplit_pinned_r<1>(b, p0_n0, p1_n0, p0_n4, p1_n4);
                            }
                        };
                        #pragma unroll
                        for (int kh = 0; kh < 2; ++kh) {
                            const int k64 = (k128 << 1) + kh;
                            const int a_nxt = (a_cur == 2) ? 0 : (a_cur + 1);
                            if (step >= 2) b32_bar_sync<3, 384>();
                            if (k64 + 1 < n_k64) stage_a(a_nxt, k64 + 1);
                            emit_r1(0, kh, hg0, hg1, hu0, hu1);
                            if (k64 + 1 < n_k64) b32_cp_async_wait<1>();
                            else                 b32_cp_async_wait<0>();
                            b32_bar_arrive<1, 384>();
                            ++step;

                            if (step >= 2) b32_bar_sync<4, 384>();
                            emit_r1(1, kh, lg0, lg1, lu0, lu1);
                            b32_bar_arrive<2, 384>();
                            ++step;
                            a_cur = a_nxt;
                        }
                    }
                } else {
                    #pragma unroll 1
                    for (int k128 = 0; k128 < n_k128; ++k128) {
                        uint32_t cg0_0[4], cg0_1[4], cg1_0[4], cg1_1[4];
                        uint32_t cu0_0[4], cu0_1[4], cu1_0[4], cu1_1[4];
                        bvt32_load_lane_r<R>(w1_codes + e_off + (static_cast<int64_t>(n16_g_base + n0) * n_k128 + k128) * kSb, lane, cg0_0, cg0_1);
                        bvt32_load_lane_r<R>(w1_codes + e_off + (static_cast<int64_t>(n16_g_base + n1) * n_k128 + k128) * kSb, lane, cg1_0, cg1_1);
                        bvt32_load_lane_r<R>(w1_codes + e_off + (static_cast<int64_t>(n16_u_base + n0) * n_k128 + k128) * kSb, lane, cu0_0, cu0_1);
                        bvt32_load_lane_r<R>(w1_codes + e_off + (static_cast<int64_t>(n16_u_base + n1) * n_k128 + k128) * kSb, lane, cu1_0, cu1_1);

                        #pragma unroll
                        for (int kh = 0; kh < 2; ++kh) {
                            const int k64 = (k128 << 1) + kh, stg = kh;
                            const int a_nxt = (a_cur == 2) ? 0 : (a_cur + 1);
                            if (k64 >= 2) {
                                if (stg == 0) b32_bar_sync<3, 384>();
                                else          b32_bar_sync<4, 384>();
                            }
                            if (k64 + 1 < n_k64) stage_a(a_nxt, k64 + 1);

                            #pragma unroll
                            for (int ksub = 0; ksub < 2; ++ksub) {
                                const int ks = kh * 2 + ksub;
                                sm.pipe.B_gate[stg][ksub][n8_0 + 0][lane] = bvt32_unpack_presplit_pinned_r<R>(cg0_0[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B_gate[stg][ksub][n8_0 + 1][lane] = bvt32_unpack_presplit_pinned_r<R>(cg0_1[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B_gate[stg][ksub][n8_0 + 2][lane] = bvt32_unpack_presplit_pinned_r<R>(cg1_0[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B_gate[stg][ksub][n8_0 + 3][lane] = bvt32_unpack_presplit_pinned_r<R>(cg1_1[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B_up[stg][ksub][n8_0 + 0][lane]   = bvt32_unpack_presplit_pinned_r<R>(cu0_0[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B_up[stg][ksub][n8_0 + 1][lane]   = bvt32_unpack_presplit_pinned_r<R>(cu0_1[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B_up[stg][ksub][n8_0 + 2][lane]   = bvt32_unpack_presplit_pinned_r<R>(cu1_0[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B_up[stg][ksub][n8_0 + 3][lane]   = bvt32_unpack_presplit_pinned_r<R>(cu1_1[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                            }
                            if (k64 + 1 < n_k64) b32_cp_async_wait<1>();
                            else                 b32_cp_async_wait<0>();
                            if (stg == 0) b32_bar_arrive<1, 384>();
                            else          b32_bar_arrive<2, 384>();
                            a_cur = a_nxt;
                        }
                    }
                }
            };

            switch (rate) {
                case 0: run_prod(std::integral_constant<int, 0>{}); break;
                case 2: run_prod(std::integral_constant<int, 2>{}); break;
                case 3: run_prod(std::integral_constant<int, 3>{}); break;
                case 4: run_prod(std::integral_constant<int, 4>{}); break;
                case 5: run_prod(std::integral_constant<int, 5>{}); break;
                case 6: run_prod(std::integral_constant<int, 6>{}); break;
                case 7: run_prod(std::integral_constant<int, 7>{}); break;
                case 8: run_prod(std::integral_constant<int, 8>{}); break;
                default: run_prod(std::integral_constant<int, 1>{}); break;
            }
            b32_bar_arrive<5, 384>();
        } else {
            const int m_grp = warp >> 2, n_grp = warp & 3;
            const int m_base = is_m64 ? 0 : (m_grp * 64);
            const int n8_base = n_grp * 4;
            const int sfa_off = g_id + ((lane & 1) << 3);
            const uint8_t* sfb_e = (w1_sfb_delta != nullptr) ? (w1_sfb_delta + static_cast<size_t>(s_meta[4]) * e_d2_stride) : nullptr;
            const int w_n16_g0 = s_meta[3] * 8 + n_grp * 2;
            const int w_n16_u0 = i_n16 + w_n16_g0;
            const int n_steps = is_dual ? (n_k64 << 1) : n_k64;

            float g_acc[4][4][4];
            float u_acc[4][4][4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) { g_acc[mi][ni][c] = 0.0f; u_acc[mi][ni][c] = 0.0f; }

            const size_t rsg_base = static_cast<size_t>(s_meta[4]) * (2 * I) + (s_meta[3] << 7);
            const size_t rsu_base = rsg_base + I;

            if (is_m64) {
                const int my_w_n16 = (m_grp == 0) ? w_n16_g0 : w_n16_u0;
                int a_cur = 0;
                uint32_t sfb4_cur = b32_load_sfb4_n32(sfb_e, my_w_n16, 0, n_k128, g_id, t_id);
                auto do_ksub_m64 = [&](int stg, auto ksub_tag, auto bid_tag, uint32_t sf) {
                    constexpr int KSUB = decltype(ksub_tag)::value;
                    constexpr int BID  = decltype(bid_tag)::value;
                    const int c0_base = KSUB << 1;
                    uint32_t b0[4], b1[4];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        uint32_t bw = (m_grp == 0) ? sm.pipe.B_gate[stg][KSUB][n8_base + ni][lane]
                                                   : sm.pipe.B_up[stg][KSUB][n8_base + ni][lane];
                        b32_presplit_to_qmma(bw, b0[ni], b1[ni]);
                    }
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int mr = mi * 16, ld_row = mr + ld_r_loc;
                        uint32_t a0, a1, a2, a3;
                        b32_ldmatrix_x4(a0, a1, a2, a3, &sm.pipe.A[a_cur][ld_row][((c0_base + ld_c_hi) ^ (ld_row & 3)) << 4]);
                        const uint32_t sfa = static_cast<uint32_t>(sm.pipe.SFA[a_cur][mr + sfa_off][KSUB]);
                        b32_mma_4x_sfb<BID>(g_acc[mi][0], g_acc[mi][1], g_acc[mi][2], g_acc[mi][3],
                            a0, a1, a2, a3, b0[0], b1[0], b0[1], b1[1], b0[2], b1[2], b0[3], b1[3], sfa, sf);
                        b32_warp_sched_fence();
                    }
                };
                if (!is_dual) {
                    #pragma unroll 1
                    for (int k128 = 0; k128 < n_k128; ++k128) {
                        const uint32_t sfb4_nxt = (k128 + 1 < n_k128) ? b32_load_sfb4_n32(sfb_e, my_w_n16, k128 + 1, n_k128, g_id, t_id) : 0x7F7F7F7Fu;
                        b32_bar_sync<1, 384>();
                        do_ksub_m64(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, sfb4_cur);
                        do_ksub_m64(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, sfb4_cur);
                        if ((k128 << 1) + 2 < n_k64) b32_bar_arrive<3, 384>();
                        a_cur = (a_cur == 2) ? 0 : (a_cur + 1);

                        b32_bar_sync<2, 384>();
                        do_ksub_m64(1, std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, sfb4_cur);
                        do_ksub_m64(1, std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, sfb4_cur);
                        if ((k128 << 1) + 3 < n_k64) b32_bar_arrive<4, 384>();
                        a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                        sfb4_cur = sfb4_nxt;
                    }
                } else {
                    int step = 0;
                    #pragma unroll 1
                    for (int k128 = 0; k128 < n_k128; ++k128) {
                        const uint32_t sfb4_nxt = (k128 + 1 < n_k128) ? b32_load_sfb4_n32(sfb_e, my_w_n16, k128 + 1, n_k128, g_id, t_id) : 0x7F7F7F7Fu;
                        const uint32_t sfb4_lo  = sfb4_cur - 0x02020202u;
                        // kh=0: hi then lo
                        b32_bar_sync<1, 384>();
                        do_ksub_m64(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, sfb4_cur);
                        do_ksub_m64(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, sfb4_cur);
                        if (step + 2 < n_steps) b32_bar_arrive<3, 384>();
                        ++step;
                        b32_bar_sync<2, 384>();
                        do_ksub_m64(1, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, sfb4_lo);
                        do_ksub_m64(1, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, sfb4_lo);
                        if (step + 2 < n_steps) b32_bar_arrive<4, 384>();
                        ++step;
                        a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                        // kh=1: hi then lo
                        b32_bar_sync<1, 384>();
                        do_ksub_m64(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, sfb4_cur);
                        do_ksub_m64(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, sfb4_cur);
                        if (step + 2 < n_steps) b32_bar_arrive<3, 384>();
                        ++step;
                        b32_bar_sync<2, 384>();
                        do_ksub_m64(1, std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, sfb4_lo);
                        do_ksub_m64(1, std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, sfb4_lo);
                        if (step + 2 < n_steps) b32_bar_arrive<4, 384>();
                        ++step;
                        a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                        sfb4_cur = sfb4_nxt;
                    }
                }
                b32_bar_sync<5, 384>();

                const int c_base = n_grp * 32 + t_id * 2;
                const size_t my_rs_base = (m_grp == 0) ? rsg_base : rsu_base;
                float rs0[4], rs1[4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c = c_base + ni * 8;
                    rs0[ni] = __half2float(B32_LDG(w1_row_scale + my_rs_base + c + 0));
                    rs1[ni] = __half2float(B32_LDG(w1_row_scale + my_rs_base + c + 1));
                }
                #pragma unroll
                for (int ch = 0; ch < 2; ++ch) {
                    if (m_grp == 0) {
                        #pragma unroll
                        for (int mi_l = 0; mi_l < 2; ++mi_l) {
                            const int mi = ch * 2 + mi_l;
                            const int r_loc0 = mi_l * 16 + g_id, r_loc1 = r_loc0 + 8;
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                const int c = c_base + ni * 8;
                                *reinterpret_cast<float2*>(&sm.m64.g_f32[r_loc0][c]) = make_float2(g_acc[mi][ni][0] * rs0[ni], g_acc[mi][ni][1] * rs1[ni]);
                                *reinterpret_cast<float2*>(&sm.m64.g_f32[r_loc1][c]) = make_float2(g_acc[mi][ni][2] * rs0[ni], g_acc[mi][ni][3] * rs1[ni]);
                            }
                        }
                    }
                    b32_bar_sync<6, 256>();
                    if (m_grp == 1) {
                        #pragma unroll
                        for (int mi_l = 0; mi_l < 2; ++mi_l) {
                            const int mi = ch * 2 + mi_l;
                            const int r_loc0 = mi_l * 16 + g_id, r_loc1 = r_loc0 + 8;
                            const int r0 = ch * 32 + r_loc0, r1 = r0 + 8;
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                const int c = c_base + ni * 8;
                                const float2 g01 = *reinterpret_cast<const float2*>(&sm.m64.g_f32[r_loc0][c]);
                                const float2 g23 = *reinterpret_cast<const float2*>(&sm.m64.g_f32[r_loc1][c]);
                                *reinterpret_cast<half2*>(&sm.m64.epi_h[r0][c]) = __floats2half2_rn(
                                    b32_swiglu_cap10(g01.x, g_acc[mi][ni][0] * rs0[ni]),
                                    b32_swiglu_cap10(g01.y, g_acc[mi][ni][1] * rs1[ni]));
                                *reinterpret_cast<half2*>(&sm.m64.epi_h[r1][c]) = __floats2half2_rn(
                                    b32_swiglu_cap10(g23.x, g_acc[mi][ni][2] * rs0[ni]),
                                    b32_swiglu_cap10(g23.y, g_acc[mi][ni][3] * rs1[ni]));
                            }
                        }
                    }
                    if (ch == 0) b32_bar_sync<7, 256>();
                }
            } else {
                int a_cur = 0;
                uint32_t sfb4_g = b32_load_sfb4_n32(sfb_e, w_n16_g0, 0, n_k128, g_id, t_id);
                uint32_t sfb4_u = b32_load_sfb4_n32(sfb_e, w_n16_u0, 0, n_k128, g_id, t_id);
                auto do_ksub_m128 = [&](int stg, auto ksub_tag, auto bid_tag, uint32_t sfg, uint32_t sfu) {
                    constexpr int KSUB = decltype(ksub_tag)::value;
                    constexpr int BID  = decltype(bid_tag)::value;
                    const int c0_base = KSUB << 1;
                    uint32_t b0[4], b1[4];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) b32_presplit_to_qmma(sm.pipe.B_gate[stg][KSUB][n8_base + ni][lane], b0[ni], b1[ni]);
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int mr = m_base + mi * 16, ld_row = mr + ld_r_loc;
                        uint32_t a0, a1, a2, a3;
                        b32_ldmatrix_x4(a0, a1, a2, a3, &sm.pipe.A[a_cur][ld_row][((c0_base + ld_c_hi) ^ (ld_row & 3)) << 4]);
                        const uint32_t sfa = static_cast<uint32_t>(sm.pipe.SFA[a_cur][mr + sfa_off][KSUB]);
                        b32_mma_4x_sfb<BID>(g_acc[mi][0], g_acc[mi][1], g_acc[mi][2], g_acc[mi][3],
                            a0, a1, a2, a3, b0[0], b1[0], b0[1], b1[1], b0[2], b1[2], b0[3], b1[3], sfa, sfg);
                        b32_warp_sched_fence();
                    }
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) b32_presplit_to_qmma(sm.pipe.B_up[stg][KSUB][n8_base + ni][lane], b0[ni], b1[ni]);
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int mr = m_base + mi * 16, ld_row = mr + ld_r_loc;
                        uint32_t a0, a1, a2, a3;
                        b32_ldmatrix_x4(a0, a1, a2, a3, &sm.pipe.A[a_cur][ld_row][((c0_base + ld_c_hi) ^ (ld_row & 3)) << 4]);
                        const uint32_t sfa = static_cast<uint32_t>(sm.pipe.SFA[a_cur][mr + sfa_off][KSUB]);
                        b32_mma_4x_sfb<BID>(u_acc[mi][0], u_acc[mi][1], u_acc[mi][2], u_acc[mi][3],
                            a0, a1, a2, a3, b0[0], b1[0], b0[1], b1[1], b0[2], b1[2], b0[3], b1[3], sfa, sfu);
                        b32_warp_sched_fence();
                    }
                };
                if (!is_dual) {
                    #pragma unroll 1
                    for (int k128 = 0; k128 < n_k128; ++k128) {
                        const uint32_t sfb4_g_nxt = (k128 + 1 < n_k128) ? b32_load_sfb4_n32(sfb_e, w_n16_g0, k128 + 1, n_k128, g_id, t_id) : 0x7F7F7F7Fu;
                        const uint32_t sfb4_u_nxt = (k128 + 1 < n_k128) ? b32_load_sfb4_n32(sfb_e, w_n16_u0, k128 + 1, n_k128, g_id, t_id) : 0x7F7F7F7Fu;
                        b32_bar_sync<1, 384>();
                        do_ksub_m128(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, sfb4_g, sfb4_u);
                        do_ksub_m128(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, sfb4_g, sfb4_u);
                        if ((k128 << 1) + 2 < n_k64) b32_bar_arrive<3, 384>();
                        a_cur = (a_cur == 2) ? 0 : (a_cur + 1);

                        b32_bar_sync<2, 384>();
                        do_ksub_m128(1, std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, sfb4_g, sfb4_u);
                        do_ksub_m128(1, std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, sfb4_g, sfb4_u);
                        if ((k128 << 1) + 3 < n_k64) b32_bar_arrive<4, 384>();
                        a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                        sfb4_g = sfb4_g_nxt; sfb4_u = sfb4_u_nxt;
                    }
                } else {
                    int step = 0;
                    #pragma unroll 1
                    for (int k128 = 0; k128 < n_k128; ++k128) {
                        const uint32_t sfb4_g_nxt = (k128 + 1 < n_k128) ? b32_load_sfb4_n32(sfb_e, w_n16_g0, k128 + 1, n_k128, g_id, t_id) : 0x7F7F7F7Fu;
                        const uint32_t sfb4_u_nxt = (k128 + 1 < n_k128) ? b32_load_sfb4_n32(sfb_e, w_n16_u0, k128 + 1, n_k128, g_id, t_id) : 0x7F7F7F7Fu;
                        const uint32_t sfb4_gl = sfb4_g - 0x02020202u, sfb4_ul = sfb4_u - 0x02020202u;
                        b32_bar_sync<1, 384>();
                        do_ksub_m128(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, sfb4_g, sfb4_u);
                        do_ksub_m128(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, sfb4_g, sfb4_u);
                        if (step + 2 < n_steps) b32_bar_arrive<3, 384>();
                        ++step;
                        b32_bar_sync<2, 384>();
                        do_ksub_m128(1, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, sfb4_gl, sfb4_ul);
                        do_ksub_m128(1, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, sfb4_gl, sfb4_ul);
                        if (step + 2 < n_steps) b32_bar_arrive<4, 384>();
                        ++step;
                        a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                        b32_bar_sync<1, 384>();
                        do_ksub_m128(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, sfb4_g, sfb4_u);
                        do_ksub_m128(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, sfb4_g, sfb4_u);
                        if (step + 2 < n_steps) b32_bar_arrive<3, 384>();
                        ++step;
                        b32_bar_sync<2, 384>();
                        do_ksub_m128(1, std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, sfb4_gl, sfb4_ul);
                        do_ksub_m128(1, std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, sfb4_gl, sfb4_ul);
                        if (step + 2 < n_steps) b32_bar_arrive<4, 384>();
                        ++step;
                        a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                        sfb4_g = sfb4_g_nxt; sfb4_u = sfb4_u_nxt;
                    }
                }
                b32_bar_sync<5, 384>();

                const int c_base = n_grp * 32 + t_id * 2;
                float sg0[4], sg1[4], su0[4], su1[4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c = c_base + ni * 8;
                    sg0[ni] = __half2float(B32_LDG(w1_row_scale + rsg_base + c + 0));
                    sg1[ni] = __half2float(B32_LDG(w1_row_scale + rsg_base + c + 1));
                    su0[ni] = __half2float(B32_LDG(w1_row_scale + rsu_base + c + 0));
                    su1[ni] = __half2float(B32_LDG(w1_row_scale + rsu_base + c + 1));
                }
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int r0 = m_base + mi * 16 + g_id, r1 = r0 + 8;
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int c = c_base + ni * 8;
                        *reinterpret_cast<half2*>(&sm.epi[r0][c]) = __floats2half2_rn(
                            b32_swiglu_cap10(g_acc[mi][ni][0] * sg0[ni], u_acc[mi][ni][0] * su0[ni]),
                            b32_swiglu_cap10(g_acc[mi][ni][1] * sg1[ni], u_acc[mi][ni][1] * su1[ni]));
                        *reinterpret_cast<half2*>(&sm.epi[r1][c]) = __floats2half2_rn(
                            b32_swiglu_cap10(g_acc[mi][ni][2] * sg0[ni], u_acc[mi][ni][2] * su0[ni]),
                            b32_swiglu_cap10(g_acc[mi][ni][3] * sg1[ni], u_acc[mi][ni][3] * su1[ni]));
                    }
                }
            }
        }
        __syncthreads();

        const int ep_tcnt = s_meta[2], ep_toff = s_meta[1], ep_n128 = s_meta[3];
        for (int rr = warp; rr < ep_tcnt; rr += 12) {
            const size_t srow = static_cast<size_t>(ep_toff + rr);
            const int col = lane << 2;
            const uint2 raw = *reinterpret_cast<const uint2*>(&sm.epi[rr][col]);
            const half2* h2p = reinterpret_cast<const half2*>(&raw);
            float2 f01 = __half22float2(h2p[0]), f23 = __half22float2(h2p[1]);
            float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
            if (apply_h128) b32_had128_warp4(v0, v1, v2, v3, lane);
            b32_k32_perm_warp4(v0, v1, v2, v3, lane);
            float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));
            uint8_t ue = 127u; float inv_s = 1.0f;
            b32_pow2_ceil_ue8m0(bmax, ue, inv_s);
            *reinterpret_cast<uint32_t*>(d_inter_a + srow * I + (ep_n128 << 7) + col) =
                b32_f32x4_to_e4m3x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s);
            if ((lane & 7) == 0) d_inter_sf[srow * (I >> 5) + (ep_n128 << 2) + (lane >> 3)] = ue;
        }
        __syncthreads();
    }
    B32_PDL_LAUNCH();
}

B32_GLOBAL B32_LB(192, 2) void k_bvt32_ws_fc1_fused_m128_relu2(
    const uint8_t* __restrict__ w1_codes,
    const int64_t* __restrict__ w1_offs,
    const uint8_t* __restrict__ w1_rates,
    const half* __restrict__ w1_row_scale,
    const uint8_t* __restrict__ w1_sfb_delta,
    const uint8_t* __restrict__ packed_a,
    const uint8_t* __restrict__ scale_flat,
    const int32_t* __restrict__ d_sorted_tok,
    const int32_t* __restrict__ d_tile_eid,
    const int32_t* __restrict__ d_tile_off,
    const int32_t* __restrict__ d_tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_work_ctr,
    uint8_t* __restrict__ d_inter_a,
    uint8_t* __restrict__ d_inter_sf,
    int apply_h128,
    int H, int I
) {
    B32_PDL_WAIT();
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g_id = lane >> 2, t_id = lane & 3;
    const int ld_r_loc = lane & 15, ld_c_hi = lane >> 4;

    union FC1R2Union {
        struct {
            uint8_t  A[3][128][64];
            uint8_t  SFA[3][128][2];
            uint32_t B[2][2][16][32];
        } pipe;
        half epi[128][128];
    };
    alignas(16) B32_SHMEM FC1R2Union sm;
    B32_SHMEM int32_t s_tok[128];
    B32_SHMEM int32_t s_meta[7];
    B32_SHMEM int64_t s_eoff[1];

    if (tid == 0) s_meta[6] = B32_LDG(d_num_tiles) * (I >> 7);
    __syncthreads();
    const int n_k32 = H >> 5, n_k64 = H >> 6, n_k128 = H >> 7;
    const size_t e_d2_stride = static_cast<size_t>(I >> 4) * n_k128 * 16;

    while (true) {
        if (tid == 0) {
            int tk = atomicAdd(d_work_ctr, 1);
            s_meta[0] = tk;
            if (tk < s_meta[6]) {
                int nn = I >> 7;
                int ti = tk / nn;
                int e  = B32_LDG(d_tile_eid + ti);
                s_meta[3] = tk - ti * nn;
                s_meta[1] = B32_LDG(d_tile_off + ti);
                s_meta[2] = B32_LDG(d_tile_cnt + ti);
                s_meta[4] = e;
                s_meta[5] = static_cast<int>(B32_LDG(w1_rates + e));
                s_eoff[0] = B32_LDG(w1_offs + e);
            }
        }
        __syncthreads();
        if (s_meta[0] >= s_meta[6]) break;

        const bool is_dual = (s_meta[5] == kRateDual2);
        if (tid < 128) {
            const int tc = s_meta[2], to = s_meta[1];
            s_tok[tid] = (tid < tc) ? B32_LDG(d_sorted_tok + to + tid) : -1;
        }
        __syncthreads();

        if (warp >= 4) {
            const int ptid = tid - 128, pwarp = warp - 4;
            const int rate = s_meta[5];
            const int64_t e_off = s_eoff[0];
            const int n16_base = s_meta[3] * 8;

            auto stage_a = [&](int a_stg, int k64) {
                #pragma unroll
                for (int rj = 0; rj < 2; ++rj) {
                    const int r = ptid + rj * 64, swz = r & 3;
                    const int tok = s_tok[r];
                    if (tok >= 0) {
                        const uint8_t* a_src = packed_a + static_cast<size_t>(tok) * H + (k64 << 6);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) b32_cp_async_16b_cg(&sm.pipe.A[a_stg][r][(c ^ swz) << 4], a_src + (c << 4));
                        const uint8_t* sfp = scale_flat + static_cast<size_t>(tok) * n_k32 + (k64 << 1);
                        sm.pipe.SFA[a_stg][r][0] = B32_LDG(sfp + 0);
                        sm.pipe.SFA[a_stg][r][1] = B32_LDG(sfp + 1);
                    } else {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) b32_cp_async_16b_cg_zfill(&sm.pipe.A[a_stg][r][(c ^ swz) << 4], packed_a, 0);
                        sm.pipe.SFA[a_stg][r][0] = 127u; sm.pipe.SFA[a_stg][r][1] = 127u;
                    }
                }
                b32_cp_async_commit();
            };

            stage_a(0, 0);
            const int nb = n16_base + pwarp * 4, n8_0 = pwarp * 8;
            auto run_p2 = [&](auto rate_tag) {
                constexpr int R = decltype(rate_tag)::value;
                constexpr int kSb = kRateB[R] * 32;
                const uint32_t p0_n0 = b32_pin_r(kPal0LoN0, lane);
                const uint32_t p1_n0 = b32_pin_r(kPal1LoN0, lane);
                const uint32_t p0_n4 = b32_pin_r(kPal0LoN4, lane);
                const uint32_t p1_n4 = b32_pin_r(kPal1LoN4, lane);
                int a_cur = 0;
                if constexpr (R == kRateDual2) {
                    int step = 0;
                    #pragma unroll 1
                    for (int k128 = 0; k128 < n_k128; ++k128) {
                        const uint8_t* p0 = w1_codes + e_off + (static_cast<int64_t>(nb + 0) * n_k128 + k128) * kSb;
                        const uint8_t* p1 = w1_codes + e_off + (static_cast<int64_t>(nb + 1) * n_k128 + k128) * kSb;
                        const uint8_t* p2 = w1_codes + e_off + (static_cast<int64_t>(nb + 2) * n_k128 + k128) * kSb;
                        const uint8_t* p3 = w1_codes + e_off + (static_cast<int64_t>(nb + 3) * n_k128 + k128) * kSb;
                        const uint4 h0 = B32_LDCS(reinterpret_cast<const uint4*>(p0) + lane);
                        const uint4 h1 = B32_LDCS(reinterpret_cast<const uint4*>(p1) + lane);
                        const uint4 h2 = B32_LDCS(reinterpret_cast<const uint4*>(p2) + lane);
                        const uint4 h3 = B32_LDCS(reinterpret_cast<const uint4*>(p3) + lane);
                        const uint4 l0 = B32_LDCS(reinterpret_cast<const uint4*>(p0 + 512) + lane);
                        const uint4 l1 = B32_LDCS(reinterpret_cast<const uint4*>(p1 + 512) + lane);
                        const uint4 l2 = B32_LDCS(reinterpret_cast<const uint4*>(p2 + 512) + lane);
                        const uint4 l3 = B32_LDCS(reinterpret_cast<const uint4*>(p3 + 512) + lane);
                        auto emit_r1 = [&](int dst_stg, int kh, const uint4& q0, const uint4& q1, const uint4& q2, const uint4& q3) {
                            auto w_pair = [&](const uint4& q, int sub, uint32_t& w0, uint32_t& w1) {
                                if (kh == 0) {
                                    w0 = (sub == 0) ? q.x : b32_shf_r(q.x, q.y, 16u);
                                    w1 = (sub == 0) ? q.z : b32_shf_r(q.z, q.w, 16u);
                                } else {
                                    w0 = (sub == 0) ? q.y : b32_shf_r(q.y, q.x, 16u);
                                    w1 = (sub == 0) ? q.w : b32_shf_r(q.w, q.z, 16u);
                                }
                            };
                            #pragma unroll
                            for (int ksub = 0; ksub < 2; ++ksub) {
                                uint32_t a, b;
                                w_pair(q0, ksub, a, b);
                                sm.pipe.B[dst_stg][ksub][n8_0 + 0][lane] = bvt32_unpack_presplit_pinned_r<1>(a, p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B[dst_stg][ksub][n8_0 + 1][lane] = bvt32_unpack_presplit_pinned_r<1>(b, p0_n0, p1_n0, p0_n4, p1_n4);
                                w_pair(q1, ksub, a, b);
                                sm.pipe.B[dst_stg][ksub][n8_0 + 2][lane] = bvt32_unpack_presplit_pinned_r<1>(a, p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B[dst_stg][ksub][n8_0 + 3][lane] = bvt32_unpack_presplit_pinned_r<1>(b, p0_n0, p1_n0, p0_n4, p1_n4);
                                w_pair(q2, ksub, a, b);
                                sm.pipe.B[dst_stg][ksub][n8_0 + 4][lane] = bvt32_unpack_presplit_pinned_r<1>(a, p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B[dst_stg][ksub][n8_0 + 5][lane] = bvt32_unpack_presplit_pinned_r<1>(b, p0_n0, p1_n0, p0_n4, p1_n4);
                                w_pair(q3, ksub, a, b);
                                sm.pipe.B[dst_stg][ksub][n8_0 + 6][lane] = bvt32_unpack_presplit_pinned_r<1>(a, p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B[dst_stg][ksub][n8_0 + 7][lane] = bvt32_unpack_presplit_pinned_r<1>(b, p0_n0, p1_n0, p0_n4, p1_n4);
                            }
                        };
                        #pragma unroll
                        for (int kh = 0; kh < 2; ++kh) {
                            const int k64 = (k128 << 1) + kh;
                            const int a_nxt = (a_cur == 2) ? 0 : (a_cur + 1);
                            if (step >= 2) b32_bar_sync<3, 192>();
                            if (k64 + 1 < n_k64) stage_a(a_nxt, k64 + 1);
                            emit_r1(0, kh, h0, h1, h2, h3);
                            if (k64 + 1 < n_k64) b32_cp_async_wait<1>();
                            else                 b32_cp_async_wait<0>();
                            b32_bar_arrive<1, 192>();
                            ++step;

                            if (step >= 2) b32_bar_sync<4, 192>();
                            emit_r1(1, kh, l0, l1, l2, l3);
                            b32_bar_arrive<2, 192>();
                            ++step;
                            a_cur = a_nxt;
                        }
                    }
                } else {
                    #pragma unroll 1
                    for (int k128 = 0; k128 < n_k128; ++k128) {
                        uint32_t c0_0[4], c0_1[4], c1_0[4], c1_1[4], c2_0[4], c2_1[4], c3_0[4], c3_1[4];
                        bvt32_load_lane_r<R>(w1_codes + e_off + (static_cast<int64_t>(nb + 0) * n_k128 + k128) * kSb, lane, c0_0, c0_1);
                        bvt32_load_lane_r<R>(w1_codes + e_off + (static_cast<int64_t>(nb + 1) * n_k128 + k128) * kSb, lane, c1_0, c1_1);
                        bvt32_load_lane_r<R>(w1_codes + e_off + (static_cast<int64_t>(nb + 2) * n_k128 + k128) * kSb, lane, c2_0, c2_1);
                        bvt32_load_lane_r<R>(w1_codes + e_off + (static_cast<int64_t>(nb + 3) * n_k128 + k128) * kSb, lane, c3_0, c3_1);
                        #pragma unroll
                        for (int kh = 0; kh < 2; ++kh) {
                            const int k64 = (k128 << 1) + kh, stg = kh;
                            const int a_nxt = (a_cur == 2) ? 0 : (a_cur + 1);
                            if (k64 >= 2) {
                                if (stg == 0) b32_bar_sync<3, 192>();
                                else          b32_bar_sync<4, 192>();
                            }
                            if (k64 + 1 < n_k64) stage_a(a_nxt, k64 + 1);
                            #pragma unroll
                            for (int ksub = 0; ksub < 2; ++ksub) {
                                const int ks = kh * 2 + ksub;
                                sm.pipe.B[stg][ksub][n8_0 + 0][lane] = bvt32_unpack_presplit_pinned_r<R>(c0_0[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B[stg][ksub][n8_0 + 1][lane] = bvt32_unpack_presplit_pinned_r<R>(c0_1[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B[stg][ksub][n8_0 + 2][lane] = bvt32_unpack_presplit_pinned_r<R>(c1_0[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B[stg][ksub][n8_0 + 3][lane] = bvt32_unpack_presplit_pinned_r<R>(c1_1[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B[stg][ksub][n8_0 + 4][lane] = bvt32_unpack_presplit_pinned_r<R>(c2_0[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B[stg][ksub][n8_0 + 5][lane] = bvt32_unpack_presplit_pinned_r<R>(c2_1[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B[stg][ksub][n8_0 + 6][lane] = bvt32_unpack_presplit_pinned_r<R>(c3_0[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                sm.pipe.B[stg][ksub][n8_0 + 7][lane] = bvt32_unpack_presplit_pinned_r<R>(c3_1[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                            }
                            if (k64 + 1 < n_k64) b32_cp_async_wait<1>();
                            else                 b32_cp_async_wait<0>();
                            if (stg == 0) b32_bar_arrive<1, 192>();
                            else          b32_bar_arrive<2, 192>();
                            a_cur = a_nxt;
                        }
                    }
                }
            };
            switch (rate) {
                case 0: run_p2(std::integral_constant<int, 0>{}); break;
                case 2: run_p2(std::integral_constant<int, 2>{}); break;
                case 3: run_p2(std::integral_constant<int, 3>{}); break;
                case 4: run_p2(std::integral_constant<int, 4>{}); break;
                case 5: run_p2(std::integral_constant<int, 5>{}); break;
                case 6: run_p2(std::integral_constant<int, 6>{}); break;
                case 7: run_p2(std::integral_constant<int, 7>{}); break;
                case 8: run_p2(std::integral_constant<int, 8>{}); break;
                default: run_p2(std::integral_constant<int, 1>{}); break;
            }
            b32_bar_arrive<5, 192>();
        } else {
            float acc[8][4][4];
            const int n8_base = warp * 4, sfa_off = g_id + ((lane & 1) << 3);
            const uint8_t* sfb_e = (w1_sfb_delta != nullptr) ? (w1_sfb_delta + static_cast<size_t>(s_meta[4]) * e_d2_stride) : nullptr;
            const int w_n16_0 = s_meta[3] * 8 + warp * 2;
            const int n_steps = is_dual ? (n_k64 << 1) : n_k64;
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;

            int a_cur = 0;
            uint32_t sfb4_cur = b32_load_sfb4_n32(sfb_e, w_n16_0, 0, n_k128, g_id, t_id);
            auto do_ksub_r2 = [&](int stg, auto ksub_tag, auto bid_tag, uint32_t sf) {
                constexpr int KSUB = decltype(ksub_tag)::value;
                constexpr int BID  = decltype(bid_tag)::value;
                const int c0_base = KSUB << 1;
                uint32_t b0[4], b1[4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) b32_presplit_to_qmma(sm.pipe.B[stg][KSUB][n8_base + ni][lane], b0[ni], b1[ni]);
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    const int mr = mi * 16, ld_row = mr + ld_r_loc;
                    uint32_t a0, a1, a2, a3;
                    b32_ldmatrix_x4(a0, a1, a2, a3, &sm.pipe.A[a_cur][ld_row][((c0_base + ld_c_hi) ^ (ld_row & 3)) << 4]);
                    const uint32_t sfa = static_cast<uint32_t>(sm.pipe.SFA[a_cur][mr + sfa_off][KSUB]);
                    b32_mma_4x_sfb<BID>(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3],
                        a0, a1, a2, a3, b0[0], b1[0], b0[1], b1[1], b0[2], b1[2], b0[3], b1[3], sfa, sf);
                    b32_warp_sched_fence();
                }
            };
            if (!is_dual) {
                #pragma unroll 1
                for (int k128 = 0; k128 < n_k128; ++k128) {
                    const uint32_t sfb4_nxt = (k128 + 1 < n_k128) ? b32_load_sfb4_n32(sfb_e, w_n16_0, k128 + 1, n_k128, g_id, t_id) : 0x7F7F7F7Fu;
                    b32_bar_sync<1, 192>();
                    do_ksub_r2(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, sfb4_cur);
                    do_ksub_r2(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, sfb4_cur);
                    if ((k128 << 1) + 2 < n_k64) b32_bar_arrive<3, 192>();
                    a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                    b32_bar_sync<2, 192>();
                    do_ksub_r2(1, std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, sfb4_cur);
                    do_ksub_r2(1, std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, sfb4_cur);
                    if ((k128 << 1) + 3 < n_k64) b32_bar_arrive<4, 192>();
                    a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                    sfb4_cur = sfb4_nxt;
                }
            } else {
                int step = 0;
                #pragma unroll 1
                for (int k128 = 0; k128 < n_k128; ++k128) {
                    const uint32_t sfb4_nxt = (k128 + 1 < n_k128) ? b32_load_sfb4_n32(sfb_e, w_n16_0, k128 + 1, n_k128, g_id, t_id) : 0x7F7F7F7Fu;
                    const uint32_t sfb4_lo  = sfb4_cur - 0x02020202u;
                    b32_bar_sync<1, 192>();
                    do_ksub_r2(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, sfb4_cur);
                    do_ksub_r2(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, sfb4_cur);
                    if (step + 2 < n_steps) b32_bar_arrive<3, 192>();
                    ++step;
                    b32_bar_sync<2, 192>();
                    do_ksub_r2(1, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, sfb4_lo);
                    do_ksub_r2(1, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, sfb4_lo);
                    if (step + 2 < n_steps) b32_bar_arrive<4, 192>();
                    ++step;
                    a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                    b32_bar_sync<1, 192>();
                    do_ksub_r2(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, sfb4_cur);
                    do_ksub_r2(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, sfb4_cur);
                    if (step + 2 < n_steps) b32_bar_arrive<3, 192>();
                    ++step;
                    b32_bar_sync<2, 192>();
                    do_ksub_r2(1, std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, sfb4_lo);
                    do_ksub_r2(1, std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, sfb4_lo);
                    if (step + 2 < n_steps) b32_bar_arrive<4, 192>();
                    ++step;
                    a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                    sfb4_cur = sfb4_nxt;
                }
            }
            b32_bar_sync<5, 192>();

            const size_t rs_base = static_cast<size_t>(s_meta[4]) * I + (s_meta[3] << 7);
            const int cb = warp * 32 + t_id * 2;
            float rs0[4], rs1[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                rs0[ni] = __half2float(B32_LDG(w1_row_scale + rs_base + cb + ni * 8 + 0));
                rs1[ni] = __half2float(B32_LDG(w1_row_scale + rs_base + cb + ni * 8 + 1));
            }
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                const int r0 = mi * 16 + g_id, r1 = r0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    *reinterpret_cast<half2*>(&sm.epi[r0][cb + ni * 8]) = __floats2half2_rn(
                        b32_clamped_relu2(acc[mi][ni][0] * rs0[ni]), b32_clamped_relu2(acc[mi][ni][1] * rs1[ni]));
                    *reinterpret_cast<half2*>(&sm.epi[r1][cb + ni * 8]) = __floats2half2_rn(
                        b32_clamped_relu2(acc[mi][ni][2] * rs0[ni]), b32_clamped_relu2(acc[mi][ni][3] * rs1[ni]));
                }
            }
        }
        __syncthreads();

        const int ep_tcnt = s_meta[2], ep_toff = s_meta[1], ep_n128 = s_meta[3];
        for (int rr = warp; rr < ep_tcnt; rr += 6) {
            const size_t srow = static_cast<size_t>(ep_toff + rr);
            const int col = lane << 2;
            const uint2 raw = *reinterpret_cast<const uint2*>(&sm.epi[rr][col]);
            const half2* h2p = reinterpret_cast<const half2*>(&raw);
            float2 f01 = __half22float2(h2p[0]), f23 = __half22float2(h2p[1]);
            float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
            if (apply_h128) b32_had128_warp4(v0, v1, v2, v3, lane);
            b32_k32_perm_warp4(v0, v1, v2, v3, lane);
            float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));
            uint8_t ue = 127u; float inv_s = 1.0f;
            b32_pow2_ceil_ue8m0(bmax, ue, inv_s);
            *reinterpret_cast<uint32_t*>(d_inter_a + srow * I + (ep_n128 << 7) + col) =
                b32_f32x4_to_e4m3x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s);
            if ((lane & 7) == 0) d_inter_sf[srow * (I >> 5) + (ep_n128 << 2) + (lane >> 3)] = ue;
        }
        __syncthreads();
    }
    B32_PDL_LAUNCH();
}

template <int OUT_FP16, bool USE_D2 = true>
B32_GLOBAL B32_LB(192, 2) void k_bvt32_ws_fc2_m128(
    const uint8_t* __restrict__ w2_codes,
    const int64_t* __restrict__ w2_offs,
    const uint8_t* __restrict__ w2_rates,
    const half* __restrict__ w2_row_scale,
    const uint8_t* __restrict__ w2_sfb_delta,
    const uint8_t* __restrict__ d_inter_a,
    const uint8_t* __restrict__ d_inter_sf,
    const int32_t* __restrict__ d_sorted_route,
    const int32_t* __restrict__ d_tile_eid,
    const int32_t* __restrict__ d_tile_off,
    const int32_t* __restrict__ d_tile_cnt,
    const int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_work_ctr,
    void* __restrict__ routes_out,
    int H, int I
) {
    B32_PDL_WAIT();
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g_id = lane >> 2, t_id = lane & 3;
    const int ld_r_loc = lane & 15, ld_c_hi = lane >> 4;

    union FC2Union {
        struct {
            uint8_t  A[3][128][64];
            uint8_t  SFA[3][128][2];
            uint32_t B[2][2][16][32];
        } pipe;
        half  epi_h[64][128];
        float epi_f[32][128];
    };
    alignas(16) B32_SHMEM FC2Union sm;
    B32_SHMEM int32_t s_route[128];
    B32_SHMEM int32_t s_meta[7];
    B32_SHMEM int64_t s_eoff[1];

    if (tid == 0) s_meta[6] = B32_LDG(d_num_tiles) * (H >> 7);
    __syncthreads();
    const int n_k32 = I >> 5, n_k64 = I >> 6, n_k128 = I >> 7;
    const size_t e_d2_stride = static_cast<size_t>(H >> 4) * n_k128 * 16;

    while (true) {
        if (tid == 0) {
            int tk = atomicAdd(d_work_ctr, 1);
            s_meta[0] = tk;
            if (tk < s_meta[6]) {
                int nn = H >> 7;
                int ti = tk / nn;
                int e  = B32_LDG(d_tile_eid + ti);
                s_meta[3] = tk - ti * nn;
                s_meta[1] = B32_LDG(d_tile_off + ti);
                s_meta[2] = B32_LDG(d_tile_cnt + ti);
                s_meta[4] = e;
                s_meta[5] = static_cast<int>(B32_LDG(w2_rates + e));
                s_eoff[0] = B32_LDG(w2_offs + e);
            }
        }
        __syncthreads();
        if (s_meta[0] >= s_meta[6]) break;

        const bool is_m64 = (s_meta[2] <= 64);
        const bool is_dual = (s_meta[5] == kRateDual2);
        if (tid < 128) {
            const int tc = s_meta[2], to = s_meta[1];
            s_route[tid] = (tid < tc) ? B32_LDG(d_sorted_route + to + tid) : -1;
        }
        __syncthreads();

        if (is_m64) {
            if (warp >= 2) {
                const int ptid = tid - 64, pwarp = warp - 2;
                const int rate = s_meta[5], t_off_loc = s_meta[1], t_cnt_loc = s_meta[2];
                const int64_t e_off = s_eoff[0];
                const int n16_base = s_meta[3] * 8;

                auto stage_a_m64 = [&](int a_stg, int k64) {
                    const int r = ptid >> 1, c_h = (ptid & 1) << 1, swz = r & 3;
                    if (r < t_cnt_loc) {
                        const uint8_t* a_src = d_inter_a + static_cast<size_t>(t_off_loc + r) * I + (k64 << 6);
                        b32_cp_async_16b_cg(&sm.pipe.A[a_stg][r][((c_h + 0) ^ swz) << 4], a_src + ((c_h + 0) << 4));
                        b32_cp_async_16b_cg(&sm.pipe.A[a_stg][r][((c_h + 1) ^ swz) << 4], a_src + ((c_h + 1) << 4));
                        if ((ptid & 1) == 0) {
                            const uint8_t* sfp = d_inter_sf + static_cast<size_t>(t_off_loc + r) * n_k32 + (k64 << 1);
                            sm.pipe.SFA[a_stg][r][0] = B32_LDG(sfp + 0);
                            sm.pipe.SFA[a_stg][r][1] = B32_LDG(sfp + 1);
                        }
                    } else {
                        b32_cp_async_16b_cg_zfill(&sm.pipe.A[a_stg][r][((c_h + 0) ^ swz) << 4], d_inter_a, 0);
                        b32_cp_async_16b_cg_zfill(&sm.pipe.A[a_stg][r][((c_h + 1) ^ swz) << 4], d_inter_a, 0);
                        if ((ptid & 1) == 0) { sm.pipe.SFA[a_stg][r][0] = 127u; sm.pipe.SFA[a_stg][r][1] = 127u; }
                    }
                    b32_cp_async_commit();
                };

                stage_a_m64(0, 0);
                const int nb = n16_base + pwarp * 2, n8_0 = pwarp * 4;

                auto run_p4 = [&](auto rate_tag) {
                    constexpr int R = decltype(rate_tag)::value;
                    constexpr int kSb = kRateB[R] * 32;
                    const uint32_t p0_n0 = b32_pin_r(kPal0LoN0, lane);
                    const uint32_t p1_n0 = b32_pin_r(kPal1LoN0, lane);
                    const uint32_t p0_n4 = b32_pin_r(kPal0LoN4, lane);
                    const uint32_t p1_n4 = b32_pin_r(kPal1LoN4, lane);
                    int a_cur = 0;
                    if constexpr (R == kRateDual2) {
                        int step = 0;
                        #pragma unroll 1
                        for (int k128 = 0; k128 < n_k128; ++k128) {
                            const uint8_t* p0 = w2_codes + e_off + (static_cast<int64_t>(nb + 0) * n_k128 + k128) * kSb;
                            const uint8_t* p1 = w2_codes + e_off + (static_cast<int64_t>(nb + 1) * n_k128 + k128) * kSb;
                            const uint4 h0 = B32_LDCS(reinterpret_cast<const uint4*>(p0) + lane);
                            const uint4 h1 = B32_LDCS(reinterpret_cast<const uint4*>(p1) + lane);
                            const uint4 l0 = B32_LDCS(reinterpret_cast<const uint4*>(p0 + 512) + lane);
                            const uint4 l1 = B32_LDCS(reinterpret_cast<const uint4*>(p1 + 512) + lane);
                            auto emit_r1 = [&](int dst_stg, int kh, const uint4& q0, const uint4& q1) {
                                auto w_pair = [&](const uint4& q, int sub, uint32_t& w0, uint32_t& w1) {
                                    if (kh == 0) {
                                        w0 = (sub == 0) ? q.x : b32_shf_r(q.x, q.y, 16u);
                                        w1 = (sub == 0) ? q.z : b32_shf_r(q.z, q.w, 16u);
                                    } else {
                                        w0 = (sub == 0) ? q.y : b32_shf_r(q.y, q.x, 16u);
                                        w1 = (sub == 0) ? q.w : b32_shf_r(q.w, q.z, 16u);
                                    }
                                };
                                #pragma unroll
                                for (int ksub = 0; ksub < 2; ++ksub) {
                                    uint32_t a, b;
                                    w_pair(q0, ksub, a, b);
                                    sm.pipe.B[dst_stg][ksub][n8_0 + 0][lane] = bvt32_unpack_presplit_pinned_r<1>(a, p0_n0, p1_n0, p0_n4, p1_n4);
                                    sm.pipe.B[dst_stg][ksub][n8_0 + 1][lane] = bvt32_unpack_presplit_pinned_r<1>(b, p0_n0, p1_n0, p0_n4, p1_n4);
                                    w_pair(q1, ksub, a, b);
                                    sm.pipe.B[dst_stg][ksub][n8_0 + 2][lane] = bvt32_unpack_presplit_pinned_r<1>(a, p0_n0, p1_n0, p0_n4, p1_n4);
                                    sm.pipe.B[dst_stg][ksub][n8_0 + 3][lane] = bvt32_unpack_presplit_pinned_r<1>(b, p0_n0, p1_n0, p0_n4, p1_n4);
                                }
                            };
                            #pragma unroll
                            for (int kh = 0; kh < 2; ++kh) {
                                const int k64 = (k128 << 1) + kh;
                                const int a_nxt = (a_cur == 2) ? 0 : (a_cur + 1);
                                if (step >= 2) b32_bar_sync<3, 192>();
                                if (k64 + 1 < n_k64) stage_a_m64(a_nxt, k64 + 1);
                                emit_r1(0, kh, h0, h1);
                                if (k64 + 1 < n_k64) b32_cp_async_wait<1>();
                                else                 b32_cp_async_wait<0>();
                                b32_bar_arrive<1, 192>();
                                ++step;

                                if (step >= 2) b32_bar_sync<4, 192>();
                                emit_r1(1, kh, l0, l1);
                                b32_bar_arrive<2, 192>();
                                ++step;
                                a_cur = a_nxt;
                            }
                        }
                    } else {
                        #pragma unroll 1
                        for (int k128 = 0; k128 < n_k128; ++k128) {
                            uint32_t c0_0[4], c0_1[4], c1_0[4], c1_1[4];
                            bvt32_load_lane_r<R>(w2_codes + e_off + (static_cast<int64_t>(nb + 0) * n_k128 + k128) * kSb, lane, c0_0, c0_1);
                            bvt32_load_lane_r<R>(w2_codes + e_off + (static_cast<int64_t>(nb + 1) * n_k128 + k128) * kSb, lane, c1_0, c1_1);
                            #pragma unroll
                            for (int kh = 0; kh < 2; ++kh) {
                                const int k64 = (k128 << 1) + kh, stg = kh;
                                const int a_nxt = (a_cur == 2) ? 0 : (a_cur + 1);
                                if (k64 >= 2) {
                                    if (stg == 0) b32_bar_sync<3, 192>();
                                    else          b32_bar_sync<4, 192>();
                                }
                                if (k64 + 1 < n_k64) stage_a_m64(a_nxt, k64 + 1);
                                #pragma unroll
                                for (int ksub = 0; ksub < 2; ++ksub) {
                                    const int ks = kh * 2 + ksub;
                                    sm.pipe.B[stg][ksub][n8_0 + 0][lane] = bvt32_unpack_presplit_pinned_r<R>(c0_0[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                    sm.pipe.B[stg][ksub][n8_0 + 1][lane] = bvt32_unpack_presplit_pinned_r<R>(c0_1[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                    sm.pipe.B[stg][ksub][n8_0 + 2][lane] = bvt32_unpack_presplit_pinned_r<R>(c1_0[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                    sm.pipe.B[stg][ksub][n8_0 + 3][lane] = bvt32_unpack_presplit_pinned_r<R>(c1_1[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                }
                                if (k64 + 1 < n_k64) b32_cp_async_wait<1>();
                                else                 b32_cp_async_wait<0>();
                                if (stg == 0) b32_bar_arrive<1, 192>();
                                else          b32_bar_arrive<2, 192>();
                                a_cur = a_nxt;
                            }
                        }
                    }
                };

                switch (rate) {
                    case 0: run_p4(std::integral_constant<int, 0>{}); break;
                    case 2: run_p4(std::integral_constant<int, 2>{}); break;
                    case 3: run_p4(std::integral_constant<int, 3>{}); break;
                    case 4: run_p4(std::integral_constant<int, 4>{}); break;
                    case 5: run_p4(std::integral_constant<int, 5>{}); break;
                    case 6: run_p4(std::integral_constant<int, 6>{}); break;
                    case 7: run_p4(std::integral_constant<int, 7>{}); break;
                    case 8: run_p4(std::integral_constant<int, 8>{}); break;
                    default: run_p4(std::integral_constant<int, 1>{}); break;
                }
                b32_bar_arrive<5, 192>();
                const int ep_tcnt = s_meta[2], ep_n128 = s_meta[3];
                if constexpr (OUT_FP16 == 1) {
                    b32_bar_sync<6, 192>();
                    for (int rr = warp; rr < ep_tcnt; rr += 6) {
                        const int rt = s_route[rr];
                        *reinterpret_cast<uint2*>(reinterpret_cast<half*>(routes_out) + static_cast<size_t>(rt) * H + (ep_n128 << 7) + (lane << 2)) =
                            *reinterpret_cast<const uint2*>(&sm.epi_h[rr][lane << 2]);
                    }
                } else {
                    #pragma unroll
                    for (int ch = 0; ch < 2; ++ch) {
                        if (ch > 0) b32_bar_arrive<5, 192>();
                        b32_bar_sync<6, 192>();
                        const int base_r = ch * 32, lim = (ep_tcnt - base_r < 32) ? (ep_tcnt - base_r) : 32;
                        for (int rr = warp; rr < lim; rr += 6) {
                            const int rt = s_route[base_r + rr];
                            float* dst = reinterpret_cast<float*>(routes_out) + static_cast<size_t>(rt) * H + (ep_n128 << 7) + (lane << 2);
                            *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(&sm.epi_f[rr][lane << 2]);
                        }
                    }
                }
            } else {
                float acc[8][4][4];
                const int n8_base = warp * 8, sfa_off = g_id + ((lane & 1) << 3);
                const uint8_t* sfb_e = USE_D2 ? (w2_sfb_delta + static_cast<size_t>(s_meta[4]) * e_d2_stride) : nullptr;
                const int w_n16_a = s_meta[3] * 8 + warp * 4;
                const int w_n16_b = w_n16_a + 2;
                const int n_steps = is_dual ? (n_k64 << 1) : n_k64;
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni)
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;

                int a_cur = 0;
                auto do_ksub_fc2_m64 = [&](int stg, auto ksub_tag, auto bid_tag, uint32_t sfa_b, uint32_t sfb_b) {
                    constexpr int KSUB = decltype(ksub_tag)::value;
                    constexpr int BID  = decltype(bid_tag)::value;
                    const int c0_base = KSUB << 1;
                    uint32_t b0[4], b1[4];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) b32_presplit_to_qmma(sm.pipe.B[stg][KSUB][n8_base + ni][lane], b0[ni], b1[ni]);
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int mr = mi * 16, ld_row = mr + ld_r_loc;
                        uint32_t a0, a1, a2, a3;
                        b32_ldmatrix_x4(a0, a1, a2, a3, &sm.pipe.A[a_cur][ld_row][((c0_base + ld_c_hi) ^ (ld_row & 3)) << 4]);
                        const uint32_t sfa = static_cast<uint32_t>(sm.pipe.SFA[a_cur][mr + sfa_off][KSUB]);
                        b32_mma_4x_sfb<BID>(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3],
                            a0, a1, a2, a3, b0[0], b1[0], b0[1], b1[1], b0[2], b1[2], b0[3], b1[3], sfa, sfa_b);
                        b32_warp_sched_fence();
                    }
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) b32_presplit_to_qmma(sm.pipe.B[stg][KSUB][n8_base + 4 + ni][lane], b0[ni], b1[ni]);
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int mr = mi * 16, ld_row = mr + ld_r_loc;
                        uint32_t a0, a1, a2, a3;
                        b32_ldmatrix_x4(a0, a1, a2, a3, &sm.pipe.A[a_cur][ld_row][((c0_base + ld_c_hi) ^ (ld_row & 3)) << 4]);
                        const uint32_t sfa = static_cast<uint32_t>(sm.pipe.SFA[a_cur][mr + sfa_off][KSUB]);
                        b32_mma_4x_sfb<BID>(acc[mi + 4][0], acc[mi + 4][1], acc[mi + 4][2], acc[mi + 4][3],
                            a0, a1, a2, a3, b0[0], b1[0], b0[1], b1[1], b0[2], b1[2], b0[3], b1[3], sfa, sfb_b);
                        b32_warp_sched_fence();
                    }
                };
                if (!is_dual) {
                    #pragma unroll 1
                    for (int k128 = 0; k128 < n_k128; ++k128) {
                        const uint32_t sfb4_a = USE_D2 ? b32_load_sfb4_n32(sfb_e, w_n16_a, k128, n_k128, g_id, t_id) : 0x7F7F7F7Fu;
                        const uint32_t sfb4_b = USE_D2 ? b32_load_sfb4_n32(sfb_e, w_n16_b, k128, n_k128, g_id, t_id) : 0x7F7F7F7Fu;
                        b32_bar_sync<1, 192>();
                        do_ksub_fc2_m64(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, sfb4_a, sfb4_b);
                        do_ksub_fc2_m64(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, sfb4_a, sfb4_b);
                        if ((k128 << 1) + 2 < n_k64) b32_bar_arrive<3, 192>();
                        a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                        b32_bar_sync<2, 192>();
                        do_ksub_fc2_m64(1, std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, sfb4_a, sfb4_b);
                        do_ksub_fc2_m64(1, std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, sfb4_a, sfb4_b);
                        if ((k128 << 1) + 3 < n_k64) b32_bar_arrive<4, 192>();
                        a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                    }
                } else {
                    int step = 0;
                    #pragma unroll 1
                    for (int k128 = 0; k128 < n_k128; ++k128) {
                        const uint32_t sfb4_a = USE_D2 ? b32_load_sfb4_n32(sfb_e, w_n16_a, k128, n_k128, g_id, t_id) : 0x7F7F7F7Fu;
                        const uint32_t sfb4_b = USE_D2 ? b32_load_sfb4_n32(sfb_e, w_n16_b, k128, n_k128, g_id, t_id) : 0x7F7F7F7Fu;
                        const uint32_t sfa_l = sfb4_a - 0x02020202u, sfb_l = sfb4_b - 0x02020202u;
                        b32_bar_sync<1, 192>();
                        do_ksub_fc2_m64(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, sfb4_a, sfb4_b);
                        do_ksub_fc2_m64(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, sfb4_a, sfb4_b);
                        if (step + 2 < n_steps) b32_bar_arrive<3, 192>();
                        ++step;
                        b32_bar_sync<2, 192>();
                        do_ksub_fc2_m64(1, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, sfa_l, sfb_l);
                        do_ksub_fc2_m64(1, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, sfa_l, sfb_l);
                        if (step + 2 < n_steps) b32_bar_arrive<4, 192>();
                        ++step;
                        a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                        b32_bar_sync<1, 192>();
                        do_ksub_fc2_m64(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, sfb4_a, sfb4_b);
                        do_ksub_fc2_m64(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, sfb4_a, sfb4_b);
                        if (step + 2 < n_steps) b32_bar_arrive<3, 192>();
                        ++step;
                        b32_bar_sync<2, 192>();
                        do_ksub_fc2_m64(1, std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, sfa_l, sfb_l);
                        do_ksub_fc2_m64(1, std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, sfa_l, sfb_l);
                        if (step + 2 < n_steps) b32_bar_arrive<4, 192>();
                        ++step;
                        a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                    }
                }
                b32_bar_sync<5, 192>();

                const int ep_tcnt = s_meta[2], ep_n128 = s_meta[3];
                const size_t rs_base = static_cast<size_t>(s_meta[4]) * H + (ep_n128 << 7);
                const int cb = warp * 64 + t_id * 2;
                float rs_a0[4], rs_a1[4], rs_b0[4], rs_b1[4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    rs_a0[ni] = __half2float(B32_LDG(w2_row_scale + rs_base + cb + ni * 8 + 0));
                    rs_a1[ni] = __half2float(B32_LDG(w2_row_scale + rs_base + cb + ni * 8 + 1));
                    rs_b0[ni] = __half2float(B32_LDG(w2_row_scale + rs_base + cb + 32 + ni * 8 + 0));
                    rs_b1[ni] = __half2float(B32_LDG(w2_row_scale + rs_base + cb + 32 + ni * 8 + 1));
                }
                if constexpr (OUT_FP16 == 1) {
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int r0 = mi * 16 + g_id, r1 = r0 + 8;
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            *reinterpret_cast<half2*>(&sm.epi_h[r0][cb + ni * 8])      = __floats2half2_rn(acc[mi][ni][0] * rs_a0[ni], acc[mi][ni][1] * rs_a1[ni]);
                            *reinterpret_cast<half2*>(&sm.epi_h[r1][cb + ni * 8])      = __floats2half2_rn(acc[mi][ni][2] * rs_a0[ni], acc[mi][ni][3] * rs_a1[ni]);
                            *reinterpret_cast<half2*>(&sm.epi_h[r0][cb + 32 + ni * 8]) = __floats2half2_rn(acc[mi + 4][ni][0] * rs_b0[ni], acc[mi + 4][ni][1] * rs_b1[ni]);
                            *reinterpret_cast<half2*>(&sm.epi_h[r1][cb + 32 + ni * 8]) = __floats2half2_rn(acc[mi + 4][ni][2] * rs_b0[ni], acc[mi + 4][ni][3] * rs_b1[ni]);
                        }
                    }
                    b32_bar_arrive<6, 192>();
                    b32_bar_sync<7, 64>();
                    for (int rr = warp; rr < ep_tcnt; rr += 6) {
                        const int rt = s_route[rr];
                        *reinterpret_cast<uint2*>(reinterpret_cast<half*>(routes_out) + static_cast<size_t>(rt) * H + (ep_n128 << 7) + (lane << 2)) =
                            *reinterpret_cast<const uint2*>(&sm.epi_h[rr][lane << 2]);
                    }
                } else {
                    #pragma unroll
                    for (int ch = 0; ch < 2; ++ch) {
                        if (ch > 0) b32_bar_sync<5, 192>();
                        #pragma unroll
                        for (int mi_l = 0; mi_l < 2; ++mi_l) {
                            const int mi = ch * 2 + mi_l, r0 = mi_l * 16 + g_id, r1 = r0 + 8;
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                *reinterpret_cast<float2*>(&sm.epi_f[r0][cb + ni * 8])      = make_float2(acc[mi][ni][0] * rs_a0[ni], acc[mi][ni][1] * rs_a1[ni]);
                                *reinterpret_cast<float2*>(&sm.epi_f[r1][cb + ni * 8])      = make_float2(acc[mi][ni][2] * rs_a0[ni], acc[mi][ni][3] * rs_a1[ni]);
                                *reinterpret_cast<float2*>(&sm.epi_f[r0][cb + 32 + ni * 8]) = make_float2(acc[mi + 4][ni][0] * rs_b0[ni], acc[mi + 4][ni][1] * rs_b1[ni]);
                                *reinterpret_cast<float2*>(&sm.epi_f[r1][cb + 32 + ni * 8]) = make_float2(acc[mi + 4][ni][2] * rs_b0[ni], acc[mi + 4][ni][3] * rs_b1[ni]);
                            }
                        }
                        b32_bar_arrive<6, 192>();
                        b32_bar_sync<7, 64>();
                        const int base_r = ch * 32, lim = (ep_tcnt - base_r < 32) ? (ep_tcnt - base_r) : 32;
                        for (int rr = warp; rr < lim; rr += 6) {
                            const int rt = s_route[base_r + rr];
                            float* dst = reinterpret_cast<float*>(routes_out) + static_cast<size_t>(rt) * H + (ep_n128 << 7) + (lane << 2);
                            *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(&sm.epi_f[rr][lane << 2]);
                        }
                    }
                }
            }
        } else {
            if (warp >= 4) {
                const int ptid = tid - 128, pwarp = warp - 4;
                const int rate = s_meta[5], t_off_loc = s_meta[1], t_cnt_loc = s_meta[2];
                const int64_t e_off = s_eoff[0];
                const int n16_base = s_meta[3] * 8;

                auto stage_a_m128 = [&](int a_stg, int k64) {
                    #pragma unroll
                    for (int rj = 0; rj < 2; ++rj) {
                        const int r = ptid + rj * 64, swz = r & 3;
                        if (r < t_cnt_loc) {
                            const uint8_t* a_src = d_inter_a + static_cast<size_t>(t_off_loc + r) * I + (k64 << 6);
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) b32_cp_async_16b_cg(&sm.pipe.A[a_stg][r][(c ^ swz) << 4], a_src + (c << 4));
                            const uint8_t* sfp = d_inter_sf + static_cast<size_t>(t_off_loc + r) * n_k32 + (k64 << 1);
                            sm.pipe.SFA[a_stg][r][0] = B32_LDG(sfp + 0);
                            sm.pipe.SFA[a_stg][r][1] = B32_LDG(sfp + 1);
                        } else {
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) b32_cp_async_16b_cg_zfill(&sm.pipe.A[a_stg][r][(c ^ swz) << 4], d_inter_a, 0);
                            sm.pipe.SFA[a_stg][r][0] = 127u; sm.pipe.SFA[a_stg][r][1] = 127u;
                        }
                    }
                    b32_cp_async_commit();
                };

                stage_a_m128(0, 0);
                const int nb = n16_base + pwarp * 4, n8_0 = pwarp * 8;

                auto run_p2 = [&](auto rate_tag) {
                    constexpr int R = decltype(rate_tag)::value;
                    constexpr int kSb = kRateB[R] * 32;
                    const uint32_t p0_n0 = b32_pin_r(kPal0LoN0, lane);
                    const uint32_t p1_n0 = b32_pin_r(kPal1LoN0, lane);
                    const uint32_t p0_n4 = b32_pin_r(kPal0LoN4, lane);
                    const uint32_t p1_n4 = b32_pin_r(kPal1LoN4, lane);
                    int a_cur = 0;
                    if constexpr (R == kRateDual2) {
                        int step = 0;
                        #pragma unroll 1
                        for (int k128 = 0; k128 < n_k128; ++k128) {
                            const uint8_t* p0 = w2_codes + e_off + (static_cast<int64_t>(nb + 0) * n_k128 + k128) * kSb;
                            const uint8_t* p1 = w2_codes + e_off + (static_cast<int64_t>(nb + 1) * n_k128 + k128) * kSb;
                            const uint8_t* p2 = w2_codes + e_off + (static_cast<int64_t>(nb + 2) * n_k128 + k128) * kSb;
                            const uint8_t* p3 = w2_codes + e_off + (static_cast<int64_t>(nb + 3) * n_k128 + k128) * kSb;
                            const uint4 h0 = B32_LDCS(reinterpret_cast<const uint4*>(p0) + lane);
                            const uint4 h1 = B32_LDCS(reinterpret_cast<const uint4*>(p1) + lane);
                            const uint4 h2 = B32_LDCS(reinterpret_cast<const uint4*>(p2) + lane);
                            const uint4 h3 = B32_LDCS(reinterpret_cast<const uint4*>(p3) + lane);
                            const uint4 l0 = B32_LDCS(reinterpret_cast<const uint4*>(p0 + 512) + lane);
                            const uint4 l1 = B32_LDCS(reinterpret_cast<const uint4*>(p1 + 512) + lane);
                            const uint4 l2 = B32_LDCS(reinterpret_cast<const uint4*>(p2 + 512) + lane);
                            const uint4 l3 = B32_LDCS(reinterpret_cast<const uint4*>(p3 + 512) + lane);
                            auto emit_r1 = [&](int dst_stg, int kh, const uint4& q0, const uint4& q1, const uint4& q2, const uint4& q3) {
                                auto w_pair = [&](const uint4& q, int sub, uint32_t& w0, uint32_t& w1) {
                                    if (kh == 0) {
                                        w0 = (sub == 0) ? q.x : b32_shf_r(q.x, q.y, 16u);
                                        w1 = (sub == 0) ? q.z : b32_shf_r(q.z, q.w, 16u);
                                    } else {
                                        w0 = (sub == 0) ? q.y : b32_shf_r(q.y, q.x, 16u);
                                        w1 = (sub == 0) ? q.w : b32_shf_r(q.w, q.z, 16u);
                                    }
                                };
                                #pragma unroll
                                for (int ksub = 0; ksub < 2; ++ksub) {
                                    uint32_t a, b;
                                    w_pair(q0, ksub, a, b);
                                    sm.pipe.B[dst_stg][ksub][n8_0 + 0][lane] = bvt32_unpack_presplit_pinned_r<1>(a, p0_n0, p1_n0, p0_n4, p1_n4);
                                    sm.pipe.B[dst_stg][ksub][n8_0 + 1][lane] = bvt32_unpack_presplit_pinned_r<1>(b, p0_n0, p1_n0, p0_n4, p1_n4);
                                    w_pair(q1, ksub, a, b);
                                    sm.pipe.B[dst_stg][ksub][n8_0 + 2][lane] = bvt32_unpack_presplit_pinned_r<1>(a, p0_n0, p1_n0, p0_n4, p1_n4);
                                    sm.pipe.B[dst_stg][ksub][n8_0 + 3][lane] = bvt32_unpack_presplit_pinned_r<1>(b, p0_n0, p1_n0, p0_n4, p1_n4);
                                    w_pair(q2, ksub, a, b);
                                    sm.pipe.B[dst_stg][ksub][n8_0 + 4][lane] = bvt32_unpack_presplit_pinned_r<1>(a, p0_n0, p1_n0, p0_n4, p1_n4);
                                    sm.pipe.B[dst_stg][ksub][n8_0 + 5][lane] = bvt32_unpack_presplit_pinned_r<1>(b, p0_n0, p1_n0, p0_n4, p1_n4);
                                    w_pair(q3, ksub, a, b);
                                    sm.pipe.B[dst_stg][ksub][n8_0 + 6][lane] = bvt32_unpack_presplit_pinned_r<1>(a, p0_n0, p1_n0, p0_n4, p1_n4);
                                    sm.pipe.B[dst_stg][ksub][n8_0 + 7][lane] = bvt32_unpack_presplit_pinned_r<1>(b, p0_n0, p1_n0, p0_n4, p1_n4);
                                }
                            };
                            #pragma unroll
                            for (int kh = 0; kh < 2; ++kh) {
                                const int k64 = (k128 << 1) + kh;
                                const int a_nxt = (a_cur == 2) ? 0 : (a_cur + 1);
                                if (step >= 2) b32_bar_sync<3, 192>();
                                if (k64 + 1 < n_k64) stage_a_m128(a_nxt, k64 + 1);
                                emit_r1(0, kh, h0, h1, h2, h3);
                                if (k64 + 1 < n_k64) b32_cp_async_wait<1>();
                                else                 b32_cp_async_wait<0>();
                                b32_bar_arrive<1, 192>();
                                ++step;

                                if (step >= 2) b32_bar_sync<4, 192>();
                                emit_r1(1, kh, l0, l1, l2, l3);
                                b32_bar_arrive<2, 192>();
                                ++step;
                                a_cur = a_nxt;
                            }
                        }
                    } else {
                        #pragma unroll 1
                        for (int k128 = 0; k128 < n_k128; ++k128) {
                            uint32_t c0_0[4], c0_1[4], c1_0[4], c1_1[4], c2_0[4], c2_1[4], c3_0[4], c3_1[4];
                            bvt32_load_lane_r<R>(w2_codes + e_off + (static_cast<int64_t>(nb + 0) * n_k128 + k128) * kSb, lane, c0_0, c0_1);
                            bvt32_load_lane_r<R>(w2_codes + e_off + (static_cast<int64_t>(nb + 1) * n_k128 + k128) * kSb, lane, c1_0, c1_1);
                            bvt32_load_lane_r<R>(w2_codes + e_off + (static_cast<int64_t>(nb + 2) * n_k128 + k128) * kSb, lane, c2_0, c2_1);
                            bvt32_load_lane_r<R>(w2_codes + e_off + (static_cast<int64_t>(nb + 3) * n_k128 + k128) * kSb, lane, c3_0, c3_1);
                            #pragma unroll
                            for (int kh = 0; kh < 2; ++kh) {
                                const int k64 = (k128 << 1) + kh, stg = kh;
                                const int a_nxt = (a_cur == 2) ? 0 : (a_cur + 1);
                                if (k64 >= 2) {
                                    if (stg == 0) b32_bar_sync<3, 192>();
                                    else          b32_bar_sync<4, 192>();
                                }
                                if (k64 + 1 < n_k64) stage_a_m128(a_nxt, k64 + 1);
                                #pragma unroll
                                for (int ksub = 0; ksub < 2; ++ksub) {
                                    const int ks = kh * 2 + ksub;
                                    sm.pipe.B[stg][ksub][n8_0 + 0][lane] = bvt32_unpack_presplit_pinned_r<R>(c0_0[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                    sm.pipe.B[stg][ksub][n8_0 + 1][lane] = bvt32_unpack_presplit_pinned_r<R>(c0_1[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                    sm.pipe.B[stg][ksub][n8_0 + 2][lane] = bvt32_unpack_presplit_pinned_r<R>(c1_0[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                    sm.pipe.B[stg][ksub][n8_0 + 3][lane] = bvt32_unpack_presplit_pinned_r<R>(c1_1[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                    sm.pipe.B[stg][ksub][n8_0 + 4][lane] = bvt32_unpack_presplit_pinned_r<R>(c2_0[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                    sm.pipe.B[stg][ksub][n8_0 + 5][lane] = bvt32_unpack_presplit_pinned_r<R>(c2_1[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                    sm.pipe.B[stg][ksub][n8_0 + 6][lane] = bvt32_unpack_presplit_pinned_r<R>(c3_0[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                    sm.pipe.B[stg][ksub][n8_0 + 7][lane] = bvt32_unpack_presplit_pinned_r<R>(c3_1[ks], p0_n0, p1_n0, p0_n4, p1_n4);
                                }
                                if (k64 + 1 < n_k64) b32_cp_async_wait<1>();
                                else                 b32_cp_async_wait<0>();
                                if (stg == 0) b32_bar_arrive<1, 192>();
                                else          b32_bar_arrive<2, 192>();
                                a_cur = a_nxt;
                            }
                        }
                    }
                };

                switch (rate) {
                    case 0: run_p2(std::integral_constant<int, 0>{}); break;
                    case 2: run_p2(std::integral_constant<int, 2>{}); break;
                    case 3: run_p2(std::integral_constant<int, 3>{}); break;
                    case 4: run_p2(std::integral_constant<int, 4>{}); break;
                    case 5: run_p2(std::integral_constant<int, 5>{}); break;
                    case 6: run_p2(std::integral_constant<int, 6>{}); break;
                    case 7: run_p2(std::integral_constant<int, 7>{}); break;
                    case 8: run_p2(std::integral_constant<int, 8>{}); break;
                    default: run_p2(std::integral_constant<int, 1>{}); break;
                }
                b32_bar_arrive<5, 192>();
                const int ep_tcnt = s_meta[2], ep_n128 = s_meta[3];
                if constexpr (OUT_FP16 == 1) {
                    b32_bar_sync<6, 192>();
                    for (int rr = warp; rr < 64; rr += 6) {
                        const int rt = s_route[rr];
                        *reinterpret_cast<uint2*>(reinterpret_cast<half*>(routes_out) + static_cast<size_t>(rt) * H + (ep_n128 << 7) + (lane << 2)) =
                            *reinterpret_cast<const uint2*>(&sm.epi_h[rr][lane << 2]);
                    }
                    b32_bar_arrive<5, 192>();
                    b32_bar_sync<6, 192>();
                    const int cnt1 = ep_tcnt - 64;
                    for (int rr = warp; rr < cnt1; rr += 6) {
                        const int rt = s_route[64 + rr];
                        *reinterpret_cast<uint2*>(reinterpret_cast<half*>(routes_out) + static_cast<size_t>(rt) * H + (ep_n128 << 7) + (lane << 2)) =
                            *reinterpret_cast<const uint2*>(&sm.epi_h[rr][lane << 2]);
                    }
                } else {
                    #pragma unroll
                    for (int ch = 0; ch < 4; ++ch) {
                        if (ch > 0) b32_bar_arrive<5, 192>();
                        b32_bar_sync<6, 192>();
                        const int base_r = ch * 32, lim = (ep_tcnt - base_r < 32) ? (ep_tcnt - base_r) : 32;
                        for (int rr = warp; rr < lim; rr += 6) {
                            const int rt = s_route[base_r + rr];
                            float* dst = reinterpret_cast<float*>(routes_out) + static_cast<size_t>(rt) * H + (ep_n128 << 7) + (lane << 2);
                            *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(&sm.epi_f[rr][lane << 2]);
                        }
                    }
                }
            } else {
                float acc[8][4][4];
                const int n8_base = warp * 4, sfa_off = g_id + ((lane & 1) << 3);
                const uint8_t* sfb_e = USE_D2 ? (w2_sfb_delta + static_cast<size_t>(s_meta[4]) * e_d2_stride) : nullptr;
                const int w_n16_0 = s_meta[3] * 8 + warp * 2;
                const int n_steps = is_dual ? (n_k64 << 1) : n_k64;
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni)
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;

                int a_cur = 0;
                auto do_ksub_fc2_m128 = [&](int stg, auto ksub_tag, auto bid_tag, uint32_t sf) {
                    constexpr int KSUB = decltype(ksub_tag)::value;
                    constexpr int BID  = decltype(bid_tag)::value;
                    const int c0_base = KSUB << 1;
                    uint32_t b0[4], b1[4];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) b32_presplit_to_qmma(sm.pipe.B[stg][KSUB][n8_base + ni][lane], b0[ni], b1[ni]);
                    #pragma unroll
                    for (int mi = 0; mi < 8; ++mi) {
                        const int mr = mi * 16, ld_row = mr + ld_r_loc;
                        uint32_t a0, a1, a2, a3;
                        b32_ldmatrix_x4(a0, a1, a2, a3, &sm.pipe.A[a_cur][ld_row][((c0_base + ld_c_hi) ^ (ld_row & 3)) << 4]);
                        const uint32_t sfa = static_cast<uint32_t>(sm.pipe.SFA[a_cur][mr + sfa_off][KSUB]);
                        b32_mma_4x_sfb<BID>(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3],
                            a0, a1, a2, a3, b0[0], b1[0], b0[1], b1[1], b0[2], b1[2], b0[3], b1[3], sfa, sf);
                        b32_warp_sched_fence();
                    }
                };
                if (!is_dual) {
                    #pragma unroll 1
                    for (int k128 = 0; k128 < n_k128; ++k128) {
                        const uint32_t sfb4_cur = USE_D2 ? b32_load_sfb4_n32(sfb_e, w_n16_0, k128, n_k128, g_id, t_id) : 0x7F7F7F7Fu;
                        b32_bar_sync<1, 192>();
                        do_ksub_fc2_m128(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, sfb4_cur);
                        do_ksub_fc2_m128(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, sfb4_cur);
                        if ((k128 << 1) + 2 < n_k64) b32_bar_arrive<3, 192>();
                        a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                        b32_bar_sync<2, 192>();
                        do_ksub_fc2_m128(1, std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, sfb4_cur);
                        do_ksub_fc2_m128(1, std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, sfb4_cur);
                        if ((k128 << 1) + 3 < n_k64) b32_bar_arrive<4, 192>();
                        a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                    }
                } else {
                    int step = 0;
                    #pragma unroll 1
                    for (int k128 = 0; k128 < n_k128; ++k128) {
                        const uint32_t sfb4_cur = USE_D2 ? b32_load_sfb4_n32(sfb_e, w_n16_0, k128, n_k128, g_id, t_id) : 0x7F7F7F7Fu;
                        const uint32_t sfb4_lo  = sfb4_cur - 0x02020202u;
                        b32_bar_sync<1, 192>();
                        do_ksub_fc2_m128(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, sfb4_cur);
                        do_ksub_fc2_m128(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, sfb4_cur);
                        if (step + 2 < n_steps) b32_bar_arrive<3, 192>();
                        ++step;
                        b32_bar_sync<2, 192>();
                        do_ksub_fc2_m128(1, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, sfb4_lo);
                        do_ksub_fc2_m128(1, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, sfb4_lo);
                        if (step + 2 < n_steps) b32_bar_arrive<4, 192>();
                        ++step;
                        a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                        b32_bar_sync<1, 192>();
                        do_ksub_fc2_m128(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, sfb4_cur);
                        do_ksub_fc2_m128(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, sfb4_cur);
                        if (step + 2 < n_steps) b32_bar_arrive<3, 192>();
                        ++step;
                        b32_bar_sync<2, 192>();
                        do_ksub_fc2_m128(1, std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, sfb4_lo);
                        do_ksub_fc2_m128(1, std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, sfb4_lo);
                        if (step + 2 < n_steps) b32_bar_arrive<4, 192>();
                        ++step;
                        a_cur = (a_cur == 2) ? 0 : (a_cur + 1);
                    }
                }
                b32_bar_sync<5, 192>();

                const int ep_tcnt = s_meta[2], ep_n128 = s_meta[3];
                const size_t rs_base = static_cast<size_t>(s_meta[4]) * H + (ep_n128 << 7);
                const int cb = warp * 32 + t_id * 2;
                float rs0[4], rs1[4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    rs0[ni] = __half2float(B32_LDG(w2_row_scale + rs_base + cb + ni * 8 + 0));
                    rs1[ni] = __half2float(B32_LDG(w2_row_scale + rs_base + cb + ni * 8 + 1));
                }
                if constexpr (OUT_FP16 == 1) {
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int r0 = mi * 16 + g_id, r1 = r0 + 8;
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            *reinterpret_cast<half2*>(&sm.epi_h[r0][cb + ni * 8]) = __floats2half2_rn(acc[mi][ni][0] * rs0[ni], acc[mi][ni][1] * rs1[ni]);
                            *reinterpret_cast<half2*>(&sm.epi_h[r1][cb + ni * 8]) = __floats2half2_rn(acc[mi][ni][2] * rs0[ni], acc[mi][ni][3] * rs1[ni]);
                        }
                    }
                    b32_bar_arrive<6, 192>();
                    b32_bar_sync<7, 128>();
                    for (int rr = warp; rr < 64; rr += 6) {
                        const int rt = s_route[rr];
                        *reinterpret_cast<uint2*>(reinterpret_cast<half*>(routes_out) + static_cast<size_t>(rt) * H + (ep_n128 << 7) + (lane << 2)) =
                            *reinterpret_cast<const uint2*>(&sm.epi_h[rr][lane << 2]);
                    }
                    b32_bar_sync<5, 192>();
                    #pragma unroll
                    for (int mi = 4; mi < 8; ++mi) {
                        const int r0 = (mi - 4) * 16 + g_id, r1 = r0 + 8;
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            *reinterpret_cast<half2*>(&sm.epi_h[r0][cb + ni * 8]) = __floats2half2_rn(acc[mi][ni][0] * rs0[ni], acc[mi][ni][1] * rs1[ni]);
                            *reinterpret_cast<half2*>(&sm.epi_h[r1][cb + ni * 8]) = __floats2half2_rn(acc[mi][ni][2] * rs0[ni], acc[mi][ni][3] * rs1[ni]);
                        }
                    }
                    b32_bar_arrive<6, 192>();
                    b32_bar_sync<7, 128>();
                    const int cnt1 = ep_tcnt - 64;
                    for (int rr = warp; rr < cnt1; rr += 6) {
                        const int rt = s_route[64 + rr];
                        *reinterpret_cast<uint2*>(reinterpret_cast<half*>(routes_out) + static_cast<size_t>(rt) * H + (ep_n128 << 7) + (lane << 2)) =
                            *reinterpret_cast<const uint2*>(&sm.epi_h[rr][lane << 2]);
                    }
                } else {
                    #pragma unroll
                    for (int ch = 0; ch < 4; ++ch) {
                        if (ch > 0) b32_bar_sync<5, 192>();
                        #pragma unroll
                        for (int mi_l = 0; mi_l < 2; ++mi_l) {
                            const int mi = ch * 2 + mi_l, r0 = mi_l * 16 + g_id, r1 = r0 + 8;
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                *reinterpret_cast<float2*>(&sm.epi_f[r0][cb + ni * 8]) = make_float2(acc[mi][ni][0] * rs0[ni], acc[mi][ni][1] * rs1[ni]);
                                *reinterpret_cast<float2*>(&sm.epi_f[r1][cb + ni * 8]) = make_float2(acc[mi][ni][2] * rs0[ni], acc[mi][ni][3] * rs1[ni]);
                            }
                        }
                        b32_bar_arrive<6, 192>();
                        b32_bar_sync<7, 128>();
                        const int base_r = ch * 32, lim = (ep_tcnt - base_r < 32) ? (ep_tcnt - base_r) : 32;
                        for (int rr = warp; rr < lim; rr += 6) {
                            const int rt = s_route[base_r + rr];
                            float* dst = reinterpret_cast<float*>(routes_out) + static_cast<size_t>(rt) * H + (ep_n128 << 7) + (lane << 2);
                            *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(&sm.epi_f[rr][lane << 2]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    B32_PDL_LAUNCH();
}

// =============================================================================
// 7. Deterministic Top-K Weighted Reducer
// =============================================================================

B32_GLOBAL B32_LB(256, 4) void k_bvt32_reduce_topk(
    const void* __restrict__ routes_in,
    int in_is_fp16,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ y_bf16,
    int M, int top_k, int E, int H
) {
    B32_PDL_WAIT();
    const int h4_cols = H >> 2;
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= M * h4_cols) return;
    const int tok = idx / h4_cols, col = (idx - tok * h4_cols) << 2;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int32_t eid = B32_LDG(topk_ids + tok * top_k + k);
        if (eid < 0 || eid >= E) continue;
        const float w = B32_LDG(topk_weights + tok * top_k + k);
        const size_t off = static_cast<size_t>(tok * top_k + k) * H + col;
        if (in_is_fp16) {
            const uint2 raw = B32_LDCS(reinterpret_cast<const uint2*>(reinterpret_cast<const half*>(routes_in) + off));
            const half2* h2p = reinterpret_cast<const half2*>(&raw);
            float2 f01 = __half22float2(h2p[0]), f23 = __half22float2(h2p[1]);
            s0 = fmaf(f01.x, w, s0); s1 = fmaf(f01.y, w, s1);
            s2 = fmaf(f23.x, w, s2); s3 = fmaf(f23.y, w, s3);
        } else {
            const float4 v = B32_LDCS(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(routes_in) + off));
            s0 = fmaf(v.x, w, s0); s1 = fmaf(v.y, w, s1);
            s2 = fmaf(v.z, w, s2); s3 = fmaf(v.w, w, s3);
        }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(s0, s1);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(s2, s3);
    uint2 out_u2;
    std::memcpy(&out_u2.x, &o0, 4);
    std::memcpy(&out_u2.y, &o1, 4);
    B32_PDL_LAUNCH();
    *reinterpret_cast<uint2*>(y_bf16 + static_cast<size_t>(tok) * H + col) = out_u2;
}

// =============================================================================
// 7b. Exact All-S Circular Viterbi Block-32 GPU Encoder with Per-ks delta2!
//     Accepts optional `d2_packed [N_rows]` uint8 where byte row holds 4x2-bit
//     delta2 for ks=0..3 (steps t=0..1 -> ks=0, 2..3 -> ks=1, 4..5 -> ks=2, 6..7 -> ks=3).
//     Exact weighted objective: sum_{j} h_j * (target_j - 2^{d2_ks} * q_j)^2!
// =============================================================================

template <int RATE>
B32_GLOBAL B32_LB(256, 2) void k_bvt32_viterbi_encode_blk32(
    const float* __restrict__ target,     // [N_rows, 32] (pre-divided by s0, NOT yet divided by 2^d2!)
    const float* __restrict__ h_diag,     // [32]
    const uint8_t* __restrict__ d2_packed,// [N_rows] optional (nullptr => all delta2=0)
    float* __restrict__ q_out,            // [N_rows, 32] (unscaled exact E2M1 lattice values)
    int64_t* __restrict__ u_out,          // [N_rows, 8] (optional, may be nullptr)
    int N_rows
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N_rows) return;
    const int tid = static_cast<int>(threadIdx.x);

    constexpr int kStep  = kRateKStep[RATE];
    constexpr int kL     = kRateL[RATE];
    constexpr int kSBits = kL - kStep;
    constexpr int kS     = 1 << kSBits;
    constexpr int kKPar  = 1 << (kStep - kSBits);

    using ParT = typename std::conditional<(kKPar <= 256), uint8_t, uint16_t>::type;
    B32_SHMEM float    s_x[32];
    B32_SHMEM float    s_hd[32];
    B32_SHMEM uint32_t s_pal_u32[16];
    B32_SHMEM float    s_edge[kS][kS];
    B32_SHMEM float    s_dp0[kS][kS];
    B32_SHMEM float    s_dp1[kS][kS];
    B32_SHMEM ParT     s_par[8][kS][kS];
    B32_SHMEM uint8_t  s_prev[8][kS][kS];

    if (tid < 32) {
        const uint32_t d2_byte = (d2_packed != nullptr) ? static_cast<uint32_t>(d2_packed[row]) : 0u;
        const int ks = tid >> 3; // 0..3
        const uint32_t d2 = (d2_byte >> (2 * ks)) & 3u;
        const float mult = b32_delta2_mult_f32(d2);
        const float inv_mult = __uint_as_float((127u - d2) << 23);
        s_x[tid]  = target[static_cast<size_t>(row) * 32 + tid] * inv_mult;
        s_hd[tid] = h_diag[tid] * (mult * mult);
    }
    if (tid < 16) {
        const float pv = (tid == 0) ? 0.0f : (tid <= 2) ? 0.5f : (tid <= 5) ? 1.0f : (tid <= 7) ? 1.5f
                       : (tid <= 10) ? 2.0f : (tid <= 12) ? 3.0f : (tid <= 14) ? 4.0f : 6.0f;
        s_pal_u32[tid] = __float_as_uint(pv);
    }
    constexpr int kS2 = kS * kS;
    constexpr uint32_t kStepMix = kMix << kSBits;
    const int lane = tid & 31;
    const int p_idx = lane & 15;
    const float v_mag = (p_idx == 0) ? 0.0f : (p_idx <= 2) ? 0.5f : (p_idx <= 5) ? 1.0f
                      : (p_idx <= 7) ? 1.5f : (p_idx <= 10) ? 2.0f : (p_idx <= 12) ? 3.0f
                      : (p_idx <= 14) ? 4.0f : 6.0f;
    const float v_lane = (lane >= 16) ? -v_mag : v_mag;
    const float v2_lane = v_lane * v_lane;

    for (int idx = tid; idx < kS2; idx += 256) {
        const int r = idx >> kSBits;
        const int c = idx & (kS - 1);
        s_dp0[r][c] = (r == c) ? 0.0f : 1.0e18f;
    }
    __syncthreads();

    #pragma unroll 1
    for (int t = 0; t < 8; ++t) {
        const float x0 = s_x[4 * t + 0], x1 = s_x[4 * t + 1], x2 = s_x[4 * t + 2], x3 = s_x[4 * t + 3];
        const float h0 = s_hd[4 * t + 0], h1 = s_hd[4 * t + 1], h2 = s_hd[4 * t + 2], h3 = s_hd[4 * t + 3];
        const float hx0 = -2.0f * h0 * x0, hx1 = -2.0f * h1 * x1, hx2 = -2.0f * h2 * x2, hx3 = -2.0f * h3 * x3;
        const float my_c0 = fmaf(h0, v2_lane, hx0 * v_lane);
        const float my_c1 = fmaf(h1, v2_lane, hx1 * v_lane);
        const float my_c2 = fmaf(h2, v2_lane, hx2 * v_lane);
        const float my_c3 = fmaf(h3, v2_lane, hx3 * v_lane);

        if constexpr (kS2 < 256) {
            constexpr int kTPE = 256 / kS2;
            const int idx = tid / kTPE;
            const int sub = tid - idx * kTPE;
            const int sc = idx >> kSBits;
            const int sn = idx & (kS - 1);
            const uint32_t base_w = (static_cast<uint32_t>(sn) << kStep) | static_cast<uint32_t>(sc);
            float best_c = 1.0e18f;
            int best_p = 0;
            #pragma unroll 4
            for (int par = sub; par < kKPar; par += kTPE) {
                const uint32_t w = base_w | (static_cast<uint32_t>(par) << kSBits);
                const uint32_t h = w * kMix + kAdd;
                const float v0 = __uint_as_float(s_pal_u32[(h >> 16) & 15u] | ((h << 19) & 0x80000000u));
                const float v1 = __uint_as_float(s_pal_u32[(h >> 20) & 15u] | ((h << 18) & 0x80000000u));
                const float v2 = __uint_as_float(s_pal_u32[(h >> 24) & 15u] | ((h << 17) & 0x80000000u));
                const float v3 = __uint_as_float(s_pal_u32[(h >> 28) & 15u] | ((h << 16) & 0x80000000u));
                const float c = fmaf(v0, fmaf(h0, v0, hx0),
                                fmaf(v1, fmaf(h1, v1, hx1),
                                fmaf(v2, fmaf(h2, v2, hx2),
                                     v3 * fmaf(h3, v3, hx3))));
                if (c < best_c) { best_c = c; best_p = par; }
            }
            #pragma unroll
            for (int off = kTPE >> 1; off >= 1; off >>= 1) {
                const float oc = __shfl_xor_sync(0xFFFFFFFFu, best_c, off);
                const int   op = __shfl_xor_sync(0xFFFFFFFFu, best_p, off);
                if (oc < best_c || (oc == best_c && op < best_p)) { best_c = oc; best_p = op; }
            }
            if (sub == 0) {
                s_edge[sc][sn] = best_c;
                s_par[t][sc][sn] = static_cast<ParT>(best_p);
            }
        } else if constexpr (kKPar >= 64) {
            for (int idx = tid; idx < kS2; idx += 256) {
                const int sc = idx >> kSBits;
                const int sn = idx & (kS - 1);
                uint32_t h = ((static_cast<uint32_t>(sn) << kStep) | static_cast<uint32_t>(sc)) * kMix + kAdd;
                float best_c = 1.0e18f;
                uint16_t best_p = 0u;
                #pragma unroll 8
                for (int par = 0; par < kKPar; ++par) {
                    const int i0 = static_cast<int>(((h >> 16) & 15u) | ((h >> 8) & 16u));
                    const int i1 = static_cast<int>(((h >> 20) & 15u) | ((h >> 9) & 16u));
                    const int i2 = static_cast<int>(((h >> 24) & 15u) | ((h >> 10) & 16u));
                    const int i3 = static_cast<int>(((h >> 28) & 15u) | ((h >> 11) & 16u));
                    const float c = __shfl_sync(0xFFFFFFFFu, my_c0, i0)
                                  + __shfl_sync(0xFFFFFFFFu, my_c1, i1)
                                  + __shfl_sync(0xFFFFFFFFu, my_c2, i2)
                                  + __shfl_sync(0xFFFFFFFFu, my_c3, i3);
                    if (c < best_c) { best_c = c; best_p = static_cast<uint16_t>(par); }
                    h += kStepMix;
                }
                s_edge[sc][sn] = best_c;
                s_par[t][sc][sn] = static_cast<ParT>(best_p);
            }
        } else {
            for (int idx = tid; idx < kS2; idx += 256) {
                const int sc = idx >> kSBits;
                const int sn = idx & (kS - 1);
                uint32_t h = ((static_cast<uint32_t>(sn) << kStep) | static_cast<uint32_t>(sc)) * kMix + kAdd;
                float best_c = 1.0e18f;
                uint16_t best_p = 0u;
                #pragma unroll 4
                for (int par = 0; par < kKPar; ++par) {
                    const float v0 = __uint_as_float(s_pal_u32[(h >> 16) & 15u] | ((h << 19) & 0x80000000u));
                    const float v1 = __uint_as_float(s_pal_u32[(h >> 20) & 15u] | ((h << 18) & 0x80000000u));
                    const float v2 = __uint_as_float(s_pal_u32[(h >> 24) & 15u] | ((h << 17) & 0x80000000u));
                    const float v3 = __uint_as_float(s_pal_u32[(h >> 28) & 15u] | ((h << 16) & 0x80000000u));
                    const float c = fmaf(v0, fmaf(h0, v0, hx0),
                                    fmaf(v1, fmaf(h1, v1, hx1),
                                    fmaf(v2, fmaf(h2, v2, hx2),
                                         v3 * fmaf(h3, v3, hx3))));
                    if (c < best_c) { best_c = c; best_p = static_cast<uint16_t>(par); }
                    h += kStepMix;
                }
                s_edge[sc][sn] = best_c;
                s_par[t][sc][sn] = static_cast<ParT>(best_p);
            }
        }
        __syncthreads();

        for (int idx = tid; idx < kS2; idx += 256) {
            const int s0 = idx >> kSBits;
            const int sn = idx & (kS - 1);
            float best_v = 1.0e18f;
            uint8_t best_sc = 0u;
            #pragma unroll
            for (int sc = 0; sc < kS; ++sc) {
                const float cand = ((t & 1) == 0 ? s_dp0[s0][sc] : s_dp1[s0][sc]) + s_edge[sc][sn];
                if (cand < best_v) { best_v = cand; best_sc = static_cast<uint8_t>(sc); }
            }
            if ((t & 1) == 0) s_dp1[s0][sn] = best_v;
            else              s_dp0[s0][sn] = best_v;
            s_prev[t][s0][sn] = best_sc;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int best_s0 = 0;
        float best_d = s_dp0[0][0];
        for (int s = 1; s < kS; ++s) {
            if (s_dp0[s][s] < best_d) { best_d = s_dp0[s][s]; best_s0 = s; }
        }
        int sn = best_s0;
        for (int t = 7; t >= 0; --t) {
            const int sc = static_cast<int>(s_prev[t][best_s0][sn]);
            const int par = static_cast<int>(s_par[t][sc][sn]);
            const uint32_t u_t = (static_cast<uint32_t>(par) << kSBits) | static_cast<uint32_t>(sc);
            const uint32_t w_t = (static_cast<uint32_t>(sn) << kStep) | u_t;
            const uint32_t b = bvt32_unpack4_p16(w_t);
            q_out[static_cast<size_t>(row) * 32 + 4 * t + 0] = b32_e2m1_nib_f32((b >> 2) & 0xFu);
            q_out[static_cast<size_t>(row) * 32 + 4 * t + 1] = b32_e2m1_nib_f32((b >> 10) & 0xFu);
            q_out[static_cast<size_t>(row) * 32 + 4 * t + 2] = b32_e2m1_nib_f32((b >> 18) & 0xFu);
            q_out[static_cast<size_t>(row) * 32 + 4 * t + 3] = b32_e2m1_nib_f32((b >> 26) & 0xFu);
            if (u_out != nullptr) u_out[static_cast<size_t>(row) * 8 + t] = static_cast<int64_t>(u_t);
            sn = sc;
        }
    }
}

// =============================================================================
// 7c. O(S) Circular Tail-Biting WAVA Block-32 GPU Encoder (Same v3.2 Bitstream!)
//     Algorithmic credit: Martin Vit (@voipmonitor) — O(S) Wrap-Around Viterbi
//     with parallel all-S closure verification + exact anchored fallback.
//     Zero stack, zero spills, NaN-safe, 100% s_end == s_start guarantee.
// =============================================================================

template <int RATE>
B32_GLOBAL B32_LB(256, 2) void k_bvt32_wava_encode_blk32(
    const float* __restrict__ target,
    const float* __restrict__ h_diag,
    const uint8_t* __restrict__ d2_packed,
    float* __restrict__ q_out,
    int64_t* __restrict__ u_out,
    int N_rows,
    int wava_revs
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    constexpr int kStep  = kRateKStep[RATE];
    constexpr int kL     = kRateL[RATE];
    constexpr int kSBits = kL - kStep;
    constexpr int kS     = 1 << kSBits;
    constexpr int kKPar  = 1 << (kStep - kSBits);
    constexpr int kS2    = kS * kS;
    constexpr uint32_t kStepMix = kMix << kSBits;
    using ParT = typename std::conditional<(kKPar <= 256), uint8_t, uint16_t>::type;

    B32_SHMEM float    s_x[32];
    B32_SHMEM float    s_hd[32];
    B32_SHMEM uint32_t s_pal_u32[16];
    B32_SHMEM float    s_edge[8][kS][kS];
    B32_SHMEM ParT     s_par[8][kS][kS];
    B32_SHMEM float    s_dp0[kS];
    B32_SHMEM float    s_dp1[kS];
    B32_SHMEM uint8_t  s_bp[8][kS];
    B32_SHMEM float    s_cyc[kS];
    B32_SHMEM float    s_base;
    B32_SHMEM int      s_best_s_shared;
    B32_SHMEM int      s_improved_shared;
    B32_SHMEM float    s_best_fb_shared;
    B32_SHMEM uint8_t  s_fb_prev[8][kS];

    if (tid < 32) {
        const uint32_t d2_byte = (d2_packed != nullptr) ? static_cast<uint32_t>(d2_packed[row]) : 0u;
        const int ks = tid >> 3;
        const uint32_t d2 = (d2_byte >> (2 * ks)) & 3u;
        const float mult = b32_delta2_mult_f32(d2);
        const float inv_mult = __uint_as_float((127u - d2) << 23);
        const float xv = target[static_cast<size_t>(row) * 32 + tid];
        const float hv = h_diag[tid];
        s_x[tid]  = isfinite(xv) ? (xv * inv_mult) : 0.0f;
        s_hd[tid] = (isfinite(hv) && hv > 0.0f) ? (hv * (mult * mult)) : 0.0f;
    }
    if (tid < 16) {
        const float pv = (tid == 0) ? 0.0f : (tid <= 2) ? 0.5f : (tid <= 5) ? 1.0f : (tid <= 7) ? 1.5f
                       : (tid <= 10) ? 2.0f : (tid <= 12) ? 3.0f : (tid <= 14) ? 4.0f : 6.0f;
        s_pal_u32[tid] = __float_as_uint(pv);
    }
    __syncthreads();

    const int p_idx = lane & 15;
    const float v_mag = (p_idx == 0) ? 0.0f : (p_idx <= 2) ? 0.5f : (p_idx <= 5) ? 1.0f
                      : (p_idx <= 7) ? 1.5f : (p_idx <= 10) ? 2.0f : (p_idx <= 12) ? 3.0f
                      : (p_idx <= 14) ? 4.0f : 6.0f;
    const float v_lane = (lane >= 16) ? -v_mag : v_mag;
    const float v2_lane = v_lane * v_lane;

    // Stage 1: Compute edge costs for all 8 steps once.
    #pragma unroll 1
    for (int t = 0; t < 8; ++t) {
        const float x0 = s_x[4 * t + 0], x1 = s_x[4 * t + 1], x2 = s_x[4 * t + 2], x3 = s_x[4 * t + 3];
        const float h0 = s_hd[4 * t + 0], h1 = s_hd[4 * t + 1], h2 = s_hd[4 * t + 2], h3 = s_hd[4 * t + 3];
        const float hx0 = -2.0f * h0 * x0, hx1 = -2.0f * h1 * x1, hx2 = -2.0f * h2 * x2, hx3 = -2.0f * h3 * x3;
        const float my_c0 = fmaf(h0, v2_lane, hx0 * v_lane);
        const float my_c1 = fmaf(h1, v2_lane, hx1 * v_lane);
        const float my_c2 = fmaf(h2, v2_lane, hx2 * v_lane);
        const float my_c3 = fmaf(h3, v2_lane, hx3 * v_lane);

        if constexpr (kS2 < 256) {
            constexpr int kTPE = 256 / kS2;
            const int idx = tid / kTPE;
            const int sub = tid - idx * kTPE;
            const int sc = idx >> kSBits;
            const int sn = idx & (kS - 1);
            const uint32_t base_w = (static_cast<uint32_t>(sn) << kStep) | static_cast<uint32_t>(sc);
            float best_c = 1.0e18f;
            int best_p = 0;
            #pragma unroll 4
            for (int par = sub; par < kKPar; par += kTPE) {
                const uint32_t w = base_w | (static_cast<uint32_t>(par) << kSBits);
                const uint32_t h = w * kMix + kAdd;
                const float v0 = __uint_as_float(s_pal_u32[(h >> 16) & 15u] | ((h << 19) & 0x80000000u));
                const float v1 = __uint_as_float(s_pal_u32[(h >> 20) & 15u] | ((h << 18) & 0x80000000u));
                const float v2 = __uint_as_float(s_pal_u32[(h >> 24) & 15u] | ((h << 17) & 0x80000000u));
                const float v3 = __uint_as_float(s_pal_u32[(h >> 28) & 15u] | ((h << 16) & 0x80000000u));
                const float c = fmaf(v0, fmaf(h0, v0, hx0),
                                fmaf(v1, fmaf(h1, v1, hx1),
                                fmaf(v2, fmaf(h2, v2, hx2),
                                     v3 * fmaf(h3, v3, hx3))));
                if (c < best_c) { best_c = c; best_p = par; }
            }
            #pragma unroll
            for (int off = kTPE >> 1; off >= 1; off >>= 1) {
                const float oc = __shfl_xor_sync(0xFFFFFFFFu, best_c, off);
                const int   op = __shfl_xor_sync(0xFFFFFFFFu, best_p, off);
                if (oc < best_c || (oc == best_c && op < best_p)) { best_c = oc; best_p = op; }
            }
            if (sub == 0) {
                s_edge[t][sc][sn] = best_c;
                s_par[t][sc][sn] = static_cast<ParT>(best_p);
            }
        } else if constexpr (kKPar >= 64) {
            for (int idx = tid; idx < kS2; idx += 256) {
                const int sc = idx >> kSBits;
                const int sn = idx & (kS - 1);
                uint32_t h = ((static_cast<uint32_t>(sn) << kStep) | static_cast<uint32_t>(sc)) * kMix + kAdd;
                float best_c = 1.0e18f;
                uint16_t best_p = 0u;
                #pragma unroll 8
                for (int par = 0; par < kKPar; ++par) {
                    const int i0 = static_cast<int>(((h >> 16) & 15u) | ((h >> 8) & 16u));
                    const int i1 = static_cast<int>(((h >> 20) & 15u) | ((h >> 9) & 16u));
                    const int i2 = static_cast<int>(((h >> 24) & 15u) | ((h >> 10) & 16u));
                    const int i3 = static_cast<int>(((h >> 28) & 15u) | ((h >> 11) & 16u));
                    const float c = __shfl_sync(0xFFFFFFFFu, my_c0, i0)
                                  + __shfl_sync(0xFFFFFFFFu, my_c1, i1)
                                  + __shfl_sync(0xFFFFFFFFu, my_c2, i2)
                                  + __shfl_sync(0xFFFFFFFFu, my_c3, i3);
                    if (c < best_c) { best_c = c; best_p = static_cast<uint16_t>(par); }
                    h += kStepMix;
                }
                s_edge[t][sc][sn] = best_c;
                s_par[t][sc][sn] = static_cast<ParT>(best_p);
            }
        } else {
            for (int idx = tid; idx < kS2; idx += 256) {
                const int sc = idx >> kSBits;
                const int sn = idx & (kS - 1);
                uint32_t h = ((static_cast<uint32_t>(sn) << kStep) | static_cast<uint32_t>(sc)) * kMix + kAdd;
                float best_c = 1.0e18f;
                uint16_t best_p = 0u;
                #pragma unroll 4
                for (int par = 0; par < kKPar; ++par) {
                    const float v0 = __uint_as_float(s_pal_u32[(h >> 16) & 15u] | ((h << 19) & 0x80000000u));
                    const float v1 = __uint_as_float(s_pal_u32[(h >> 20) & 15u] | ((h << 18) & 0x80000000u));
                    const float v2 = __uint_as_float(s_pal_u32[(h >> 24) & 15u] | ((h << 17) & 0x80000000u));
                    const float v3 = __uint_as_float(s_pal_u32[(h >> 28) & 15u] | ((h << 16) & 0x80000000u));
                    const float c = fmaf(v0, fmaf(h0, v0, hx0),
                                    fmaf(v1, fmaf(h1, v1, hx1),
                                    fmaf(v2, fmaf(h2, v2, hx2),
                                         v3 * fmaf(h3, v3, hx3))));
                    if (c < best_c) { best_c = c; best_p = static_cast<uint16_t>(par); }
                    h += kStepMix;
                }
                s_edge[t][sc][sn] = best_c;
                s_par[t][sc][sn] = static_cast<ParT>(best_p);
            }
        }
    }
    __syncthreads();

    // Stage 2: O(S) WAVA + parallel all-S closure check.
    int n_revs = wava_revs < 1 ? 1 : (wava_revs > 8 ? 8 : wava_revs);
    if (tid < kS) {
        s_dp0[tid] = 0.0f;
        s_cyc[tid] = 1.0e30f;
    }
    __syncthreads();

    #pragma unroll 1
    for (int rev = 0; rev < n_revs; ++rev) {
        const bool last_rev = (rev == n_revs - 1);
        #pragma unroll 1
        for (int t = 0; t < 8; ++t) {
            if (tid < kS) {
                const float* dp_in = (t & 1) ? s_dp1 : s_dp0;
                float* dp_out = (t & 1) ? s_dp0 : s_dp1;
                float best_v = 1.0e30f;
                uint8_t best_sc = 0u;
                #pragma unroll 1
                for (int sc = 0; sc < kS; ++sc) {
                    const float cand = dp_in[sc] + s_edge[t][sc][tid];
                    if (cand < best_v) { best_v = cand; best_sc = static_cast<uint8_t>(sc); }
                }
                dp_out[tid] = best_v;
                if (last_rev) s_bp[t][tid] = best_sc;
            }
            __syncthreads();
        }
        if (tid == 0) s_base = s_dp0[0];
        __syncthreads();
        if (tid < kS) s_dp0[tid] -= s_base;
        __syncthreads();
    }

    if (tid < kS) {
        int cur = tid;
        float acc = 0.0f;
        #pragma unroll 1
        for (int t = 7; t >= 0; --t) {
            const int sc = static_cast<int>(s_bp[t][cur]);
            acc += s_edge[t][sc][cur];
            cur = sc;
        }
        if (cur == tid) s_cyc[tid] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        int best_s = -1;
        float best_d = 1.0e29f;
        #pragma unroll 1
        for (int s = 0; s < kS; ++s) {
            if (s_cyc[s] < best_d) { best_d = s_cyc[s]; best_s = s; }
        }
        s_best_s_shared = best_s;
        s_best_fb_shared = 1.0e30f;
    }
    __syncthreads();

    if (s_best_s_shared < 0) {
        // Parallel anchored fallback across tid < kS (reuses s_edge in SMEM, 0 stack!).
        #pragma unroll 1
        for (int s0 = 0; s0 < kS; ++s0) {
            if (tid < kS) s_dp0[tid] = (tid == s0) ? 0.0f : 1.0e30f;
            __syncthreads();
            #pragma unroll 1
            for (int t = 0; t < 8; ++t) {
                if (tid < kS) {
                    const float* in = (t & 1) ? s_dp1 : s_dp0;
                    float* out = (t & 1) ? s_dp0 : s_dp1;
                    float bv = 1.0e30f; uint8_t bsc = 0u;
                    #pragma unroll 1
                    for (int sc = 0; sc < kS; ++sc) {
                        const float cand = in[sc] + s_edge[t][sc][tid];
                        if (cand < bv) { bv = cand; bsc = static_cast<uint8_t>(sc); }
                    }
                    out[tid] = bv;
                    s_fb_prev[t][tid] = bsc;
                }
                __syncthreads();
            }
            if (tid == 0) {
                if (s_dp0[s0] < s_best_fb_shared) {
                    s_best_fb_shared = s_dp0[s0];
                    s_best_s_shared = s0;
                    s_improved_shared = 1;
                } else {
                    s_improved_shared = 0;
                }
            }
            __syncthreads();
            if (s_improved_shared && tid < kS) {
                #pragma unroll 1
                for (int t = 0; t < 8; ++t) s_bp[t][tid] = s_fb_prev[t][tid];
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        int sn = (s_best_s_shared >= 0) ? s_best_s_shared : 0;
        #pragma unroll 1
        for (int t = 7; t >= 0; --t) {
            const int sc = static_cast<int>(s_bp[t][sn]);
            const int par = static_cast<int>(s_par[t][sc][sn]);
            const uint32_t u_t = (static_cast<uint32_t>(par) << kSBits) | static_cast<uint32_t>(sc);
            const uint32_t w_t = (static_cast<uint32_t>(sn) << kStep) | u_t;
            const uint32_t b = bvt32_unpack4_p16(w_t);
            q_out[static_cast<size_t>(row) * 32 + 4 * t + 0] = b32_e2m1_nib_f32((b >> 2) & 0xFu);
            q_out[static_cast<size_t>(row) * 32 + 4 * t + 1] = b32_e2m1_nib_f32((b >> 10) & 0xFu);
            q_out[static_cast<size_t>(row) * 32 + 4 * t + 2] = b32_e2m1_nib_f32((b >> 18) & 0xFu);
            q_out[static_cast<size_t>(row) * 32 + 4 * t + 3] = b32_e2m1_nib_f32((b >> 26) & 0xFu);
            if (u_out != nullptr) u_out[static_cast<size_t>(row) * 8 + t] = static_cast<int64_t>(u_t);
            sn = sc;
        }
    }
}

template <typename KernelFn, typename... Args>
static inline cudaError_t launch_with_pdl(
    KernelFn kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool use_pdl, Args... args
) {
#if defined(__CUDACC__)
    if (use_pdl) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr; cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, kernel, args...);
    }
    kernel<<<grid, block, smem, stream>>>(args...);
    return cudaGetLastError();
#else
    (void)kernel; (void)grid; (void)block; (void)smem; (void)stream; (void)use_pdl;
    int dummy[] = {0, ((void)args, 0)...};
    (void)dummy;
    return cudaSuccess;
#endif
}

static inline size_t align256(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }

static inline size_t dec_wave_balance_smem(size_t n_ctas, int n_sms, size_t smem_per_sm, size_t static_smem) {
    if (n_sms <= 0 || n_ctas == 0 || smem_per_sm < 98304u) return 0u;
    constexpr size_t kMaxC = 9u;
    const size_t full_wave = static_cast<size_t>(n_sms) * kMaxC;
    if (n_ctas <= full_wave) return 0u;
    const size_t waves = (n_ctas + full_wave - 1u) / full_wave;
    const size_t c_need = (n_ctas + static_cast<size_t>(n_sms) * waves - 1u) / (static_cast<size_t>(n_sms) * waves);
    const size_t c_tgt = (c_need < 5u) ? 5u : c_need;
    if (c_tgt >= kMaxC) return 0u;
    const size_t want_bytes = (smem_per_sm / (c_tgt + 1u)) + 1024u;
    if (want_bytes <= static_smem || want_bytes > 32768u) return 0u;
    return align256(want_bytes - static_smem);
}

static inline float host_fp16_to_f32(uint16_t h) {
    const uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t e = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t m = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t f32;
    if (e == 0u) {
        if (m == 0u) f32 = s;
        else {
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

static inline void host_load_lane(const uint8_t* sbp, int rate, int lane, uint32_t c0[4], uint32_t c1[4]) {
    if (rate == 0) {
        uint32_t p[2] = {0,0}, m = 0; uint16_t h = 0;
        std::memcpy(p, sbp + lane * 8, 8);
        std::memcpy(&m, sbp + 256 + lane * 4, 4);
        std::memcpy(&h, sbp + 384 + lane * 2, 2);
        const uint32_t a0 = p[0], a1 = (m & 0xFFFFu) | ((static_cast<uint32_t>(h) & 0xFFu) << 16) | (a0 << 24);
        c0[0] = a0; c0[1] = b32_shf_r(a0, a1, 14u); c0[2] = b32_shf_r(a0, a1, 28u); c0[3] = b32_shf_r(a1, a0 >> 8, 10u);
        const uint32_t b0 = p[1], b1 = (m >> 16) | ((static_cast<uint32_t>(h) >> 8) << 16) | (b0 << 24);
        c1[0] = b0; c1[1] = b32_shf_r(b0, b1, 14u); c1[2] = b32_shf_r(b0, b1, 28u); c1[3] = b32_shf_r(b1, b0 >> 8, 10u);
    } else if (rate == 1 || rate == kRateDual2) {
        uint32_t p[4] = {0,0,0,0}; std::memcpy(p, sbp + lane * 16, 16);
        c0[0] = p[0]; c0[1] = b32_shf_r(p[0], p[1], 16u); c0[2] = p[1]; c0[3] = b32_shf_r(p[1], p[0], 16u);
        c1[0] = p[2]; c1[1] = b32_shf_r(p[2], p[3], 16u); c1[2] = p[3]; c1[3] = b32_shf_r(p[3], p[2], 16u);
    } else if (rate == 2) {
        uint32_t p[4] = {0,0,0,0}; uint16_t e = 0;
        std::memcpy(p, sbp + lane * 16, 16); std::memcpy(&e, sbp + 512 + lane * 2, 2);
        const uint32_t a2 = (static_cast<uint32_t>(e) & 0xFFu) | (p[0] << 8);
        c0[0] = p[0]; c0[1] = b32_shf_r(p[0], p[1], 18u); c0[2] = b32_shf_r(p[1], a2, 4u); c0[3] = b32_shf_r(p[1], a2, 22u);
        const uint32_t b2 = (static_cast<uint32_t>(e) >> 8) | (p[2] << 8);
        c1[0] = p[2]; c1[1] = b32_shf_r(p[2], p[3], 18u); c1[2] = b32_shf_r(p[3], b2, 4u); c1[3] = b32_shf_r(p[3], b2, 22u);
    } else if (rate == 3) {
        uint32_t p[4] = {0,0,0,0}, e = 0;
        std::memcpy(p, sbp + lane * 16, 16); std::memcpy(&e, sbp + 512 + lane * 4, 4);
        const uint32_t a2 = (e & 0xFFFFu) | (p[0] << 16);
        c0[0] = p[0]; c0[1] = b32_shf_r(p[0], p[1], 20u); c0[2] = b32_shf_r(p[1], a2, 8u); c0[3] = b32_shf_r(p[1], a2, 28u);
        const uint32_t b2 = (e >> 16) | (p[2] << 16);
        c1[0] = p[2]; c1[1] = b32_shf_r(p[2], p[3], 20u); c1[2] = b32_shf_r(p[3], b2, 8u); c1[3] = b32_shf_r(p[3], b2, 28u);
    } else if (rate == 4) {
        uint32_t p[4] = {0,0,0,0}, e16 = 0; uint16_t e8 = 0;
        std::memcpy(p, sbp + lane * 16, 16); std::memcpy(&e16, sbp + 512 + lane * 4, 4); std::memcpy(&e8, sbp + 640 + lane * 2, 2);
        const uint32_t a2 = (e16 & 0xFFFFu) | ((static_cast<uint32_t>(e8) & 0xFFu) << 16) | (p[0] << 24);
        c0[0] = p[0]; c0[1] = b32_shf_r(p[0], p[1], 22u); c0[2] = b32_shf_r(p[1], a2, 12u); c0[3] = b32_shf_r(a2, p[0] >> 8, 2u);
        const uint32_t b2 = (e16 >> 16) | ((static_cast<uint32_t>(e8) >> 8) << 16) | (p[2] << 24);
        c1[0] = p[2]; c1[1] = b32_shf_r(p[2], p[3], 22u); c1[2] = b32_shf_r(p[3], b2, 12u); c1[3] = b32_shf_r(b2, p[2] >> 8, 2u);
    } else if (rate == 5) {
        uint32_t p[4] = {0,0,0,0}, e[2] = {0,0};
        std::memcpy(p, sbp + lane * 16, 16); std::memcpy(e, sbp + 512 + lane * 8, 8);
        c0[0] = p[0]; c0[1] = b32_shf_r(p[0], p[1], 24u); c0[2] = b32_shf_r(p[1], e[0], 16u); c0[3] = b32_shf_r(e[0], p[0], 8u);
        c1[0] = p[2]; c1[1] = b32_shf_r(p[2], p[3], 24u); c1[2] = b32_shf_r(p[3], e[1], 16u); c1[3] = b32_shf_r(e[1], p[2], 8u);
    } else if (rate == 6) {
        uint32_t p[4] = {0,0,0,0}, e[2] = {0,0}, h = 0;
        std::memcpy(p, sbp + lane * 16, 16); std::memcpy(e, sbp + 512 + lane * 8, 8); std::memcpy(&h, sbp + 768 + lane * 4, 4);
        const uint32_t a3 = (h & 0xFFFFu) | (p[0] << 16);
        c0[0] = p[0]; c0[1] = b32_shf_r(p[0], p[1], 28u); c0[2] = b32_shf_r(p[1], e[0], 24u); c0[3] = b32_shf_r(e[0], a3, 20u);
        const uint32_t b3 = (h >> 16) | (p[2] << 16);
        c1[0] = p[2]; c1[1] = b32_shf_r(p[2], p[3], 28u); c1[2] = b32_shf_r(p[3], e[1], 24u); c1[3] = b32_shf_r(e[1], b3, 20u);
    } else if (rate == 7) {
        uint32_t p[4] = {0,0,0,0}, q[4] = {0,0,0,0};
        std::memcpy(p, sbp + lane * 16, 16); std::memcpy(q, sbp + 512 + lane * 16, 16);
        c0[0] = p[0]; c0[1] = p[1]; c0[2] = q[0]; c0[3] = q[1];
        c1[0] = p[2]; c1[1] = p[3]; c1[2] = q[2]; c1[3] = q[3];
    } else {
        uint32_t p[4] = {0,0,0,0}; std::memcpy(p, sbp + lane * 16, 16);
        c0[0] = p[0]; c0[1] = b32_shf_r(p[0], p[1], 16u); c0[2] = p[1]; c0[3] = b32_shf_r(p[1], p[0], 16u);
        c1[0] = p[2]; c1[1] = b32_shf_r(p[2], p[3], 16u); c1[2] = p[3]; c1[3] = b32_shf_r(p[3], p[2], 16u);
    }
}

} // namespace bvt_v32

// =============================================================================
// 8. C ABI Exports (ZERO .bss, ZERO .nv.global, ZERO host-init!)
// =============================================================================

extern "C" {

size_t bvt_v32_scratch_bytes(int max_M, int top_k, int E, int H, int I) {
    using namespace bvt_v32;
    const size_t R = static_cast<size_t>(max_M) * static_cast<size_t>(top_k);
    const size_t max_tiles = static_cast<size_t>(E) + R;
    const size_t r_dec = (R < 64u) ? R : 64u;
    const size_t mid_mxfp8 = align256(R * I) + align256(R * (I >> 5));
    const size_t mid_dec_f16 = align256(r_dec * I * sizeof(uint16_t));
    const size_t mid_union = (mid_mxfp8 > mid_dec_f16) ? mid_mxfp8 : mid_dec_f16;
    size_t off = 0;
    off += align256(static_cast<size_t>(max_M) * H);
    off += align256(static_cast<size_t>(max_M) * (H >> 5));
    off += mid_union;
    off += align256(R * H * sizeof(uint16_t));
    off += align256(static_cast<size_t>(E + 1) * 4 * sizeof(int32_t));
    off += align256(R * 2 * sizeof(int32_t));
    off += align256(max_tiles * 3 * sizeof(int32_t));
    off += align256(16 * sizeof(int32_t));
    return off;
}

int bvt_v32_encode_blk32_device(
    const void* target_f32,
    const void* h_diag_f32,
    const void* d2_packed_u8,
    int rate,
    void* q_out_f32,
    void* u_out_i64,
    int N_rows,
    void* stream_vp
) {
    using namespace bvt_v32;
    if (rate < 0 || rate >= 7 || N_rows <= 0) return -1;
    const auto* tgt = static_cast<const float*>(target_f32);
    const auto* hd  = static_cast<const float*>(h_diag_f32);
    const auto* d2p = static_cast<const uint8_t*>(d2_packed_u8);
    auto* qo = static_cast<float*>(q_out_f32);
    auto* uo = static_cast<int64_t*>(u_out_i64);
    cudaStream_t stream = static_cast<cudaStream_t>(stream_vp);
    cudaError_t err = cudaSuccess;
    switch (rate) {
        case 0: err = launch_with_pdl(k_bvt32_viterbi_encode_blk32<0>, dim3(N_rows), dim3(256), 0, stream, false, tgt, hd, d2p, qo, uo, N_rows); break;
        case 1: err = launch_with_pdl(k_bvt32_viterbi_encode_blk32<1>, dim3(N_rows), dim3(256), 0, stream, false, tgt, hd, d2p, qo, uo, N_rows); break;
        case 2: err = launch_with_pdl(k_bvt32_viterbi_encode_blk32<2>, dim3(N_rows), dim3(256), 0, stream, false, tgt, hd, d2p, qo, uo, N_rows); break;
        case 3: err = launch_with_pdl(k_bvt32_viterbi_encode_blk32<3>, dim3(N_rows), dim3(256), 0, stream, false, tgt, hd, d2p, qo, uo, N_rows); break;
        case 4: err = launch_with_pdl(k_bvt32_viterbi_encode_blk32<4>, dim3(N_rows), dim3(256), 0, stream, false, tgt, hd, d2p, qo, uo, N_rows); break;
        case 5: err = launch_with_pdl(k_bvt32_viterbi_encode_blk32<5>, dim3(N_rows), dim3(256), 0, stream, false, tgt, hd, d2p, qo, uo, N_rows); break;
        case 6: err = launch_with_pdl(k_bvt32_viterbi_encode_blk32<6>, dim3(N_rows), dim3(256), 0, stream, false, tgt, hd, d2p, qo, uo, N_rows); break;
        default: return -1;
    }
    return (err == cudaSuccess) ? 0 : -2;
}

int bvt_v32_encode_blk32_wava_device(
    const void* target_f32,
    const void* h_diag_f32,
    const void* d2_packed_u8,
    int rate,
    void* q_out_f32,
    void* u_out_i64,
    int N_rows,
    int wava_revs,
    void* stream_vp
) {
    using namespace bvt_v32;
    if (rate < 0 || rate >= 7 || N_rows <= 0) return -1;
    if (target_f32 == nullptr || h_diag_f32 == nullptr || q_out_f32 == nullptr) return -4;
    const auto* tgt = static_cast<const float*>(target_f32);
    const auto* hd  = static_cast<const float*>(h_diag_f32);
    const auto* d2p = static_cast<const uint8_t*>(d2_packed_u8);
    auto* qo = static_cast<float*>(q_out_f32);
    auto* uo = static_cast<int64_t*>(u_out_i64);
    cudaStream_t stream = static_cast<cudaStream_t>(stream_vp);
    cudaError_t err = cudaSuccess;
    switch (rate) {
        case 0: err = launch_with_pdl(k_bvt32_wava_encode_blk32<0>, dim3(N_rows), dim3(256), 0, stream, false, tgt, hd, d2p, qo, uo, N_rows, wava_revs); break;
        case 1: err = launch_with_pdl(k_bvt32_wava_encode_blk32<1>, dim3(N_rows), dim3(256), 0, stream, false, tgt, hd, d2p, qo, uo, N_rows, wava_revs); break;
        case 2: err = launch_with_pdl(k_bvt32_wava_encode_blk32<2>, dim3(N_rows), dim3(256), 0, stream, false, tgt, hd, d2p, qo, uo, N_rows, wava_revs); break;
        case 3: err = launch_with_pdl(k_bvt32_wava_encode_blk32<3>, dim3(N_rows), dim3(256), 0, stream, false, tgt, hd, d2p, qo, uo, N_rows, wava_revs); break;
        case 4: err = launch_with_pdl(k_bvt32_wava_encode_blk32<4>, dim3(N_rows), dim3(256), 0, stream, false, tgt, hd, d2p, qo, uo, N_rows, wava_revs); break;
        case 5: err = launch_with_pdl(k_bvt32_wava_encode_blk32<5>, dim3(N_rows), dim3(256), 0, stream, false, tgt, hd, d2p, qo, uo, N_rows, wava_revs); break;
        case 6: err = launch_with_pdl(k_bvt32_wava_encode_blk32<6>, dim3(N_rows), dim3(256), 0, stream, false, tgt, hd, d2p, qo, uo, N_rows, wava_revs); break;
        default: return -1;
    }
    return (err == cudaSuccess) ? 0 : -2;
}

int bvt_v32_unpack_device(
    const void* codes, const void* sfb_delta, int rate, const void* row_scale_fp16,
    void* out_nk_f32, int N, int K, void* stream_vp
) {
    using namespace bvt_v32;
    if (rate < 0 || rate >= kNumRates || (N & 15) != 0 || (K & 127) != 0) return -1;
    const int n_sb = (N >> 4) * (K >> 7);
    const int grid = (n_sb + 3) >> 2;
    cudaError_t err = launch_with_pdl(
        k_bvt32_unpack_device, dim3(grid), dim3(128), 0, static_cast<cudaStream_t>(stream_vp), false,
        static_cast<const uint8_t*>(codes), static_cast<const uint8_t*>(sfb_delta),
        rate, static_cast<const half*>(row_scale_fp16),
        static_cast<float*>(out_nk_f32), N, K
    );
    return (err == cudaSuccess) ? 0 : -2;
}

void bvt_v32_decode_host(
    const uint8_t* codes, const uint8_t* sfb_delta, int rate, const uint16_t* row_scale_fp16,
    float* out_nk, int N, int K
) {
    using namespace bvt_v32;
    const int n_n16 = N >> 4, n_k128 = K >> 7;
    const int sb = b32_sb_bytes(rate);
    for (int n16 = 0; n16 < n_n16; ++n16) {
        for (int k128 = 0; k128 < n_k128; ++k128) {
            const size_t sb_idx = static_cast<size_t>(n16) * n_k128 + k128;
            const uint8_t* sbp = codes + sb_idx * sb;
            const uint8_t* d2p = (sfb_delta != nullptr) ? (sfb_delta + sb_idx * 16) : nullptr;
            for (int lane = 0; lane < 32; ++lane) {
                const int r8 = lane >> 2, t = lane & 3;
                const float rs0 = host_fp16_to_f32(row_scale_fp16[n16 * 16 + r8]);
                const float rs1 = host_fp16_to_f32(row_scale_fp16[n16 * 16 + 8 + r8]);
                const uint8_t d0 = (d2p != nullptr) ? d2p[r8] : 0u;
                const uint8_t d1 = (d2p != nullptr) ? d2p[8 + r8] : 0u;
                if (rate == kRateDual2) {
                    uint32_t c0h[4] = {0,0,0,0}, c1h[4] = {0,0,0,0}, c0l[4] = {0,0,0,0}, c1l[4] = {0,0,0,0};
                    host_load_lane(sbp,       1, lane, c0h, c1h);
                    host_load_lane(sbp + 512, 1, lane, c0l, c1l);
                    for (int ks = 0; ks < 4; ++ks) {
                        const float sc0 = rs0 * b32_delta2_mult_f32((d0 >> (2 * ks)) & 3u);
                        const float sc1 = rs1 * b32_delta2_mult_f32((d1 >> (2 * ks)) & 3u);
                        const int kb = (k128 * 4 + ks) * 32;
                        uint32_t bh0, bh1, bl0, bl1;
                        bvt32_unpack_qmma_r<1>(c0h[ks], bh0, bh1);
                        bvt32_unpack_qmma_r<1>(c0l[ks], bl0, bl1);
                        for (int j = 0; j < 4; ++j) {
                            const float v0 = b32_e2m1_nib_f32((bh0 >> (8 * j + 2)) & 0xFu) + 0.25f * b32_e2m1_nib_f32((bl0 >> (8 * j + 2)) & 0xFu);
                            const float v1 = b32_e2m1_nib_f32((bh1 >> (8 * j + 2)) & 0xFu) + 0.25f * b32_e2m1_nib_f32((bl1 >> (8 * j + 2)) & 0xFu);
                            out_nk[static_cast<size_t>(n16 * 16 + r8) * K + kb + t * 4 + j]      = v0 * sc0;
                            out_nk[static_cast<size_t>(n16 * 16 + r8) * K + kb + 16 + t * 4 + j] = v1 * sc0;
                        }
                        bvt32_unpack_qmma_r<1>(c1h[ks], bh0, bh1);
                        bvt32_unpack_qmma_r<1>(c1l[ks], bl0, bl1);
                        for (int j = 0; j < 4; ++j) {
                            const float v0 = b32_e2m1_nib_f32((bh0 >> (8 * j + 2)) & 0xFu) + 0.25f * b32_e2m1_nib_f32((bl0 >> (8 * j + 2)) & 0xFu);
                            const float v1 = b32_e2m1_nib_f32((bh1 >> (8 * j + 2)) & 0xFu) + 0.25f * b32_e2m1_nib_f32((bl1 >> (8 * j + 2)) & 0xFu);
                            out_nk[static_cast<size_t>(n16 * 16 + 8 + r8) * K + kb + t * 4 + j]      = v0 * sc1;
                            out_nk[static_cast<size_t>(n16 * 16 + 8 + r8) * K + kb + 16 + t * 4 + j] = v1 * sc1;
                        }
                    }
                } else {
                    uint32_t c0[4] = {0,0,0,0}, c1[4] = {0,0,0,0};
                    host_load_lane(sbp, rate, lane, c0, c1);
                    for (int ks = 0; ks < 4; ++ks) {
                        const float sc0 = rs0 * b32_delta2_mult_f32((d0 >> (2 * ks)) & 3u);
                        const float sc1 = rs1 * b32_delta2_mult_f32((d1 >> (2 * ks)) & 3u);
                        const int kb = (k128 * 4 + ks) * 32;
                        uint32_t b0, b1;
                        bvt32_unpack_qmma_generic(c0[ks], rate, b0, b1);
                        for (int j = 0; j < 4; ++j) {
                            out_nk[static_cast<size_t>(n16 * 16 + r8) * K + kb + t * 4 + j]      = b32_e2m1_nib_f32((b0 >> (8 * j + 2)) & 0xFu) * sc0;
                            out_nk[static_cast<size_t>(n16 * 16 + r8) * K + kb + 16 + t * 4 + j] = b32_e2m1_nib_f32((b1 >> (8 * j + 2)) & 0xFu) * sc0;
                        }
                        bvt32_unpack_qmma_generic(c1[ks], rate, b0, b1);
                        for (int j = 0; j < 4; ++j) {
                            out_nk[static_cast<size_t>(n16 * 16 + 8 + r8) * K + kb + t * 4 + j]      = b32_e2m1_nib_f32((b0 >> (8 * j + 2)) & 0xFu) * sc1;
                            out_nk[static_cast<size_t>(n16 * 16 + 8 + r8) * K + kb + 16 + t * 4 + j] = b32_e2m1_nib_f32((b1 >> (8 * j + 2)) & 0xFu) * sc1;
                        }
                    }
                }
            }
        }
    }
}

int bvt_v32_moe_forward(
    const void* w1_codes, const void* w1_offs, const void* w1_rates, const void* w1_row_scale, const void* w1_sfb_delta,
    const void* w2_codes, const void* w2_offs, const void* w2_rates, const void* w2_row_scale, const void* w2_sfb_delta,
    const void* x_bf16,
    const void* prepacked_a,
    const void* prepacked_sf,
    const void* topk_ids,
    const void* topk_weights,
    void* y_out,
    void* scratch, size_t scratch_bytes,
    int M, int top_k, int E, int H, int I,
    int act_type,
    int apply_h128_in,
    int apply_h128_mid,
    int per_route_out,
    int route_out_fp16,
    int enable_pdl,
    int force_regime,
    void* stream_vp
) {
    using namespace bvt_v32;
    if (M <= 0 || top_k <= 0 || E <= 0 || E > kMaxExperts || (H & 127) != 0 || (I & 127) != 0) return -1;
    if (H > 5120 || I > 4096) return -1;
    const size_t R = static_cast<size_t>(M) * static_cast<size_t>(top_k);
    if (R > 65535u) return -5;
    if (scratch_bytes < bvt_v32_scratch_bytes(M, top_k, E, H, I)) return -2;

    int dev_id = 0;
    (void)cudaGetDevice(&dev_id);
    int n_sms = 188;
    size_t smem_per_sm = 102400u;
    if (dev_id >= 0 && dev_id < 64) {
        static std::atomic<int> s_cached_sms[64]{};
        static std::atomic<size_t> s_cached_smem[64]{};
        int cached_s = s_cached_sms[dev_id].load(std::memory_order_acquire);
        if (cached_s <= 0) {
            cudaDeviceProp prop{};
            (void)cudaGetDeviceProperties(&prop, dev_id);
            cached_s = (prop.multiProcessorCount > 0) ? prop.multiProcessorCount : 188;
            const size_t smem_v = (prop.sharedMemPerMultiprocessor > 0) ? prop.sharedMemPerMultiprocessor : 102400u;
            s_cached_smem[dev_id].store(smem_v, std::memory_order_relaxed);
            s_cached_sms[dev_id].store(cached_s, std::memory_order_release);
        }
        n_sms = cached_s;
        smem_per_sm = s_cached_smem[dev_id].load(std::memory_order_relaxed);
    } else {
        cudaDeviceProp prop{};
        (void)cudaGetDeviceProperties(&prop, dev_id);
        n_sms = (prop.multiProcessorCount > 0) ? prop.multiProcessorCount : 188;
        smem_per_sm = (prop.sharedMemPerMultiprocessor > 0) ? prop.sharedMemPerMultiprocessor : 102400u;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_vp);
    const bool use_pdl = (enable_pdl != 0);

    uint8_t* base = static_cast<uint8_t*>(scratch);
    const size_t max_tiles = static_cast<size_t>(E) + R;
    const size_t r_dec = (R < 64u) ? R : 64u;
    const size_t mid_mxfp8 = align256(R * I) + align256(R * (I >> 5));
    const size_t mid_dec_f16 = align256(r_dec * I * sizeof(uint16_t));
    const size_t mid_union = (mid_mxfp8 > mid_dec_f16) ? mid_mxfp8 : mid_dec_f16;
    if (force_regime == 0 && R > 64u) return -2;
    size_t off = 0;
    uint8_t* d_pa   = base + off; off += align256(static_cast<size_t>(M) * H);
    uint8_t* d_sf   = base + off; off += align256(static_cast<size_t>(M) * (H >> 5));
    half* d_act_raw = reinterpret_cast<half*>(base + off);
    uint8_t* d_ia   = base + off;
    uint8_t* d_isf  = base + off + align256(R * I);
    off += mid_union;
    void* d_rt_tmp  = base + off; off += align256(R * H * sizeof(uint16_t));
    int32_t* d_ecnt = reinterpret_cast<int32_t*>(base + off);
    int32_t* d_eoff = d_ecnt + (E + 1);
    int32_t* d_ecur = d_eoff + (E + 1);
    off += align256(static_cast<size_t>(E + 1) * 4 * sizeof(int32_t));
    int32_t* d_stok = reinterpret_cast<int32_t*>(base + off);
    int32_t* d_srt  = d_stok + R;
    off += align256(R * 2 * sizeof(int32_t));
    int32_t* d_teid = reinterpret_cast<int32_t*>(base + off);
    int32_t* d_toff = d_teid + max_tiles;
    int32_t* d_tcnt = d_toff + max_tiles;
    off += align256(max_tiles * 3 * sizeof(int32_t));
    int32_t* d_ntiles = reinterpret_cast<int32_t*>(base + off);
    int32_t* d_wctr0  = d_ntiles + 1;
    int32_t* d_wctr1  = d_ntiles + 2;

    const uint8_t* pa_use = static_cast<const uint8_t*>(prepacked_a);
    const uint8_t* sf_use = static_cast<const uint8_t*>(prepacked_sf);

    if (pa_use == nullptr) {
        if (x_bf16 == nullptr) return -4;
        const int n_warps = M * (H >> 7);
        cudaError_t err = launch_with_pdl(
            k_bvt32_prep_a_mxfp8, dim3((n_warps + 7) >> 3), dim3(256), 0, stream, use_pdl,
            static_cast<const __nv_bfloat16*>(x_bf16), d_pa, d_sf, M, H, apply_h128_in
        );
        if (err != cudaSuccess) return -10;
        pa_use = d_pa; sf_use = d_sf;
    }

    int regime = force_regime;
    if (regime < 0) {
        if (M <= 128 && R <= 24u) regime = 0;
        else if (M <= 128)        regime = 1;
        else                      regime = 2;
    }

    void* routes_dst = per_route_out ? y_out : d_rt_tmp;
    const int rt_fp16 = per_route_out ? route_out_fp16 : 1;

    const auto* w1c  = static_cast<const uint8_t*>(w1_codes);
    const auto* w1o  = static_cast<const int64_t*>(w1_offs);
    const auto* w1r  = static_cast<const uint8_t*>(w1_rates);
    const auto* w1rs = static_cast<const half*>(w1_row_scale);
    const auto* w1d2 = static_cast<const uint8_t*>(w1_sfb_delta);
    const auto* w2c  = static_cast<const uint8_t*>(w2_codes);
    const auto* w2o  = static_cast<const int64_t*>(w2_offs);
    const auto* w2r  = static_cast<const uint8_t*>(w2_rates);
    const auto* w2rs = static_cast<const half*>(w2_row_scale);
    const auto* w2d2 = static_cast<const uint8_t*>(w2_sfb_delta);
    const auto* tids = static_cast<const int32_t*>(topk_ids);
    const auto* twts = static_cast<const float*>(topk_weights);

    cudaError_t err = cudaSuccess;
    if (regime == 0) {
        if (act_type == 1) {
            dim3 g1(I >> 4, static_cast<unsigned int>(R));
            const size_t smem_w1 = dec_wave_balance_smem(static_cast<size_t>(I >> 4) * R, n_sms, smem_per_sm, 10240u);
            err = launch_with_pdl(k_bvt32_dec_w1_fused_silu, g1, dim3(128), smem_w1, stream, use_pdl,
                w1c, w1o, w1r, w1rs, w1d2, pa_use, sf_use, tids, d_act_raw, M, top_k, E, H, I);
        } else {
            dim3 g1(I >> 6, static_cast<unsigned int>(R));
            const size_t smem_w1 = dec_wave_balance_smem(static_cast<size_t>(I >> 6) * R, n_sms, smem_per_sm, 10240u);
            err = launch_with_pdl(k_bvt32_dec_w1_fused_relu2, g1, dim3(128), smem_w1, stream, use_pdl,
                w1c, w1o, w1r, w1rs, w1d2, pa_use, sf_use, tids, d_act_raw, M, top_k, E, H, I);
        }
        if (err != cudaSuccess) return -20;
        const size_t n64_ctas = static_cast<size_t>(H >> 6) * R;
        const bool use_w2_n32 = (n64_ctas <= static_cast<size_t>(n_sms) * 4u) && (((I >> 7) & 1) == 0);
        if (use_w2_n32) {
            dim3 g2(H >> 5, static_cast<unsigned int>(R));
            const size_t smem_w2 = dec_wave_balance_smem(static_cast<size_t>(H >> 5) * R, n_sms, smem_per_sm, 8192u);
            err = launch_with_pdl(k_bvt32_dec_w2_fused_h128<32>, g2, dim3(128), smem_w2, stream, use_pdl,
                w2c, w2o, w2r, w2rs, w2d2, d_act_raw, tids, routes_dst, rt_fp16, apply_h128_mid, M, top_k, E, H, I);
        } else {
            dim3 g2(H >> 6, static_cast<unsigned int>(R));
            const size_t smem_w2 = dec_wave_balance_smem(n64_ctas, n_sms, smem_per_sm, 8192u);
            err = launch_with_pdl(k_bvt32_dec_w2_fused_h128<64>, g2, dim3(128), smem_w2, stream, use_pdl,
                w2c, w2o, w2r, w2rs, w2d2, d_act_raw, tids, routes_dst, rt_fp16, apply_h128_mid, M, top_k, E, H, I);
        }
        if (err != cudaSuccess) return -21;
    } else if (regime == 1) {
        err = launch_with_pdl(k_bvt32_route_group, dim3(1), dim3(256), 0, stream, use_pdl,
            tids, d_ecnt, d_eoff, d_ecur, d_stok, d_srt, d_teid, d_toff, d_tcnt, d_ntiles, d_wctr0, d_wctr1,
            per_route_out ? routes_dst : nullptr, rt_fp16, H,
            M, top_k, E, 4);
        if (err != cudaSuccess) return -30;
        const int grid_m16 = n_sms * 4;
        if (act_type == 1) {
            err = launch_with_pdl(k_bvt32_m16_w1_fused<1>, dim3(grid_m16), dim3(128), 0, stream, use_pdl,
                w1c, w1o, w1r, w1rs, w1d2, pa_use, sf_use, d_stok, d_teid, d_toff, d_tcnt, d_ntiles, d_wctr0,
                d_ia, d_isf, apply_h128_mid, H, I);
        } else {
            err = launch_with_pdl(k_bvt32_m16_w1_fused<0>, dim3(grid_m16), dim3(128), 0, stream, use_pdl,
                w1c, w1o, w1r, w1rs, w1d2, pa_use, sf_use, d_stok, d_teid, d_toff, d_tcnt, d_ntiles, d_wctr0,
                d_ia, d_isf, apply_h128_mid, H, I);
        }
        if (err != cudaSuccess) return -31;
        err = launch_with_pdl(k_bvt32_m16_w2, dim3(grid_m16), dim3(128), 0, stream, use_pdl,
            w2c, w2o, w2r, w2rs, w2d2, d_ia, d_isf, d_srt, d_teid, d_toff, d_tcnt, d_ntiles, d_wctr1,
            routes_dst, rt_fp16, H, I);
        if (err != cudaSuccess) return -32;
    } else {
        err = launch_with_pdl(k_bvt32_route_group, dim3(1), dim3(256), 0, stream, use_pdl,
            tids, d_ecnt, d_eoff, d_ecur, d_stok, d_srt, d_teid, d_toff, d_tcnt, d_ntiles, d_wctr0, d_wctr1,
            per_route_out ? routes_dst : nullptr, rt_fp16, H,
            M, top_k, E, 7);
        if (err != cudaSuccess) return -40;
        if (act_type == 1) {
            err = launch_with_pdl(k_bvt32_ws_fc1_fused_m128_silu, dim3(n_sms), dim3(384), 0, stream, use_pdl,
                w1c, w1o, w1r, w1rs, w1d2, pa_use, sf_use, d_stok, d_teid, d_toff, d_tcnt, d_ntiles, d_wctr0,
                d_ia, d_isf, apply_h128_mid, H, I);
        } else {
            err = launch_with_pdl(k_bvt32_ws_fc1_fused_m128_relu2, dim3(n_sms * 2), dim3(192), 0, stream, use_pdl,
                w1c, w1o, w1r, w1rs, w1d2, pa_use, sf_use, d_stok, d_teid, d_toff, d_tcnt, d_ntiles, d_wctr0,
                d_ia, d_isf, apply_h128_mid, H, I);
        }
        if (err != cudaSuccess) return -41;
        const int grid_fc2 = n_sms * 2;
        if (w2d2 != nullptr) {
            if (rt_fp16) {
                err = launch_with_pdl(k_bvt32_ws_fc2_m128<1, true>, dim3(grid_fc2), dim3(192), 0, stream, use_pdl,
                    w2c, w2o, w2r, w2rs, w2d2, d_ia, d_isf, d_srt, d_teid, d_toff, d_tcnt, d_ntiles, d_wctr1,
                    routes_dst, H, I);
            } else {
                err = launch_with_pdl(k_bvt32_ws_fc2_m128<0, true>, dim3(grid_fc2), dim3(192), 0, stream, use_pdl,
                    w2c, w2o, w2r, w2rs, w2d2, d_ia, d_isf, d_srt, d_teid, d_toff, d_tcnt, d_ntiles, d_wctr1,
                    routes_dst, H, I);
            }
        } else {
            if (rt_fp16) {
                err = launch_with_pdl(k_bvt32_ws_fc2_m128<1, false>, dim3(grid_fc2), dim3(192), 0, stream, use_pdl,
                    w2c, w2o, w2r, w2rs, w2d2, d_ia, d_isf, d_srt, d_teid, d_toff, d_tcnt, d_ntiles, d_wctr1,
                    routes_dst, H, I);
            } else {
                err = launch_with_pdl(k_bvt32_ws_fc2_m128<0, false>, dim3(grid_fc2), dim3(192), 0, stream, use_pdl,
                    w2c, w2o, w2r, w2rs, w2d2, d_ia, d_isf, d_srt, d_teid, d_toff, d_tcnt, d_ntiles, d_wctr1,
                    routes_dst, H, I);
            }
        }
        if (err != cudaSuccess) return -42;
    }

    if (!per_route_out) {
        const int total_vec4 = M * (H >> 2);
        err = launch_with_pdl(k_bvt32_reduce_topk, dim3((total_vec4 + 255) >> 8), dim3(256), 0, stream, use_pdl,
            routes_dst, rt_fp16, tids, twts, static_cast<__nv_bfloat16*>(y_out), M, top_k, E, H);
        if (err != cudaSuccess) return -50;
    }
    return 0;
}

} // extern "C"
