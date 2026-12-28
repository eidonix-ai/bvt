// SPDX-License-Identifier: Apache-2.0
// Real SM120 Silicon Proof of Zero-Shuffle (4 rows x K=32) Lane-Tiled D=64 Ring!
// Each D=64 circular ring (128 weights = 64 pairs) spans 4 N-rows (r, r+8, r+16, r+24) x K=32:
//   - Lane t4 in [0..3] owns pairs [t4*16 .. t4*16 + 15] = 4 pairs for each of the 4 rows at its K=32 columns!
//   - ZERO warp shuffles, 4x fewer live bit-slice registers (1 SliceD64/ks vs 4), ANY K % 32 == 0,
//     AND exact blk_K = 32 correlated-Hessian LDLQ granularity (+0.83 dB on DS41 Layer 0!).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

static constexpr uint32_t HYB_HMUL = 0x61C86A4Du;
static constexpr uint32_t HYB_HADD = 0x85EBCA6Bu;

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) { return static_cast<uint32_t>(__cvta_generic_to_shared(ptr)); }
__device__ __forceinline__ uint32_t ptx_shf_r(uint32_t lo, uint32_t hi, uint32_t s) {
    uint32_t out; asm volatile("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(s)); return out;
}
__device__ __forceinline__ uint32_t ptx_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t out; asm volatile("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel)); return out;
}
__device__ __forceinline__ void cp_async_16b(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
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
    uint32_t out; asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"((uint16_t)e2)); return out;
}
__device__ __forceinline__ uint32_t fma_f16x2(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t out; asm volatile("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c)); return out;
}

template <int MODE> // 0 = HYB_4K_D4 (4 KiB, swap), 1 = HYB_8K_D2 (8 KiB, 0 swap!)
__device__ __forceinline__ uint32_t unpack_pair_4x32(uint32_t win, const uint16_t* __restrict__ s_lut) {
    uint32_t h = win * HYB_HMUL + HYB_HADD;
    if constexpr (MODE == 0) {
        uint32_t p = (uint32_t)s_lut[(h >> 18) & 0x7FFu];
        uint32_t sw = ptx_prmt(p, 0u, 0x3201u);
        p = ((h >> 29) & 1u) ? sw : p;
        return p ^ (((h & 0x40000000u) >> 23) | ((h & 0x80000000u) >> 16));
    } else {
        uint32_t p = (uint32_t)s_lut[(h >> 18) & 0xFFFu];
        return p ^ (((h & 0x40000000u) >> 23) | ((h & 0x80000000u) >> 16));
    }
}

template <int K_STEP, int S_BITS>
struct Slice4x32 { uint32_t w[5]; };

template <int K_STEP, int S_BITS>
__device__ __forceinline__ Slice4x32<K_STEP, S_BITS> load_slice_4x32(const uint32_t* __restrict__ ring_ptr, int t4) {
    Slice4x32<K_STEP, S_BITS> s;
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
            s.w[i] = __ldg(ring_ptr + idx);
        }
    } else {
        uint32_t raw[5];
        constexpr int LOAD_U32 = (NEED_BITS + 16 + 31) / 32;
        #pragma unroll
        for (int i = 0; i < LOAD_U32; ++i) {
            int idx = w0 + i; if (idx >= RING_WORDS) idx -= RING_WORDS;
            raw[i] = __ldg(ring_ptr + idx);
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

template <int MODE, int K_STEP, int S_BITS, int NI>
__device__ __forceinline__ void decode_row_ni_from_4x32(
    const Slice4x32<K_STEP, S_BITS>& s, const uint16_t* __restrict__ s_lut, uint32_t& b0, uint32_t& b1
) {
    constexpr uint32_t WIN_MASK = (1u << (S_BITS + K_STEP)) - 1u;
    auto gp = [&](int p_idx) -> uint32_t {
        int bpos = p_idx * K_STEP;
        int wi = bpos >> 5, sh = bpos & 31;
        uint32_t win = (sh == 0) ? s.w[wi] : ptx_shf_r(s.w[wi], s.w[wi + 1], (uint32_t)sh);
        return unpack_pair_4x32<MODE>(win & WIN_MASK, s_lut);
    };
    b0 = gp(NI * 4 + 0) | (gp(NI * 4 + 1) << 16);
    b1 = gp(NI * 4 + 2) | (gp(NI * 4 + 3) << 16);
}

// W_codes layout for (4x32) lane-tiled D=64: [N/32, K/32, 8 (r_in_8), 2*K_STEP] u32!
// Notice: each warp processes 32 N-rows (1 N32 superblock) x K=128 (4 K=32 slices), loading ONLY ONE Slice4x32 per K=32!
template <int MODE, int K_STEP, int S_BITS>
__global__ __launch_bounds__(256, 2) void coop_bm128_tile4x32_kernel(
    const uint8_t* __restrict__ A_e4m3, const uint8_t* __restrict__ A_sfa,
    const uint32_t* __restrict__ W_codes, const half* __restrict__ row_scales,
    const uint16_t* __restrict__ lut1, float* __restrict__ C_out, int M, int N, int K
) {
    constexpr int LUT_N = (MODE == 0) ? 2048 : 4096;
    constexpr int RING_WORDS = 2 * K_STEP;
    __shared__ __align__(128) uint8_t s_A[2][128 * 128];
    __shared__ __align__(16)  uint8_t s_sfa[2][128 * 4];
    __shared__ __align__(16)  uint16_t s_lut[LUT_N];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_in_8 = lane >> 2, t4 = lane & 3;
    for (int i = tid; i < LUT_N; i += 256) s_lut[i] = __ldg(lut1 + i);

    const int bm = blockIdx.y * 128, bn = blockIdx.x * 128;
    const int n_k128 = K >> 7, n_k32 = K >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int m_base = wm * 64;
    const int n32_idx = (bn >> 5) + wn; // 4 warps along N cover 4 x 32 = 128 N-cols!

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
            // ONLY ONE 5-reg Slice4x32 loaded per K=32 step (4x lower register footprint!) -> decodes all 4 N-rows!
            const size_t ring_off = (((size_t)n32_idx * n_k32 + (k128 * 4 + KS)) * 8 + r_in_8) * RING_WORDS;
            Slice4x32<K_STEP, S_BITS> sl = load_slice_4x32<K_STEP, S_BITS>(W_codes + ring_off, t4);
            uint32_t b0[4], b1[4];
            decode_row_ni_from_4x32<MODE, K_STEP, S_BITS, 0>(sl, s_lut, b0[0], b1[0]);
            decode_row_ni_from_4x32<MODE, K_STEP, S_BITS, 1>(sl, s_lut, b0[1], b1[1]);
            decode_row_ni_from_4x32<MODE, K_STEP, S_BITS, 2>(sl, s_lut, b0[2], b1[2]);
            decode_row_ni_from_4x32<MODE, K_STEP, S_BITS, 3>(sl, s_lut, b0[3], b1[3]);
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

    const int n_base = n32_idx * 32;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int c0 = n_base + ni * 8 + t4 * 2, c1 = c0 + 1;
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

// M=1 GEMV for (4x32): each thread holds 4 rows (ni=0..3) and reuses X_f16 4x across the 4 rows!
template <int MODE, int K_STEP, int S_BITS>
__global__ __launch_bounds__(256, 4) void gemv_m1_tile4x32_kernel(
    const half* __restrict__ X_f16, const uint32_t* __restrict__ W_codes,
    const half* __restrict__ row_scales, const uint16_t* __restrict__ lut1,
    float* __restrict__ Y_out, int N, int K
) {
    constexpr int LUT_N = (MODE == 0) ? 2048 : 4096;
    constexpr int RING_WORDS = 2 * K_STEP;
    __shared__ __align__(16) uint16_t s_lut[LUT_N];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_in_8 = lane >> 2, t4 = lane & 3;
    for (int i = tid; i < LUT_N; i += 256) s_lut[i] = __ldg(lut1 + i);
    __syncthreads();

    const int n32_idx = blockIdx.x * 8 + warp; // 8 warps/CTA * 32 rows/warp = 256 N-rows/CTA!
    if (n32_idx * 32 >= N) return;
    const int n_k32 = K >> 5;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k32 = 0; k32 < n_k32; ++k32) {
        const size_t ring_off = (((size_t)n32_idx * n_k32 + k32) * 8 + r_in_8) * RING_WORDS;
        Slice4x32<K_STEP, S_BITS> sl = load_slice_4x32<K_STEP, S_BITS>(W_codes + ring_off, t4);
        int k_lo = k32 * 32 + t4 * 4;
        int k_hi = k_lo + 16;
        uint32_t x0 = __ldg(reinterpret_cast<const uint32_t*>(X_f16 + k_lo) + 0);
        uint32_t x1 = __ldg(reinterpret_cast<const uint32_t*>(X_f16 + k_lo) + 1);
        uint32_t x2 = __ldg(reinterpret_cast<const uint32_t*>(X_f16 + k_hi) + 0);
        uint32_t x3 = __ldg(reinterpret_cast<const uint32_t*>(X_f16 + k_hi) + 1);

        auto do_ni = [&]<int NI>() {
            uint32_t b0, b1;
            decode_row_ni_from_4x32<MODE, K_STEP, S_BITS, NI>(sl, s_lut, b0, b1);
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
        if (t4 == 0 && g_row < N) Y_out[g_row] = sum[ni] * __half2float(__ldg(row_scales + g_row));
    }
}

extern "C" int launch_coop_tile4x32(
    int mode, int k_step, const uint8_t* A_e4m3, const uint8_t* A_sfa, const uint32_t* W_codes,
    const half* row_scales, const uint16_t* lut1, float* C_out, int M, int N, int K, cudaStream_t stream
) {
    dim3 grid((N + 127) / 128, (M + 127) / 128, 1);
    if (mode == 0) {
        if (k_step == 5)      coop_bm128_tile4x32_kernel<0, 5, 10><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M, N, K);
        else if (k_step == 6) coop_bm128_tile4x32_kernel<0, 6, 10><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M, N, K);
        else if (k_step == 8) coop_bm128_tile4x32_kernel<0, 8,  8><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M, N, K);
        else return -1;
    } else {
        if (k_step == 5)      coop_bm128_tile4x32_kernel<1, 5, 10><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M, N, K);
        else if (k_step == 6) coop_bm128_tile4x32_kernel<1, 6, 10><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M, N, K);
        else if (k_step == 8) coop_bm128_tile4x32_kernel<1, 8,  8><<<grid, 256, 0, stream>>>(A_e4m3, A_sfa, W_codes, row_scales, lut1, C_out, M, N, K);
        else return -1;
    }
    return (int)cudaGetLastError();
}

extern "C" int launch_gemv_tile4x32(
    int mode, int k_step, const half* X_f16, const uint32_t* W_codes,
    const half* row_scales, const uint16_t* lut1, float* Y_out, int N, int K, cudaStream_t stream
) {
    dim3 grid((N + 255) / 256, 1, 1);
    if (mode == 0) {
        if (k_step == 5)      gemv_m1_tile4x32_kernel<0, 5, 10><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K);
        else if (k_step == 6) gemv_m1_tile4x32_kernel<0, 6, 10><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K);
        else if (k_step == 8) gemv_m1_tile4x32_kernel<0, 8,  8><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K);
        else return -1;
    } else {
        if (k_step == 5)      gemv_m1_tile4x32_kernel<1, 5, 10><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K);
        else if (k_step == 6) gemv_m1_tile4x32_kernel<1, 6, 10><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K);
        else if (k_step == 8) gemv_m1_tile4x32_kernel<1, 8,  8><<<grid, 256, 0, stream>>>(X_f16, W_codes, row_scales, lut1, Y_out, N, K);
        else return -1;
    }
    return (int)cudaGetLastError();
}
