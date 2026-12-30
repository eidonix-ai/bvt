// SPDX-License-Identifier: Apache-2.0
// 1-Launch Batched Mixed-Rate BVT v5 PURE (`hyb_n32k64`, `hash_msb_d2`, `HYB-INT8`) SM120 GPU Unpacker!
// Uses exact 2-op carry-free 0-safe SWAR s8 negation (`(p + bias) ^ bias`).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

static constexpr uint32_t HYB_HMUL = 0x61C86A4Du;
static constexpr uint32_t HYB_HADD = 0x85EBCA6Bu;

__device__ __forceinline__ uint4 ldg_nc_v4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ldg_nc_v2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ldg_nc_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t decode_pair_s8x2_d2(
    uint32_t win, const uint16_t* __restrict__ s_lut
) {
    uint32_t h = win * HYB_HMUL + HYB_HADD;
    uint32_t p = (uint32_t)s_lut[(h >> 18) & 0xFFFu];
    uint32_t s = h >> 30;
    uint32_t m01 = (s * 0x0081u) & 0x0101u;
    uint32_t bias = 0x8080u - m01;
    return (uint16_t)((p + bias) ^ bias);
}

__device__ __forceinline__ void load_lane_striped_dyn(
    const uint8_t* sb_base, int lane, int k_step, uint32_t u[8]
) {
    if (k_step == 3) {
        uint2 v0 = ldg_nc_v2(reinterpret_cast<const uint2*>(sb_base) + lane);
        u[0] = v0.x; u[1] = v0.y;
        u[2] = ldg_nc_u32(reinterpret_cast<const uint32_t*>(sb_base + 256) + lane);
    } else if (k_step == 4) {
        uint4 v0 = ldg_nc_v4(reinterpret_cast<const uint4*>(sb_base) + lane);
        u[0] = v0.x; u[1] = v0.y; u[2] = v0.z; u[3] = v0.w;
    } else if (k_step == 5) {
        uint4 v0 = ldg_nc_v4(reinterpret_cast<const uint4*>(sb_base) + lane);
        u[0] = v0.x; u[1] = v0.y; u[2] = v0.z; u[3] = v0.w;
        u[4] = ldg_nc_u32(reinterpret_cast<const uint32_t*>(sb_base + 512) + lane);
    } else if (k_step == 6) {
        uint4 v0 = ldg_nc_v4(reinterpret_cast<const uint4*>(sb_base) + lane);
        uint2 v1 = ldg_nc_v2(reinterpret_cast<const uint2*>(sb_base + 512) + lane);
        u[0] = v0.x; u[1] = v0.y; u[2] = v0.z; u[3] = v0.w;
        u[4] = v1.x; u[5] = v1.y;
    } else if (k_step == 7) {
        uint4 v0 = ldg_nc_v4(reinterpret_cast<const uint4*>(sb_base) + lane);
        uint2 v1 = ldg_nc_v2(reinterpret_cast<const uint2*>(sb_base + 512) + lane);
        u[0] = v0.x; u[1] = v0.y; u[2] = v0.z; u[3] = v0.w;
        u[4] = v1.x; u[5] = v1.y;
        u[6] = ldg_nc_u32(reinterpret_cast<const uint32_t*>(sb_base + 768) + lane);
    } else {
        uint4 v0 = ldg_nc_v4(reinterpret_cast<const uint4*>(sb_base) + lane);
        uint4 v1 = ldg_nc_v4(reinterpret_cast<const uint4*>(sb_base + 512) + lane);
        u[0] = v0.x; u[1] = v0.y; u[2] = v0.z; u[3] = v0.w;
        u[4] = v1.x; u[5] = v1.y; u[6] = v1.z; u[7] = v1.w;
    }
}

__device__ __forceinline__ int rate_id_to_kstep(int rid) {
    if (rid == 0) return 3;
    if (rid == 1) return 4;
    if (rid == 3) return 5;
    if (rid == 5) return 6;
    if (rid == 6) return 7;
    return 8;
}

__global__ void bvt5_unpack_batched_int8_bf16_kernel(
    const uint8_t* __restrict__ codes_all,
    const int64_t* __restrict__ expert_offs,
    const uint8_t* __restrict__ expert_rates,
    const float* __restrict__ row_scales_scaled, // [E_loc, N] fp32 (eff_rs * inv_lut_rms)
    const uint16_t* __restrict__ g_lut_u16,
    __nv_bfloat16* __restrict__ out_bf16,
    int E_loc,
    int N,
    int K,
    int out_n_off,
    int out_k_off,
    int out_stride_n,
    size_t out_stride_e,
    uint32_t s_bits_packed,
    int split_gu_stride
) {
    __shared__ __align__(16) uint16_t s_lut[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_lut[i] = g_lut_u16[i];
    __syncthreads();

    const int n_sb_n = N >> 5;
    const int n_sb_k = K >> 6;
    const int sb_per_e = n_sb_n * n_sb_k;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int g_warp = blockIdx.x * warps_per_cta + warp_in_cta;
    const int e = g_warp / sb_per_e;
    if (e >= E_loc) return;
    const int sb_idx = g_warp - e * sb_per_e;
    const int sb_n = sb_idx / n_sb_k;
    const int sb_k = sb_idx - sb_n * n_sb_k;

    const int rid = (int)expert_rates[e];
    const int k_step = rate_id_to_kstep(rid);
    const int s_bits = (int)((s_bits_packed >> (rid * 4)) & 0xFu);
    const uint32_t win_mask = (1u << (s_bits + k_step)) - 1u;

    const int r = lane >> 2;
    const int t4 = lane & 3;
    const int next_lane = (lane & 0x1C) | ((lane + 1) & 3);

    const float* rs_e = row_scales_scaled + (size_t)e * (size_t)N;
    const int local_row_base = (sb_n << 5) + r;
    float rs4[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) rs4[ni] = rs_e[local_row_base + (ni << 3)];

    const uint8_t* sb_base = codes_all + expert_offs[e] + (size_t)sb_idx * (size_t)(128 * k_step);
    uint32_t raw_u32[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    load_lane_striped_dyn(sb_base, lane, k_step, raw_u32);
    const uint16_t* raw_hw = reinterpret_cast<const uint16_t*>(raw_u32);

    __nv_bfloat16* out_e = out_bf16 + (size_t)e * out_stride_e;
    const int half_n = N >> 1;
    int dst_rows[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int lr = local_row_base + (ni << 3);
        dst_rows[ni] = (split_gu_stride > 0 && lr >= half_n)
            ? (out_n_off + split_gu_stride + (lr - half_n))
            : (out_n_off + lr);
    }

    #pragma unroll
    for (int ab = 0; ab < 2; ++ab) {
        uint16_t hw_arr[9];
        for (int i = 0; i < k_step; ++i) hw_arr[i] = raw_hw[ab * k_step + i];
        uint32_t halo16 = __shfl_sync(0xFFFFFFFFu, (uint32_t)hw_arr[0], next_lane);
        hw_arr[k_step] = (uint16_t)halo16;

        uint32_t w[5] = {0u, 0u, 0u, 0u, 0u};
        for (int i = 0; i <= k_step; ++i) {
            w[i >> 1] |= ((uint32_t)hw_arr[i]) << ((i & 1) << 4);
        }

        const int k32_base = out_k_off + (sb_k << 6) + (ab << 5);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int bit_pos = j * k_step;
            const int wi = bit_pos >> 5;
            const int bo = bit_pos & 31;
            uint32_t win = (w[wi] >> bo);
            if (bo + s_bits + k_step > 32) win |= (w[wi + 1] << (32 - bo));
            win &= win_mask;

            uint16_t s2 = decode_pair_s8x2_d2(win, s_lut);
            float f0 = (float)(int8_t)(s2 & 0xFFu);
            float f1 = (float)(int8_t)(s2 >> 8);

            const int ni = j >> 2;
            const int half = (j >> 1) & 1;
            const int j2 = (j & 1) << 1;
            const float sc = rs4[ni];
            __nv_bfloat162 b2 = __floats2bfloat162_rn(f0 * sc, f1 * sc);
            const int col = k32_base + (half << 4) + (t4 << 2) + j2;
            const size_t off = (size_t)dst_rows[ni] * (size_t)out_stride_n + (size_t)col;
            *reinterpret_cast<__nv_bfloat162*>(out_e + off) = b2;
        }
    }
}

extern "C" int bvt5_unpack_batched_int8_bf16_cuda(
    const uint8_t* codes_all, const int64_t* expert_offs, const uint8_t* expert_rates,
    const float* row_scales_scaled, const uint16_t* g_lut_u16, void* out_bf16,
    int E_loc, int N, int K, int out_n_off, int out_k_off, int out_stride_n, int64_t out_stride_e,
    uint32_t s_bits_packed, int split_gu_stride, cudaStream_t stream
) {
    if (E_loc <= 0 || N <= 0 || K <= 0) return 0;
    const int total_sb = E_loc * (N >> 5) * (K >> 6);
    constexpr int WARPS = 4;
    const int grid = (total_sb + WARPS - 1) / WARPS;
    bvt5_unpack_batched_int8_bf16_kernel<<<grid, WARPS * 32, 0, stream>>>(
        codes_all, expert_offs, expert_rates, row_scales_scaled, g_lut_u16,
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        E_loc, N, K, out_n_off, out_k_off, out_stride_n, (size_t)out_stride_e, s_bits_packed, split_gu_stride
    );
    return (int)cudaGetLastError();
}
