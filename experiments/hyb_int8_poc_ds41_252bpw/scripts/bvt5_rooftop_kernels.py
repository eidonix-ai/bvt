# SPDX-License-Identifier: Apache-2.0
"""Blackwell SM120 Hardware-Rooftop Fused Kernels for BVT v5 PURE (`HYB-INT8` + Per-Token `INT8` MoE Activations)."""
from __future__ import annotations

import sys
import torch
import triton
import triton.language as tl

for _p in ("/data/bvt5_research", "/data/bvt4_ds41_245bpw/scripts"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bvt4_rooftop_kernels import (
    _segmented_dot_pgu_kernel,
    bf16_row_dot,
    fused_h128_k32_inv,
)
from bvt5_codec import get_butterfly_int8_lib


def fused_h128_k32_int8_pack(x_bf16: torch.Tensor) -> torch.Tensor:
    """1-kernel exact warp-butterfly H128 -> K32_PERM -> Per-Token INT8 pack (`[M, K]` -> `[M, K+4]` uint8)."""
    assert x_bf16.ndim == 2 and x_bf16.is_cuda and x_bf16.dtype == torch.bfloat16
    M, K = x_bf16.shape
    assert K % 128 == 0
    out = torch.empty((M, K + 4), dtype=torch.uint8, device=x_bf16.device)
    if M == 0:
        return out
    lib = get_butterfly_int8_lib()
    xc = x_bf16.contiguous()
    st = torch.cuda.current_stream(x_bf16.device).cuda_stream
    rc = lib.h128_k32_int8_pack_cuda(xc.data_ptr(), out.data_ptr(), M, K, st)
    assert rc == 0, f"h128_k32_int8_pack_cuda rc={rc}"
    return out


def int8_unpack_dispatch(packed_u8: torch.Tensor, K: int) -> torch.Tensor:
    """1-kernel unpack Per-Token INT8 (`[M, K+4]` uint8 -> `[M, K]` bf16)."""
    assert packed_u8.ndim == 2 and packed_u8.is_cuda and packed_u8.shape[1] == K + 4
    M = packed_u8.shape[0]
    out = torch.empty((M, K), dtype=torch.bfloat16, device=packed_u8.device)
    if M == 0:
        return out
    lib = get_butterfly_int8_lib()
    pc = packed_u8.contiguous()
    st = torch.cuda.current_stream(packed_u8.device).cuda_stream
    rc = lib.int8_unpack_to_bf16_cuda(pc.data_ptr(), out.data_ptr(), M, K, st)
    assert rc == 0, f"int8_unpack_to_bf16_cuda rc={rc}"
    return out


def fused_swiglu_h128_k32_int8_qdq_fwd(pgu_bf16: torch.Tensor, tp_size: int = 2) -> torch.Tensor:
    """1-kernel exact warp-butterfly SwiGLU_cap10 -> H128 -> K32_PERM -> Per-TP-Rank Per-Token INT8 QDQ BF16."""
    assert pgu_bf16.ndim == 2 and pgu_bf16.is_cuda and pgu_bf16.dtype == torch.bfloat16
    M, two_I = pgu_bf16.shape
    I_dim = two_I // 2
    assert (I_dim // tp_size) % 128 == 0
    out = torch.empty((M, I_dim), dtype=torch.bfloat16, device=pgu_bf16.device)
    if M == 0:
        return out
    lib = get_butterfly_int8_lib()
    pc = pgu_bf16.contiguous()
    st = torch.cuda.current_stream(pgu_bf16.device).cuda_stream
    rc = lib.swiglu_fwht128_k32_int8_qdq_fwd_cuda(pc.data_ptr(), out.data_ptr(), M, I_dim, int(tp_size), st)
    assert rc == 0, f"swiglu_fwht128_k32_int8_qdq_fwd_cuda rc={rc}"
    return out


def fused_swiglu_int8_bwd_and_scale_dot(
    pgu_bf16: torch.Tensor,
    d_mid_q_bf16: torch.Tensor,
    offs_i32: torch.Tensor,
    n_local: int,
    *,
    tp_size: int = 2,
    w_sorted: torch.Tensor | None = None,
    return_d_wts: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Returns `(mid_q, d_pgu, dot_g [E, I], dot_u [E, I], d_w_sorted [M] or None)` with exact Per-TP-Rank INT8."""
    M, two_I = pgu_bf16.shape
    I_dim = two_I // 2
    dev = pgu_bf16.device
    mid_q = torch.empty((M, I_dim), dtype=torch.bfloat16, device=dev)
    d_pgu = torch.empty((M, two_I), dtype=torch.bfloat16, device=dev)
    dot_g = torch.zeros((n_local, I_dim), dtype=torch.float32, device=dev)
    dot_u = torch.zeros((n_local, I_dim), dtype=torch.float32, device=dev)
    dw_num = torch.zeros((M,), dtype=torch.float32, device=dev) if return_d_wts else torch.empty((1,), dtype=torch.float32, device=dev)
    if M == 0:
        return mid_q, d_pgu, dot_g, dot_u, (dw_num if return_d_wts else None)

    pgu_c = pgu_bf16.contiguous()
    dmid_c = d_mid_q_bf16.contiguous()
    lib = get_butterfly_int8_lib()
    st = torch.cuda.current_stream(dev).cuda_stream
    rc = lib.swiglu_fwht128_k32_int8_bwd_cuda(
        pgu_c.data_ptr(), dmid_c.data_ptr(), mid_q.data_ptr(), d_pgu.data_ptr(),
        dw_num.data_ptr(), M, I_dim, int(tp_size), 1 if return_d_wts else 0, st,
    )
    assert rc == 0, f"swiglu_fwht128_k32_int8_bwd_cuda rc={rc}"
    _segmented_dot_pgu_kernel[(n_local, I_dim // 128)](
        pgu_c, d_pgu, offs_i32.contiguous(), dot_g, dot_u,
        I_DIM=I_dim, BLOCK_M=64, BLOCK_K=128, num_warps=4, num_stages=2,
    )
    d_w_sorted = None
    if return_d_wts:
        assert w_sorted is not None
        wf = w_sorted.float()
        d_w_sorted = torch.where(wf.abs() > 1e-12, dw_num / torch.where(wf.abs() > 1e-12, wf, torch.ones_like(wf)), torch.zeros_like(wf))
    return mid_q, d_pgu, dot_g, dot_u, d_w_sorted


@triton.jit
def _i8_rowscale_to_bf16_kernel(
    i8_ptr, sc_ptr, out_ptr,
    K: tl.constexpr, BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    kb = tl.program_id(1)
    offs = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    sc = tl.load(sc_ptr + row).to(tl.float32)
    base = row.to(tl.int64) * K + offs
    q = tl.load(i8_ptr + base).to(tl.float32)
    tl.store(out_ptr + base, (q * sc).to(tl.bfloat16))


@triton.jit
def _i8_rowscale_w2_to_bf16_kernel(
    i8_ptr, sc0_ptr, sc1_ptr, out_ptr,
    K_FULL: tl.constexpr, I_LOC: tl.constexpr, BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    kb = tl.program_id(1)
    col0 = kb * BLOCK_K
    offs = col0 + tl.arange(0, BLOCK_K)
    sc = tl.load(sc0_ptr + row).to(tl.float32) if col0 < I_LOC else tl.load(sc1_ptr + row).to(tl.float32)
    base = row.to(tl.int64) * K_FULL + offs
    q = tl.load(i8_ptr + base).to(tl.float32)
    tl.store(out_ptr + base, (q * sc).to(tl.bfloat16))


def dequant_w13_i8_to_bf16(w13_i8: torch.Tensor, rs_w13: torch.Tensor, out: torch.Tensor) -> None:
    E, N, K = w13_i8.shape
    BLOCK_K = 1024 if (K % 1024 == 0) else 256
    _i8_rowscale_to_bf16_kernel[(E * N, K // BLOCK_K)](
        w13_i8, rs_w13.contiguous(), out, K=K, BLOCK_K=BLOCK_K, num_warps=4,
    )


def dequant_w2_i8_to_bf16(w2_i8: torch.Tensor, rs0: torch.Tensor, rs1: torch.Tensor, out: torch.Tensor) -> None:
    E, N, K_FULL = w2_i8.shape
    I_LOC = K_FULL // 2
    BLOCK_K = 128
    _i8_rowscale_w2_to_bf16_kernel[(E * N, K_FULL // BLOCK_K)](
        w2_i8, rs0.contiguous(), rs1.contiguous(), out, K_FULL=K_FULL, I_LOC=I_LOC, BLOCK_K=BLOCK_K, num_warps=4,
    )
