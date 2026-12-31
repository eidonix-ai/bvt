# SPDX-License-Identifier: Apache-2.0
"""Blackwell SM120 Zero-Atomic Tensor-Core Sparse Attention with Fused `dCompressKV` (`bvt41_sparse_attn_rooftop.py`).

Extends `bvt4_sparse_attn_rooftop.py` with zero-extra-launch fused `compress_kv_grad` support:
  - `kv_grad_limit == S`: exact zero-atomic `dQ` + `dKV_win` (identical to v4).
  - `kv_grad_limit > S` (`== kv_all.shape[1]`): computes `dKV_comp = p^T @ dO + dS^T @ Q`
    directly inside `_rooftop_sparse_attn_bwd_dq_kernel` for compressed slots (`idx >= S`)
    with ZERO extra reads of `Q`/`dO`/`KV`/`LSE`/`Delta` and ZERO extra kernel launches!
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from bvt4_sparse_attn_rooftop import (
    _rooftop_sparse_attn_bwd_dkv_win_kernel,
    _rooftop_sparse_attn_fwd_kernel,
)


@triton.jit
def _rooftop_sparse_attn_bwd_dq_and_comp_kernel(
    Q_ptr, KV_ptr, DO_ptr, LSE_ptr, DELTA_ptr, IDXS_ptr, DQ_ptr, DKV_COMP_ptr,
    stride_qb, stride_qm, stride_qh, stride_qd,
    stride_kvb, stride_kvn, stride_kvd,
    stride_lb, stride_lm, stride_lh,
    stride_ib, stride_im, stride_ik,
    stride_dcb, stride_dcn, stride_dcd,
    S,
    topk,
    softmax_scale,
    H_CHUNK: tl.constexpr,
    D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COMPUTE_COMP_DKV: tl.constexpr,
):
    """Exact dQ backward across all topk slots + fused compressed-KV gradient scatter (`idx >= S`)."""
    pos = tl.program_id(0)
    h_blk = tl.program_id(1)
    batch = tl.program_id(2)

    offs_h = h_blk * H_CHUNK + tl.arange(0, H_CHUNK)
    offs_d = tl.arange(0, D)

    q_ptrs = Q_ptr + batch * stride_qb + pos * stride_qm + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd
    do_ptrs = DO_ptr + batch * stride_qb + pos * stride_qm + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs)
    do = tl.load(do_ptrs)
    lse = tl.load(LSE_ptr + batch * stride_lb + pos * stride_lm + offs_h * stride_lh)
    delta = tl.load(DELTA_ptr + batch * stride_lb + pos * stride_lm + offs_h * stride_lh)

    acc_dq = tl.zeros((H_CHUNK, D), dtype=tl.float32)

    num_blocks = tl.cdiv(topk, BLOCK_K)
    for blk in range(0, num_blocks):
        offs_k = blk * BLOCK_K + tl.arange(0, BLOCK_K)
        in_range = offs_k < topk
        idx_ptrs = IDXS_ptr + batch * stride_ib + pos * stride_im + offs_k * stride_ik
        idxs = tl.load(idx_ptrs, mask=in_range, other=-1)
        valid = idxs >= 0
        safe_idxs = tl.where(valid, idxs, 0)

        kv_ptrs = KV_ptr + batch * stride_kvb + safe_idxs[:, None] * stride_kvn + offs_d[None, :] * stride_kvd
        kv = tl.load(kv_ptrs, mask=valid[:, None], other=0.0)

        scores = tl.dot(q, tl.trans(kv), out_dtype=tl.float32) * softmax_scale
        p = tl.where(valid[None, :], tl.exp(scores - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(kv), out_dtype=tl.float32)
        ds = p * (dp - delta[:, None]) * softmax_scale
        acc_dq += tl.dot(ds.to(tl.bfloat16), kv, out_dtype=tl.float32)

        if COMPUTE_COMP_DKV:
            is_comp = valid & (idxs >= S)
            # Only perform compressed dKV matmuls + atomic scatter if this block has any compressed indices
            # (sliding window is packed into the first W slots, so window-only blocks skip this cleanly).
            has_comp = tl.sum(is_comp.to(tl.int32), axis=0) > 0
            if has_comp:
                p_c = tl.where(is_comp[None, :], p, 0.0).to(tl.bfloat16)
                ds_c = tl.where(is_comp[None, :], ds, 0.0).to(tl.bfloat16)
                dkv_blk = tl.dot(tl.trans(p_c), do, out_dtype=tl.float32)
                dkv_blk += tl.dot(tl.trans(ds_c), q, out_dtype=tl.float32)
                comp_idxs = tl.where(is_comp, idxs - S, 0)
                dkv_c_ptrs = DKV_COMP_ptr + batch * stride_dcb + comp_idxs[:, None] * stride_dcn + offs_d[None, :] * stride_dcd
                tl.atomic_add(dkv_c_ptrs, dkv_blk, mask=is_comp[:, None])

    dq_ptrs = DQ_ptr + batch * stride_qb + pos * stride_qm + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd
    tl.store(dq_ptrs, acc_dq.to(tl.bfloat16))


class _SparseAttnRooftopV41AutogradFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        softmax_scale: float,
        kv_grad_limit: int,
        window_size: int,
    ) -> torch.Tensor:
        b, s, h, d = q.shape
        topk = topk_idxs.shape[-1]
        assert h == 64 and d == 512, f"Expected (H=64, D=512), got ({h}, {d})"
        q_c = q.contiguous()
        kv_c = kv.contiguous()
        idxs_c = topk_idxs.contiguous()
        sink_f = attn_sink.float().contiguous()
        o = torch.empty_like(q_c)
        lse = torch.empty((b, s, h), dtype=torch.float32, device=q.device)

        H_CHUNK = 32
        _rooftop_sparse_attn_fwd_kernel[(s, h // H_CHUNK, b)](
            q_c, kv_c, o, lse, sink_f, idxs_c,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            kv_c.stride(0), kv_c.stride(1), kv_c.stride(2),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            idxs_c.stride(0), idxs_c.stride(1), idxs_c.stride(2),
            topk, float(softmax_scale),
            H_CHUNK=H_CHUNK, D=d, BLOCK_K=32, num_warps=4, num_stages=2,
        )
        ctx.save_for_backward(q_c, kv_c, o, lse, sink_f, idxs_c)
        ctx.softmax_scale = float(softmax_scale)
        ctx.kv_grad_limit = int(kv_grad_limit) if kv_grad_limit > 0 else s
        ctx.window_size = int(window_size)
        ctx.sink_dtype = attn_sink.dtype
        ctx.kv_dtype = kv.dtype
        return o

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_c, kv_c, o, lse, sink_f, idxs_c = ctx.saved_tensors
        b, s, h, d = q_c.shape
        n_kv = kv_c.shape[1]
        topk = idxs_c.shape[-1]
        do_c = grad_out.to(q_c.dtype).contiguous()
        delta = (do_c.float() * o.float()).sum(dim=-1).contiguous()

        p_sink = torch.exp(sink_f.view(1, 1, h) - lse)
        d_sink = -(p_sink * delta).sum(dim=(0, 1)).to(ctx.sink_dtype)

        want_comp = (ctx.kv_grad_limit > s) and (n_kv > s)
        n_comp = max(n_kv - s, 1)
        dkv_comp = torch.zeros((b, n_comp, d), dtype=torch.float32, device=q_c.device) if want_comp else torch.empty((1, 1, 1), dtype=torch.float32, device=q_c.device)

        dq = torch.empty_like(q_c)
        H_CHUNK = 16 if want_comp else 32
        _rooftop_sparse_attn_bwd_dq_and_comp_kernel[(s, h // H_CHUNK, b)](
            q_c, kv_c, do_c, lse, delta, idxs_c, dq, dkv_comp,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            kv_c.stride(0), kv_c.stride(1), kv_c.stride(2),
            lse.stride(0), lse.stride(1), lse.stride(2),
            idxs_c.stride(0), idxs_c.stride(1), idxs_c.stride(2),
            dkv_comp.stride(0), dkv_comp.stride(1), dkv_comp.stride(2),
            s, topk, ctx.softmax_scale,
            H_CHUNK=H_CHUNK, D=d, BLOCK_K=32, COMPUTE_COMP_DKV=want_comp,
            num_warps=4, num_stages=1 if want_comp else 2,
        )

        dkv_win = torch.empty((b, s, d), dtype=torch.bfloat16, device=q_c.device)
        BLOCK_K = 16
        _rooftop_sparse_attn_bwd_dkv_win_kernel[(triton.cdiv(s, BLOCK_K), b)](
            q_c, kv_c, do_c, lse, delta, dkv_win,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            kv_c.stride(0), kv_c.stride(1), kv_c.stride(2),
            dkv_win.stride(0), dkv_win.stride(1), dkv_win.stride(2),
            lse.stride(0), lse.stride(1), lse.stride(2),
            s, ctx.window_size, ctx.softmax_scale,
            H_STEP=32, D=d, BLOCK_K=BLOCK_K, num_warps=4, num_stages=1,
        )
        if n_kv > s:
            tail = dkv_comp.to(ctx.kv_dtype) if want_comp else kv_c.new_zeros((b, n_kv - s, d))
            dkv = torch.cat((dkv_win.to(ctx.kv_dtype), tail), dim=1)
        else:
            dkv = dkv_win.to(ctx.kv_dtype)
        return dq, dkv, d_sink, None, None, None, None


def sparse_attn_rooftop_v41(
    q: torch.Tensor,
    kv_all: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
    *,
    kv_grad_limit: int,
    window_size: int = 128,
) -> torch.Tensor:
    return _SparseAttnRooftopV41AutogradFn.apply(
        q, kv_all, attn_sink, topk_idxs, float(softmax_scale), int(kv_grad_limit), int(window_size)
    )
