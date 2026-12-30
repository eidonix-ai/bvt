#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""BVT v5 Research Primitives — Unified SM120 GPU Encoder Core for All 10 Experimental Ideas.

Supports arbitrary combinations of:
  - Per-N32-stripe mixed-rate allocation inside each matrix (menu {R150..R400})
  - Native Blackwell HW `sfb` micro-scales (`E8M0` or `E4M3` per K=256 / K=128 / K=64)
  - Cross-block transforms (`FWHT128`, `FWHT256`, `FWHT512`, `SpinQuant` learned O(128))
  - `h_per_row=1` Output-Fisher ring weighting
  - Custom per-layer/proj 8 KiB LUTs in BOTH `MODE=1 (HYB-E4M3)` AND `MODE=3 (HYB-INT8)` + Lloyd-Max refinement
  - Hessian-weighted SVD (`QERA`) low-rank FP8 residual `W = A B + Q_trellis(W - A B)`
  - Exact byte-level iso-bitrate accounting!
"""
from __future__ import annotations

import ctypes
import math
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

for p in (
    "/data/bvt4_ds41_245bpw/scripts",
    "/data/bvt33_pair8k/ptq",
    "/data/trellismx-1214-250bpw-v8-onpolicy/src",
    "/data/prq3-moe-qad/src",
    "/data/ssd2/prq3-moe-qad/src",
):
    if p not in sys.path:
        sys.path.insert(0, p)

from bvt4_codec import (
    BVT4_RATE_IDS,
    BVT4_RATE_SPECS,
    E4M3_POS_F64,
    HYB_HADD,
    HYB_HMUL,
    P1_8K_D2_RMS,
    P1_8K_D2_U16,
    apply_k32_perm,
    fwht128_torch,
    get_device_tables,
    pack_blk32_k32_to_rings,
    pack_hdiag32_k32_to_ring,
    unpack_rings_to_blk32_k32,
)
from reencode_bvt4_student_ridge_32gpu import build_h_rings_per_row

BVT5_SO = "/data/bvt5_research/libbvt5_ultra_encoder.so"
_LIB_BVT5 = None

# Positive valid E4M3 lookup (codes 0..126; code 127 is NaN)
E4M3_POS_VALID = torch.tensor(E4M3_POS_F64[:127], dtype=torch.float32)


def get_bvt5_lib():
    global _LIB_BVT5
    if _LIB_BVT5 is None:
        lib = ctypes.CDLL(BVT5_SO)
        lib.bvt4_ultra_encode_cuda.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_void_p,
        ]
        lib.bvt4_ultra_encode_cuda.restype = ctypes.c_int
        _LIB_BVT5 = lib
    return _LIB_BVT5


def fwht_block(x: torch.Tensor, block: int) -> torch.Tensor:
    orig = x.shape
    assert orig[-1] % block == 0, f"Last dim {orig[-1]} not divisible by {block}"
    y = x.contiguous().reshape(-1, orig[-1] // block, block).float()
    h = 1
    while h < block:
        y = y.reshape(-1, block // (2 * h), 2, h)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, block)
        h <<= 1
    return (y * (block ** -0.5)).reshape(orig)


def apply_ortho128(x: torch.Tensor, R: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Apply orthogonal [128, 128] rotation R along last dim in blocks of 128."""
    orig = x.shape
    assert orig[-1] % 128 == 0
    y = x.contiguous().reshape(-1, 128).float()
    M = R.t() if inverse else R
    return (y @ M).reshape(orig)


def apply_rot(x: torch.Tensor, rot_mode: str, R: Optional[torch.Tensor] = None, inverse: bool = False) -> torch.Tensor:
    if rot_mode == "h128":
        return fwht128_torch(x)
    if rot_mode == "h256":
        return fwht_block(x, 256)
    if rot_mode == "h512":
        return fwht_block(x, 512)
    if rot_mode == "o128":
        assert R is not None
        return apply_ortho128(x, R, inverse=inverse)
    if rot_mode == "none":
        return x.float()
    raise ValueError(f"Unknown rot_mode={rot_mode}")


def int8_per_token_qdq(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    sc = amax / 127.0
    return (xf / sc).round().clamp(-127.0, 127.0) * sc


def fp8_rowwise_qdq(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    sc = amax / 448.0
    q = (xf / sc).to(torch.float8_e4m3fn).float() * sc
    return q


def build_canonical_int8_lut(sigma_max: float = 3.8) -> Tuple[np.ndarray, float]:
    b0 = (P1_8K_D2_U16 & 0xFF).astype(np.uint8)
    b1 = (P1_8K_D2_U16 >> 8).astype(np.uint8)
    v0 = E4M3_POS_F64[b0] / P1_8K_D2_RMS
    v1 = E4M3_POS_F64[b1] / P1_8K_D2_RMS
    i0 = np.clip(np.round(v0 * (127.0 / sigma_max)), 0, 127).astype(np.uint16)
    i1 = np.clip(np.round(v1 * (127.0 / sigma_max)), 0, 127).astype(np.uint16)
    lut = (i0 | (i1 << 8)).astype(np.uint16)
    rms = float(np.sqrt(np.mean(np.stack((i0.astype(np.float64), i1.astype(np.float64)), -1) ** 2)))
    return lut, rms


def encode_rings_bvt5(
    target_rings: torch.Tensor,
    h_ring: torch.Tensor,
    rate_id: int,
    *,
    s_bits: int,
    mode: int = 1,
    lut_u16: Optional[torch.Tensor] = None,
    lut_rms: Optional[float] = None,
    mode_halo: int = 0,
    top_k_fallback: int = 8,
    return_v_steps: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    dev = target_rings.device
    dt = get_device_tables(dev, alloc_encoder_scratch=True)
    lib = get_bvt5_lib()
    sp = BVT4_RATE_SPECS[int(rate_id)]
    N_rings = int(target_rings.shape[0])
    h_per_row = 1 if h_ring.ndim == 2 else 0
    lut_g = dt["lut_u16"] if lut_u16 is None else lut_u16.contiguous()
    rms_v = float(P1_8K_D2_RMS) if lut_rms is None else float(lut_rms)
    x_in = target_rings.contiguous()
    h_in = h_ring.contiguous()
    q_out = torch.empty_like(x_in)
    v_out = torch.empty((N_rings, 64), dtype=torch.uint8, device=dev) if return_v_steps else None
    st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    rc = lib.bvt4_ultra_encode_cuda(
        int(mode), int(sp.k_step), int(s_bits),
        ctypes.c_void_p(x_in.data_ptr()),
        ctypes.c_void_p(h_in.data_ptr()),
        ctypes.c_void_p(lut_g.data_ptr()),
        ctypes.c_void_p(dt["bp_scratch"].data_ptr()),
        ctypes.c_void_p(q_out.data_ptr()),
        ctypes.c_void_p(v_out.data_ptr()) if v_out is not None else None,
        ctypes.c_void_p(dt["closed_cnt"].data_ptr()),
        N_rings, 376, h_per_row, int(mode_halo), int(top_k_fallback),
        rms_v, st,
    )
    assert rc == 0, f"bvt5_ultra_encode_cuda failed rc={rc} (mode={mode}, rid={rate_id}, sb={s_bits})"
    return q_out, v_out


def v_steps_to_lut_idx_and_signs(v_steps: torch.Tensor, rate_id: int, s_bits: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Given circular v_steps `[N_rings, 64]` uint8, compute exact 12-bit LUT index and signs `(idx, s0, s1)` matching CUDA!"""
    sp = BVT4_RATE_SPECS[int(rate_id)]
    ks = sp.k_step
    s_mask = (1 << s_bits) - 1
    shift_hi = s_bits - ks
    win_mask = (1 << (s_bits + ks)) - 1
    v_i64 = v_steps.to(torch.int64)  # [N_rings, 64]
    # Reconstruct 8-step circular rolling state identically to bvt4_ultra_encoder.cu:270-275
    st = torch.zeros_like(v_i64)
    for k in range(8):
        shifted = torch.roll(v_i64, shifts=8 - k, dims=1)
        st = (st >> ks) | (shifted << shift_hi)
    win = ((st & s_mask) | (v_i64 << s_bits)) & win_mask
    h = (win * HYB_HMUL + HYB_HADD) & 0xFFFFFFFF
    idx = (h >> 18) & 0xFFF
    s0 = torch.where((h & 0x40000000) != 0, -1.0, 1.0)
    s1 = torch.where((h & 0x80000000) != 0, -1.0, 1.0)
    return idx, s0, s1


@torch.no_grad()
def prepare_cholesky_rot_k32(
    H_in: torch.Tensor,
    damp: float,
    *,
    rot_mode: str = "h128",
    R: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = H_in.device
    K = int(H_in.shape[0])
    H0 = 0.5 * (H_in.float() + H_in.float().t())
    # Rotate both sides: H_rot = R^T H0 R (since apply_rot is orthogonal, apply_rot(x) = x @ R)
    H_rot = apply_rot(apply_rot(H0, rot_mode, R, inverse=False).t(), rot_mode, R, inverse=False).t()
    if damp > 0.0:
        dm = torch.diagonal(H_rot).mean().clamp(min=1e-6)
        H_rot = H_rot + (damp * dm) * torch.eye(K, device=dev, dtype=torch.float32)

    H_k32 = apply_k32_perm(apply_k32_perm(H_rot, inverse=False).t(), inverse=False).t().contiguous()
    try:
        L_chol = torch.linalg.cholesky(H_k32)
    except torch.linalg.LinAlgError:
        dm = torch.diagonal(H_k32).mean().clamp(min=1e-6)
        H_k32 = H_k32 + (0.05 * dm) * torch.eye(K, device=dev, dtype=torch.float32)
        L_chol = torch.linalg.cholesky(H_k32)

    h_diag = torch.diagonal(L_chol).clamp(min=1e-6).pow(2)
    n_blk32 = K // 32
    L_blk_inv = torch.empty((n_blk32, 32, 32), device=dev, dtype=torch.float32)
    h_rings = torch.empty((n_blk32, 128), device=dev, dtype=torch.float32)
    eye32 = torch.eye(32, device=dev, dtype=torch.float32)
    for b in range(n_blk32):
        c0, c1 = 32 * b, 32 * b + 32
        L_blk_inv[b] = torch.linalg.solve_triangular(L_chol[c0:c1, c0:c1], eye32, upper=False)
        h_rings[b] = pack_hdiag32_k32_to_ring(h_diag[c0:c1])
    return H_k32, L_chol, h_rings, L_blk_inv


@torch.no_grad()
def _compute_sfb_micro_scales(
    W_enc_k32: torch.Tensor,
    row_scale: torch.Tensor,
    sfb_block_k: int,
    sfb_dtype: str = "e8m0",
) -> torch.Tensor:
    """Compute per-block micro-scale tensor `[N, K]` along K (in K32_PERM order, aligned to multiples of 32!).
    Note: K32_PERM permutes ONLY within each 32-column block, so any multiple-of-32 block (64/128/256)
    is 100% invariant to K32_PERM and aligns cleanly with Blackwell `mxf8f6f4` `sfb`!
    """
    N, K = W_enc_k32.shape
    assert sfb_block_k >= 32 and sfb_block_k % 32 == 0 and K % sfb_block_k == 0
    n_blks = K // sfb_block_k
    W_norm = W_enc_k32 / row_scale[:, None].clamp_min(1e-6)
    blk_rms = W_norm.view(N, n_blks, sfb_block_k).pow(2).mean(dim=-1).sqrt().clamp(min=1e-4)  # [N, n_blks]
    if sfb_dtype == "e8m0":
        # Exact power-of-2 Blackwell UE8M0 micro-scale: round(log2(blk_rms)) -> 2^exp!
        # Clamp exponent relative to row_scale within [-6, +6] so no block underflows/overflows.
        exp_i = torch.round(torch.log2(blk_rms)).clamp(-6.0, 6.0)
        sc_blk = torch.exp2(exp_i)
    elif sfb_dtype == "e4m3":
        # Unsigned FP8 E4M3 positive micro-scale (quantized to float8_e4m3fn)
        sc_blk = blk_rms.clamp(0.015625, 32.0).to(torch.float8_e4m3fn).float().clamp_min(0.015625)
    else:
        raise ValueError(f"Unknown sfb_dtype={sfb_dtype}")
    return sc_blk.repeat_interleave(sfb_block_k, dim=1)  # [N, K]


@torch.no_grad()
def encode_matrix_ldlq_bvt5(
    W_orig: torch.Tensor,
    *,
    H_k32: torch.Tensor,
    L_chol: torch.Tensor,
    h_rings: torch.Tensor,
    L_blk_inv: torch.Tensor,
    stripe_rates: Sequence[int],
    s_bits_map: Dict[int, int],
    row_weights: Optional[torch.Tensor] = None,
    rot_mode: str = "h128",
    R: Optional[torch.Tensor] = None,
    sfb_block_k: int = 0,
    sfb_dtype: str = "e8m0",
    mode: int = 1,
    lut_u16: Optional[torch.Tensor] = None,
    lut_rms: Optional[float] = None,
    scale_iters: int = 2,
    return_v_and_targets: bool = False,
) -> Dict[str, torch.Tensor]:
    """Unified GPU LDLQ encoder supporting per-N32-stripe mixed rates, sfb micro-scales, h_per_row=1, and custom E4M3/INT8 LUTs!"""
    dev = W_orig.device
    N, K = int(W_orig.shape[0]), int(W_orig.shape[1])
    assert N % 32 == 0 and K % 64 == 0
    n_stripes = N // 32
    assert len(stripe_rates) == n_stripes
    n_blk32 = K // 32

    W_enc = apply_k32_perm(apply_rot(W_orig.float(), rot_mode, R, inverse=False), inverse=False)
    row_scale = W_enc.pow(2).mean(dim=1).sqrt().clamp(min=1e-6).to(torch.float16).float().clamp(min=1e-6)
    Q_best = torch.empty_like(W_enc)
    sfb_full = torch.ones_like(W_enc)

    # Pre-group N32 stripes by rate_id so each K-block does at most <=6 clean batched CUDA launches!
    stripe_arr = np.asarray(stripe_rates, dtype=np.int32)
    uniq_rates = sorted(set(int(r) for r in stripe_arr))
    rate_row_idx: Dict[int, torch.Tensor] = {}
    for rid in uniq_rates:
        st_ids = np.flatnonzero(stripe_arr == rid)
        rows = np.concatenate([np.arange(s * 32, (s + 1) * 32, dtype=np.int64) for s in st_ids])
        rate_row_idx[rid] = torch.from_numpy(rows).to(dev)

    saved_v: Dict[int, List[torch.Tensor]] = {rid: [] for rid in uniq_rates} if return_v_and_targets else {}
    saved_t: Dict[int, List[torch.Tensor]] = {rid: [] for rid in uniq_rates} if return_v_and_targets else {}
    saved_h: Dict[int, List[torch.Tensor]] = {rid: [] for rid in uniq_rates} if return_v_and_targets else {}

    n_iters = max(1, int(scale_iters))
    eff_sfb_k = sfb_block_k
    if eff_sfb_k > 0 and (K % eff_sfb_k != 0):
        eff_sfb_k = 128 if (K % 128 == 0) else 64
    for it in range(n_iters):
        last_it = (it == n_iters - 1)
        if eff_sfb_k > 0:
            sfb_full = _compute_sfb_micro_scales(W_enc, row_scale, eff_sfb_k, sfb_dtype)
        eff_scale = row_scale[:, None] * sfb_full  # [N, K]
        acc_res = torch.zeros((N, K), device=dev, dtype=torch.float32)

        for b in range(n_blk32 - 1, -1, -1):
            c0, c1 = 32 * b, 32 * b + 32
            w_t = W_enc[:, c0:c1] + acc_res[:, c0:c1] @ L_blk_inv[b]
            sc_b = eff_scale[:, c0:c1]
            target_k32 = w_t / sc_b

            q_b = torch.empty((N, 32), device=dev, dtype=torch.float32)
            for rid in uniq_rates:
                ridx = rate_row_idx[rid]
                t_sub = target_k32.index_select(0, ridx)
                rings = pack_blk32_k32_to_rings(t_sub)
                # Note: when sfb varies across rows inside a ring or row_weights is active, scale h_ring by sfb^2 * row_w!
                if row_weights is not None or eff_sfb_k > 0:
                    # Exact distortion weighting: h_col * (row_w * sc_b^2 / mean(sc_b^2))
                    rw_sub = row_weights.index_select(0, ridx) if row_weights is not None else torch.ones((ridx.numel(),), device=dev)
                    if eff_sfb_k > 0:
                        sfb_sub = sfb_full.index_select(0, ridx)[:, c0]  # constant across all 32 cols of blk b!
                        rw_sub = rw_sub * sfb_sub.pow(2)
                    h_in_b = build_h_rings_per_row(h_rings[b], rw_sub)
                else:
                    h_in_b = h_rings[b]

                need_v = bool(last_it and return_v_and_targets)
                q_r, v_r = encode_rings_bvt5(
                    rings, h_in_b, rid, s_bits=s_bits_map[rid],
                    mode=mode, lut_u16=lut_u16, lut_rms=lut_rms,
                    mode_halo=0, top_k_fallback=8, return_v_steps=need_v,
                )
                if need_v and v_r is not None:
                    saved_v[rid].append(v_r)
                    saved_t[rid].append(rings)
                    saved_h[rid].append(h_in_b if h_in_b.ndim == 2 else h_in_b.unsqueeze(0).expand_as(rings))
                q_sub = unpack_rings_to_blk32_k32(q_r, ridx.numel())
                q_b.index_copy_(0, ridx, q_sub)

            Q_best[:, c0:c1] = q_b
            err_b = W_enc[:, c0:c1] - q_b * sc_b
            if b > 0:
                acc_res[:, :c0].addmm_(err_b, L_chol[c0:c1, :c0])

        # Closed-form H-weighted optimal FP16 row_scale update (holding sfb_full fixed!)
        Qs = Q_best * sfb_full
        QH = Qs @ H_k32
        num = (W_enc * QH).sum(dim=1)
        den = (Qs * QH).sum(dim=1).clamp(min=1e-12)
        row_scale = (num / den).clamp(min=1e-6).to(torch.float16).float().clamp(min=1e-6)

    rs_fp16 = row_scale.to(torch.float16)
    W_q_enc = Q_best * (rs_fp16.float()[:, None] * sfb_full)
    W_hat = apply_rot(apply_k32_perm(W_q_enc, inverse=True), rot_mode, R, inverse=True)

    # Exact byte accounting for this matrix (single TP rank!)
    code_bytes = sum(int((32 * K * BVT4_RATE_SPECS[int(r)].bpw) // 8) for r in stripe_arr)
    row_scale_bytes = N * 2  # FP16
    sfb_bytes = (N * (K // eff_sfb_k)) if eff_sfb_k > 0 else 0
    meta_bytes = (n_stripes if len(uniq_rates) > 1 else 0) + 16
    out: Dict[str, Any] = {
        "W_hat": W_hat,
        "code_bytes": code_bytes,
        "overhead_bytes": row_scale_bytes + sfb_bytes + meta_bytes,
        "total_bytes": code_bytes + row_scale_bytes + sfb_bytes + meta_bytes,
    }
    if return_v_and_targets:
        out["saved_v"] = saved_v
        out["saved_t"] = saved_t
        out["saved_h"] = saved_h
    return out


@torch.no_grad()
def refine_lut_lloyd_max(
    lut_init_u16: torch.Tensor,
    lut_init_rms: float,
    samples_v_t_h: List[Tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    mode: int = 1,
    prior_weight: float = 20.0,
) -> Tuple[torch.Tensor, float]:
    """Exact Hessian-weighted 2D Lloyd-Max LUT update over `[4096]` pairs in E4M3 (`mode=1`) or INT8 (`mode=3`).
    `samples_v_t_h` is a list of `(rate_id, s_bits, v_steps [M, 64], rings [M, 128], h_rings [M, 128])`.
    """
    dev = lut_init_u16.device
    # Decode current LUT positive magnitudes for empirical-Bayes shrinkage prior!
    lu_cpu = lut_init_u16.cpu().numpy()
    if mode == 1:
        b0 = (lu_cpu & 0xFF).astype(np.uint8)
        b1 = (lu_cpu >> 8).astype(np.uint8)
        p0 = torch.tensor(E4M3_POS_F64[b0], dtype=torch.float64, device=dev)
        p1 = torch.tensor(E4M3_POS_F64[b1], dtype=torch.float64, device=dev)
    else:
        p0 = torch.tensor((lu_cpu & 0x7F).astype(np.float64), dtype=torch.float64, device=dev)
        p1 = torch.tensor(((lu_cpu >> 8) & 0x7F).astype(np.float64), dtype=torch.float64, device=dev)

    num0 = p0 * prior_weight
    den0 = torch.full((4096,), prior_weight, dtype=torch.float64, device=dev)
    num1 = p1 * prior_weight
    den1 = torch.full((4096,), prior_weight, dtype=torch.float64, device=dev)

    for rid, sb, v_st, rings, h_r in samples_v_t_h:
        idx, s0, s1 = v_steps_to_lut_idx_and_signs(v_st, rid, sb)  # [M, 64]
        t0 = rings[:, 0::2].double() * lut_init_rms * s0.double()
        t1 = rings[:, 1::2].double() * lut_init_rms * s1.double()
        # Normalize h_r per ring so high-scale layers don't swamp low-scale rings
        h_norm = h_r.double() / h_r.double().mean(dim=1, keepdim=True).clamp_min(1e-12)
        h0 = h_norm[:, 0::2]
        h1 = h_norm[:, 1::2]
        flat_i = idx.reshape(-1)
        num0.scatter_add_(0, flat_i, (h0 * t0).reshape(-1))
        den0.scatter_add_(0, flat_i, h0.reshape(-1))
        num1.scatter_add_(0, flat_i, (h1 * t1).reshape(-1))
        den1.scatter_add_(0, flat_i, h1.reshape(-1))

    m0 = (num0 / den0.clamp_min(1e-12)).clamp_min(0.0).float()
    m1 = (num1 / den1.clamp_min(1e-12)).clamp_min(0.0).float()

    if mode == 1:
        # Snap each positive float to nearest valid positive E4M3 byte [0..126]
        grid = E4M3_POS_VALID.to(dev)  # [127]
        c0 = (m0[:, None] - grid[None, :]).abs().argmin(dim=1).cpu().numpy().astype(np.uint16)
        c1 = (m1[:, None] - grid[None, :]).abs().argmin(dim=1).cpu().numpy().astype(np.uint16)
        new_lu = (c0 | (c1 << 8)).astype(np.uint16)
        v0 = E4M3_POS_F64[c0]
        v1 = E4M3_POS_F64[c1]
        new_rms = float(np.sqrt(np.mean(np.stack((v0, v1), -1) ** 2)))
    else:
        c0 = m0.round().clamp(0.0, 127.0).cpu().numpy().astype(np.uint16)
        c1 = m1.round().clamp(0.0, 127.0).cpu().numpy().astype(np.uint16)
        new_lu = (c0 | (c1 << 8)).astype(np.uint16)
        new_rms = float(np.sqrt(np.mean(np.stack((c0.astype(np.float64), c1.astype(np.float64)), -1) ** 2)))
    return torch.from_numpy(new_lu).to(dev), new_rms


@torch.no_grad()
def qera_hessian_svd_lowrank(
    E_mat: torch.Tensor,
    H_in: torch.Tensor,
    rank: int,
    *,
    quant_fp8: bool = True,
) -> Tuple[torch.Tensor, int]:
    """Exact QERA Hessian-weighted rank-r approximation A @ B of residual E_mat `[N, K]` under Hessian H_in `[K, K]`.
    Returns `(AB_hat [N, K], exact_bytes)`.
    """
    dev = E_mat.device
    N, K = E_mat.shape
    H0 = 0.5 * (H_in.float() + H_in.float().t())
    dm = H0.diagonal().mean().clamp_min(1e-6)
    H_d = H0 + (0.01 * dm) * torch.eye(K, device=dev, dtype=torch.float32)
    L = torch.linalg.cholesky(H_d)  # H_d = L @ L^T
    # Minimize ||(E - AB) L||_F^2 -> SVD of M = E @ L!
    M = E_mat.float() @ L
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    r = min(int(rank), S.shape[0])
    sr = S[:r].clamp_min(0.0).sqrt()
    A = U[:, :r] * sr[None, :]                              # [N, r]
    B_rot = sr[:, None] * Vh[:r, :]                         # [r, K]
    # Solve B @ L = B_rot  =>  L^T @ B^T = B_rot^T
    B = torch.linalg.solve_triangular(L.t(), B_rot.t(), upper=True).t()  # [r, K]
    if quant_fp8:
        A_q = fp8_rowwise_qdq(A)
        B_q = fp8_rowwise_qdq(B)
        # FP8 weights (1 B/elem) + FP16 per-row scales (2 B/row)
        nbytes = (N * r + r * K) * 1 + (N + r) * 2
    else:
        A_q = A.to(torch.bfloat16).float()
        B_q = B.to(torch.bfloat16).float()
        nbytes = (N * r + r * K) * 2
    return (A_q @ B_q), nbytes


def solve_stripe_kkt(
    stripe_importances: np.ndarray,
    stripe_weights_count: np.ndarray,
    total_code_bytes_budget: int,
    menu: Sequence[int] = BVT4_RATE_IDS,
) -> np.ndarray:
    """Exact greedy convex-hull KKT allocator across arbitrary N32 stripes (returns uint8 rate_id per stripe)."""
    import heapq
    pts = [(BVT4_RATE_SPECS[r].bpw, BVT4_RATE_SPECS[r].n01_mse, r) for r in sorted(menu)]
    hull = []
    for p in pts:
        while len(hull) >= 2:
            x1, y1, _ = hull[-2]; x2, y2, _ = hull[-1]; x3, y3, _ = p
            if (y2 - y1) * (x3 - x2) >= (y3 - y2) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append(p)
    hr = [p[2] for p in hull]
    hb = [p[0] for p in hull]
    hm = [p[1] for p in hull]

    M = len(stripe_importances)
    imp = np.maximum(np.asarray(stripe_importances, dtype=np.float64), np.mean(stripe_importances) * 0.02 + 1e-12)
    wc = np.asarray(stripe_weights_count, dtype=np.int64)
    idx_h = np.zeros(M, dtype=np.int32)
    cur = int(round(np.sum(wc * hb[0] / 8.0)))
    heap = []

    def push(i: int, hi: int):
        if hi + 1 >= len(hr):
            return
        db = int(round(wc[i] * (hb[hi + 1] - hb[hi]) / 8.0))
        dg = imp[i] * (hm[hi] - hm[hi + 1])
        heapq.heappush(heap, (-dg / max(db, 1), i, hi + 1, db))

    for i in range(M):
        push(i, 0)
    while heap:
        _, i, nxt, db = heapq.heappop(heap)
        if cur + db > total_code_bytes_budget:
            continue
        cur += db
        idx_h[i] = nxt
        push(i, nxt)
    return np.array([hr[j] for j in idx_h], dtype=np.uint8)
