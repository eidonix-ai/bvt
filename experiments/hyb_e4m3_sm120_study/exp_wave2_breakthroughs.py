#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Wave-2 High-Impact Breakthrough Verification Suite (GPUs 8..13 in parallel, 0 extra delay!):
  GPU 8  (--mode tile_4x32):      Zero-shuffle (4 rows x K=32) & (2 rows x K=64) lane-tiled D=64 ring on DS41 L0/L10/L30!
  GPU 9  (--mode hyb_8k_d2):      HYB-8K-D2 (8 KiB, ZERO SWAP, 16,384 signed pairs = existing pair_msb FLARE contract!)
                                  quality (N(0,1) + DS41 L0/L10/L30) + SM120 Coop-BM128 & 188-SM Saturated Decode + SASS!
  GPU 10 (--mode nemo_fixed):     Fixed-orientation real NemoChonk-Flash-422B (W1 [1536,7168], W2 [7168,1536], ClampedReLU^2)
                                  across L5, L47, L86 + kurtosis/heavy-tail outlier diagnosis (why 1MAD collapses on outliers!).
  GPU 11 (--mode dense_attn):     Real DS41 dense layers (shared_experts + self_attn.o_proj + kv_b_proj, L0 & L10)
                                  across R250/R300/R400 + Coupled Vernier 4.0/5.0/6.0 bpw!
  GPU 12 (--mode mini_qad):       Real 80-step Discrete QAD (STE + Adam + re-encode/4 steps) on real DS41 L0_e83 & L30_e91
                                  comparing PAIR8K (D16) vs HYB-4K (D32, D64-1x128, D64-4x32) vs HYB-8K-D2 vs 1MAD-U4096!
  GPU 13 (--mode mixed_245_sm120): Full 384-expert Zipf 2.45 bpw Mixed-Rate SM120 Whole-Layer Prefill (M=4096, 8192) & Decode
                                   (PAIR8K vs HYB-4K-D4 vs HYB-8K-D2 vs 1MAD-0B + 5% 5.0bpw Vernier Hot vs Cold experts)!
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
if os.environ.get("BVT_SRC_REF"): sys.path.insert(0, os.environ["BVT_SRC_REF"])
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hyb_codebooks import (
    HYB_RATE_SPECS,
    ONEMAD_E4M3_RMS,
    build_hyb_e4m3_lut,
    decode_hyb_window_f32_np,
    extract_circular_windows_np,
    pack_circular_ring_u32,
)
from bvt33.pair8k_codec import PAIR8K_RATE_SPECS, quant_blk32_pair8k_cuda
from trellis_residual.bvt_v3 import QMMA_LANE128_TO_H128, fwht128_torch
from ldlq_helpers import compute_eff_rank_adaptive_damp, load_ds41_experts, swiglu_cap10
from exp_quality_ds41 import (
    CALIB_DIR,
    DEFAULT_SNAP_1214,
    HybCudaContext,
    build_lane_ordered_d64_perm,
    h_sqnr_db,
    ldlq_encode_matrix_single,
    sqnr_db_from_err,
)

LIB_W2_PATH = (Path(__file__).resolve().parent / "libhyb_wave2_d2_8k.so")
LIB_SM_PATH = (Path(__file__).resolve().parent / "libsm120_hyb_bench.so")
_LIB_W2 = None
_LIB_SM = None


def _get_lib_w2():
    global _LIB_W2
    if _LIB_W2 is None:
        lib = ctypes.CDLL(str(LIB_W2_PATH))
        lib.hyb8k_d2_wava_encode_cuda.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.hyb8k_d2_wava_encode_cuda.restype = ctypes.c_int
        lib.launch_coop_bm128_hyb8k_d2.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_coop_bm128_hyb8k_d2.restype = ctypes.c_int
        lib.launch_gemv_m1_hyb8k_d2.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_gemv_m1_hyb8k_d2.restype = ctypes.c_int
        _LIB_W2 = lib
    return _LIB_W2


def _get_lib_sm():
    global _LIB_SM
    if _LIB_SM is None:
        lib = ctypes.CDLL(str(LIB_SM_PATH))
        lib.launch_coop_bm128.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_coop_bm128.restype = ctypes.c_int
        lib.launch_gemv_m1.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_gemv_m1.restype = ctypes.c_int
        _LIB_SM = lib
    return _LIB_SM


@torch.no_grad()
def encode_hyb8k_d2(
    target: torch.Tensor,
    h_diag: torch.Tensor,
    lut_h2: torch.Tensor,
    *,
    k_step: int,
    s_bits: int,
    h_per_row: int = 0,
    top_k_fallback: int = 8,
    wava_revs: int = 2,
    return_v: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], float]:
    lib = _get_lib_w2()
    dev = target.device
    N = target.shape[0]
    t_c = target.contiguous().float()
    h_c = h_diag.contiguous().float()
    q_out = torch.empty_like(t_c)
    v_out = torch.empty((N, 64), dtype=torch.uint8, device=dev) if return_v else None
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    rc = lib.hyb8k_d2_wava_encode_cuda(
        ctypes.c_void_p(t_c.data_ptr()), ctypes.c_void_p(h_c.data_ptr()),
        ctypes.c_void_p(lut_h2.data_ptr()), ctypes.c_void_p(q_out.data_ptr()),
        ctypes.c_void_p(v_out.data_ptr()) if v_out is not None else None,
        None, int(N), 64, int(k_step), int(s_bits), int(top_k_fallback), int(h_per_row), int(wava_revs), stream_ptr,
    )
    assert rc == 0, f"hyb8k_d2_wava_encode_cuda failed: {rc}"
    torch.cuda.synchronize(dev)
    return q_out, v_out, (time.perf_counter() - t0) * 1000.0


@torch.no_grad()
def ldlq_encode_tiled_d64(
    ctx: HybCudaContext,
    W: torch.Tensor,            # [N, K]
    H_cal: torch.Tensor,        # [K, K] damped
    *,
    tile_rows: int,             # 1 (1x128), 2 (2x64), or 4 (4x32)!
    rate_id: int,
    codec: str = "HYB_4K_D4",   # "HYB_4K_D4", "HYB_8K_D2", "1MAD_U4096"
    lut8k_h2: Optional[torch.Tensor] = None,
    rms8k: float = 1.0,
    scale_iters: int = 2,
) -> Tuple[torch.Tensor, float]:
    """Exact Block-LDLQ with (tile_rows x blk_K) D=64 lane-tiled rings (blk_K = 128 // tile_rows).
    - tile_rows=1: 1 row x 128 K-cols (blk_K=128)
    - tile_rows=2: 2 rows x 64 K-cols (blk_K=64)  [zero warp shuffle in m16n8k32!]
    - tile_rows=4: 4 rows x 32 K-cols (blk_K=32)  [EXACT m16n8k32 K=32 atom, ZERO warp shuffle, full 32-col LDLQ feedback!]
    Each row keeps its own independent FP16 row_scale; ring weights are weighted by (row_scale[r]^2 * h_diag[k])!
    """
    dev = W.device
    N, K = W.shape
    blk = 128 // tile_rows
    assert N % tile_rows == 0 and K % blk == 0

    W_rot = fwht128_torch(W)
    H_rot = fwht128_torch(fwht128_torch(H_cal).t()).t()

    # Preserve exact m16n8k32 lane permutation within each K=128 block (or contiguous within K=32/64)
    perm, inv_perm = build_lane_ordered_d64_perm(K, dev)
    W_enc = W_rot.index_select(1, perm)
    H_enc = H_rot.index_select(0, perm).index_select(1, perm)
    H_enc = 0.5 * (H_enc + H_enc.t())
    try:
        L_chol = torch.linalg.cholesky(H_enc)
    except torch.linalg.LinAlgError:
        dm = torch.diagonal(H_enc).mean().clamp(min=1e-6)
        H_enc = H_enc + (0.05 * dm) * torch.eye(K, device=dev, dtype=torch.float32)
        L_chol = torch.linalg.cholesky(H_enc)

    n_blk = K // blk
    L_diag = torch.diagonal(L_chol).clamp(min=1e-6)
    h_diag = L_diag * L_diag
    eye_b = torch.eye(blk, device=dev, dtype=torch.float32)
    L_blk_inv = torch.empty((n_blk, blk, blk), device=dev, dtype=torch.float32)
    for b in range(n_blk):
        L_blk_inv[b] = torch.linalg.solve_triangular(L_chol[b * blk : (b + 1) * blk, b * blk : (b + 1) * blk], eye_b, upper=False)

    sp = HYB_RATE_SPECS[rate_id]
    if codec == "HYB_4K_D4":
        _, _, rms_cb = ctx.get_lut(11, is_d4=True)
    elif codec == "HYB_8K_D2":
        rms_cb = rms8k
    elif codec == "1MAD_U4096":
        rms_cb = ONEMAD_E4M3_RMS
    else:
        raise ValueError(codec)

    rms_row = W_enc.pow(2).mean(dim=1).sqrt().clamp(min=1e-8)
    row_scale = (rms_row / rms_cb).to(torch.float16).float().clamp(min=1e-6)
    Q_best = torch.empty_like(W_enc)

    total_ms = 0.0
    n_groups = N // tile_rows
    for _ in range(scale_iters):
        acc_res = torch.zeros((N, K), device=dev, dtype=torch.float32)
        # Per-ring H weighting accounts for each row's exact row_scale^2!
        rs2_grp = (row_scale.pow(2)).reshape(n_groups, tile_rows, 1)  # [N/tr, tr, 1]
        for b in range(n_blk - 1, -1, -1):
            c0, c1 = b * blk, (b + 1) * blk
            w_t = W_enc[:, c0:c1] + acc_res[:, c0:c1] @ L_blk_inv[b]
            target_mat = w_t / row_scale[:, None]  # [N, blk]
            # Pack tile_rows consecutive rows into [N/tile_rows, 128] rings!
            # (Equivalently rows r, r+8, r+16, r+24 in hardware — rows are independent in H!)
            target_rings = target_mat.reshape(n_groups, 128)
            h_rings = (rs2_grp * h_diag[c0:c1].view(1, 1, blk)).reshape(n_groups, 128)
            # Normalize per-ring h_diag mean to 1 for numerical cleanliness
            h_rings = h_rings / h_rings.mean(dim=1, keepdim=True).clamp(min=1e-12)

            if codec == "HYB_4K_D4":
                # Call lib directly with h_per_row = 1!
                from exp_quality_ds41 import _get_lib
                lib = _get_lib()
                _, lh2, _ = ctx.get_lut(11, is_d4=True)
                q_r = torch.empty_like(target_rings)
                stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                rc = lib.hyb_wava_encode_cuda(
                    ctypes.c_void_p(target_rings.contiguous().data_ptr()),
                    ctypes.c_void_p(h_rings.contiguous().data_ptr()),
                    ctypes.c_void_p(lh2.data_ptr()), None,
                    ctypes.c_void_p(q_r.data_ptr()), None, None,
                    int(n_groups), 64, int(sp.k_step), int(sp.s_bits), 11, 0, 0, 8, 1, 2, stream_ptr,
                )
                assert rc == 0
                torch.cuda.synchronize(dev)
                total_ms += (time.perf_counter() - t0) * 1000.0
            elif codec == "HYB_8K_D2":
                q_r, _, ms = encode_hyb8k_d2(target_rings, h_rings, lut8k_h2, k_step=sp.k_step, s_bits=sp.s_bits, h_per_row=1)
                total_ms += ms
            elif codec == "1MAD_U4096":
                from exp_quality_ds41 import _get_lib
                lib = _get_lib()
                q_r = torch.empty_like(target_rings)
                grid = min(n_groups, 188)
                stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                rc = lib.onemad_u4096_encode_cuda(
                    ctypes.c_void_p(target_rings.contiguous().data_ptr()),
                    ctypes.c_void_p(h_rings.contiguous().data_ptr()),
                    ctypes.c_void_p(ctx.hb64.data_ptr()),
                    ctypes.c_void_p(ctx.bp_scratch_u4096.data_ptr()),
                    ctypes.c_void_p(q_r.data_ptr()), None, None,
                    int(n_groups), int(grid), 64, int(sp.k_step), 1, 2, stream_ptr,
                )
                assert rc == 0
                torch.cuda.synchronize(dev)
                total_ms += (time.perf_counter() - t0) * 1000.0

            q_b = q_r.reshape(N, blk)
            Q_best[:, c0:c1] = q_b
            err_b = W_enc[:, c0:c1] - q_b * row_scale[:, None]
            if b > 0:
                acc_res[:, :c0].addmm_(err_b, L_chol[c0:c1, :c0])

        QH = Q_best @ H_enc
        rs_opt = ((W_enc * QH).sum(dim=1) / (Q_best * QH).sum(dim=1).clamp(min=1e-12)).clamp(min=1e-6)
        row_scale = rs_opt.to(torch.float16).float().clamp(min=1e-6)

    W_hat = fwht128_torch((Q_best * row_scale[:, None]).index_select(1, inv_perm))
    return W_hat, total_ms


def bench_cuda_us(fn, warmup: int = 8, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return (ev0.elapsed_time(ev1) * 1000.0) / float(iters)


def load_ds41_layer_expert_bundle(layer: int, eid: int, dev: torch.device):
    cal_path = CALIB_DIR / f"layer_{layer:02d}.pt"
    cal = torch.load(cal_path, map_location="cpu", weights_only=False)
    mask = (cal["route_ids"] == eid).any(dim=1)
    X_all = cal["X"][mask].float().to(dev)
    split = int(0.8 * X_all.shape[0])
    X_cal, X_val = X_all[:split], X_all[split:]
    wmap = json.loads((DEFAULT_SNAP_1214 / "model.safetensors.index.json").read_text())["weight_map"]
    W1_t, W3_t, W2_t = load_ds41_experts(layer, DEFAULT_SNAP_1214, wmap, dev, expert_ids=[eid])
    W1, W3, W2 = W1_t[0].float().to(dev), W3_t[0].float().to(dev), W2_t[0].float().to(dev)
    W13 = torch.cat([W1, W3], dim=0)
    m_cal = X_cal.shape[0]
    H1_cal = (X_cal.t() @ X_cal) / max(m_cal, 1)
    H1_cal = 0.5 * (H1_cal + H1_cal.t())
    H1_val = (X_val.t() @ X_val) / max(X_val.shape[0], 1)
    lam1_s, _ = compute_eff_rank_adaptive_damp(H1_cal, 0.05, n_eff=float(m_cal), dim=H1_cal.shape[0])
    H1_cal_d = H1_cal + max(lam1_s * float(H1_cal.diagonal().mean().item()), 1e-5) * torch.eye(H1_cal.shape[0], device=dev, dtype=torch.float32)
    mid_cal = swiglu_cap10(X_cal @ W1.t(), X_cal @ W3.t())
    mid_val = swiglu_cap10(X_val @ W1.t(), X_val @ W3.t())
    H2_cal = (mid_cal.t() @ mid_cal) / max(m_cal, 1)
    H2_cal = 0.5 * (H2_cal + H2_cal.t())
    H2_val = (mid_val.t() @ mid_val) / max(mid_val.shape[0], 1)
    lam2_s, _ = compute_eff_rank_adaptive_damp(H2_cal, 0.05, n_eff=float(m_cal), dim=H2_cal.shape[0])
    H2_cal_d = H2_cal + max(lam2_s * float(H2_cal.diagonal().mean().item()), 1e-5) * torch.eye(H2_cal.shape[0], device=dev, dtype=torch.float32)
    Y_val_ref = mid_val @ W2.t()
    Y_val_en = float(Y_val_ref.double().pow(2).sum().item())
    return W1, W3, W13, W2, X_cal, X_val, H1_cal_d, H1_val, H2_cal_d, H2_val, Y_val_ref, Y_val_en


def eval_expert_hat(W13_h, W2_h, W13, W2, X_val, H1_val, H2_val, Y_val_ref, Y_val_en):
    N_i = W13.shape[0] // 2
    W1_h, W3_h = W13_h[:N_i], W13_h[N_i:]
    Y_h = swiglu_cap10(X_val @ W1_h.t(), X_val @ W3_h.t()) @ W2_h.t()
    nse = float((Y_val_ref.double() - Y_h.double()).pow(2).sum().item()) / max(Y_val_en, 1e-30)
    return {
        "w1_hsqnr_db": round(h_sqnr_db(W13, W13_h, H1_val), 3),
        "w2_hsqnr_db": round(h_sqnr_db(W2, W2_h, H2_val), 3),
        "e2e_db": round(-10.0 * math.log10(max(nse, 1e-30)), 3),
    }


# =============================================================================
# MODE 1 (GPU 8): (4x32) & (2x64) Lane-Tiled D=64 Ring Breakthrough on DS41 L0/L10/L30!
# =============================================================================
@torch.no_grad()
def run_tile_4x32(dev: torch.device) -> Dict[str, Any]:
    print("\n=== [Wave-2 GPU 8] (4 rows x K=32) & (2 rows x K=64) Lane-Tiled D=64 Ring on DS41 ===", flush=True)
    ctx = HybCudaContext(dev, sigma=16.0)
    _, lf32_8k, rms_8k = build_hyb_e4m3_lut(12, is_d4=False, sigma=16.0)
    lut8k_h2 = torch.from_numpy(lf32_8k).to(device=dev, dtype=torch.float16).contiguous()
    out: Dict[str, Any] = {}

    for layer, eid in [(0, 83), (0, 197), (10, 269), (30, 91)]:
        ekey = f"L{layer}_e{eid}"
        W1, W3, W13, W2, X_cal, X_val, H1_c, H1_v, H2_c, H2_v, Y_ref, Y_en = load_ds41_layer_expert_bundle(layer, eid, dev)
        out[ekey] = {}
        for rid in (1, 3, 5, 7):  # R200, R250, R300, R400
            sp = HYB_RATE_SPECS[rid]
            rdict: Dict[str, Any] = {}
            # 1. PAIR8K D=16 (blk=32)
            w13_p, ms1 = ldlq_encode_matrix_single(ctx, W13, H1_c, kind="pair8k", rate_id=rid, d_pairs=16)
            w2_p, ms2 = ldlq_encode_matrix_single(ctx, W2, H2_c, kind="pair8k", rate_id=rid, d_pairs=16)
            rdict["PAIR8K_D16_blk32"] = {**eval_expert_hat(w13_p, w2_p, W13, W2, X_val, H1_v, H2_v, Y_ref, Y_en), "ms": round(ms1 + ms2, 1)}
            # 2. HYB_4K_D4: 1x128 (blk128), 2x64 (blk64), 4x32 (blk32)
            for tr, lbl in [(1, "HYB4K_D4_1x128_blk128"), (2, "HYB4K_D4_2x64_blk64"), (4, "HYB4K_D4_4x32_blk32")]:
                w13_h, m1 = ldlq_encode_tiled_d64(ctx, W13, H1_c, tile_rows=tr, rate_id=rid, codec="HYB_4K_D4")
                w2_h, m2 = ldlq_encode_tiled_d64(ctx, W2, H2_c, tile_rows=tr, rate_id=rid, codec="HYB_4K_D4")
                rdict[lbl] = {**eval_expert_hat(w13_h, w2_h, W13, W2, X_val, H1_v, H2_v, Y_ref, Y_en), "ms": round(m1 + m2, 1)}
            # 3. HYB_8K_D2 (NO SWAP!) 4x32 (blk32)
            w13_8, m1 = ldlq_encode_tiled_d64(ctx, W13, H1_c, tile_rows=4, rate_id=rid, codec="HYB_8K_D2", lut8k_h2=lut8k_h2, rms8k=rms_8k)
            w2_8, m2 = ldlq_encode_tiled_d64(ctx, W2, H2_c, tile_rows=4, rate_id=rid, codec="HYB_8K_D2", lut8k_h2=lut8k_h2, rms8k=rms_8k)
            rdict["HYB8K_D2_4x32_blk32"] = {**eval_expert_hat(w13_8, w2_8, W13, W2, X_val, H1_v, H2_v, Y_ref, Y_en), "ms": round(m1 + m2, 1)}
            # 4. 1MAD_U4096 4x32 (blk32) on R200/R250 only (fast!)
            if rid in (1, 3):
                w13_m, m1 = ldlq_encode_tiled_d64(ctx, W13, H1_c, tile_rows=4, rate_id=rid, codec="1MAD_U4096")
                w2_m, m2 = ldlq_encode_tiled_d64(ctx, W2, H2_c, tile_rows=4, rate_id=rid, codec="1MAD_U4096")
                rdict["1MAD_U4096_4x32_blk32"] = {**eval_expert_hat(w13_m, w2_m, W13, W2, X_val, H1_v, H2_v, Y_ref, Y_en), "ms": round(m1 + m2, 1)}
            out[ekey][sp.name] = rdict
            s_str = " | ".join(f"{k}: E2E={v['e2e_db']:.2f}(W2={v['w2_hsqnr_db']:.2f})" for k, v in rdict.items())
            print(f"  {ekey} {sp.name}: {s_str}", flush=True)
    return out


# =============================================================================
# MODE 2 (GPU 9): HYB-8K-D2 (8 KiB, 0 SWAP, 16,384 pairs) Quality + SM120 Silicon + SASS!
# =============================================================================
@torch.no_grad()
def run_hyb_8k_d2(dev: torch.device) -> Dict[str, Any]:
    print("\n=== [Wave-2 GPU 9] HYB-8K-D2 (8 KiB, ZERO SWAP, pair_msb) Quality + SM120 Silicon ===", flush=True)
    lu16, lf32, rms_8k = build_hyb_e4m3_lut(12, is_d4=False, sigma=16.0)
    lut_h2 = torch.from_numpy(lf32).to(device=dev, dtype=torch.float16).contiguous()
    lut_u16_gpu = torch.from_numpy(lu16).to(device=dev, dtype=torch.uint16).contiguous()
    out: Dict[str, Any] = {"n01": {}, "sm120_parity": {}, "sm120_prefill": {}, "sm120_decode": {}, "sass": {}}

    # 1. N(0,1) locked sweep (2,097,152 weights) + bit-exact roundtrip
    X = torch.randn((16384, 128), generator=torch.Generator().manual_seed(20261227), dtype=torch.float32).to(dev)
    h128 = torch.ones((128,), device=dev, dtype=torch.float32)
    for rid, sp in HYB_RATE_SPECS.items():
        encode_hyb8k_d2(X[:64] * rms_8k, h128, lut_h2, k_step=sp.k_step, s_bits=sp.s_bits)
        q, v, ms = encode_hyb8k_d2(X * rms_8k, h128, lut_h2, k_step=sp.k_step, s_bits=sp.s_bits, return_v=(rid == 3))
        if rid == 3:
            words = pack_circular_ring_u32(v[:64].cpu().numpy(), sp.k_step, sp.s_bits)
            wins = extract_circular_windows_np(words, 64, sp.k_step, sp.s_bits)
            q_ref = decode_hyb_window_f32_np(wins, lu16, 12, is_d4=False).reshape(64, 128)
            assert float(np.max(np.abs(q[:64].cpu().numpy() - q_ref))) == 0.0
        s0 = ((X * q).sum(dim=1) / q.pow(2).sum(dim=1).clamp(min=1e-12)).to(torch.float16).float()
        sq = sqnr_db_from_err(X, q * s0[:, None])
        out["n01"][sp.name] = {"sqnr_db": round(sq, 3), "ms": round(ms, 1)}
        print(f"  N(0,1) HYB_8K_D2 {sp.name}: {sq:.3f} dB ({ms:.1f} ms)", flush=True)

    # 2. SM120 Bit-exact Parity + Coop-BM128 + 188-SM Saturated Decode
    from exp_sm120_bench import mxfp8_quantize_ref, pack_random_superblocks_and_ref
    lib_w2 = _get_lib_w2()
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

    # Exact parity at M=256, N=256, K=512 for R250 & R300
    for ks, sb, rname in [(5, 10, "R250"), (6, 10, "R300")]:
        W_sb_arr, W_ref_exact = pack_random_superblocks_and_ref(2, 64, ks, sb, 256, 512, lu16, 12, False, seed=777 + ks)
        W_gpu = torch.from_numpy(W_sb_arr).to(device=dev)
        rs = torch.ones((256,), dtype=torch.float16, device=dev) * 0.5
        A_f32 = (torch.randn((256, 512), generator=torch.Generator().manual_seed(99), dtype=torch.float32) * 0.5).numpy()
        A_e4m3_np, A_sfa_np, A_deq_np = mxfp8_quantize_ref(A_f32)
        A_e4m3 = torch.from_numpy(A_e4m3_np).to(dev)
        A_sfa = torch.from_numpy(A_sfa_np).to(dev)
        C_gpu = torch.empty((256, 256), dtype=torch.float32, device=dev)
        rc = lib_w2.launch_coop_bm128_hyb8k_d2(
            ks, ctypes.c_void_p(A_e4m3.data_ptr()), ctypes.c_void_p(A_sfa.data_ptr()),
            ctypes.c_void_p(W_gpu.data_ptr()), ctypes.c_void_p(rs.data_ptr()), ctypes.c_void_p(lut_u16_gpu.data_ptr()),
            ctypes.c_void_p(C_gpu.data_ptr()), 256, 256, 512, stream_ptr,
        )
        assert rc == 0
        C_ref = (torch.from_numpy(A_deq_np).float() @ torch.from_numpy(W_ref_exact).float().t()) * 0.5
        err_g = float((C_gpu.cpu() - C_ref).abs().max().item())

        X_v = torch.randn((512,), dtype=torch.float16, device=dev) * 0.5
        Y_gpu = torch.empty((256,), dtype=torch.float32, device=dev)
        rc2 = lib_w2.launch_gemv_m1_hyb8k_d2(
            ks, ctypes.c_void_p(X_v.data_ptr()), ctypes.c_void_p(W_gpu.data_ptr()),
            ctypes.c_void_p(rs.data_ptr()), ctypes.c_void_p(lut_u16_gpu.data_ptr()),
            ctypes.c_void_p(Y_gpu.data_ptr()), 256, 512, stream_ptr,
        )
        assert rc2 == 0
        Y_ref = (X_v.float().cpu() @ torch.from_numpy(W_ref_exact).float().t()) * 0.5
        err_v = float((Y_gpu.cpu() - Y_ref).abs().max().item())
        rel_g = err_g / max(float(C_ref.abs().max().item()), 1e-6)
        rel_v = err_v / max(float(Y_ref.abs().max().item()), 1e-6)
        out["sm120_parity"][rname] = {"gemm_max_err": round(err_g, 6), "gemm_rel": round(rel_g, 7), "gemv_max_err": round(err_v, 6), "gemv_rel": round(rel_v, 6)}
        assert rel_g < 1e-4 and rel_v < 2e-3, f"Parity failed: rel_g={rel_g}, rel_v={rel_v}"
    print(f"  SM120 HYB_8K_D2 Parity PASS: {out['sm120_parity']}", flush=True)

    # Prefill benchmark on DS41 FC1 (4608x5120) & FC2 (5120x2304)
    for sname, N, K in [("DS41_FC1", 4608, 5120), ("DS41_FC2", 5120, 2304)]:
        out["sm120_prefill"][sname] = {}
        A_e = torch.randint(0, 120, (8192, K), dtype=torch.uint8, device=dev)
        A_s = torch.full((8192, K // 32), 127, dtype=torch.uint8, device=dev)
        rs = torch.ones((N,), dtype=torch.float16, device=dev)
        C = torch.empty((8192, N), dtype=torch.float32, device=dev)
        for ks, rname in [(4, "R200"), (5, "R250"), (6, "R300"), (8, "R400")]:
            W_buf = torch.randint(0, 1 << 30, (N // 16, K // 128, 16, 2 * ks), dtype=torch.int32, device=dev)
            rres = {}
            for M in (1024, 4096, 8192):
                us = bench_cuda_us(
                    lambda: lib_w2.launch_coop_bm128_hyb8k_d2(
                        ks, ctypes.c_void_p(A_e.data_ptr()), ctypes.c_void_p(A_s.data_ptr()),
                        ctypes.c_void_p(W_buf.data_ptr()), ctypes.c_void_p(rs.data_ptr()),
                        ctypes.c_void_p(lut_u16_gpu.data_ptr()), ctypes.c_void_p(C.data_ptr()), M, N, K, stream_ptr,
                    ), warmup=8, iters=30,
                )
                tf = (2.0 * M * N * K) / (us * 1e6)
                rres[f"M{M}"] = {"us": round(us, 2), "tflops": round(tf, 2)}
            out["sm120_prefill"][sname][rname] = rres
            print(f"  SM120 Prefill {sname} HYB_8K_D2 {rname}: M4096={rres['M4096']['tflops']:.1f} TF, M8192={rres['M8192']['tflops']:.1f} TF", flush=True)

    # 188-SM HBM-Saturated Decode (16x FC1 = 73728 x 5120)
    N_sat, K_sat = 73728, 5120
    X_s = torch.randn((K_sat,), dtype=torch.float16, device=dev)
    rs_s = torch.ones((N_sat,), dtype=torch.float16, device=dev)
    Y_s = torch.empty((N_sat,), dtype=torch.float32, device=dev)
    for ks, rname, bpw in [(4, "R200", 2.0), (5, "R250", 2.5), (6, "R300", 3.0), (8, "R400", 4.0)]:
        W_buf = torch.randint(0, 1 << 30, (N_sat // 16, K_sat // 128, 16, 2 * ks), dtype=torch.int32, device=dev)
        us = bench_cuda_us(
            lambda: lib_w2.launch_gemv_m1_hyb8k_d2(
                ks, ctypes.c_void_p(X_s.data_ptr()), ctypes.c_void_p(W_buf.data_ptr()),
                ctypes.c_void_p(rs_s.data_ptr()), ctypes.c_void_p(lut_u16_gpu.data_ptr()),
                ctypes.c_void_p(Y_s.data_ptr()), N_sat, K_sat, stream_ptr,
            ), warmup=8, iters=30,
        )
        nbytes = N_sat * K_sat * (bpw / 8.0) + N_sat * 2
        gbs = (nbytes / 1e9) / (us * 1e-6)
        out["sm120_decode"][rname] = {"us": round(us, 2), "gb_s": round(gbs, 1), "pct_peak": round(100.0 * gbs / 1792.0, 1)}
        print(f"  SM120 Sat-Decode HYB_8K_D2 {rname}: {us:.1f} us ({gbs:.1f} GB/s, {100.0*gbs/1792.0:.1f}%)", flush=True)

    # SASS audit via cuobjdump
    p = subprocess.run([os.environ.get("CUOBJDUMP", "cuobjdump"), "-sass", str(LIB_W2_PATH)], capture_output=True, text=True)
    cur = None
    for line in p.stdout.splitlines():
        if "Function :" in line:
            cur = line.split("Function :")[1].strip()
            if "coop_bm128_hyb8k_d2" in cur:
                out["sass"][cur] = {"total": 0, "PRMT": 0, "IMAD": 0, "LDS": 0, "STL_LDL": 0}
            else:
                cur = None
        elif cur is not None and "/*" in line and "*/" in line:
            out["sass"][cur]["total"] += 1
            body = line.split("*/", 1)[1].strip()
            op = body.split()[0] if body.split() else ""
            if "PRMT" in op: out["sass"][cur]["PRMT"] += 1
            if "IMAD" in op: out["sass"][cur]["IMAD"] += 1
            if op.startswith("LDS"): out["sass"][cur]["LDS"] += 1
            if op.startswith("STL") or op.startswith("LDL"): out["sass"][cur]["STL_LDL"] += 1
    return out


# =============================================================================
# MODE 3 (GPU 10): Fixed NemoChonk-Flash-422B (W1 [1536,7168], W2 [7168,1536]) + Heavy-Tail Diagnosis!
# =============================================================================
MXFP4_LUT_16 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def clamped_relu2(x: torch.Tensor, clamp: float = 16.0) -> torch.Tensor:
    return torch.clamp(torch.relu(x), max=clamp).pow(2)


@torch.no_grad()
def run_nemo_fixed(dev: torch.device) -> Dict[str, Any]:
    print("\n=== [Wave-2 GPU 10] Fixed NemoChonk-422B (W1 [1536,7168], W2 [7168,1536]) + Heavy-Tail Audit ===", flush=True)
    snaps = sorted(glob.glob(os.environ.get("NEMOCHONK_SNAPSHOT_GLOB", str(Path.home() / ".cache/huggingface/hub/models--mistralai--NemoChonk-Flash-422B*/snapshots/*"))))
    snap = Path(snaps[0])
    wmap = json.loads(Path(sorted(glob.glob(str(snap / "*index.json")))[0]).read_text())["weight_map"]
    moe_layers = sorted({int(k.split(".")[1]) for k in wmap if k.startswith("layers.") and ".experts.0.w1.weight" in k and not k.endswith("_scale")})
    lut_mxfp4 = torch.from_numpy(MXFP4_LUT_16).to(dev)

    def deq(kw: str):
        with safe_open(str(snap / wmap[kw]), framework="pt", device="cpu") as f:
            raw = f.get_tensor(kw)
        if raw.dtype in (torch.bfloat16, torch.float16):
            return raw.to(device=dev, dtype=torch.float32)
        with safe_open(str(snap / wmap[kw + "_scale"]), framework="pt", device="cpu") as f:
            sc = f.get_tensor(kw + "_scale")
        wu8, su8 = raw.view(torch.uint8).to(dev), sc.view(torch.uint8).to(dev)
        codes = torch.stack((wu8 & 15, wu8 >> 4), dim=-1).flatten(-2).long()
        vals = lut_mxfp4[codes].reshape(wu8.shape[0], -1, 32)
        sf = torch.ldexp(torch.ones_like(su8, dtype=torch.float32), su8.int() - 127)
        return (vals * sf.unsqueeze(-1)).flatten(-2).float()

    ctx = HybCudaContext(dev, sigma=16.0)
    _, lf32_8k, rms_8k = build_hyb_e4m3_lut(12, is_d4=False, sigma=16.0)
    lut8k_h2 = torch.from_numpy(lf32_8k).to(device=dev, dtype=torch.float16).contiguous()
    h128 = torch.ones((128,), device=dev, dtype=torch.float32)
    h32 = torch.ones((32,), device=dev, dtype=torch.float32)

    # CORRECT orientation: X_in = [1024, 7168], W1 = [1536, 7168] (K=7168), W2 = [7168, 1536] (K=1536, NOT div by 512!)
    X_in = torch.randn((1024, 7168), generator=torch.Generator().manual_seed(2026), dtype=torch.float32).to(dev) * (1.0 / math.sqrt(7168.0)) * 3.5
    out: Dict[str, Any] = {"experts": {}, "heavy_tail_stress": {}}

    def quant_mat(W_mat: torch.Tensor, kind: str, rid: int):
        sp = HYB_RATE_SPECS[rid]
        W_rot = fwht128_torch(W_mat)
        N, K = W_rot.shape
        rms_row = W_rot.pow(2).mean(dim=1).sqrt().clamp(min=1e-8)
        if kind == "PAIR8K":
            psp = PAIR8K_RATE_SPECS[rid]
            sc = rms_row * (psp.g_nom / 0.94)
            q, _ = quant_blk32_pair8k_cuda((W_rot / sc[:, None]).reshape(-1, 32), h32, rid, return_v_steps=False, top_k_fallback=8)
            Q = q.reshape(N, K)
        elif kind == "HYB_4K_D4":
            _, _, rcb = ctx.get_lut(11, is_d4=True)
            q, _, _, _ = ctx.encode_rings((W_rot / (rms_row / rcb)[:, None]).reshape(-1, 128), h128, d_pairs=64, k_step=sp.k_step, s_bits=sp.s_bits, lut_bits=11, codec_mode=0)
            Q = q.reshape(N, K)
        elif kind == "HYB_8K_D2":
            q, _, _ = encode_hyb8k_d2((W_rot / (rms_row / rms_8k)[:, None]).reshape(-1, 128), h128, lut8k_h2, k_step=sp.k_step, s_bits=sp.s_bits)
            Q = q.reshape(N, K)
        elif kind == "1MAD_U4096":
            q, _, _, _ = ctx.encode_rings((W_rot / (rms_row / ONEMAD_E4M3_RMS)[:, None]).reshape(-1, 128), h128, d_pairs=64, k_step=sp.k_step, s_bits=12, codec_mode=3)
            Q = q.reshape(N, K)
        s0 = ((W_rot * Q).sum(dim=1) / Q.pow(2).sum(dim=1).clamp(min=1e-12)).to(torch.float16).float()
        return fwht128_torch(Q * s0[:, None])

    for layer in (moe_layers[0], moe_layers[len(moe_layers) // 2], moe_layers[-1]):  # L5, L47, L86!
        W1 = deq(f"layers.{layer}.experts.0.w1.weight")
        W2 = deq(f"layers.{layer}.experts.0.w2.weight")
        # Ensure W1 is [1536, 7168], W2 is [7168, 1536]
        if W1.shape == (7168, 1536): W1 = W1.t().contiguous()
        if W2.shape == (1536, 7168): W2 = W2.t().contiguous()
        ekey = f"L{layer}_e0"
        # Measure weight kurtosis & max/rms BEFORE and AFTER FWHT128
        w1_rot, w2_rot = fwht128_torch(W1), fwht128_torch(W2)
        def kurt(T):
            m = T.pow(2).mean().clamp(min=1e-12)
            return float((T.pow(4).mean() / (m * m)).item())
        pre_act = X_in @ W1.t()
        Y_ref = clamped_relu2(pre_act) @ W2.t()
        Y_en = float(Y_ref.double().pow(2).sum().item())
        out["experts"][ekey] = {
            "shapes": [list(W1.shape), list(W2.shape)],
            "w1_kurt_raw": round(kurt(W1), 2), "w1_kurt_h128": round(kurt(w1_rot), 2),
            "w2_kurt_raw": round(kurt(W2), 2), "w2_kurt_h128": round(kurt(w2_rot), 2),
            "frac_active_relu": round(float((pre_act > 0).float().mean().item()), 3),
            "rates": {},
        }
        for rid in (1, 3, 5, 7):
            sp = HYB_RATE_SPECS[rid]
            rdict = {}
            for kind in ("PAIR8K", "HYB_4K_D4", "HYB_8K_D2", "1MAD_U4096"):
                w1h = quant_mat(W1, kind, rid)
                w2h = quant_mat(W2, kind, rid)
                Yh = clamped_relu2(X_in @ w1h.t()) @ w2h.t()
                nse = float((Y_ref.double() - Yh.double()).pow(2).sum().item()) / max(Y_en, 1e-30)
                rdict[kind] = {
                    "w1_db": round(sqnr_db_from_err(W1, w1h), 3),
                    "w2_db": round(sqnr_db_from_err(W2, w2h), 3),
                    "e2e_db": round(-10.0 * math.log10(max(nse, 1e-30)), 3),
                }
            out["experts"][ekey]["rates"][sp.name] = rdict
            print(f"  {ekey} (kurt W1={out['experts'][ekey]['w1_kurt_raw']}->{out['experts'][ekey]['w1_kurt_h128']}) {sp.name}: "
                  + " | ".join(f"{k}: E2E={v['e2e_db']:.2f}(W1={v['w1_db']:.2f},W2={v['w2_db']:.2f})" for k, v in rdict.items()), flush=True)

    # Heavy-tail / outlier stress test (explaining why 1MAD max-range clips on outliers vs HYB full E4M3 tail!)
    # Compare: Gaussian N(0,1), Laplace (kurt=6), Student-t df=3 (heavy outliers!), and Gaussian + 1% 8-sigma spikes!
    g = torch.Generator().manual_seed(42)
    u = torch.rand((4096, 128), generator=g) - 0.5
    lap = (-torch.sign(u) * torch.log1p(-2.0 * u.abs().clamp(max=0.499999))).to(dev)
    lap = lap / lap.std()
    n_base = torch.randn((4096, 128), generator=g).to(dev)
    chi3 = torch.randn((4096, 128, 3), generator=g).pow(2).sum(dim=-1).to(dev) / 3.0
    st3 = n_base / chi3.sqrt().clamp(min=0.05)
    st3 = st3 / st3.std()
    spiky = n_base.clone()
    mask = torch.rand((4096, 128), generator=g).to(dev) < 0.01
    spiky[mask] *= 6.0
    spiky = spiky / spiky.std()

    for dname, Dmat in [("Laplace_k6", lap), ("StudentT3", st3), ("Gaussian_1pct_6sig", spiky)]:
        out["heavy_tail_stress"][dname] = {}
        for rid in (3, 7):  # R250, R400
            sp = HYB_RATE_SPECS[rid]
            res = {}
            for kind in ("PAIR8K", "HYB_4K_D4", "HYB_8K_D2", "1MAD_U4096"):
                # Quantize directly WITHOUT FWHT128 to expose raw codebook tail dynamic range!
                rms_r = Dmat.pow(2).mean(dim=1).sqrt().clamp(min=1e-8)
                if kind == "PAIR8K":
                    psp = PAIR8K_RATE_SPECS[rid]
                    q, _ = quant_blk32_pair8k_cuda((Dmat / (rms_r * (psp.g_nom / 0.94))[:, None]).reshape(-1, 32), h32, rid, return_v_steps=False, top_k_fallback=8)
                    Q = q.reshape_as(Dmat)
                elif kind == "HYB_4K_D4":
                    _, _, rcb = ctx.get_lut(11, is_d4=True)
                    Q, _, _, _ = ctx.encode_rings(Dmat / (rms_r / rcb)[:, None], h128, d_pairs=64, k_step=sp.k_step, s_bits=sp.s_bits, lut_bits=11, codec_mode=0)
                elif kind == "HYB_8K_D2":
                    Q, _, _ = encode_hyb8k_d2(Dmat / (rms_r / rms_8k)[:, None], h128, lut8k_h2, k_step=sp.k_step, s_bits=sp.s_bits)
                elif kind == "1MAD_U4096":
                    Q, _, _, _ = ctx.encode_rings(Dmat / (rms_r / ONEMAD_E4M3_RMS)[:, None], h128, d_pairs=64, k_step=sp.k_step, s_bits=12, codec_mode=3)
                s0 = ((Dmat * Q).sum(dim=1) / Q.pow(2).sum(dim=1).clamp(min=1e-12)).to(torch.float16).float()
                res[kind] = round(sqnr_db_from_err(Dmat, Q * s0[:, None]), 3)
            out["heavy_tail_stress"][dname][sp.name] = res
            print(f"  Heavy-Tail {dname} {sp.name}: {res}", flush=True)
    return out


# =============================================================================
# MODE 4 (GPU 11): Real DS41 Dense Layers (shared_experts + self_attn.o_proj + kv_b_proj)
# =============================================================================
@torch.no_grad()
def run_dense_attn(dev: torch.device) -> Dict[str, Any]:
    print("\n=== [Wave-2 GPU 11] Real DS41 Dense & Attention Layers (Single-Plane + Vernier 5.0/6.0 bpw) ===", flush=True)
    wmap = json.loads((DEFAULT_SNAP_1214 / "model.safetensors.index.json").read_text())["weight_map"]
    ctx = HybCudaContext(dev, sigma=16.0)
    _, lf32_8k, rms_8k = build_hyb_e4m3_lut(12, is_d4=False, sigma=16.0)
    lut8k_h2 = torch.from_numpy(lf32_8k).to(device=dev, dtype=torch.float16).contiguous()
    h128 = torch.ones((128,), device=dev, dtype=torch.float32)
    h32 = torch.ones((32,), device=dev, dtype=torch.float32)

    def load_dense(key: str) -> torch.Tensor:
        with safe_open(str(DEFAULT_SNAP_1214 / wmap[key]), framework="pt", device="cpu") as f:
            t = f.get_tensor(key)
        if t.dtype == torch.float8_e4m3fn:
            sk = key.replace(".weight", ".scale")
            with safe_open(str(DEFAULT_SNAP_1214 / wmap[sk]), framework="pt", device="cpu") as f:
                si = f.get_tensor(sk).float()
            tf = t.float()
            M, K = tf.shape
            if si.ndim == 2:
                br = (M + si.shape[0] - 1) // si.shape[0]
                bc = (K + si.shape[1] - 1) // si.shape[1]
                si_exp = si.repeat_interleave(br, dim=0).repeat_interleave(bc, dim=1)[:M, :K]
                return (tf * si_exp).to(dev)
            return (tf * si).to(dev)
        return t.float().to(dev)

    targets = [
        ("L0_shared_w1", "layers.0.ffn.shared_experts.w1.weight"),
        ("L0_shared_w2", "layers.0.ffn.shared_experts.w2.weight"),
        ("L0_attn_wo_b", "layers.0.attn.wo_b.weight"),
        ("L0_attn_wq_b", "layers.0.attn.wq_b.weight"),
        ("L10_shared_w2", "layers.10.ffn.shared_experts.w2.weight"),
        ("L10_attn_wo_b", "layers.10.attn.wo_b.weight"),
    ]
    out: Dict[str, Any] = {}
    for name, key in targets:
        if key not in wmap:
            print(f"  Missing key {key}", flush=True)
            continue
        W = load_dense(key)
        N, K = W.shape
        # Pad K to multiple of 128 if needed (all DS41 shared/o_proj have K % 128 == 0!)
        assert K % 128 == 0, f"{key} shape {W.shape}"
        W_rot = fwht128_torch(W)
        rms_row = W_rot.pow(2).mean(dim=1).sqrt().clamp(min=1e-8)
        out[name] = {"shape": [N, K], "single": {}, "vernier": {}}

        for rid in (3, 5, 7):  # R250, R300, R400
            sp = HYB_RATE_SPECS[rid]
            rres = {}
            for kind in ("PAIR8K", "HYB_4K_D4", "HYB_8K_D2", "1MAD_U4096"):
                if kind == "PAIR8K":
                    psp = PAIR8K_RATE_SPECS[rid]
                    q, _ = quant_blk32_pair8k_cuda((W_rot / (rms_row * (psp.g_nom / 0.94))[:, None]).reshape(-1, 32), h32, rid, return_v_steps=False, top_k_fallback=8)
                    Q = q.reshape(N, K)
                elif kind == "HYB_4K_D4":
                    _, _, rcb = ctx.get_lut(11, is_d4=True)
                    q, _, _, _ = ctx.encode_rings((W_rot / (rms_row / rcb)[:, None]).reshape(-1, 128), h128, d_pairs=64, k_step=sp.k_step, s_bits=sp.s_bits, lut_bits=11, codec_mode=0)
                    Q = q.reshape(N, K)
                elif kind == "HYB_8K_D2":
                    q, _, _ = encode_hyb8k_d2((W_rot / (rms_row / rms_8k)[:, None]).reshape(-1, 128), h128, lut8k_h2, k_step=sp.k_step, s_bits=sp.s_bits)
                    Q = q.reshape(N, K)
                elif kind == "1MAD_U4096":
                    q, _, _, _ = ctx.encode_rings((W_rot / (rms_row / ONEMAD_E4M3_RMS)[:, None]).reshape(-1, 128), h128, d_pairs=64, k_step=sp.k_step, s_bits=12, codec_mode=3)
                    Q = q.reshape(N, K)
                s0 = ((W_rot * Q).sum(dim=1) / Q.pow(2).sum(dim=1).clamp(min=1e-12)).to(torch.float16).float()
                rres[kind] = round(sqnr_db_from_err(W_rot, Q * s0[:, None]), 3)
            out[name]["single"][sp.name] = rres

        # 2-Plane Vernier (4.0, 5.0, 6.0 bpw) with HYB_4K_D4 vs 1MAD_U4096!
        _, _, rms4k = ctx.get_lut(11, is_d4=True, sigma=16.0)
        for vname, r1, r2, delta in [("4.0_20+20", 1, 1, 2), ("5.0_25+25", 3, 3, 2), ("5.0_30+20", 5, 1, 3), ("6.0_30+30", 5, 5, 3)]:
            sp1, sp2 = HYB_RATE_SPECS[r1], HYB_RATE_SPECS[r2]
            vres = {}
            for kind in ("HYB_4K_D4", "1MAD_U4096"):
                if kind == "HYB_4K_D4":
                    q1, _, _, _ = ctx.encode_rings((W_rot / (rms_row / rms4k)[:, None]).reshape(-1, 128), h128, d_pairs=64, k_step=sp1.k_step, s_bits=sp1.s_bits, lut_bits=11, codec_mode=0)
                    Q1 = q1.reshape(N, K)
                    s0 = ((W_rot * Q1).sum(dim=1) / Q1.pow(2).sum(dim=1).clamp(min=1e-12)).to(torch.float16).float()
                    res = ((W_rot - Q1 * s0[:, None]) / s0[:, None]) * float(1 << delta)
                    sig2 = float(res.std().item())
                    q2, _, _, _ = ctx.encode_rings(res.reshape(-1, 128), h128, d_pairs=64, k_step=sp2.k_step, s_bits=sp2.s_bits, lut_bits=11, codec_mode=0, sigma=sig2)
                    Qt = Q1 + q2.reshape(N, K) * float(2.0 ** (-delta))
                else:
                    q1, _, _, _ = ctx.encode_rings((W_rot / (rms_row / ONEMAD_E4M3_RMS)[:, None]).reshape(-1, 128), h128, d_pairs=64, k_step=sp1.k_step, s_bits=12, codec_mode=3)
                    Q1 = q1.reshape(N, K)
                    s0 = ((W_rot * Q1).sum(dim=1) / Q1.pow(2).sum(dim=1).clamp(min=1e-12)).to(torch.float16).float()
                    res = ((W_rot - Q1 * s0[:, None]) / s0[:, None]) * float(1 << delta)
                    q2, _, _, _ = ctx.encode_rings(res.reshape(-1, 128), h128, d_pairs=64, k_step=sp2.k_step, s_bits=12, codec_mode=3)
                    Qt = Q1 + q2.reshape(N, K) * float(2.0 ** (-delta))
                s0f = ((W_rot * Qt).sum(dim=1) / Qt.pow(2).sum(dim=1).clamp(min=1e-12)).to(torch.float16).float()
                vres[kind] = round(sqnr_db_from_err(W_rot, Qt * s0f[:, None]), 3)
            out[name]["vernier"][vname] = vres
        print(f"  {name} {W.shape}: R250={out[name]['single']['R250']} | R400={out[name]['single']['R400']} | V5.0={out[name]['vernier']['5.0_25+25']} | V6.0={out[name]['vernier']['6.0_30+30']}", flush=True)
    return out


# =============================================================================
# MODE 5 (GPU 12): Real 80-Step Discrete QAD Optimization on Real DS41 L0_e83 & L30_e91!
# =============================================================================
def run_mini_qad(dev: torch.device) -> Dict[str, Any]:
    print("\n=== [Wave-2 GPU 12] Real 80-Step Discrete QAD (STE + Adam + Re-Encode/4) on DS41 Experts ===", flush=True)
    ctx = HybCudaContext(dev, sigma=16.0)
    _, lf32_8k, rms_8k = build_hyb_e4m3_lut(12, is_d4=False, sigma=16.0)
    lut8k_h2 = torch.from_numpy(lf32_8k).to(device=dev, dtype=torch.float16).contiguous()
    h128 = torch.ones((128,), device=dev, dtype=torch.float32)
    h64 = torch.ones((64,), device=dev, dtype=torch.float32)
    h32 = torch.ones((32,), device=dev, dtype=torch.float32)
    out: Dict[str, Any] = {}

    for layer, eid in [(0, 83), (30, 91)]:
        ekey = f"L{layer}_e{eid}"
        W1, W3, W13, W2, X_cal, X_val, H1_c, H1_v, H2_c, H2_v, Y_val_ref, Y_val_en = load_ds41_layer_expert_bundle(layer, eid, dev)
        Y_cal_ref = swiglu_cap10(X_cal @ W1.t(), X_cal @ W3.t()) @ W2.t()
        Y_cal_en = float(Y_cal_ref.double().pow(2).sum().item())
        N_i = W1.shape[0]
        rid = 3  # R250 (2.50 bpw, the exact 2.45 bpw sweet spot!)
        sp = HYB_RATE_SPECS[rid]
        out[ekey] = {}

        # Compare 5 QAD arms: PAIR8K (D16), HYB4K_D32, HYB4K_D64_1x128, HYB4K_D64_4x32, HYB8K_D2_4x32, 1MAD_U4096!
        arms = ["PAIR8K_D16", "HYB4K_D32", "HYB4K_D64_1x128", "HYB4K_D64_4x32", "HYB8K_D2_4x32", "1MAD_U4096"]
        for arm in arms:
            # Step-0 LDLQ init (exact matched!)
            with torch.no_grad():
                if arm == "PAIR8K_D16":
                    w13_0, _ = ldlq_encode_matrix_single(ctx, W13, H1_c, kind="pair8k", rate_id=rid, d_pairs=16)
                    w2_0, _ = ldlq_encode_matrix_single(ctx, W2, H2_c, kind="pair8k", rate_id=rid, d_pairs=16)
                elif arm == "HYB4K_D32":
                    w13_0, _ = ldlq_encode_matrix_single(ctx, W13, H1_c, kind="hyb", rate_id=rid, d_pairs=32, lut_bits=11, codec_mode=0)
                    w2_0, _ = ldlq_encode_matrix_single(ctx, W2, H2_c, kind="hyb", rate_id=rid, d_pairs=32, lut_bits=11, codec_mode=0)
                elif arm == "HYB4K_D64_1x128":
                    w13_0, _ = ldlq_encode_tiled_d64(ctx, W13, H1_c, tile_rows=1, rate_id=rid, codec="HYB_4K_D4")
                    w2_0, _ = ldlq_encode_tiled_d64(ctx, W2, H2_c, tile_rows=1, rate_id=rid, codec="HYB_4K_D4")
                elif arm == "HYB4K_D64_4x32":
                    w13_0, _ = ldlq_encode_tiled_d64(ctx, W13, H1_c, tile_rows=4, rate_id=rid, codec="HYB_4K_D4")
                    w2_0, _ = ldlq_encode_tiled_d64(ctx, W2, H2_c, tile_rows=4, rate_id=rid, codec="HYB_4K_D4")
                elif arm == "HYB8K_D2_4x32":
                    w13_0, _ = ldlq_encode_tiled_d64(ctx, W13, H1_c, tile_rows=4, rate_id=rid, codec="HYB_8K_D2", lut8k_h2=lut8k_h2, rms8k=rms_8k)
                    w2_0, _ = ldlq_encode_tiled_d64(ctx, W2, H2_c, tile_rows=4, rate_id=rid, codec="HYB_8K_D2", lut8k_h2=lut8k_h2, rms8k=rms_8k)
                elif arm == "1MAD_U4096":
                    w13_0, _ = ldlq_encode_tiled_d64(ctx, W13, H1_c, tile_rows=4, rate_id=rid, codec="1MAD_U4096")
                    w2_0, _ = ldlq_encode_tiled_d64(ctx, W2, H2_c, tile_rows=4, rate_id=rid, codec="1MAD_U4096")

                def eval_val(w13_q, w2_q):
                    Yh = swiglu_cap10(X_val @ w13_q[:N_i].t(), X_val @ w13_q[N_i:].t()) @ w2_q.t()
                    nse = float((Y_val_ref.double() - Yh.double()).pow(2).sum().item()) / max(Y_val_en, 1e-30)
                    return -10.0 * math.log10(max(nse, 1e-30))

                step0_db = eval_val(w13_0, w2_0)

            # Fast re-encode helper (in FWHT128 space, exact discrete WAVA projection every 4 steps!)
            @torch.no_grad()
            def project_discrete(W_lat: torch.Tensor) -> Tuple[torch.Tensor, float]:
                W_rot = fwht128_torch(W_lat)
                N, K = W_rot.shape
                rms_r = W_rot.pow(2).mean(dim=1).sqrt().clamp(min=1e-8)
                t0 = time.perf_counter()
                if arm == "PAIR8K_D16":
                    psp = PAIR8K_RATE_SPECS[rid]
                    q, _ = quant_blk32_pair8k_cuda((W_rot / (rms_r * (psp.g_nom / 0.94))[:, None]).reshape(-1, 32), h32, rid, return_v_steps=False, top_k_fallback=8)
                    Q = q.reshape(N, K)
                elif arm == "HYB4K_D32":
                    _, _, rcb = ctx.get_lut(11, is_d4=True)
                    q, _, _, _ = ctx.encode_rings((W_rot / (rms_r / rcb)[:, None]).reshape(-1, 64), h64, d_pairs=32, k_step=sp.k_step, s_bits=sp.s_bits, lut_bits=11, codec_mode=0)
                    Q = q.reshape(N, K)
                elif arm in ("HYB4K_D64_1x128", "HYB4K_D64_4x32"):
                    _, _, rcb = ctx.get_lut(11, is_d4=True)
                    # Pack either 1x128 or 4x32 rings
                    tn = W_rot / (rms_r / rcb)[:, None]
                    if arm == "HYB4K_D64_4x32":
                        tn_r = tn.reshape(N // 4, 4, K // 32, 32).permute(0, 2, 1, 3).reshape(-1, 128)
                        q, _, _, _ = ctx.encode_rings(tn_r, h128, d_pairs=64, k_step=sp.k_step, s_bits=sp.s_bits, lut_bits=11, codec_mode=0)
                        Q = q.reshape(N // 4, K // 32, 4, 32).permute(0, 2, 1, 3).reshape(N, K)
                    else:
                        q, _, _, _ = ctx.encode_rings(tn.reshape(-1, 128), h128, d_pairs=64, k_step=sp.k_step, s_bits=sp.s_bits, lut_bits=11, codec_mode=0)
                        Q = q.reshape(N, K)
                elif arm == "HYB8K_D2_4x32":
                    tn = W_rot / (rms_r / rms_8k)[:, None]
                    tn_r = tn.reshape(N // 4, 4, K // 32, 32).permute(0, 2, 1, 3).reshape(-1, 128)
                    q, _, _ = encode_hyb8k_d2(tn_r, h128, lut8k_h2, k_step=sp.k_step, s_bits=sp.s_bits)
                    Q = q.reshape(N // 4, K // 32, 4, 32).permute(0, 2, 1, 3).reshape(N, K)
                elif arm == "1MAD_U4096":
                    tn = W_rot / (rms_r / ONEMAD_E4M3_RMS)[:, None]
                    tn_r = tn.reshape(N // 4, 4, K // 32, 32).permute(0, 2, 1, 3).reshape(-1, 128)
                    q, _, _, _ = ctx.encode_rings(tn_r, h128, d_pairs=64, k_step=sp.k_step, s_bits=12, codec_mode=3)
                    Q = q.reshape(N // 4, K // 32, 4, 32).permute(0, 2, 1, 3).reshape(N, K)
                torch.cuda.synchronize(dev)
                ms = (time.perf_counter() - t0) * 1000.0
                s0 = ((W_rot * Q).sum(dim=1) / Q.pow(2).sum(dim=1).clamp(min=1e-12)).to(torch.float16).float()
                return fwht128_torch(Q * s0[:, None]), ms

            # Initialize latent masters from Step-0 quantized weights (warm-started discrete QAD!)
            W13_lat = w13_0.clone().detach().requires_grad_(True)
            W2_lat = w2_0.clone().detach().requires_grad_(True)
            W13_q = w13_0.clone().detach()
            W2_q = w2_0.clone().detach()
            opt = torch.optim.Adam([W13_lat, W2_lat], lr=1.5e-4)

            bs = 512
            n_cal = X_cal.shape[0]
            reenc_ms_tot = 0.0
            n_reenc = 0
            best_val_db = step0_db
            flip_rates = []

            for step in range(1, 81):
                opt.zero_grad()
                idx = ((step - 1) * bs) % max(n_cal - bs, 1)
                xb = X_cal[idx : idx + bs]
                yb_ref = Y_cal_ref[idx : idx + bs]
                # Straight-through estimator around discrete quantized weights!
                w13_ste = W13_q + (W13_lat - W13_lat.detach())
                w2_ste = W2_q + (W2_lat - W2_lat.detach())
                yb = swiglu_cap10(xb @ w13_ste[:N_i].t(), xb @ w13_ste[N_i:].t()) @ w2_ste.t()
                loss = (yb - yb_ref).pow(2).mean()
                loss.backward()
                opt.step()

                if step % 4 == 0:
                    prev_w13, prev_w2 = W13_q, W2_q
                    W13_q, m1 = project_discrete(W13_lat.detach())
                    W2_q, m2 = project_discrete(W2_lat.detach())
                    reenc_ms_tot += m1 + m2
                    n_reenc += 1
                    fl = float(((W13_q - prev_w13).abs() > 1e-6).float().mean().item()) * 100.0
                    flip_rates.append(fl)
                    vdb = eval_val(W13_q, W2_q)
                    if vdb > best_val_db:
                        best_val_db = vdb

            final_db = eval_val(W13_q, W2_q)
            out[ekey][arm] = {
                "step0_db": round(step0_db, 3),
                "step80_db": round(final_db, 3),
                "best_val_db": round(best_val_db, 3),
                "qad_gain_db": round(final_db - step0_db, 3),
                "mean_reenc_ms": round(reenc_ms_tot / max(n_reenc, 1), 1),
                "mean_flip_pct": round(float(np.mean(flip_rates)), 2),
                "last_flip_pct": round(float(flip_rates[-1]), 2),
            }
            print(f"  QAD {ekey} {arm:16s}: step0={step0_db:.2f} -> step80={final_db:.2f} (best={best_val_db:.2f}, gain={final_db-step0_db:+.2f}dB, reenc={reenc_ms_tot/n_reenc:.1f}ms, flip={np.mean(flip_rates):.1f}%->{flip_rates[-1]:.1f}%)", flush=True)
    return out


# =============================================================================
# MODE 6 (GPU 13): Full 384-Expert Zipf 2.45 bpw Mixed-Rate SM120 Whole-Layer Benchmark!
# =============================================================================
@torch.no_grad()
def run_mixed_245_sm120(dev: torch.device) -> Dict[str, Any]:
    print("\n=== [Wave-2 GPU 13] Full 384-Expert Zipf 2.45 bpw Mixed-Rate SM120 Whole-Layer Prefill & Decode ===", flush=True)
    lib_sm = _get_lib_sm()
    lib_w2 = _get_lib_w2()
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

    # Realistic DS41 TP=2 layer: 384 experts, FC1 N=4608 K=5120, FC2 N=5120 K=2304, top-8 routing.
    # Measure exact per-rate tile throughput across Zipf M-buckets (M_exp in {128, 256, 512, 1024})
    # AND exact saturated decode (E_act = 96 unique experts/step for C=16)!
    # 2.45 bpw mixed-rate mix: 20% R200 (2.0) + 65% R250 (2.5) + 10% R300 (3.0) + 5% R400 (4.0) => avg = 2.475 bpw
    # Plus Vernier 5.0 bpw (3.0+2.0) replacing top-5% HOT experts vs 5% COLD experts!
    lut1 = torch.randint(0, 120, (4096,), dtype=torch.uint16, device=dev)
    lut2 = torch.randint(0, 120, (1024,), dtype=torch.uint16, device=dev)

    # Zipf(s=1.05) token distribution across 384 experts for M_global=4096 (32,768 routed tok) & M_global=8192 (65,536 routed tok)
    ranks = np.arange(1, 385, dtype=np.float64)
    probs = (ranks ** -1.05)
    probs /= probs.sum()

    def measure_rate_ms_per_m128(codec_key: str, rate_code: int, N: int, K: int, M_tile: int) -> float:
        A_e = torch.randint(0, 120, (M_tile, K), dtype=torch.uint8, device=dev)
        A_s = torch.full((M_tile, K // 32), 127, dtype=torch.uint8, device=dev)
        rs = torch.ones((N,), dtype=torch.float16, device=dev)
        C = torch.empty((M_tile, N), dtype=torch.float32, device=dev)
        ks_map = {20: 4, 25: 5, 30: 6, 40: 8}
        if codec_key == "HYB_8K_D2":
            ks = ks_map[rate_code]
            W = torch.randint(0, 1 << 30, (N // 16, K // 128, 16, 2 * ks), dtype=torch.int32, device=dev)
            us = bench_cuda_us(lambda: lib_w2.launch_coop_bm128_hyb8k_d2(
                ks, ctypes.c_void_p(A_e.data_ptr()), ctypes.c_void_p(A_s.data_ptr()), ctypes.c_void_p(W.data_ptr()),
                ctypes.c_void_p(rs.data_ptr()), ctypes.c_void_p(lut1.data_ptr()), ctypes.c_void_p(C.data_ptr()),
                M_tile, N, K, stream_ptr), warmup=5, iters=20)
            return us
        cid = {"PAIR8K": 0, "HYB_4K_D4": 1, "HYB_2K_D4": 3, "1MAD_0B": 5, "VERN_2x2K": 6}[codec_key]
        rc = rate_code if (cid == 6 or rate_code in (25, 30, 40)) else 25
        ks = {25: 5, 30: 6, 40: 8, 42: 4, 60: 6}[rc]
        w_words = 2 * ks
        W = torch.randint(0, 1 << 30, (N // 16, K // 128, 16, w_words), dtype=torch.int32, device=dev)
        W2 = torch.randint(0, 1 << 30, (N // 16, K // 128, 16, w_words), dtype=torch.int32, device=dev) if cid == 6 else W
        us = bench_cuda_us(lambda: lib_sm.launch_coop_bm128(
            cid, rc, ctypes.c_void_p(A_e.data_ptr()), ctypes.c_void_p(A_s.data_ptr()),
            ctypes.c_void_p(W.data_ptr()), ctypes.c_void_p(W2.data_ptr()) if cid == 6 else None,
            ctypes.c_void_p(rs.data_ptr()), ctypes.c_void_p(lut1.data_ptr()),
            ctypes.c_void_p(lut2.data_ptr()) if cid == 6 else None,
            ctypes.c_void_p(C.data_ptr()), M_tile, N, K, stream_ptr), warmup=5, iters=20)
        return us

    # Measure exact saturated per-token-tile latency (M=4096 amortized to per-M=128 tile on full 188 SMs) for FC1 + FC2!
    out: Dict[str, Any] = {"unit_us_per_m128_tile": {}, "zipf_layer_ms": {}}
    codecs = ["PAIR8K", "HYB_8K_D2", "HYB_4K_D4", "HYB_2K_D4", "1MAD_0B"]
    rates_rc = [("R250", 25), ("R300", 30), ("R400", 40)]

    for ck in codecs:
        out["unit_us_per_m128_tile"][ck] = {}
        for rname, rc in rates_rc:
            u_fc1 = measure_rate_ms_per_m128(ck, rc, 4608, 5120, 4096) / 32.0
            u_fc2 = measure_rate_ms_per_m128(ck, rc, 5120, 2304, 4096) / 32.0
            out["unit_us_per_m128_tile"][ck][rname] = {"fc1": round(u_fc1, 3), "fc2": round(u_fc2, 3), "tot": round(u_fc1 + u_fc2, 3)}
        # Use measured R200 on HYB_8K_D2, and exact R250 proxy (conservative!) on libsm120 codecs
        if ck == "HYB_8K_D2":
            u_fc1 = measure_rate_ms_per_m128(ck, 20, 4608, 5120, 4096) / 32.0
            u_fc2 = measure_rate_ms_per_m128(ck, 20, 5120, 2304, 4096) / 32.0
            out["unit_us_per_m128_tile"][ck]["R200"] = {"fc1": round(u_fc1, 3), "fc2": round(u_fc2, 3), "tot": round(u_fc1 + u_fc2, 3)}
        else:
            out["unit_us_per_m128_tile"][ck]["R200"] = out["unit_us_per_m128_tile"][ck]["R250"]
    # Also Vernier 2-plane (average of 20+20 [rc=42] and 30+30 [rc=60])
    v4_fc1 = measure_rate_ms_per_m128("VERN_2x2K", 42, 4608, 5120, 4096) / 32.0
    v4_fc2 = measure_rate_ms_per_m128("VERN_2x2K", 42, 5120, 2304, 4096) / 32.0
    v6_fc1 = measure_rate_ms_per_m128("VERN_2x2K", 60, 4608, 5120, 4096) / 32.0
    v6_fc2 = measure_rate_ms_per_m128("VERN_2x2K", 60, 5120, 2304, 4096) / 32.0
    out["unit_us_per_m128_tile"]["VERN_2x2K"] = {
        "V40": {"fc1": round(v4_fc1, 3), "fc2": round(v4_fc2, 3), "tot": round(v4_fc1 + v4_fc2, 3)},
        "V50": {"fc1": round(0.5 * (v4_fc1 + v6_fc1), 3), "fc2": round(0.5 * (v4_fc2 + v6_fc2), 3), "tot": round(0.5 * (v4_fc1 + v4_fc2 + v6_fc1 + v6_fc2), 3)},
        "V60": {"fc1": round(v6_fc1, 3), "fc2": round(v6_fc2, 3), "tot": round(v6_fc1 + v6_fc2, 3)},
    }

    # Compute exact whole-layer 384-expert Zipf prefill latency at M=4096 & M=8192 (tiles = ceil(tok_e / 128))!
    # Rate assignments across 384 experts sorted hottest->coldest:
    #   Baseline 2.475 bpw: top 5% (19 exp) R400, next 10% (38 exp) R300, next 65% (250 exp) R250, bottom 20% (77 exp) R200
    #   Vernier-HOT  (5%): top 19 hottest experts upgraded R400 -> 5.0 bpw Vernier
    #   Vernier-COLD (5%): bottom 19 cold experts upgraded R200 -> 5.0 bpw Vernier (same 5% expert count, minimal token share!)
    for M_glob in (4096, 8192):
        toks_e = np.round(probs * (M_glob * 8)).astype(int)
        tiles_e = np.maximum(1, (toks_e + 127) // 128)  # M=128 tiles per active expert
        tot_tiles = int(tiles_e.sum())
        hot19_tile_share = float(tiles_e[:19].sum()) / tot_tiles
        cold19_tile_share = float(tiles_e[-19:].sum()) / tot_tiles

        res_m = {"total_m128_tiles": tot_tiles, "hot19_tile_pct": round(100 * hot19_tile_share, 1), "cold19_tile_pct": round(100 * cold19_tile_share, 1), "codecs": {}}
        for ck in codecs:
            u = out["unit_us_per_m128_tile"][ck]
            # Uniform-rank mixed-rate (hottest get higher bitrates as DP naturally assigns!)
            layer_us = (
                tiles_e[:19].sum() * u["R400"]["tot"]
                + tiles_e[19:57].sum() * u["R300"]["tot"]
                + tiles_e[57:307].sum() * u["R250"]["tot"]
                + tiles_e[307:].sum() * u["R200"]["tot"]
            )
            res_m["codecs"][ck] = {"layer_ms": round(layer_us / 1000.0, 3)}
        # Vernier hot vs cold tax on HYB_4K_D4 and HYB_8K_D2
        u_hyb = out["unit_us_per_m128_tile"]["HYB_8K_D2"]
        u_v = out["unit_us_per_m128_tile"]["VERN_2x2K"]["V50"]["tot"]
        base_us = res_m["codecs"]["HYB_8K_D2"]["layer_ms"] * 1000.0
        hot_us = base_us + tiles_e[:19].sum() * (u_v - u_hyb["R400"]["tot"])
        cold_us = base_us + tiles_e[-19:].sum() * (u_v - u_hyb["R200"]["tot"])
        res_m["vernier_5pct_hot_tax_pct"] = round(100.0 * (hot_us / base_us - 1.0), 2)
        res_m["vernier_5pct_cold_tax_pct"] = round(100.0 * (cold_us / base_us - 1.0), 2)
        out["zipf_layer_ms"][f"M{M_glob}"] = res_m
        print(f"  Zipf 384-exp 2.475bpw M={M_glob} ({tot_tiles} tiles; hot5%={res_m['hot19_tile_pct']}%, cold5%={res_m['cold19_tile_pct']}%): "
              + " | ".join(f"{k}={v['layer_ms']:.2f}ms" for k, v in res_m["codecs"].items())
              + f" | Vernier5% HOT={res_m['vernier_5pct_hot_tax_pct']:+.1f}%, COLD={res_m['vernier_5pct_cold_tax_pct']:+.1f}%", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["tile_4x32", "hyb_8k_d2", "nemo_fixed", "dense_attn", "mini_qad", "mixed_245_sm120"])
    ap.add_argument("--device", type=int, required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    dev = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(dev)
    fn = {
        "tile_4x32": run_tile_4x32,
        "hyb_8k_d2": run_hyb_8k_d2,
        "nemo_fixed": run_nemo_fixed,
        "dense_attn": run_dense_attn,
        "mini_qad": run_mini_qad,
        "mixed_245_sm120": run_mixed_245_sm120,
    }[args.mode]
    res = fn(dev)
    payload = {"gpu": torch.cuda.get_device_name(dev), "mode": args.mode, "results": res}
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {args.mode} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
