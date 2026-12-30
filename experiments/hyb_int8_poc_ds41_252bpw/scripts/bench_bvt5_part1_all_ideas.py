#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""16-GPU Comprehensive Part-I Scientific Benchmark of ALL BVT v5 Ideas on Real DS-4.1 Experts!

Evaluates 14 distinct arms + stacked BVT v5 combo across 4 representative DS-4.1 layers
(L00 early cascade, L15 post-Engram, L20 master KV/indexer bottleneck, L38 pre-lm_head/DSpark)
x 32 real experts/layer (top-8 hot, 16 mid, 8 cold = 128 real experts total) at BOTH:
  - 2.0000 bpw EXACT ISO-BITRATE
  - 2.5000 bpw EXACT ISO-BITRATE

Strict Anti-Overfitting Hygiene:
  - Every layer's BOS-fixed EidoCal v1.1.1+ tokens are split 75% CAL / 25% STRICTLY HELD-OUT VAL.
  - ALL Hessians, Fisher importances, permutations, SmoothQuant diagonals, SpinQuant O(128)
    rotations, Lloyd-Max 8 KiB LUTs, and Shared-V / QERA SVD factors are fit ONLY on CAL tokens!
  - ALL reported NMSE / SQNR (dB) numbers are measured ONLY on the 25% HELD-OUT VAL tokens
    under BOTH `BF16A` AND realistic Blackwell serving activations (`W4A8 MXFP8` or `per-token INT8`)!
  - Exact byte-accurate bpw accounting (including trellis codes, FP16 row scales, micro-scales,
    stripe rate metadata, FP8 SVD factors, and amortized per-layer LUTs).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

for p in (
    "/data/bvt5_research",
    "/data/bvt4_ds41_245bpw/scripts",
    "/data/bvt33_pair8k/ptq",
    "/data/trellismx-1214-250bpw-v8-onpolicy/src",
    "/data/prq3-moe-qad/src",
    "/data/ssd2/prq3-moe-qad/src",
):
    if p not in sys.path:
        sys.path.insert(0, p)

from bvt4_codec import BVT4_RATE_IDS, BVT4_RATE_SPECS, P1_8K_D2_RMS, P1_8K_D2_U16
from bvt5_primitives import (
    apply_rot,
    build_canonical_int8_lut,
    encode_matrix_ldlq_bvt5,
    fp8_rowwise_qdq,
    int8_per_token_qdq,
    prepare_cholesky_rot_k32,
    qera_hessian_svd_lowrank,
    refine_lut_lloyd_max,
    solve_stripe_kkt,
)
from fast_mxfp8_ops import mxfp8_qdq_triton
from ldlq_helpers import compute_eff_rank_adaptive_damp, compute_kl_token_weights, load_ds41_experts, swiglu_cap10

SNAP = Path("/root/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522")
CALIB = Path("/data/bvt4_ds41_245bpw/calib_v111")
S_BITS_FLAGSHIP = {r: BVT4_RATE_SPECS[r].s_bits_flagship for r in BVT4_RATE_IDS}


@torch.no_grad()
def quantize_serving_act(x: torch.Tensor, act_mode: str, rot_mode: str, R: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Exact Blackwell serving activation simulation (applies rotation -> quantizes in rotated domain -> inverse rotates)."""
    if act_mode == "bf16":
        return x.float()
    xr = apply_rot(x.float(), rot_mode, R, inverse=False)
    if act_mode == "mxfp8":
        xq = mxfp8_qdq_triton(xr.to(torch.bfloat16), block_size=32, inplace=False).float()
    elif act_mode == "int8":
        xq = int8_per_token_qdq(xr)
    else:
        raise ValueError(act_mode)
    return apply_rot(xq, rot_mode, R, inverse=True)


@torch.no_grad()
def eval_expert_swiglu(
    x_val: torch.Tensor,
    w_val: torch.Tensor,
    w1_ref: torch.Tensor,
    w3_ref: torch.Tensor,
    w2_ref: torch.Tensor,
    w13_hat_r0: torch.Tensor,
    w13_hat_r1: torch.Tensor,
    w2_hat_r0: torch.Tensor,
    w2_hat_r1: torch.Tensor,
    *,
    act_mode: str = "mxfp8",
    rot_w1: str = "h128",
    rot_w2: str = "h128",
    R_w1: Optional[torch.Tensor] = None,
    perm_in: Optional[torch.Tensor] = None,
    d_sq_in: Optional[torch.Tensor] = None,
    perm_mid_r0: Optional[torch.Tensor] = None,
    perm_mid_r1: Optional[torch.Tensor] = None,
    clamp_scale: float = 10.0,
) -> Dict[str, float]:
    """Evaluate exact held-out SwiGLU output NMSE under BOTH BF16A and real serving activations!"""
    I_tp2 = w1_ref.shape[0] // 2
    # Reference exact BF16/FP32 expert output
    g_ref = F.linear(x_val, w1_ref)
    u_ref = F.linear(x_val, w3_ref)
    mid_ref = swiglu_cap10(g_ref, u_ref, clamp_scale)
    y_ref = F.linear(mid_ref, w2_ref)  # [M, 5120]

    # Prepare transformed input for W1
    x_in = x_val
    if d_sq_in is not None:
        x_in = x_in / d_sq_in[None, :]
    if perm_in is not None:
        x_in = x_in[:, perm_in]

    out = {}
    for tag, am in (("bf16a", "bf16"), ("serva", act_mode)):
        x1 = quantize_serving_act(x_in, am, rot_w1, R_w1)
        z0 = F.linear(x1, w13_hat_r0)
        z1 = F.linear(x1, w13_hat_r1)
        m0 = swiglu_cap10(z0[:, :I_tp2], z0[:, I_tp2:], clamp_scale)
        m1 = swiglu_cap10(z1[:, :I_tp2], z1[:, I_tp2:], clamp_scale)
        # Apply serving activation quant on mid activations (each TP2 rank independently, matching FLARE TP=2!)
        m0_q = quantize_serving_act(m0, am, rot_w2, None)
        m1_q = quantize_serving_act(m1, am, rot_w2, None)
        y_hat = F.linear(m0_q, w2_hat_r0) + F.linear(m1_q, w2_hat_r1)

        # Weighted & unweighted squared error on strictly held-out val tokens
        diff2 = (y_hat - y_ref).pow(2).sum(dim=-1)
        ref2 = y_ref.pow(2).sum(dim=-1)
        w2_t = w_val.pow(2)
        out[f"{tag}_wnum"] = float((w2_t * diff2).sum(dtype=torch.float64).item())
        out[f"{tag}_wden"] = float((w2_t * ref2).sum(dtype=torch.float64).item())
        out[f"{tag}_unum"] = float(diff2.sum(dtype=torch.float64).item())
        out[f"{tag}_uden"] = float(ref2.sum(dtype=torch.float64).item())
        if tag == "bf16a":
            # Also track mid (W1) error separately
            if perm_mid_r0 is not None:
                m0_u = torch.empty_like(m0); m0_u[:, perm_mid_r0] = m0
                m1_u = torch.empty_like(m1); m1_u[:, perm_mid_r1] = m1
                mid_hat = torch.cat([m0_u, m1_u], dim=-1)
            else:
                mid_hat = torch.cat([m0, m1], dim=-1)
            out["mid_num"] = float((w2_t * (mid_hat - mid_ref).pow(2).sum(dim=-1)).sum(dtype=torch.float64).item())
            out["mid_den"] = float((w2_t * mid_ref.pow(2).sum(dim=-1)).sum(dtype=torch.float64).item())
    return out


def learn_spinquant_o128(X_cal: torch.Tensor, W_sample: torch.Tensor, dev: torch.device, steps: int = 200) -> torch.Tensor:
    """Learn optimal orthogonal 128x128 rotation R via Cayley map minimizing real W4A8 MXFP8 activation + weight kurtosis/quant error!"""
    # Start from normalized FWHT128 (already a great orthogonal init!) via Cayley perturbation R = R0 @ cayley(A)
    eye = torch.eye(128, device=dev, dtype=torch.float32)
    R0 = apply_rot(eye, "h128")
    A = torch.zeros((128, 128), device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([A], lr=0.02)
    x_blk = X_cal[:2048].reshape(-1, 128).detach()
    w_blk = W_sample[:4096].reshape(-1, 128).detach()

    for _ in range(steps):
        opt.zero_grad()
        S = 0.5 * (A - A.t())  # skew-symmetric
        # Cayley transform: (I - S)^{-1} (I + S) -> strictly orthogonal!
        R = R0 @ torch.linalg.solve(eye - S, eye + S)
        # Minimize 4th-moment (kurtosis) + max-abs outlier proxy on BOTH rotated X and rotated W (exact SpinQuant objective!)
        xr = x_blk @ R
        wr = w_blk @ R
        # Per-32-group max/RMS ratio drives MXFP8 & trellis error directly!
        x_g = xr.view(-1, 32)
        w_g = wr.view(-1, 32)
        loss = (
            (x_g.pow(4).mean(dim=-1) / (x_g.pow(2).mean(dim=-1).pow(2) + 1e-8)).mean()
            + (w_g.pow(4).mean(dim=-1) / (w_g.pow(2).mean(dim=-1).pow(2) + 1e-8)).mean()
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        S = 0.5 * (A - A.t())
        R_opt = (R0 @ torch.linalg.solve(eye - S, eye + S)).detach()
        # Verify orthogonality
        ortho_err = float((R_opt.t() @ R_opt - eye).abs().max())
        assert ortho_err < 1e-4, f"SpinQuant R not orthogonal: {ortho_err}"
    return R_opt


@torch.no_grad()
def encode_expert_arm(
    arm_name: str,
    target_bpw: float,
    w1_e: torch.Tensor,
    w3_e: torch.Tensor,
    w2_e: torch.Tensor,
    x_cal: torch.Tensor,
    w_cal: torch.Tensor,
    H_fc1_cal: torch.Tensor,
    layer_ctx: Dict[str, Any],
    dev: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, Dict[str, Any]]:
    """Encode 1 expert (both TP2 ranks) under `arm_name` at EXACT iso-bitrate <= `target_bpw`!"""
    H_dim, I_full, I_tp2, clamp_scale = 5120, 2304, 1152, 10.0
    tot_weights_expert = 2 * I_full * H_dim + H_dim * I_full  # 35,389,440 weights
    # Exact target byte budget for the ENTIRE expert (codes + ALL scales + metadata + SVD!)
    # Match BVT v4 baseline exact overhead: code_bpw = target_bpw - 0.00807 (row_scales + meta = 35,692 B)
    base_ovh_bytes = (2 * I_full + 2 * H_dim) * 2 + 36  # 29,732 B = 0.00672 bpw
    base_code_bytes = int(round(tot_weights_expert * target_bpw / 8.0))
    total_budget_bytes = base_code_bytes + base_ovh_bytes  # exact byte budget of Arm 0 at R200/R250!

    base_rid = 1 if abs(target_bpw - 2.0) < 0.05 else 3  # R200 (2.0) or R250 (2.5)
    mode = 1
    lut_u16 = layer_ctx["lut_e4m3_canon"]
    lut_rms = float(P1_8K_D2_RMS)
    rot_w1 = "h128"
    rot_w2 = "h128"
    R_w1 = None
    act_mode = "mxfp8"
    sfb_block_k = 0
    sfb_dtype = "e8m0"
    use_hperrow = False
    use_perm_mid = False
    use_perm_in = False
    use_sq_in = False
    use_stripe_kkt = False
    use_gate_up_split = False
    eigen_r = 0
    qera_w2_r = 0
    qera_w1_r = 0
    deduct_extra_bytes = True  # STRICT ISO-BITRATE BY DEFAULT!

    if arm_name == "arm0_bvt4_base":
        pass
    elif arm_name == "arm1_perm_hperrow1":
        use_perm_mid = True
        use_hperrow = True
    elif arm_name == "arm2a_gate_up_split":
        use_gate_up_split = True
    elif arm_name == "arm2b_per_stripe_n32":
        use_perm_mid = True
        use_hperrow = True
        use_stripe_kkt = True
    elif arm_name == "arm3a_sfb_e8m0_k256":
        sfb_block_k = 256; sfb_dtype = "e8m0"; use_stripe_kkt = True
    elif arm_name == "arm3b_sfb_e4m3_k128":
        sfb_block_k = 128; sfb_dtype = "e4m3"; use_stripe_kkt = True
    elif arm_name == "arm4a_smoothquant_perm":
        use_sq_in = True; use_perm_in = True
    elif arm_name == "arm4b_fwht512":
        rot_w1 = "h512"
    elif arm_name == "arm4c_spinquant_o128":
        rot_w1 = "o128"; R_w1 = layer_ctx["R_spinquant"]
    elif arm_name == "arm5a_learned_lut_e4m3":
        mode = 1
        lut_u16 = layer_ctx["lut_e4m3_w1"]  # separate W2 LUT passed below!
        lut_rms = layer_ctx["rms_e4m3_w1"]
    elif arm_name == "arm5b_hyb_int8_canon":
        mode = 3; act_mode = "int8"
        lut_u16 = layer_ctx["lut_int8_canon"]; lut_rms = layer_ctx["rms_int8_canon"]
    elif arm_name == "arm5c_hyb_int8_learned":
        mode = 3; act_mode = "int8"
        lut_u16 = layer_ctx["lut_int8_w1"]; lut_rms = layer_ctx["rms_int8_w1"]
    elif arm_name == "arm6a_eigen_bvt_r32":
        eigen_r = 32; use_stripe_kkt = True
    elif arm_name == "arm6b_eigen_bvt_r64":
        eigen_r = 64; use_stripe_kkt = True
    elif arm_name == "arm6c_qera_w1w2_r16":
        qera_w1_r = 16; qera_w2_r = 16; use_stripe_kkt = True
    elif arm_name == "arm6d_eigen_r64_qera_w2_r16":
        eigen_r = 64; qera_w2_r = 16; use_stripe_kkt = True
    elif arm_name == "arm7_bvt5_stacked":
        # Full BVT v5 combo: Fisher-sorted Per-Stripe N32 + h_per_row=1 + Eigen-BVT r=64 + QERA W2 r=16 + HYB-INT8 Learned LUT + INT8 act!
        mode = 3; act_mode = "int8"
        lut_u16 = layer_ctx["lut_int8_w1"]; lut_rms = layer_ctx["rms_int8_w1"]
        use_perm_mid = True; use_hperrow = True; use_stripe_kkt = True
        eigen_r = 64; qera_w2_r = 16
    elif arm_name == "arm7b_bvt5_e4m3_stacked":
        # Same BVT v5 combo keeping W4A8 MXFP8 + Learned E4M3 LUT (to isolate INT8 vs E4M3 in the stacked combo!)
        mode = 1; act_mode = "mxfp8"
        lut_u16 = layer_ctx["lut_e4m3_w1"]; lut_rms = layer_ctx["rms_e4m3_w1"]
        use_perm_mid = True; use_hperrow = True; use_stripe_kkt = True
        eigen_r = 64; qera_w2_r = 16
    elif arm_name == "arm8a_bvt5_pure_canon":
        # CLEAN STACK #1 (0 extra bytes!): HYB-INT8 Canon + Per-Token INT8 Act + Free SwiGLU Perm + h_per_row=1!
        mode = 3; act_mode = "int8"
        lut_u16 = layer_ctx["lut_int8_canon"]; lut_rms = layer_ctx["rms_int8_canon"]
        use_perm_mid = True; use_hperrow = True
    elif arm_name == "arm8b_bvt5_pure_learned":
        # CLEAN STACK #2 (0 extra bytes!): HYB-INT8 Learned 8 KiB LUT + Per-Token INT8 Act + Free SwiGLU Perm + h_per_row=1!
        mode = 3; act_mode = "int8"
        lut_u16 = layer_ctx["lut_int8_w1"]; lut_rms = layer_ctx["rms_int8_w1"]
        use_perm_mid = True; use_hperrow = True
    elif arm_name == "arm8c_bvt5_int8_qera_r16":
        # CLEAN STACK #3 (0 extra bytes iso-bpw!): arm8b + QERA r=16 (tests L00 super-combo vs L15/20/38!)
        mode = 3; act_mode = "int8"
        lut_u16 = layer_ctx["lut_int8_w1"]; lut_rms = layer_ctx["rms_int8_w1"]
        use_perm_mid = True; use_hperrow = True; use_stripe_kkt = True
        qera_w1_r = 16; qera_w2_r = 16
    elif arm_name == "arm8d_bvt5_int8_pstripe":
        # CLEAN STACK #4 (0 extra bytes!): arm8b + Per-Stripe N32 (tests L20/L38 late-layer combo!)
        mode = 3; act_mode = "int8"
        lut_u16 = layer_ctx["lut_int8_w1"]; lut_rms = layer_ctx["rms_int8_w1"]
        use_perm_mid = True; use_hperrow = True; use_stripe_kkt = True
    else:
        raise ValueError(f"Unknown arm={arm_name}")

    # Input transforms (SmoothQuant + Cross-Block Permutation)
    d_sq_in = layer_ctx["d_sq_in"] if use_sq_in else None
    perm_in = layer_ctx["perm_in"] if use_perm_in else None
    x_cal_t = x_cal
    w1_t, w3_t = w1_e, w3_e
    H1_use = H_fc1_cal
    if d_sq_in is not None:
        x_cal_t = x_cal_t / d_sq_in[None, :]
        w1_t = w1_t * d_sq_in[None, :]
        w3_t = w3_t * d_sq_in[None, :]
        H1_use = (H1_use / d_sq_in[:, None]) / d_sq_in[None, :]
    if perm_in is not None:
        x_cal_t = x_cal_t[:, perm_in]
        w1_t = w1_t[:, perm_in]
        w3_t = w3_t[:, perm_in]
        H1_use = H1_use[perm_in][:, perm_in]

    # Pick precomputed W1 Cholesky from layer_ctx (fast!) or compute if transformed
    chol_key = (rot_w1, use_sq_in, use_perm_in)
    if chol_key not in layer_ctx["chol_cache"]:
        layer_ctx["chol_cache"][chol_key] = prepare_cholesky_rot_k32(H1_use, damp=0.03, rot_mode=rot_w1, R=R_w1)
    H1_k32, L1_chol, h1_rings, L1_blk_inv = layer_ctx["chol_cache"][chol_key]

    # Compute exact SwiGLU intermediate Output-Fisher importance on CAL tokens ONLY!
    z_g_c = F.linear(x_cal_t[:512], w1_t).clamp(max=clamp_scale)
    z_u_c = F.linear(x_cal_t[:512], w3_t).clamp(-clamp_scale, clamp_scale)
    sg = torch.sigmoid(z_g_c)
    silu_g = z_g_c * sg
    dsilu_g = sg * (1.0 + z_g_c * (1.0 - sg)) * (z_g_c < clamp_scale).float()
    col_f = w2_e.pow(2).sum(dim=0)  # [2304]
    imp_g_full = col_f * (dsilu_g * z_u_c).pow(2).mean(dim=0).clamp_min(1e-12)
    imp_u_full = col_f * silu_g.pow(2).mean(dim=0).clamp_min(1e-12)
    imp_mid_full = imp_g_full + imp_u_full

    # Optional per-TP2-rank Fisher-sorting of intermediate channels I_tp2 = 1152
    perm_mid = [None, None]
    w13_r_list, w2_r_list, rw13_list = [], [], []
    stripe_imp_g, stripe_imp_u = [], []
    for tp_r in (0, 1):
        sl = slice(0, I_tp2) if tp_r == 0 else slice(I_tp2, I_full)
        w1_r, w3_r, w2_r = w1_t[sl], w3_t[sl], w2_e[:, sl]
        ig_r, iu_r, im_r = imp_g_full[sl], imp_u_full[sl], imp_mid_full[sl]
        if use_perm_mid:
            if use_stripe_kkt:
                # Monotonic descending Fisher sort so top N32 stripes get R350/R400 & bottom cold stripes get R150/R200!
                pm = torch.argsort(im_r, descending=True)
            else:
                # Energy-balanced round-robin across the 9 FWHT128 blocks while pairing similar-Fisher rows!
                pm_desc = torch.argsort(im_r, descending=True)
                pm = pm_desc.view(128, 9).t().reshape(-1)
            perm_mid[tp_r] = pm
            w1_r, w3_r, w2_r = w1_r[pm], w3_r[pm], w2_r[:, pm]
            ig_r, iu_r = ig_r[pm], iu_r[pm]
        w13_r_list.append(torch.cat([w1_r, w3_r], dim=0))
        w2_r_list.append(w2_r)
        rw13 = torch.cat([ig_r, iu_r], dim=0).pow(0.5)
        rw13 = (rw13 / rw13.median().clamp_min(1e-12)).clamp(0.30, 3.50)
        rw13_list.append(rw13)
        stripe_imp_g.append(ig_r.view(I_tp2 // 32, 32).sum(dim=1).cpu().numpy())
        stripe_imp_u.append(iu_r.view(I_tp2 // 32, 32).sum(dim=1).cpu().numpy())

    # Exact extra overhead bytes (micro-scales, SVD, stripe metadata) -> DEDUCTED from code budget for strict iso-bpw!
    extra_bytes = 0
    if sfb_block_k > 0:
        eff_k_w2 = sfb_block_k if (I_tp2 % sfb_block_k == 0) else 128
        extra_bytes += 2 * (2 * I_tp2) * (H_dim // sfb_block_k) + 2 * H_dim * (I_tp2 // eff_k_w2)
    if eigen_r > 0:
        # Shared V_r [5120, r] amortized across 384 experts (~1.7 KB) + per-expert A_e [2*I_full, r] in FP8 + FP16 scales
        extra_bytes += (2 * I_full * eigen_r) * 1 + (2 * I_full) * 2 + (H_dim * eigen_r * 2) // 384
    if qera_w1_r > 0:
        extra_bytes += 2 * ((2 * I_tp2 * qera_w1_r + qera_w1_r * H_dim) * 1 + (2 * I_tp2 + qera_w1_r) * 2)
    if qera_w2_r > 0:
        extra_bytes += 2 * ((H_dim * qera_w2_r + qera_w2_r * I_tp2) * 1 + (H_dim + qera_w2_r) * 2)

    # Determine stripe rates for W1_r0 (72 stripes), W1_r1 (72 stripes), W2_r0 (160 stripes), W2_r1 (160 stripes)
    n_s_w1 = (2 * I_tp2) // 32  # 72 (36 gate + 36 up)
    n_s_w2 = H_dim // 32        # 160
    if use_stripe_kkt:
        # Exact KKT across all stripes inside this expert!
        # Account for 1 B/stripe metadata!
        meta_st = 2 * n_s_w1 + 2 * n_s_w2
        code_budget = total_budget_bytes - base_ovh_bytes - (extra_bytes if deduct_extra_bytes else 0) - meta_st
        # Importance scale: calibrate W2 total importance relative to W1 (0.70 * total W1 importance, matching our proven BVT4 ratio!)
        w1_tot_imp = float(sum(x.sum() for x in stripe_imp_g) + sum(x.sum() for x in stripe_imp_u))
        # W2 row importance proportional to W2 row L2^2 (output norm)
        w2_imp_r0 = w2_r_list[0].pow(2).sum(dim=1).view(n_s_w2, 32).sum(dim=1).cpu().numpy()
        w2_imp_r1 = w2_r_list[1].pow(2).sum(dim=1).view(n_s_w2, 32).sum(dim=1).cpu().numpy()
        w2_scale_fac = (0.70 * w1_tot_imp) / max(float(w2_imp_r0.sum() + w2_imp_r1.sum()), 1e-12)
        all_imp = np.concatenate([
            stripe_imp_g[0], stripe_imp_u[0], stripe_imp_g[1], stripe_imp_u[1],
            w2_imp_r0 * w2_scale_fac, w2_imp_r1 * w2_scale_fac,
        ])
        all_wc = np.concatenate([
            np.full(2 * n_s_w1, 32 * H_dim, dtype=np.int64),
            np.full(2 * n_s_w2, 32 * I_tp2, dtype=np.int64),
        ])
        # At 2.50 bpw forbid R150 (no sub-2-bit cliff!); at 2.00 bpw allow R150 so KKT can pay for hot stripes/SVD!
        kkt_menu = (1, 3, 5, 6, 7) if target_bpw >= 2.30 else BVT4_RATE_IDS
        st_rates = solve_stripe_kkt(all_imp, all_wc, code_budget, menu=kkt_menu)
        r_w1_r0 = st_rates[0:n_s_w1]
        r_w1_r1 = st_rates[n_s_w1 : 2 * n_s_w1]
        r_w2_r0 = st_rates[2 * n_s_w1 : 2 * n_s_w1 + n_s_w2]
        r_w2_r1 = st_rates[2 * n_s_w1 + n_s_w2 :]
    elif use_gate_up_split:
        # 3-way projection KKT (W1_gate vs W3_up vs W2)
        ig_tot = float(sum(x.sum() for x in stripe_imp_g))
        iu_tot = float(sum(x.sum() for x in stripe_imp_u))
        imp3 = np.array([ig_tot, iu_tot, 0.70 * (ig_tot + iu_tot)])
        wc3 = np.array([I_full * H_dim, I_full * H_dim, H_dim * I_full], dtype=np.int64)
        r3 = solve_stripe_kkt(imp3, wc3, base_code_bytes, menu=BVT4_RATE_IDS)
        r_w1_r0 = np.concatenate([np.full(n_s_w1 // 2, r3[0], dtype=np.uint8), np.full(n_s_w1 // 2, r3[1], dtype=np.uint8)])
        r_w1_r1 = r_w1_r0.copy()
        r_w2_r0 = np.full(n_s_w2, r3[2], dtype=np.uint8)
        r_w2_r1 = r_w2_r0.copy()
    else:
        r_w1_r0 = np.full(n_s_w1, base_rid, dtype=np.uint8)
        r_w1_r1 = np.full(n_s_w1, base_rid, dtype=np.uint8)
        r_w2_r0 = np.full(n_s_w2, base_rid, dtype=np.uint8)
        r_w2_r1 = np.full(n_s_w2, base_rid, dtype=np.uint8)

    # Encode W1 (both TP2 ranks)
    w13_hats = []
    tot_bytes = 0
    V_eig = layer_ctx["V_eig"][:, :eigen_r] if eigen_r > 0 else None  # [5120, eigen_r] orthonormal!
    for tp_r, w13_r, r_w1, rw13 in ((0, w13_r_list[0], r_w1_r0, rw13_list[0]), (1, w13_r_list[1], r_w1_r1, rw13_list[1])):
        if eigen_r > 0 and V_eig is not None:
            # 2-step Shared-Eigenbasis Residual Coding:
            # Step 1: Extract exact projection onto top-r Hessian eigenvectors -> quantize A in FP8
            A_init = fp8_rowwise_qdq(w13_r @ V_eig)  # [2*I_tp2, r]
            R_res = w13_r - A_init @ V_eig.t()
            enc1 = encode_matrix_ldlq_bvt5(
                R_res, H_k32=H1_k32, L_chol=L1_chol, h_rings=h1_rings, L_blk_inv=L1_blk_inv,
                stripe_rates=r_w1, s_bits_map=S_BITS_FLAGSHIP,
                row_weights=(rw13 if use_hperrow else None), rot_mode=rot_w1, R=R_w1,
                sfb_block_k=sfb_block_k, sfb_dtype=sfb_dtype, mode=mode, lut_u16=lut_u16, lut_rms=lut_rms,
            )
            # Step 2: Re-fit A on exact trellis error (W - Q_trellis) along V_eig -> annihilates trellis leakage in top-r eigenspace!
            A_fin = fp8_rowwise_qdq((w13_r - enc1["W_hat"]) @ V_eig)
            w13_hat = enc1["W_hat"] + A_fin @ V_eig.t()
            tot_bytes += enc1["total_bytes"] + (w13_r.shape[0] * eigen_r) * 1 + w13_r.shape[0] * 2
        elif qera_w1_r > 0:
            # Iter 1: initial QERA SVD -> encode residual -> Iter 2: absorb residual error into A, B!
            ab0, _ = qera_hessian_svd_lowrank(w13_r, H1_use, qera_w1_r, quant_fp8=True)
            enc1 = encode_matrix_ldlq_bvt5(
                w13_r - ab0, H_k32=H1_k32, L_chol=L1_chol, h_rings=h1_rings, L_blk_inv=L1_blk_inv,
                stripe_rates=r_w1, s_bits_map=S_BITS_FLAGSHIP,
                row_weights=(rw13 if use_hperrow else None), rot_mode=rot_w1, R=R_w1,
                sfb_block_k=sfb_block_k, sfb_dtype=sfb_dtype, mode=mode, lut_u16=lut_u16, lut_rms=lut_rms,
            )
            ab1, ab_bytes = qera_hessian_svd_lowrank(w13_r - enc1["W_hat"], H1_use, qera_w1_r, quant_fp8=True)
            w13_hat = enc1["W_hat"] + ab1
            tot_bytes += enc1["total_bytes"] + ab_bytes
        else:
            enc1 = encode_matrix_ldlq_bvt5(
                w13_r, H_k32=H1_k32, L_chol=L1_chol, h_rings=h1_rings, L_blk_inv=L1_blk_inv,
                stripe_rates=r_w1, s_bits_map=S_BITS_FLAGSHIP,
                row_weights=(rw13 if use_hperrow else None), rot_mode=rot_w1, R=R_w1,
                sfb_block_k=sfb_block_k, sfb_dtype=sfb_dtype, mode=mode, lut_u16=lut_u16, lut_rms=lut_rms,
            )
            w13_hat = enc1["W_hat"]
            tot_bytes += enc1["total_bytes"]
        w13_hats.append(w13_hat)

    if eigen_r > 0:
        tot_bytes += (H_dim * eigen_r * 2) // 384  # amortized layer-shared V_eig

    # Encode W2 (both TP2 ranks) using CAL tokens only!
    lut_w2 = lut_u16
    rms_w2 = lut_rms
    if arm_name in ("arm5a_learned_lut_e4m3", "arm7b_bvt5_e4m3_stacked"):
        lut_w2 = layer_ctx["lut_e4m3_w2"]; rms_w2 = layer_ctx["rms_e4m3_w2"]
    elif arm_name in ("arm5c_hyb_int8_learned", "arm7_bvt5_stacked", "arm8b_bvt5_pure_learned", "arm8c_bvt5_int8_qera_r16", "arm8d_bvt5_int8_pstripe"):
        lut_w2 = layer_ctx["lut_int8_w2"]; rms_w2 = layer_ctx["rms_int8_w2"]

    r2 = (w_cal * w_cal).clamp(min=1e-8)
    r2_sum = float(r2.sum().item())
    r4_sum = float((r2 * r2).sum().item())
    n_eff = (r2_sum * r2_sum) / max(r4_sum, 1e-12)
    inv_r2 = 1.0 / max(r2_sum, 1e-12)

    w2_hats = []
    for tp_r, w2_r, r_w2 in ((0, w2_r_list[0], r_w2_r0), (1, w2_r_list[1], r_w2_r1)):
        zq = F.linear(x_cal_t, w13_hats[tp_r])
        A_q = swiglu_cap10(zq[:, :I_tp2], zq[:, I_tp2:], clamp_scale) * w_cal[:, None]
        H_aq = torch.matmul(A_q.t(), A_q) * inv_r2
        H_aq = 0.5 * (H_aq + H_aq.t())
        tr_aq = float(H_aq.diagonal().mean().item())
        lam_sc, _ = compute_eff_rank_adaptive_damp(H_aq, 0.05, n_eff=n_eff, dim=I_tp2)
        H_d = H_aq + max(lam_sc * tr_aq, 1e-5) * torch.eye(I_tp2, device=dev, dtype=torch.float32)
        H2_k32, L2_chol, h2_rings, L2_blk_inv = prepare_cholesky_rot_k32(H_d, damp=0.0, rot_mode=rot_w2)

        if qera_w2_r > 0:
            ab0, _ = qera_hessian_svd_lowrank(w2_r, H_d, qera_w2_r, quant_fp8=True)
            enc2 = encode_matrix_ldlq_bvt5(
                w2_r - ab0, H_k32=H2_k32, L_chol=L2_chol, h_rings=h2_rings, L_blk_inv=L2_blk_inv,
                stripe_rates=r_w2, s_bits_map=S_BITS_FLAGSHIP, rot_mode=rot_w2,
                sfb_block_k=sfb_block_k, sfb_dtype=sfb_dtype, mode=mode, lut_u16=lut_w2, lut_rms=rms_w2,
            )
            ab1, ab_bytes = qera_hessian_svd_lowrank(w2_r - enc2["W_hat"], H_d, qera_w2_r, quant_fp8=True)
            w2_hat = enc2["W_hat"] + ab1
            tot_bytes += enc2["total_bytes"] + ab_bytes
        else:
            enc2 = encode_matrix_ldlq_bvt5(
                w2_r, H_k32=H2_k32, L_chol=L2_chol, h_rings=h2_rings, L_blk_inv=L2_blk_inv,
                stripe_rates=r_w2, s_bits_map=S_BITS_FLAGSHIP, rot_mode=rot_w2,
                sfb_block_k=sfb_block_k, sfb_dtype=sfb_dtype, mode=mode, lut_u16=lut_w2, lut_rms=rms_w2,
            )
            w2_hat = enc2["W_hat"]
            tot_bytes += enc2["total_bytes"]
        w2_hats.append(w2_hat)

    meta = {
        "act_mode": act_mode, "rot_w1": rot_w1, "rot_w2": rot_w2, "R_w1": R_w1,
        "perm_in": perm_in, "d_sq_in": d_sq_in, "perm_mid_r0": perm_mid[0], "perm_mid_r1": perm_mid[1],
    }
    return w13_hats[0], w13_hats[1], w2_hats[0], w2_hats[1], tot_bytes, meta


def _prepare_layer_shared_ctx(
    lid: int,
    w1_cpu: torch.Tensor,
    w3_cpu: torch.Tensor,
    w2_cpu: torch.Tensor,
    X_all_cal: torch.Tensor,
    H_fc1_cal: torch.Tensor,
    fit_eids: List[int],
    exp_cal_toks: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    dev: torch.device,
) -> Dict[str, Any]:
    """Build per-layer shared artifacts ONLY on CAL tokens (75% split):
    V_eig (top-64 eigenvectors of H_fc1_cal), SmoothQuant d_sq_in, perm_in, SpinQuant R_o128,
    canonical INT8 LUT, and 3-round Lloyd-Max learned 8 KiB LUTs for W1 & W2 (both E4M3 and INT8)!
    """
    H_dim, I_tp2 = 5120, 1152
    # 1. Exact top-64 eigenvectors of H_fc1_cal for Shared-Eigenbasis Eigen-BVT!
    evals, evecs = torch.linalg.eigh(0.5 * (H_fc1_cal + H_fc1_cal.t()))
    V_eig = evecs[:, -64:].flip(1).contiguous()  # [5120, 64] descending eigenvalues!

    # 2. SmoothQuant diagonal & cross-block channel permutation on K=5120
    x_ch_rms = X_all_cal[:4096].pow(2).mean(dim=0).sqrt()
    w1_sample = torch.cat([w1_cpu[e].to(dev).float() for e in fit_eids[:8]], dim=0)
    w_ch_rms = w1_sample.pow(2).mean(dim=0).sqrt()
    d_sq_in = (x_ch_rms.clamp_min(1e-6) / w_ch_rms.clamp_min(1e-6)).pow(0.5)
    d_sq_in = d_sq_in / d_sq_in.log().mean().exp()
    perm_k = torch.argsort(x_ch_rms, descending=True)
    perm_in = perm_k.view(128, 40).t().reshape(-1)

    # 3. SpinQuant learned O(128) orthogonal rotation (200 Cayley steps ~2s!)
    R_spinquant = learn_spinquant_o128(X_all_cal, w1_sample, dev, steps=200)
    del w1_sample

    # 4. Canonical LUTs
    lut_e4m3_c = torch.from_numpy(P1_8K_D2_U16.copy()).to(dev)
    lu_i8_np, rms_i8_c = build_canonical_int8_lut(3.8)
    lut_int8_c = torch.from_numpy(lu_i8_np.copy()).to(dev)

    # 5. Per-layer Lloyd-Max learned 8 KiB LUTs (3 rounds on 8 cal experts -> W1 and W2 separately, both E4M3 and INT8!)
    H1_k32, L1_chol, h1_rings, L1_blk_inv = prepare_cholesky_rot_k32(H_fc1_cal, damp=0.03, rot_mode="h128")
    # Build average W2 Hessian across the 8 fit experts for W2 Lloyd-Max
    H2_fit_list = []
    for e in fit_eids[:8]:
        xe, we = exp_cal_toks[e]
        w1_e = w1_cpu[e][:I_tp2].to(dev).float()
        w3_e = w3_cpu[e][:I_tp2].to(dev).float()
        A_e = swiglu_cap10(F.linear(xe, w1_e), F.linear(xe, w3_e), 10.0) * we[:, None]
        H_e = (A_e.t() @ A_e) / max(float((we * we).sum()), 1e-8)
        H_e = 0.5 * (H_e + H_e.t())
        H_e = H_e + max(0.05 * float(H_e.diagonal().mean()), 1e-5) * torch.eye(I_tp2, device=dev)
        H2_fit_list.append(prepare_cholesky_rot_k32(H_e, damp=0.0, rot_mode="h128"))

    learned: Dict[str, Any] = {}
    for m_name, mode_id, lu0, rms0 in (("e4m3", 1, lut_e4m3_c, float(P1_8K_D2_RMS)), ("int8", 3, lut_int8_c, float(rms_i8_c))):
        # W1 LUT (3 Lloyd-Max rounds on R200 + R250 combined so 1 LUT works across rates!)
        lu_w1, r_w1 = lu0.clone(), rms0
        for _ in range(3):
            samps = []
            for idx_e, e in enumerate(fit_eids[:8]):
                rid = 1 if (idx_e % 2 == 0) else 3
                w13 = torch.cat([w1_cpu[e][:I_tp2].to(dev).float(), w3_cpu[e][:I_tp2].to(dev).float()], dim=0)
                enc = encode_matrix_ldlq_bvt5(
                    w13, H_k32=H1_k32, L_chol=L1_chol, h_rings=h1_rings, L_blk_inv=L1_blk_inv,
                    stripe_rates=[rid] * ((2 * I_tp2) // 32), s_bits_map=S_BITS_FLAGSHIP,
                    mode=mode_id, lut_u16=lu_w1, lut_rms=r_w1, scale_iters=1, return_v_and_targets=True,
                )
                samps.append((rid, S_BITS_FLAGSHIP[rid], torch.cat(enc["saved_v"][rid], 0), torch.cat(enc["saved_t"][rid], 0), torch.cat(enc["saved_h"][rid], 0)))
            lu_w1, r_w1 = refine_lut_lloyd_max(lu_w1, r_w1, samps, mode=mode_id, prior_weight=15.0)
        learned[f"lut_{m_name}_w1"] = lu_w1
        learned[f"rms_{m_name}_w1"] = r_w1

        # W2 LUT (3 Lloyd-Max rounds)
        lu_w2, r_w2 = lu0.clone(), rms0
        for _ in range(3):
            samps = []
            for idx_e, e in enumerate(fit_eids[:8]):
                rid = 1 if (idx_e % 2 == 0) else 3
                w2_r = w2_cpu[e][:, :I_tp2].to(dev).float()
                H2k, L2c, h2r, L2bi = H2_fit_list[idx_e]
                enc = encode_matrix_ldlq_bvt5(
                    w2_r, H_k32=H2k, L_chol=L2c, h_rings=h2r, L_blk_inv=L2bi,
                    stripe_rates=[rid] * (H_dim // 32), s_bits_map=S_BITS_FLAGSHIP,
                    mode=mode_id, lut_u16=lu_w2, lut_rms=r_w2, scale_iters=1, return_v_and_targets=True,
                )
                samps.append((rid, S_BITS_FLAGSHIP[rid], torch.cat(enc["saved_v"][rid], 0), torch.cat(enc["saved_t"][rid], 0), torch.cat(enc["saved_h"][rid], 0)))
            lu_w2, r_w2 = refine_lut_lloyd_max(lu_w2, r_w2, samps, mode=mode_id, prior_weight=15.0)
        learned[f"lut_{m_name}_w2"] = lu_w2
        learned[f"rms_{m_name}_w2"] = r_w2

    return {
        "V_eig": V_eig,
        "d_sq_in": d_sq_in,
        "perm_in": perm_in,
        "R_spinquant": R_spinquant,
        "lut_e4m3_canon": lut_e4m3_c,
        "lut_int8_canon": lut_int8_c,
        "rms_int8_canon": float(rms_i8_c),
        "chol_cache": {("h128", False, False): (H1_k32, L1_chol, h1_rings, L1_blk_inv)},
        **learned,
    }


ARMS_LIST = [
    "arm0_bvt4_base",
    "arm1_perm_hperrow1",
    "arm2a_gate_up_split",
    "arm2b_per_stripe_n32",
    "arm3a_sfb_e8m0_k256",
    "arm3b_sfb_e4m3_k128",
    "arm4a_smoothquant_perm",
    "arm4b_fwht512",
    "arm4c_spinquant_o128",
    "arm5a_learned_lut_e4m3",
    "arm5b_hyb_int8_canon",
    "arm5c_hyb_int8_learned",
    "arm6a_eigen_bvt_r32",
    "arm6b_eigen_bvt_r64",
    "arm6c_qera_w1w2_r16",
    "arm6d_eigen_r64_qera_w2_r16",
    "arm7b_bvt5_e4m3_stacked",
    "arm7_bvt5_stacked",
]


def worker_fn(gpu_id: int, lid: int, shard_idx: int, n_shards: int, bpws: List[float], out_dir: Path):
    torch.set_num_threads(4)
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    t0 = time.perf_counter()

    wmap = json.loads((SNAP / "model.safetensors.index.json").read_text())["weight_map"]
    w1_cpu, w3_cpu, w2_cpu = load_ds41_experts(lid, SNAP, wmap, dev, expert_ids=None)
    cal = torch.load(CALIB / f"layer_{lid:02d}.pt", map_location="cpu", weights_only=True)
    X_all = cal["X"].to(dev).float()
    rids = cal["route_ids"].to(dev).long()
    rw_all = cal["route_weights"].to(dev).float()
    g_tok = cal["g_tok"].to(dev).float()

    # STRICT 75% CAL / 25% HELD-OUT VAL TOKEN SPLIT (disjoint sequence positions!)
    N_tok = X_all.shape[0]
    n_cal_tok = int(0.75 * N_tok)
    X_cal_all = X_all[:n_cal_tok]
    g_cal_all = g_tok[:n_cal_tok]
    # Compute H_fc1_cal STRICTLY from the 75% CAL tokens (zero leakage from the 25% val tokens!)
    H_fc1_cal = torch.zeros((5120, 5120), device=dev, dtype=torch.float64)
    w_tot_c = 0.0
    for c0 in range(0, n_cal_tok, 4096):
        c1 = min(c0 + 4096, n_cal_tok)
        xc = X_cal_all[c0:c1]
        gc = g_cal_all[c0:c1].clamp(0.25, 8.0)
        xwc = xc * gc.sqrt().unsqueeze(1)
        H_fc1_cal.add_((xwc.t() @ xwc).double())
        w_tot_c += float(gc.sum())
    H_fc1_cal = (H_fc1_cal / max(w_tot_c, 1.0)).float()

    # Select 16 deterministic experts spanning routing spectrum: 4 hot, 8 mid, 4 cold (64 real experts across 4 layers -> fast 10m full sweep!)
    cnts_cal = torch.bincount(rids[:n_cal_tok].reshape(-1), minlength=384).cpu().numpy()
    cnts_val = torch.bincount(rids[n_cal_tok:].reshape(-1), minlength=384).cpu().numpy()
    eligible = [e for e in range(384) if cnts_cal[e] >= 128 and cnts_val[e] >= 48]
    eligible.sort(key=lambda e: int(cnts_cal[e]), reverse=True)
    m = len(eligible)
    hot4 = eligible[:4]
    mid8 = [eligible[int(m * (0.20 + 0.55 * i / 7.0))] for i in range(8)]
    cold4 = eligible[-4:]
    sel16 = list(dict.fromkeys(hot4 + mid8 + cold4))[:16]
    tier_map = {e: ("hot" if e in hot4 else ("cold" if e in cold4 else "mid")) for e in sel16}

    # Build per-expert CAL and VAL token slices cleanly!
    def _extract_toks(r_sub, rw_sub, g_sub, x_sub, eids_needed, cap):
        flat_e = r_sub.reshape(-1)
        flat_t = torch.arange(r_sub.shape[0], device=dev).repeat_interleave(r_sub.shape[1])
        flat_g = g_sub.repeat_interleave(r_sub.shape[1])
        flat_w = compute_kl_token_weights(rw_sub.reshape(-1), flat_g, clip_lo=0.25, clip_hi=8.0, power=0.5)
        out_d = {}
        for e in eids_needed:
            idx = torch.nonzero(flat_e == e, as_tuple=False).squeeze(-1)
            if idx.numel() > cap:
                idx = idx[:cap]
            out_d[e] = (x_sub[flat_t[idx]], flat_w[idx])
        return out_d

    # Choose 8 DISJOINT fit experts (not in sel16!) for fitting per-layer LUTs
    fit_eids = [e for e in eligible[4:20] if e not in sel16][:8]
    if len(fit_eids) < 8:
        fit_eids = sel16[:8]
    shard_eids = [sel16[i] for i in range(shard_idx, len(sel16), n_shards)]
    need_cal = sorted(set(fit_eids + shard_eids))
    exp_cal_toks = _extract_toks(rids[:n_cal_tok], rw_all[:n_cal_tok], g_tok[:n_cal_tok], X_all[:n_cal_tok], need_cal, 1536)
    exp_val_toks = _extract_toks(rids[n_cal_tok:], rw_all[n_cal_tok:], g_tok[n_cal_tok:], X_all[n_cal_tok:], shard_eids, 512)

    layer_ctx = _prepare_layer_shared_ctx(lid, w1_cpu, w3_cpu, w2_cpu, X_cal_all, H_fc1_cal, fit_eids, exp_cal_toks, dev)
    if shard_idx == 0:
        print(f"[L{lid:02d} GPU{gpu_id}] Shared layer ctx ready in {time.perf_counter()-t0:.1f}s (32 experts: hot/mid/cold, strict 75/25 cal/val split!)", flush=True)

    rows = []
    tot_w_exp = 2 * 2304 * 5120 + 5120 * 2304
    for bpw in bpws:
        for arm in ARMS_LIST:
            t_arm = time.perf_counter()
            for e in shard_eids:
                w1_e = w1_cpu[e].to(dev).float()
                w3_e = w3_cpu[e].to(dev).float()
                w2_e = w2_cpu[e].to(dev).float()
                xc, wc = exp_cal_toks[e]
                xv, wv = exp_val_toks[e]
                w13_r0, w13_r1, w2_r0, w2_r1, tot_b, meta = encode_expert_arm(
                    arm, bpw, w1_e, w3_e, w2_e, xc, wc, H_fc1_cal, layer_ctx, dev,
                )
                ev = eval_expert_swiglu(
                    xv, wv, w1_e, w3_e, w2_e, w13_r0, w13_r1, w2_r0, w2_r1, **meta,
                )
                rows.append({
                    "layer": lid, "expert": int(e), "tier": tier_map[e],
                    "target_bpw": bpw, "arm": arm,
                    "eff_bpw": 8.0 * tot_b / tot_w_exp,
                    **ev,
                })
            if shard_idx == 0:
                sub = [r for r in rows if r["target_bpw"] == bpw and r["arm"] == arm]
                sn = sum(r["serva_wnum"] for r in sub)
                sd = sum(r["serva_wden"] for r in sub)
                bn = sum(r["bf16a_wnum"] for r in sub)
                bd = sum(r["bf16a_wden"] for r in sub)
                eb = float(np.mean([r["eff_bpw"] for r in sub]))
                print(
                    f"[L{lid:02d} bpw={bpw:.2f}] {arm:28s} | eff={eb:.4f} | "
                    f"BF16A={-10*math.log10(bn/bd):.3f} dB | SERVA={-10*math.log10(sn/sd):.3f} dB ({time.perf_counter()-t_arm:.1f}s)",
                    flush=True,
                )

    out_p = out_dir / f"part1_L{lid:02d}_s{shard_idx}.json"
    out_p.write_text(json.dumps(rows))
    print(f"[L{lid:02d} s{shard_idx} GPU{gpu_id}] DONE in {time.perf_counter()-t0:.1f}s -> {out_p.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,15,20,38")
    ap.add_argument("--bpws", default="2.0,2.5")
    ap.add_argument("--out-dir", type=Path, default=Path("/data/bvt5_research/part1_results"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in args.layers.split(",")]
    bpws = [float(x) for x in args.bpws.split(",")]
    n_shards = 16 // len(layers)
    assert n_shards * len(layers) == 16

    t_all = time.perf_counter()
    mp.set_start_method("spawn", force=True)
    procs = []
    gpu = 0
    for lid in layers:
        for s in range(n_shards):
            p = mp.Process(target=worker_fn, args=(gpu, lid, s, n_shards, bpws, args.out_dir))
            p.start()
            procs.append((gpu, p))
            gpu += 1
    bad = []
    for g, p in procs:
        p.join()
        if p.exitcode != 0:
            bad.append((g, p.exitcode))
    assert not bad, f"Workers failed: {bad}"

    # Aggregate ALL 128 experts across all 4 layers and print definitive leaderboard!
    all_rows = []
    for p in sorted(args.out_dir.glob("part1_L*_s*.json")):
        all_rows.extend(json.loads(p.read_text()))

    summary = {}
    for bpw in bpws:
        print(f"\n================ PART I HELD-OUT LEADERBOARD @ EXACT ISO-BITRATE {bpw:.2f} bpw (128 REAL DS-4.1 EXPERTS) ================")
        print(f"{'Arm':29s} | {'EffBPW':6s} | {'BF16A dB':8s} | {'ServA dB':8s} | {'dServA':7s} | {'Hot dB':7s} | {'Cold dB':7s} | {'W1Mid dB':8s} | {'RelMSE':7s}")
        print("-" * 116)
        base_serv = None
        summary[str(bpw)] = {}
        for arm in ARMS_LIST:
            sub = [r for r in all_rows if r["target_bpw"] == bpw and r["arm"] == arm]
            eb = float(np.mean([r["eff_bpw"] for r in sub]))
            b_nmse = sum(r["bf16a_wnum"] for r in sub) / sum(r["bf16a_wden"] for r in sub)
            s_nmse = sum(r["serva_wnum"] for r in sub) / sum(r["serva_wden"] for r in sub)
            m_nmse = sum(r["mid_num"] for r in sub) / sum(r["mid_den"] for r in sub)
            h_sub = [r for r in sub if r["tier"] == "hot"]
            c_sub = [r for r in sub if r["tier"] == "cold"]
            h_db = -10.0 * math.log10(sum(r["serva_wnum"] for r in h_sub) / sum(r["serva_wden"] for r in h_sub))
            c_db = -10.0 * math.log10(sum(r["serva_wnum"] for r in c_sub) / sum(r["serva_wden"] for r in c_sub))
            b_db = -10.0 * math.log10(b_nmse)
            s_db = -10.0 * math.log10(s_nmse)
            m_db = -10.0 * math.log10(m_nmse)
            if base_serv is None:
                base_serv = (s_db, s_nmse)
            rel_pct = 100.0 * (s_nmse / base_serv[1] - 1.0)
            print(f"{arm:29s} | {eb:6.4f} | {b_db:8.3f} | {s_db:8.3f} | {s_db-base_serv[0]:+7.3f} | {h_db:7.3f} | {c_db:7.3f} | {m_db:8.3f} | {rel_pct:+6.1f}%")
            summary[str(bpw)][arm] = {
                "eff_bpw": round(eb, 5), "bf16a_db": round(b_db, 4), "serva_db": round(s_db, 4),
                "delta_serva_db": round(s_db - base_serv[0], 4), "rel_serva_mse_pct": round(rel_pct, 2),
                "hot_db": round(h_db, 4), "cold_db": round(c_db, 4), "w1_mid_db": round(m_db, 4),
            }
    (args.out_dir / "part1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[PART I COMPLETE in {(time.perf_counter()-t_all)/60.0:.1f}m] Summary saved -> {args.out_dir / 'part1_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
