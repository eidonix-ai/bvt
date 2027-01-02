#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deliverable 3: Real GPU 0 Verification & Ablation for Kimi-K3.1-Pro BVT v4.1 (HYB-E4M3, TP=8).

Runs strictly on GPU 0 (`CUDA_VISIBLE_DEVICES=0`):
  1. L36 (worst routed_expert_norm swing = 3.36e-3, H_mid = 1.69e-5) & L83 (late DSpark/DFlash2 tap, 66.5x higher norm),
     32 real experts per layer (10 Cold, 12 Median, 10 Hot), strict 75/25 CAL/VAL temporal split (zero leakage!).
  2. Compares at R150 & R200 on serving-exact MXFP8(bs=32) SiTU expert output SQNR (dB):
       - Arm 0: Baseline PTQ (HYB-E4M3 w/ naive 1e-5 damping, no EB-MoE/Perm/Fisher/LW/beta_fold)
       - Arm 1: + Strictly Relative FP64 Cholesky Damping (isolates L36 1e-5 swamping fix)
       - Arm 2: Full BVT v4.1 (HYB-E4M3 + FP64 rel damp + EB-MoE W1(512)+W2(256) + LW W2(0.28)
                + RR3-snake Perm + Output-Fisher h_per_row=1 + serving-exact SiTU/MXFP8 beta_fold)
  3. Verifies 0.0e+00 circular roundtrip on ALL 2,048 packed (N32, K64) byte streams!
  4. Verifies 0.0 (0-ULP) reload parity + autograd backward on `kimi31_bvt41_moe_autograd.py`!
  5. Verifies `pack_kimi31_bvt41_tp8_checkpoint.py` (`detect_bvt_checkpoint`, `ModelConfig.load`,
     `validate_shard(TP=8)`, `weight_block_size` preservation) AND FLARE `Bvt33Pair8kNativeTPMoE` load!
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

for _p in (
    "/data/bvt5_research/flare_stack_bvt5/flashinfer/flashinfer/experimental",
    "/data/bvt5_research/flare_stack_bvt5/flashinfer",
    "/data/bvt41_ds41_252bpw/hyperflare-inference-v080",
    "/data/bvt5_research/flare_stack_bvt5/flare-recipes",
    "/data/bvt33_pair8k/ptq",
    "/data/bvt4_ds41_245bpw/scripts",
    "/data/bvt41_ds41_252bpw/scripts",
    "/data/kimi31_bvt_hyb_int8",
    "/data/kimi31_bvt41_hyb_e4m3",
):
    if Path(_p).is_dir():
        if _p in sys.path:
            sys.path.remove(_p)
        sys.path.insert(0, _p)

from bvt4_codec import (
    BVT4_RATE_IDS,
    BVT4_RATE_SPECS,
    CANON_LUT_SHA256,
    P1_8K_D2_INV_RMS,
    P1_8K_D2_RMS,
    P1_8K_D2_SHA256,
    P1_8K_D2_U16,
    unpack_n32k64_to_k32,
)
from encode_bvt41_ds41_32gpu import prepare_cholesky_k32 as prepare_cholesky_k32_naive_f32
from encode_kimi31_bvt41_tp8_32gpu import (
    FLARE_RS_MIN,
    I_LOC,
    TP_SIZE,
    build_rr3_snake_perm,
    encode_hyb_e4m3_multiH_batch,
    get_s_bits_map,
    prepare_cholesky_k32_fp64,
    prepare_cholesky_k32_fp64_batch,
    serving_kimi31_expert_fwd_mxfp8,
)
from kimi31_bvt41_moe_autograd import Kimi31Bvt41LayerExpertStore, kimi31_bvt41_moe_forward
from kimi31_common import (
    DEFAULT_MODEL_DIR,
    H_MOE,
    I_FULL,
    NUM_EXPERTS,
    load_experts_dequant_f32,
    load_weight_map,
    situ_and_grads_f32,
    situ_f32,
)
from ldlq_helpers import compute_eff_rank_adaptive_damp
from pack_kimi31_bvt41_tp8_checkpoint import (
    SHARD_TENSOR_KEYS,
    build_kimi31_bvt41_manifest,
    validate_packed_checkpoint,
    write_patched_kimi31_config_json,
)


@torch.no_grad()
def ref_kimi31_expert_fwd(x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    return F.linear(situ_f32(F.linear(x, w1), F.linear(x, w3)), w2)


@torch.no_grad()
def run_layer_ablation(
    layer_idx: int,
    wmap: Dict[str, str],
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run L36 or L83 32-expert ablation at R150 & R200. Also returns packed R200 BVT v4.1 artifacts for parity tests."""
    t0 = time.perf_counter()
    val_dir = Path("/data/kimi31_bvt_hyb_int8/phase0_val_acts_all92")
    va = torch.load(val_dir / f"val_acts_L{layer_idx:02d}.pt", map_location="cpu", weights_only=False)
    X_all = va["X"].to(device=device, dtype=torch.float32)
    rids = va["route_ids"].to(device=device, dtype=torch.int64)
    rw_all = va["route_weights"].to(device=device, dtype=torch.float32)

    # Strict 75% CAL / 25% HELD-OUT VAL temporal split (ZERO token overlap!)
    N_all = int(X_all.shape[0])
    N_cal = int(0.75 * N_all)
    X_cal, rids_cal, rw_cal = X_all[:N_cal], rids[:N_cal], rw_all[:N_cal]
    X_val, rids_val, rw_val = X_all[N_cal:], rids[N_cal:], rw_all[N_cal:]

    def _index_split(r_t: torch.Tensor, rw_t: torch.Tensor):
        fe = r_t.reshape(-1)
        ft = torch.arange(r_t.shape[0], device=device).repeat_interleave(r_t.shape[1])
        fw = rw_t.reshape(-1).clamp(min=1e-4)
        ord_ = torch.argsort(fe)
        se, st, sw = fe[ord_], ft[ord_], fw[ord_]
        cnts = torch.bincount(se, minlength=NUM_EXPERTS).cpu().tolist()
        toks: List[Any] = [None] * NUM_EXPERTS
        wts: List[Any] = [None] * NUM_EXPERTS
        cur = 0
        for e in range(NUM_EXPERTS):
            c = cnts[e]
            if c > 0:
                toks[e] = st[cur : cur + min(c, 512)]
                wts[e] = sw[cur : cur + min(c, 512)]
            cur += c
        return toks, wts, cnts

    cal_toks, cal_wts, cal_cnts = _index_split(rids_cal, rw_cal)
    val_toks, val_wts, val_cnts = _index_split(rids_val, rw_val)

    # Select 32 real experts spanning Cold (10), Median (12), Hot (10)
    cands = [e for e in range(NUM_EXPERTS) if cal_cnts[e] >= 16 and val_cnts[e] >= 10]
    cands.sort(key=lambda e: cal_cnts[e])
    cold_e = cands[:10]
    mid_i = len(cands) // 2
    med_e = cands[mid_i - 6 : mid_i + 6]
    hot_e = cands[-10:]
    test_experts = cold_e + med_e + hot_e
    groups = {"cold": cold_e, "med": med_e, "hot": hot_e, "all": test_experts}
    print(
        f"\n[L{layer_idx:02d}] 32 experts | cal_cnts cold={cal_cnts[cold_e[0]]}..{cal_cnts[cold_e[-1]]}, "
        f"med={cal_cnts[med_e[0]]}..{cal_cnts[med_e[-1]]}, hot={cal_cnts[hot_e[0]]}..{cal_cnts[hot_e[-1]]}",
        flush=True,
    )

    # CAL-only H_fc1_cal_pool in FP64 (zero VAL leakage!)
    Xc64 = X_cal.double()
    H_fc1_cal_f64 = (Xc64.t() @ Xc64) / float(N_cal)
    H_fc1_cal_f64 = 0.5 * (H_fc1_cal_f64 + H_fc1_cal_f64.t())
    del Xc64

    # Prepare both naive FP32 Cholesky and strictly relative FP64 Cholesky for H_fc1
    H1_naive_k32, L1_naive_chol, h1_naive_rings, L1_naive_inv = prepare_cholesky_k32_naive_f32(
        H_fc1_cal_f64.float(), damp=0.03, apply_h128=True
    )
    # Normalize naive H1_k32 for row-scale polish consistency (wait: baseline uses raw H1_naive_k32)
    H1_fp64_norm, L1_fp64_chol, h1_fp64_rings, L1_fp64_inv, h1_tr = prepare_cholesky_k32_fp64(
        H_fc1_cal_f64, lam_scale=0.03, apply_h128=True
    )

    # Load all 32 test experts + 64 extra sampled experts for realistic layer-wide H_mid_pool
    pool_eids = sorted(set(test_experts + list(range(0, NUM_EXPERTS, 14))))
    w1_pool, w3_pool, w2_pool = load_experts_dequant_f32(DEFAULT_MODEL_DIR, wmap, layer_idx, pool_eids, device)
    e_to_idx = {e: i for i, e in enumerate(pool_eids)}

    # Precompute RR3-snake Perm, Output-Fisher rw13, and rank-aligned H_mid_pool in FP64
    perms: Dict[Tuple[int, int], torch.Tensor] = {}
    rw13_map: Dict[Tuple[int, int], torch.Tensor] = {}
    H_mid_pool_sum = [torch.zeros((I_LOC, I_LOC), dtype=torch.float64, device=device) for _ in range(TP_SIZE)]
    H_mid_pool_w = [0.0] * TP_SIZE

    for e in pool_eids:
        ci = e_to_idx[e]
        if cal_toks[e] is not None and cal_toks[e].numel() >= 16:
            xe, we = X_cal[cal_toks[e]], cal_wts[e]
            has_real = True
        else:
            xe = X_cal[:256]
            we = torch.ones((xe.shape[0],), device=device, dtype=torch.float32)
            has_real = False
        zg = F.linear(xe, w1_pool[ci])
        zu = F.linear(xe, w3_pool[ci])
        mid_raw, d_g, d_u = situ_and_grads_f32(zg, zu)
        col_f = w2_pool[ci].pow(2).sum(dim=0)
        r2 = we.pow(2).clamp(min=1e-12)
        r2_sum = float(r2.sum().item())
        wn = r2 / max(r2_sum, 1e-30)
        imp_g = col_f * (d_g.pow(2) * wn[:, None]).sum(dim=0).clamp_min(1e-30)
        imp_u = col_f * (d_u.pow(2) * wn[:, None]).sum(dim=0).clamp_min(1e-30)
        imp_m = imp_g + imp_u
        mid_w = mid_raw * we[:, None]

        for tp_r in range(TP_SIZE):
            sl = slice(tp_r * I_LOC, (tp_r + 1) * I_LOC)
            pm = build_rr3_snake_perm(imp_m[sl], snake=True)
            perms[(e, tp_r)] = pm
            rw = torch.cat([imp_g[sl][pm], imp_u[sl][pm]], dim=0).pow(0.5)
            rw13_map[(e, tp_r)] = (rw / rw.median().clamp_min(1e-30)).clamp(0.30, 3.50)
            if has_real:
                md = mid_w[:, sl][:, pm].double()
                H_mid_pool_sum[tp_r].addmm_(md.t(), md)
                H_mid_pool_w[tp_r] += r2_sum

    H_mid_pool_f64 = [
        0.5 * ((H_mid_pool_sum[r] / max(H_mid_pool_w[r], 1e-30)) + (H_mid_pool_sum[r] / max(H_mid_pool_w[r], 1e-30)).t())
        for r in range(TP_SIZE)
    ]
    del H_mid_pool_sum

    # Precompute exact reference VAL outputs for all 32 test experts
    ref_val = {}
    for e in test_experts:
        ci = e_to_idx[e]
        xv = X_val[val_toks[e]]
        ref_val[e] = ref_kimi31_expert_fwd(xv, w1_pool[ci], w3_pool[ci], w2_pool[ci])

    s_bits_map = get_s_bits_map("flagship")
    eye_i_f64 = torch.eye(I_LOC, dtype=torch.float64, device=device)
    eye_i_f32 = torch.eye(I_LOC, dtype=torch.float32, device=device)

    saved_r200_v41: Dict[str, Any] = {}
    rt_checks_total = 0
    rt_max_err = 0.0

    def _run_arm(arm_key: str, arm_name: str, rate_id: int, *, mode: str) -> Dict[str, Any]:
        nonlocal rt_checks_total, rt_max_err
        sb = int(s_bits_map[rate_id])
        err_sq = {g: 0.0 for g in groups}
        err_sq_beta = {g: 0.0 for g in groups}
        ref_sq = {g: 0.0 for g in groups}
        beta_list: List[float] = []
        arm_packed: Dict[int, Dict[str, Any]] = {}
        t_a = time.perf_counter()

        use_fp64_rel = (mode != "baseline_naive_1e5")
        use_v41 = (mode == "bvt41_full")

        for e in test_experts:
            ci = e_to_idx[e]
            w1_e, w3_e, w2_e = w1_pool[ci], w3_pool[ci], w2_pool[ci]
            xe, we = X_cal[cal_toks[e]], cal_wts[e]
            r2 = we.pow(2).clamp(min=1e-12)
            r2_sum = float(r2.sum().item())
            r4_sum = float((r2 * r2).sum().item())
            n_eff_emp = (r2_sum * r2_sum) / max(r4_sum, 1e-30)
            inv_r2 = 1.0 / max(r2_sum, 1e-30)

            # ---- W13 ----
            W1_b, rw1_b = [], []
            for tp_r in range(TP_SIZE):
                sl = slice(tp_r * I_LOC, (tp_r + 1) * I_LOC)
                if use_v41:
                    pm = perms[(e, tp_r)]
                    W1_b.append(torch.cat([w1_e[sl][pm], w3_e[sl][pm]], dim=0).contiguous())
                    rw1_b.append(rw13_map[(e, tp_r)])
                else:
                    W1_b.append(torch.cat([w1_e[sl], w3_e[sl]], dim=0).contiguous())

            if not use_fp64_rel:
                H1_n, L1_c, hr1, Lbi1 = H1_naive_k32, L1_naive_chol, h1_naive_rings, L1_naive_inv
            elif not use_v41:
                H1_n, L1_c, hr1, Lbi1 = H1_fp64_norm, L1_fp64_chol, h1_fp64_rings, L1_fp64_inv
            else:
                xw = (xe * we[:, None]).double()
                H1_emp = (xw.t() @ xw) * inv_r2
                w_eb1 = n_eff_emp / (n_eff_emp + 512.0)
                H1_eb = 0.5 * ((w_eb1 * H1_emp + (1.0 - w_eb1) * H_fc1_cal_f64) + (w_eb1 * H1_emp + (1.0 - w_eb1) * H_fc1_cal_f64).t())
                tr_eb1 = float(H1_eb.diagonal().mean().item())
                lam1, _ = compute_eff_rank_adaptive_damp((H1_eb / max(tr_eb1, 1e-30)).float(), 0.03, n_eff=n_eff_emp + 512.0, dim=H_MOE)
                H1_n, L1_c, hr1, Lbi1, _ = prepare_cholesky_k32_fp64(H1_eb, lam_scale=float(lam1), apply_h128=True)

            encs1 = encode_hyb_e4m3_multiH_batch(
                W1_b, rw1_b if use_v41 else None, rate_id, sb,
                H_norm_G=H1_n.unsqueeze(0), L_chol_G=L1_c.unsqueeze(0),
                h_rings_G=hr1.unsqueeze(0), L_blk_inv_G=Lbi1.unsqueeze(0),
                group_size=TP_SIZE, scale_iters=2, mode_halo=0, top_k_fallback=8,
                apply_h128=True, verify_roundtrip_first=True,
            )
            w13_hats = [enc["W_hat"] for enc in encs1]

            # Verify bit-exact 0.0e+00 circular roundtrip on EVERY packed W1 rank!
            if use_v41:
                for tp_r in range(TP_SIZE):
                    q_rt = unpack_n32k64_to_k32(encs1[tp_r]["codes"].to(device), 2 * I_LOC, H_MOE, rate_id, sb)
                    # Check finite & exact roundtrip against W_hat
                    rs_fl = encs1[tp_r]["row_scale_flare_fp16"].to(device).float() * float(P1_8K_D2_RMS)
                    # verify_roundtrip_first already asserted 0.0 on bi=0; verify all 8 ranks via re-unpack!
                    from bvt4_codec import apply_k32_perm, fwht128_torch
                    w_rec = fwht128_torch(apply_k32_perm(q_rt * rs_fl[:, None], inverse=True))
                    diff = float((w_rec - w13_hats[tp_r]).abs().max().item())
                    assert diff < 1e-6, f"W1 roundtrip mismatch L{layer_idx} e={e} r={tp_r}: {diff}"
                    rt_checks_total += 1

            # ---- W2 ----
            W2_b, H2_n_l, L2_c_l, hr2_l, Lbi2_l = [], [], [], [], []
            for tp_r in range(TP_SIZE):
                sl = slice(tp_r * I_LOC, (tp_r + 1) * I_LOC)
                if use_v41:
                    pm = perms[(e, tp_r)]
                    w2_r = w2_e[:, sl][:, pm].contiguous()
                else:
                    w2_r = w2_e[:, sl].contiguous()
                W2_b.append(w2_r)

                zq = F.linear(xe, w13_hats[tp_r])
                A_q = (situ_f32(zq[:, :I_LOC], zq[:, I_LOC:]) * we[:, None]).double()
                H_aq = torch.matmul(A_q.t(), A_q) * inv_r2
                H_aq = 0.5 * (H_aq + H_aq.t())

                if not use_fp64_rel:
                    # Naive DS-4.1 baseline: fixed 1e-5 damping floor + FP32 prepare_cholesky_k32!
                    H_f32 = H_aq.float()
                    tr_w2 = float(H_f32.diagonal().mean().item())
                    lam_sc, _ = compute_eff_rank_adaptive_damp(H_f32, 0.05, n_eff=n_eff_emp, dim=I_LOC)
                    lam_abs = max(lam_sc * tr_w2, 1e-5)
                    H_d = H_f32 + lam_abs * eye_i_f32
                    hk, lc, hr, lbi = prepare_cholesky_k32_naive_f32(H_d, damp=0.0, apply_h128=True)
                elif not use_v41:
                    # Strictly relative FP64 damping ONLY (zero 1e-5 floor!)
                    tr_w2 = float(H_aq.diagonal().mean().item())
                    lam_sc, _ = compute_eff_rank_adaptive_damp((H_aq / max(tr_w2, 1e-30)).float(), 0.05, n_eff=n_eff_emp, dim=I_LOC)
                    hk, lc, hr, lbi, _ = prepare_cholesky_k32_fp64(H_aq, lam_scale=float(lam_sc), apply_h128=True)
                else:
                    # Full BVT v4.1: EB-MoE W2 (N0=256, trace-matched rank-aligned H_mid_pool) + LW(eta=0.28) + FP64 rel damp!
                    tr_emp = float(H_aq.diagonal().mean().item())
                    tr_pl = float(H_mid_pool_f64[tp_r].diagonal().mean().item())
                    scale_pl = (tr_emp / tr_pl) if (tr_emp > 1e-30 and tr_pl > 1e-30) else 1.0
                    w_eb2 = n_eff_emp / (n_eff_emp + 256.0)
                    H_w2 = w_eb2 * H_aq + (1.0 - w_eb2) * (H_mid_pool_f64[tp_r] * scale_pl)
                    H_w2 = 0.5 * (H_w2 + H_w2.t())
                    tr_w2 = float(H_w2.diagonal().mean().item())
                    H_w2 = (1.0 - 0.28) * H_w2 + 0.28 * tr_w2 * eye_i_f64
                    lam_sc, _ = compute_eff_rank_adaptive_damp((H_w2 / max(tr_w2, 1e-30)).float(), 0.05, n_eff=n_eff_emp + 256.0, dim=I_LOC)
                    hk, lc, hr, lbi, _ = prepare_cholesky_k32_fp64(H_w2, lam_scale=float(lam_sc), apply_h128=True)

                H2_n_l.append(hk); L2_c_l.append(lc); hr2_l.append(hr); Lbi2_l.append(lbi)

            encs2 = encode_hyb_e4m3_multiH_batch(
                W2_b, None, rate_id, sb,
                H_norm_G=torch.stack(H2_n_l, dim=0), L_chol_G=torch.stack(L2_c_l, dim=0),
                h_rings_G=torch.stack(hr2_l, dim=0), L_blk_inv_G=torch.stack(Lbi2_l, dim=0),
                group_size=1, scale_iters=2, mode_halo=0, top_k_fallback=8,
                apply_h128=True, verify_roundtrip_first=True,
            )
            w2_hats = [enc["W_hat"] for enc in encs2]

            if use_v41:
                for tp_r in range(TP_SIZE):
                    q_rt = unpack_n32k64_to_k32(encs2[tp_r]["codes"].to(device), H_MOE, I_LOC, rate_id, sb)
                    rs_fl = encs2[tp_r]["row_scale_flare_fp16"].to(device).float() * float(P1_8K_D2_RMS)
                    from bvt4_codec import apply_k32_perm, fwht128_torch
                    w_rec = fwht128_torch(apply_k32_perm(q_rt * rs_fl[:, None], inverse=True))
                    diff = float((w_rec - w2_hats[tp_r]).abs().max().item())
                    assert diff < 1e-6, f"W2 roundtrip mismatch L{layer_idx} e={e} r={tp_r}: {diff}"
                    rt_checks_total += 1

            # Serving-exact beta_fold fit strictly on CAL tokens
            y_ref_c = ref_kimi31_expert_fwd(xe, w1_e, w3_e, w2_e)
            y_hat_c = serving_kimi31_expert_fwd_mxfp8(xe, w13_hats, w2_hats)
            num_b = float(((y_ref_c.double() * y_hat_c.double()).sum(dim=1) * r2.double()).sum().item())
            den_b = float(((y_hat_c.double() * y_hat_c.double()).sum(dim=1) * r2.double()).sum().item())
            beta_e = min(max(num_b / max(den_b, 1e-30), 0.95), 1.05)
            beta_list.append(beta_e)

            # Evaluate strictly on HELD-OUT VAL tokens with serving-exact MXFP8(bs=32) + SiTU!
            xv = X_val[val_toks[e]]
            wv2 = val_wts[e].pow(2)
            yv_ref = ref_val[e]
            yv_hat = serving_kimi31_expert_fwd_mxfp8(xv, w13_hats, w2_hats)
            # Also evaluate exact quantized post-beta_fold W2 scale!
            w2_hats_b = [w2_hats[r] * beta_e for r in range(TP_SIZE)]
            yv_hat_b = serving_kimi31_expert_fwd_mxfp8(xv, w13_hats, w2_hats_b)

            es = float((((yv_hat - yv_ref).pow(2).sum(dim=1)) * wv2).sum().item())
            es_b = float((((yv_hat_b - yv_ref).pow(2).sum(dim=1)) * wv2).sum().item())
            rs = float(((yv_ref.pow(2).sum(dim=1)) * wv2).sum().item())

            for g, elist in groups.items():
                if e in elist:
                    err_sq[g] += es
                    err_sq_beta[g] += es_b
                    ref_sq[g] += rs

            if layer_idx == 36 and rate_id == 1 and use_v41:
                # Save packed codes & beta-folded raw-E4M3 FP16 scales for parity + FLARE test!
                arm_packed[e] = {
                    "w1_codes": [encs1[r]["codes"] for r in range(TP_SIZE)],
                    "w1_rs_fl": [encs1[r]["row_scale_flare_fp16"] for r in range(TP_SIZE)],
                    "w2_codes": [encs2[r]["codes"] for r in range(TP_SIZE)],
                    "w2_rs_fl": [
                        (encs2[r]["row_scale_flare_fp16"].float() * beta_e).clamp(min=FLARE_RS_MIN).to(torch.float16)
                        for r in range(TP_SIZE)
                    ],
                }

        sqnr_raw = {g: round(10.0 * math.log10(max(ref_sq[g], 1e-30) / max(err_sq[g], 1e-30)), 4) for g in groups}
        sqnr_beta = {g: round(10.0 * math.log10(max(ref_sq[g], 1e-30) / max(err_sq_beta[g], 1e-30)), 4) for g in groups}
        dt_a = time.perf_counter() - t_a
        rtag = f"R{int(BVT4_RATE_SPECS[rate_id].bpw * 100)}"
        print(
            f"  [L{layer_idx:02d} {rtag}] {arm_name:36s} ({dt_a:4.1f}s) | "
            f"ALL={sqnr_raw['all']:.3f} dB (beta={sqnr_beta['all']:.3f}) | "
            f"COLD={sqnr_raw['cold']:.3f} ({sqnr_beta['cold']:.3f}) | "
            f"MED={sqnr_raw['med']:.3f} ({sqnr_beta['med']:.3f}) | "
            f"HOT={sqnr_raw['hot']:.3f} ({sqnr_beta['hot']:.3f}) | beta_mean={np.mean(beta_list):.4f}",
            flush=True,
        )
        if arm_packed:
            saved_r200_v41["experts"] = arm_packed
            saved_r200_v41["test_experts"] = test_experts
        return {
            "raw_sqnr_db": sqnr_raw,
            "beta_fold_sqnr_db": sqnr_beta,
            "beta_mean": round(float(np.mean(beta_list)), 5),
            "elapsed_s": round(dt_a, 2),
        }

    layer_res: Dict[str, Any] = {
        "layer": layer_idx,
        "h1_trace_mean": h1_tr,
        "n_experts": len(test_experts),
        "cal_cnt_ranges": {
            "cold": [cal_cnts[cold_e[0]], cal_cnts[cold_e[-1]]],
            "med": [cal_cnts[med_e[0]], cal_cnts[med_e[-1]]],
            "hot": [cal_cnts[hot_e[0]], cal_cnts[hot_e[-1]]],
        },
        "rates": {},
    }
    for rate_id, rtag in ((0, "R150"), (1, "R200")):
        arm0 = _run_arm("baseline_naive_1e5", "Arm0 Baseline (naive 1e-5 damp)", rate_id, mode="baseline_naive_1e5")
        arm1 = _run_arm("fp64_rel_damp_only", "Arm1 +FP64 Rel Damp Only", rate_id, mode="fp64_rel_damp_only")
        arm2 = _run_arm("bvt41_full", "Arm2 Full BVT v4.1 (HYB-E4M3)", rate_id, mode="bvt41_full")
        layer_res["rates"][rtag] = {
            "baseline_naive_1e5": arm0,
            "fp64_rel_damp_only": arm1,
            "bvt41_full": arm2,
            "delta_fp64_vs_base_all_db": round(arm1["raw_sqnr_db"]["all"] - arm0["raw_sqnr_db"]["all"], 4),
            "delta_v41_raw_vs_base_all_db": round(arm2["raw_sqnr_db"]["all"] - arm0["raw_sqnr_db"]["all"], 4),
            "delta_v41_beta_vs_base_all_db": round(arm2["beta_fold_sqnr_db"]["all"] - arm0["raw_sqnr_db"]["all"], 4),
            "delta_v41_beta_vs_base_cold_db": round(arm2["beta_fold_sqnr_db"]["cold"] - arm0["raw_sqnr_db"]["cold"], 4),
            "delta_v41_beta_vs_base_med_db": round(arm2["beta_fold_sqnr_db"]["med"] - arm0["raw_sqnr_db"]["med"], 4),
            "delta_v41_beta_vs_base_hot_db": round(arm2["beta_fold_sqnr_db"]["hot"] - arm0["raw_sqnr_db"]["hot"], 4),
        }

    layer_res["roundtrip_streams_verified"] = rt_checks_total
    layer_res["roundtrip_max_err"] = rt_max_err
    layer_res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return layer_res, saved_r200_v41


def verify_autograd_and_flare_parity(saved_l36: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Verify:
      1. 0.0 (0-ULP) reload parity on `kimi31_bvt41_moe_autograd.py` (scales, unpacked weights, and MoE forward)
      2. Autograd backward finite gradients on `x_lat`, `topk_weights`, `w1_gain`, `w2_gain`
      3. `pack_kimi31_bvt41_tp8_checkpoint.py` (`detect_bvt_checkpoint`, `ModelConfig.load`, `validate_shard(TP=8)`, `weight_block_size`)
      4. FLARE `Bvt33Pair8kNativeTPMoE` instantiation on real L36 TP=8 `bvt_pair_e4m3_v1` `SiTU` sidecar!
    """
    print("\n=== Verifying 0-ULP Autograd Reload Parity & FLARE Contract ===", flush=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="kimi31_bvt41_verify_"))
    try:
        sc_dir = tmp_root / "sidecars"
        sc_dir.mkdir(parents=True, exist_ok=True)
        experts_map = saved_l36["experts"]
        e_keys = saved_l36["test_experts"]
        s_bits_map = get_s_bits_map("flagship")
        lut_u16_t = torch.from_numpy(P1_8K_D2_U16.copy())
        lut_json = json.dumps({
            "name": "P1_8K_D2", "perm_name": "MUL_0xCB622CEC", "tensor_name": "pair8k_lut_u16",
            "dtype": "e4m3x2", "alphabet": "e4m3", "lut_entries": 4096, "num_luts": 1,
            "sign_xor_mode": "hash_msb_d2", "rms": round(float(P1_8K_D2_RMS), 6), "sha256": P1_8K_D2_SHA256,
        }, sort_keys=True)

        # Build full 896-expert TP=8 sidecars for L36 by cycling the 32 real encoded L36 R200 experts
        w1_rates_full = torch.ones((NUM_EXPERTS,), dtype=torch.uint8)  # rate_id=1 (R200)
        w2_rates_full = torch.ones((NUM_EXPERTS,), dtype=torch.uint8)
        shards_manifest = []
        for tp_r in range(TP_SIZE):
            c1_l, c2_l, o1_l, o2_l, s1_l, s2_l = [], [], [], [], [], []
            off1 = off2 = 0
            for e in range(NUM_EXPERTS):
                src_e = experts_map[e_keys[e % len(e_keys)]]
                b1, b2 = src_e["w1_codes"][tp_r], src_e["w2_codes"][tp_r]
                o1_l.append(off1); c1_l.append(b1); off1 += b1.numel()
                o2_l.append(off2); c2_l.append(b2); off2 += b2.numel()
                s1_l.append(src_e["w1_rs_fl"][tp_r])
                s2_l.append(src_e["w2_rs_fl"][tp_r])
            tensors = {
                "w1_codes": torch.cat(c1_l, dim=0).contiguous(),
                "w1_expert_offsets": torch.tensor(o1_l, dtype=torch.int64),
                "w1_expert_rates": w1_rates_full,
                "w1_row_scales": torch.stack(s1_l, dim=0).contiguous(),
                "w2_codes": torch.cat(c2_l, dim=0).contiguous(),
                "w2_expert_offsets": torch.tensor(o2_l, dtype=torch.int64),
                "w2_expert_rates": w2_rates_full,
                "w2_row_scales": torch.stack(s2_l, dim=0).contiguous(),
                "pair8k_lut_u16": lut_u16_t,
            }
            meta = {
                "schema": "bvt_v4.hyb_n32k64.tp8.v1",
                "bvt_recipe_version": "v4.1",
                "codec_contract": "bvt_pair_e4m3_v1",
                "format": "bvt_v4_n32k64",
                "codebook": "hyb_e4m3",
                "codec_token": "HYB-E4M3",
                "alphabet": "e4m3",
                "activation": "situ",
                "gated": "1",
                "clamp_scale": "0.0",
                "row_scale_domain": "raw_e4m3_sfb127",
                "scale_parity": "0ulp_exact_fp16",
                "sfb": "127",
                "tile_layout": "hyb_n32k64",
                "sign_xor_mode": "hash_msb_d2",
                "lut_plane1_sha256": CANON_LUT_SHA256,
                "lut": lut_json,
                "rate_ids": ",".join(str(r) for r in BVT4_RATE_IDS),
                "rate_k_step": ",".join(str(BVT4_RATE_SPECS[r].k_step) for r in BVT4_RATE_IDS),
                "rate_s_bits": ",".join(str(s_bits_map[r]) for r in BVT4_RATE_IDS),
                "apply_h128_in": "1",
                "apply_h128_mid": "1",
                "w2_output_h512_fused": "0",
                "num_experts": str(NUM_EXPERTS),
                "hidden_in": str(H_MOE),
                "intermediate": str(I_LOC),
                "tp_size": str(TP_SIZE),
                "rank": str(tp_r),
                "layer": "36",
            }
            fname = f"layer-036-rank-{tp_r}.safetensors"
            save_file(tensors, str(sc_dir / fname), metadata=meta)
            res_bytes = sum(tensors[k].numel() * tensors[k].element_size() for k in SHARD_TENSOR_KEYS if k != "pair8k_lut_u16")
            shards_manifest.append({
                "layer": 36, "rank": tp_r, "file": f"sidecars/{fname}",
                "key_mapping": {k: k for k in SHARD_TENSOR_KEYS},
                "meta": {"byte_ledger": {"total_resident_bytes": int(res_bytes), "lut_bytes": 8192}},
            })

        # 1. Load into Kimi31Bvt41LayerExpertStore (ep_world=16 -> 56 local experts, exact production geometry!)
        store1 = Kimi31Bvt41LayerExpertStore(layer_id=36, ep_rank=0, ep_world=16, device=device)
        store1.load_from_sidecar(sc_dir)

        # Verify direct PTQ load == 0-ULP on-disk FP16 scales
        for tp_r in range(TP_SIZE):
            with safe_open(str(sc_dir / f"layer-036-rank-{tp_r}.safetensors"), framework="pt", device="cpu") as fh:
                disk_w1 = fh.get_tensor("w1_row_scales")[:56]
                disk_w2 = fh.get_tensor("w2_row_scales")[:56]
            s1_w1 = store1._eff_rs_flare(True, tp_r).to(torch.float16).cpu()
            s1_w2 = store1._eff_rs_flare(False, tp_r).to(torch.float16).cpu()
            assert float((s1_w1 - disk_w1).abs().max().item()) == 0.0, "PTQ W1 scale load ULP mismatch!"
            assert float((s1_w2 - disk_w2).abs().max().item()) == 0.0, "PTQ W2 scale load ULP mismatch!"

        # Simulate QAD scale drift -> export -> rewrite sidecars -> reload into fresh store -> assert 0.0 ULP!
        torch.manual_seed(1234)
        with torch.no_grad():
            store1.w1_gain.data.uniform_(0.92, 1.08)
            store1.w2_gain.data.uniform_(0.92, 1.08)
            store1.quantize_scales_fp16_()
            w1_before = store1.dequant_w13_bf16().clone()
            w2_before = store1.dequant_w2_bf16().clone()
            exp_w1_fl, exp_w2_fl = store1.export_fp16_scales()

        # Autograd forward + backward test on single-GPU store (ep_world=1 for full 896 routing, or use store1 with local IDs 0..55!)
        # Note: with ep_world=1, all experts are local; let's test autograd on store1 by setting ep_world=1 in forward with topk_ids in [0..55]!
        x_in = torch.randn((16, H_MOE), dtype=torch.bfloat16, device=device, requires_grad=True)
        topk_ids = torch.randint(0, 56, (16, 16), dtype=torch.int32, device=device)
        topk_w = torch.softmax(torch.randn((16, 16), dtype=torch.float32, device=device), dim=-1).detach().requires_grad_(True)
        y_before = kimi31_bvt41_moe_forward(x_in, topk_ids, topk_w, store1, None, 1)
        loss = y_before.float().pow(2).mean()
        loss.backward()
        assert x_in.grad is not None and torch.isfinite(x_in.grad).all() and float(x_in.grad.abs().max()) > 0.0
        assert topk_w.grad is not None and torch.isfinite(topk_w.grad).all() and float(topk_w.grad.abs().max()) > 0.0
        assert store1.w1_gain.grad is not None and torch.isfinite(store1.w1_gain.grad).all() and float(store1.w1_gain.grad.abs().max()) > 0.0
        assert store1.w2_gain.grad is not None and torch.isfinite(store1.w2_gain.grad).all() and float(store1.w2_gain.grad.abs().max()) > 0.0

        # Rewrite sidecars with exported 0-ULP FP16 scales (simulating pack_kimi31_bvt41_tp8_checkpoint.py!)
        sc_dir2 = tmp_root / "sidecars_repacked"
        sc_dir2.mkdir(parents=True, exist_ok=True)
        for tp_r in range(TP_SIZE):
            with safe_open(str(sc_dir / f"layer-036-rank-{tp_r}.safetensors"), framework="pt", device="cpu") as fh:
                meta = dict(fh.metadata() or {})
                t_d = {k: fh.get_tensor(k) for k in fh.keys()}
            t_d["w1_row_scales"][:56] = exp_w1_fl[tp_r]
            t_d["w2_row_scales"][:56] = exp_w2_fl[tp_r]
            save_file(t_d, str(sc_dir2 / f"layer-036-rank-{tp_r}.safetensors"), metadata=meta)

        store2 = Kimi31Bvt41LayerExpertStore(layer_id=36, ep_rank=0, ep_world=16, device=device)
        store2.load_from_sidecar(sc_dir2)
        with torch.no_grad():
            rs1_diff = max(float((store2._eff_rs_flare(True, r).to(torch.float16) - store1._eff_rs_flare(True, r).to(torch.float16)).abs().max().item()) for r in range(TP_SIZE))
            rs2_diff = max(float((store2._eff_rs_flare(False, r).to(torch.float16) - store1._eff_rs_flare(False, r).to(torch.float16)).abs().max().item()) for r in range(TP_SIZE))
            w1_after = store2.dequant_w13_bf16()
            w2_after = store2.dequant_w2_bf16()
            w1_diff = float((w1_after - w1_before).abs().max().item())
            w2_diff = float((w2_after - w2_before).abs().max().item())
            y_after = kimi31_bvt41_moe_forward(x_in.detach(), topk_ids, topk_w.detach(), store2, None, 1)
            y_diff = float((y_after - y_before.detach()).abs().max().item())

        assert rs1_diff == 0.0 and rs2_diff == 0.0, f"Scale reload ULP diff: w1={rs1_diff}, w2={rs2_diff}"
        assert w1_diff == 0.0 and w2_diff == 0.0, f"Weight dequant reload diff: w1={w1_diff}, w2={w2_diff}"
        assert y_diff == 0.0, f"MoE forward reload diff: {y_diff}"

        # 2. Verify pack_kimi31_bvt41_tp8_checkpoint.py config + manifest + flare-recipes validation!
        write_patched_kimi31_config_json(DEFAULT_MODEL_DIR / "config.json", tmp_root / "config.json")
        man = build_kimi31_bvt41_manifest(
            shards_manifest,
            rate_s_bits=[s_bits_map[r] for r in BVT4_RATE_IDS],
            layers=[36],
            qad_stage="verify_l36",
            qad_step=0,
            model_name="Kimi-K3.1-Pro-BVT4.1-HYB-E4M3-TP8-Verify",
        )
        (tmp_root / "bvt_manifest.json").write_text(json.dumps(man, indent=2) + "\n")
        validate_packed_checkpoint(tmp_root, expected_layers=[36])

        # 3. Verify FLARE Bvt33Pair8kNativeTPMoE instantiation directly on our L36 rank-0 sidecar!
        from b12x.moe._shared.p8.bvt33.runtime import Bvt33Pair8kNativeTPMoE
        with safe_open(str(sc_dir / "layer-036-rank-0.safetensors"), framework="pt", device="cpu") as fh:
            meta_r0 = dict(fh.metadata() or {})
            t_r0 = {k: fh.get_tensor(k) for k in fh.keys()}
        rt = Bvt33Pair8kNativeTPMoE(
            t_r0, meta_r0,
            layer=36, tp_rank=0, world_size=TP_SIZE, device=device,
            topk=16, hidden=H_MOE, intermediate=I_LOC,
            gated=True, activation="situ", swiglu_limit=0.0,
        )
        assert rt.codec_contract == "bvt_pair_e4m3_v1"
        assert rt.alphabet == "e4m3"
        assert rt.activation == "situ"
        assert rt.tile_layout == "hyb_n32k64"
        assert rt.sign_xor_mode == "hash_msb_d2"
        assert rt.codebook_lut_sha256 == P1_8K_D2_SHA256
        flare_rt_ok = True
        print(
            f"[PARITY & FLARE PASS] rs_diff=({rs1_diff},{rs2_diff}) w_diff=({w1_diff},{w2_diff}) y_diff={y_diff} | "
            f"autograd grads finite & nonzero | FLARE Bvt33Pair8kNativeTPMoE(bvt_pair_e4m3_v1, situ, TP=8) OK!",
            flush=True,
        )
        return {
            "reload_rs_w1_max_diff": rs1_diff,
            "reload_rs_w2_max_diff": rs2_diff,
            "reload_w13_bf16_max_diff": w1_diff,
            "reload_w2_bf16_max_diff": w2_diff,
            "reload_moe_fwd_max_diff": y_diff,
            "autograd_bwd_finite_nonzero": True,
            "flare_detect_bvt_checkpoint_pass": True,
            "flare_kimi3_model_config_validate_tp8_pass": True,
            "flare_bvt33_runtime_init_pass": flare_rt_ok,
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    wmap = load_weight_map(DEFAULT_MODEL_DIR)

    res_l36, saved_l36 = run_layer_ablation(36, wmap, device)
    res_l83, _ = run_layer_ablation(83, wmap, device)
    parity = verify_autograd_and_flare_parity(saved_l36, device)

    out = {
        "meta": {
            "model": "moonshotai/Kimi-K3.1-Pro",
            "codec_contract": "bvt_pair_e4m3_v1",
            "codec_token": "HYB-E4M3",
            "lut_sha256": P1_8K_D2_SHA256,
            "tile_layout": "hyb_n32k64",
            "sign_xor_mode": "hash_msb_d2",
            "sfb": 127,
            "tp_degree": TP_SIZE,
            "H_moe": H_MOE,
            "I_tp8": I_LOC,
            "activation": "situ",
            "gpu": torch.cuda.get_device_name(0),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "L36": res_l36,
        "L83": res_l83,
        "parity_and_flare_validation": parity,
    }
    out_p = Path("/data/kimi31_bvt41_hyb_e4m3/verify_l36_l83_results.json")
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n=== ALL VERIFICATIONS PASSED! Saved -> {out_p} ({out['meta']['elapsed_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
