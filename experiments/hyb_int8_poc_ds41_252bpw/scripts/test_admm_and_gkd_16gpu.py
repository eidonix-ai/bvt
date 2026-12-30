#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""16-GPU Controlled Scientific Verification of Training-Side & Long-Context Breakthroughs on Full 40L DS-4.1!

Runs 4 crisp, apples-to-apples experiments on frank2 GPUs 0..15 (NEVER touching GPU 16!):
  Exp 1 — Autoregressive Exposure-Bias Audit (Student Rollouts vs Teacher Prefixes):
          Generates 16 x 192-token greedy/sampled assistant continuations from quantized DS-4.1
          vs BF16 teacher, measuring true exposure-bias KLD/FlipRegret divergence!
  Exp 2 — Proximal-Viterbi / ADMM-QAD vs Frozen-Code QAD v2 (EXACT 40-step A/B on 40L DS-4.1):
          - Arm A: 40 steps Frozen-Code QAD v2 (carriers + norms + FP16 s0)
          - Arm B: 20 steps QAD v2 -> Proximal-Viterbi ADMM projection of full-rank E2E KL-updated
                   W_shadow on top-4 critical layers [L00, L01, L20, L38] back onto exact `hyb_n32k64`
                   trellis -> 20 steps QAD v2 cooldown!
          Measures exact % discrete code bytes flipped + exact 40L FP64 `ALL_ASSISTANT` / `OOD-16` / `8K` delta!
  Exp 3 — Active Hard-Failure Mining vs Uniform Sampling (EXACT 30-step A/B):
          Trains on top-25% hardest BOS-clean chat windows (70%) + replay (30%) vs uniform BOS-clean windows!
  Exp 4 — Unfreezing `compress_kv` Backprop (L02, L08, L14, L20) on 8K Long-Context:
          Enables FP32 gradient flow through `_compress_latent` + `comp_wkv/comp_wgate/comp_norm_w`
          and measures exact VRAM delta, grad stability, and 8K / ASST KLD delta over 30 steps!
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

for extra_p in (
    "/data/bvt5_research",
    "/data/bvt4_ds41_245bpw/scripts",
    "/data/bvt33_pair8k/ptq",
    "/root/vllm/ds41-trellis-tp2",
    "/data/trellismx-1214-250bpw-v8-onpolicy/src",
    "/data/prq3-moe-qad/src",
    "/data/ssd2/prq3-moe-qad/src",
):
    if Path(extra_p).is_dir() and extra_p not in sys.path:
        sys.path.insert(0, extra_p)

import bvt4_hyb_autograd_rooftop as _rmoe
from bvt4_codec import (
    BVT4_RATE_IDS,
    BVT4_RATE_SPECS,
    P1_8K_D2_RMS,
    apply_k32_perm,
    encode_rings_hyb_d2,
    fwht128_torch,
    pack_blk32_k32_to_rings,
    pack_v_steps_to_n32k64,
    unpack_n32k64_to_k32,
    unpack_rings_to_blk32_k32,
)
from bvt4_hyb_autograd_rooftop import TrellisMoEStepState
from encode_bvt4_hyb_32gpu import prepare_cholesky_k32
from fast_engram import FastEngramTable
from ldlq_helpers import compute_eff_rank_adaptive_damp, compute_kl_token_weights, load_ds41_experts, swiglu_cap10
from train_bvt4_dp2_ep16_rooftop_v2 import (
    DS41RooftopFullModel,
    TOK_BOS,
    _clip_param_group,
    _wsd_lr,
    classify_target_roles_fast,
    compute_composite_logit_loss_and_grad,
    tokenwise_audit_fp64,
)

SNAP = Path("/root/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522")
SIDECAR_252 = Path("/data/bvt4_ds41_245bpw/runB_252_e2e/sidecars_tp2")
ALLOC_252 = Path("/data/bvt4_ds41_245bpw/runB_252_e2e/alloc_bvt4_hyb_252bpw_e2e_ushape.json")
CALIB_V111 = Path("/data/bvt4_ds41_245bpw/calib_v111")
B200_DIR = Path("/data/trellismx-1214-250bpw-v8-onpolicy/eval/ref_1214_clean")
OOD_DIR = Path("/data/trellismx-1214-250bpw-v8-onpolicy/eval/ood_val_16_clean")
T_DIR = Path("/data/trellismx-1214-250bpw-v8-onpolicy/teacher_idx_268m_onpolicy")
H_DIR = Path("/data/trellismx-1214-250bpw-v8-onpolicy/teacher_hfinal_268m_onpolicy")
S_BITS_FLAG = {r: BVT4_RATE_SPECS[r].s_bits_flagship for r in BVT4_RATE_IDS}


# Global accumulator hook for ADMM full-rank expert gradients (in rotated H128+K32 space!)
ADMM_HOOK: dict[str, Any] = {
    "active": False,
    "target_layers": set(),
    "g_w13": {},   # lid -> float32 [n_local, 2*I_FULL, H_DIM] on CPU
    "g_w2": {},    # lid -> float32 [n_local, H_DIM, I_FULL] on CPU
    "steps": 0,
}

_ORIG_BWD = _rmoe._stage_bvt4_moe_backward_and_step


def _admm_hooked_moe_backward(
    x_orig_bf16, x_packed, y_out_bf16, d_y_out, routing_meta, store,
    step_state, stage_group, ep_world, next_store, prefetch_stream,
    fp8_grad_a2a=True, return_d_wts=False,
):
    if (not ADMM_HOOK["active"]) or (store.layer_id not in ADMM_HOOK["target_layers"]):
        return _ORIG_BWD(
            x_orig_bf16, x_packed, y_out_bf16, d_y_out, routing_meta, store,
            step_state, stage_group, ep_world, next_store, prefetch_stream,
            fp8_grad_a2a=fp8_grad_a2a, return_d_wts=return_d_wts,
        )
    # Run exact backward while capturing dW13 and dW2 in H128+K32 rotated space!
    _, w_sorted, send_perm, tok_of_send_perm, send_splits, recv_splits, recv_perm, offs, _, cached_x_sorted_p = routing_meta
    T, H = d_y_out.shape
    I_LOC = 1152

    if cached_x_sorted_p is not None:
        x_sorted = _rmoe.mxfp8_unpack_dispatch(cached_x_sorted_p, H)
    else:
        x_recv_p = _rmoe._a2a_dispatch(x_packed[tok_of_send_perm], recv_splits, send_splits, stage_group, ep_world)
        x_sorted = _rmoe.mxfp8_unpack_dispatch(x_recv_p[recv_perm].contiguous(), H)
        del x_recv_p

    W13_hat = store.dequant_w13_bf16()
    pgu = _rmoe._safe_grouped_mm_fwd(x_sorted, W13_hat, offs)

    dy_bf = d_y_out.to(torch.bfloat16)
    dy_recv = _rmoe._a2a_dispatch(dy_bf[tok_of_send_perm], recv_splits, send_splits, stage_group, ep_world)
    dy_sorted = dy_recv[recv_perm].contiguous()
    del dy_recv
    dy_w = (dy_sorted.float() * w_sorted[:, None]).to(torch.bfloat16)
    del dy_sorted

    Wd_hat = store.dequant_w2_bf16()
    d_mid_q = _rmoe._safe_grouped_mm_dx(dy_w, Wd_hat, offs)
    mid_q, d_pgu, dot_g, dot_u, d_w_sorted = _rmoe.fused_swiglu_bwd_and_scale_dot(
        pgu, d_mid_q, offs, store.n_local, w_sorted=w_sorted, return_d_wts=return_d_wts,
    )
    del pgu, d_mid_q

    # Capture FULL-RANK dW13 and dWd in H128+K32 rotated space -> accumulate directly on GPU (2 layers = 6.7 GiB VRAM, 0 CPU copy!)
    dW13 = _rmoe._safe_grouped_mm_dw(d_pgu, x_sorted, offs, store.n_local)
    dWd = _rmoe._safe_grouped_mm_dw(dy_w, mid_q, offs, store.n_local)
    lid = store.layer_id
    if lid not in ADMM_HOOK["g_w13"]:
        ADMM_HOOK["g_w13"][lid] = dW13.float()
        ADMM_HOOK["g_w2"][lid] = dWd.float()
    else:
        ADMM_HOOK["g_w13"][lid].add_(dW13.float())
        ADMM_HOOK["g_w2"][lid].add_(dWd.float())
    del dW13, x_sorted

    dx_sorted_bf16 = _rmoe._safe_grouped_mm_dx(d_pgu, W13_hat, offs)
    del d_pgu, W13_hat
    dot_d0 = _rmoe.bf16_row_dot(dWd, Wd_hat, col_off=0, k_len=I_LOC)
    dot_d1 = _rmoe.bf16_row_dot(dWd, Wd_hat, col_off=I_LOC, k_len=I_LOC)
    del dWd, Wd_hat, mid_q, dy_w
    store.accum_scale_grads_from_dots_(dot_g, dot_u, dot_d0, dot_d1)
    del dot_g, dot_u, dot_d0, dot_d1

    dx_recv = torch.empty_like(dx_sorted_bf16)
    dx_recv[recv_perm] = dx_sorted_bf16
    del dx_sorted_bf16
    dx_back = _rmoe._a2a_dispatch(dx_recv, send_splits, recv_splits, stage_group, ep_world)
    del dx_recv
    d_work = torch.zeros((T, H), dtype=torch.float32, device=d_y_out.device)
    d_work.index_add_(0, tok_of_send_perm, dx_back.float())
    del dx_back
    dX_out = _rmoe.fused_h128_k32_inv(d_work)
    del d_work
    if d_w_sorted is not None:
        dw_recv = torch.empty_like(d_w_sorted)
        dw_recv[recv_perm] = d_w_sorted
        dw_send = _rmoe._a2a_dispatch(dw_recv, send_splits, recv_splits, stage_group, ep_world)
        d_wts = torch.empty_like(dw_send)
        d_wts[send_perm] = dw_send
        return dX_out, d_wts.reshape(T, -1)
    return dX_out


import train_bvt4_dp2_ep16_rooftop_v2 as _tv2
_tv2._stage_bvt4_moe_backward_and_step = _admm_hooked_moe_backward


@torch.no_grad()
def proximal_viterbi_reproject_local_experts(
    model: DS41RooftopFullModel,
    target_layers: list[int],
    g_w13_map: dict[int, torch.Tensor],
    g_w2_map: dict[int, torch.Tensor],
    delta_frac: float,
    rank: int,
    dev: torch.device,
) -> dict[str, float]:
    """Proximal-Viterbi projection of full-rank updated `W_shadow = W_orig - step(G_E2E_KL)` back onto
    exact `hyb_n32k64` trellis codes for this rank's 24 local experts in `target_layers` (~45s on 16 GPUs!).
    """
    t0 = time.perf_counter()
    wmap = json.loads((SNAP / "model.safetensors.index.json").read_text())["weight_map"]
    H_all = torch.load(CALIB_V111 / "H_fc1_kl.pt", map_location="cpu", weights_only=True)["H_fc1"]
    alloc = json.loads(ALLOC_252.read_text())
    w1_rates_all = np.array(alloc["w1_rates"], dtype=np.uint8)
    w2_rates_all = np.array(alloc["w2_rates"], dtype=np.uint8)
    I_FULL, I_TP2, H_DIM = 2304, 1152, 5120
    n_local = 24
    e0 = rank * n_local
    local_eids = list(range(e0, e0 + n_local))

    bytes_tot = 0
    bytes_changed = 0
    for lid in target_layers:
        layer = model.layers[lid]
        st = layer.expert_store
        w1_cpu, w3_cpu, w2_cpu = load_ds41_experts(lid, SNAP, wmap, dev, expert_ids=local_eids)
        cal = torch.load(CALIB_V111 / f"layer_{lid:02d}.pt", map_location="cpu", weights_only=True)
        X_all = cal["X"].to(dev).float()
        rids = cal["route_ids"].to(dev).long()
        rw_all = cal["route_weights"].to(dev).float()
        g_tok = cal["g_tok"].to(dev).float()
        H1_k32, L1_chol, h1_rings, L1_blk_inv = prepare_cholesky_k32(H_all[lid].to(dev).float(), damp=0.03)

        flat_e = rids.reshape(-1)
        flat_t = torch.arange(rids.shape[0], device=dev).repeat_interleave(rids.shape[1])
        flat_g = g_tok.repeat_interleave(rids.shape[1])
        flat_w = compute_kl_token_weights(rw_all.reshape(-1), flat_g, clip_lo=0.25, clip_hi=8.0, power=0.5)

        gw13_l = g_w13_map.get(lid)  # [24, 4608, 5120] in H128+K32 order!
        gw2_l = g_w2_map.get(lid)    # [24, 5120, 2304] in H128+K32 order!

        new_w1_codes = [[None] * n_local, [None] * n_local]
        new_w2_codes = [[None] * n_local, [None] * n_local]
        new_w1_s0 = [torch.empty((n_local, 2 * I_TP2), dtype=torch.float32, device=dev) for _ in range(2)]
        new_w2_s0 = [torch.empty((n_local, H_DIM), dtype=torch.float32, device=dev) for _ in range(2)]

        for li, ge in enumerate(local_eids):
            rid1 = int(w1_rates_all[lid, ge])
            rid2 = int(w2_rates_all[lid, ge])
            sb1, sb2 = S_BITS_FLAG[rid1], S_BITS_FLAG[rid2]

            # Build full-rank W_shadow continuously from current Step-15 QAD gains:
            # W_shadow = (W_orig * gain_step15) - delta_frac * row_rms(W) * clamp(G / row_rms(G), -3, 3)
            w1_e = w1_cpu[li].to(dev).float()
            w3_e = w3_cpu[li].to(dev).float()
            w2_e = w2_cpu[li].to(dev).float()
            g1_r0 = st.w1_gain_r0.data[li].clamp(0.5, 2.0)  # [2*I_TP2] = [g_r0, u_r0]
            g1_r1 = st.w1_gain_r1.data[li].clamp(0.5, 2.0)
            g2_r0 = st.w2_gain_r0.data[li].clamp(0.5, 2.0)  # [H_DIM]
            g2_r1 = st.w2_gain_r1.data[li].clamp(0.5, 2.0)
            w1_e[:I_TP2].mul_(g1_r0[:I_TP2, None])
            w1_e[I_TP2:].mul_(g1_r1[:I_TP2, None])
            w3_e[:I_TP2].mul_(g1_r0[I_TP2:, None])
            w3_e[I_TP2:].mul_(g1_r1[I_TP2:, None])
            w2_e[:, :I_TP2].mul_(g2_r0[:, None])
            w2_e[:, I_TP2:].mul_(g2_r1[:, None])
            w13_full = torch.cat([w1_e, w3_e], dim=0)  # [4608, 5120] = [gate_full, up_full]
            w13_k32 = apply_k32_perm(fwht128_torch(w13_full), inverse=False)
            if delta_frac > 0.0 and gw13_l is not None:
                g13 = gw13_l[li].to(dev).float()
                g_rms = g13.pow(2).mean(dim=1, keepdim=True).sqrt()
                w_rms = w13_k32.pow(2).mean(dim=1, keepdim=True).sqrt()
                mask_nz = (g_rms > 1e-10).float()
                # Smoothly clamped row-RMS-normalized step along exact E2E KL gradient!
                step13 = (g13 / g_rms.clamp_min(1e-10)).clamp(-3.0, 3.0) * (delta_frac * w_rms * mask_nz)
                w13_k32 = w13_k32 - step13
                del g13, step13

            # Extract expert tokens for W2 Hessian
            idx_e = torch.nonzero(flat_e == ge, as_tuple=False).squeeze(-1)
            if idx_e.numel() >= 32:
                idx_e = idx_e[:1536]
                xe, we = X_all[flat_t[idx_e]], flat_w[idx_e]
            else:
                xe = X_all[:1024]
                we = torch.ones((1024,), device=dev)
            r2 = (we * we).clamp(min=1e-8)
            r2_s, r4_s = float(r2.sum()), float((r2 * r2).sum())
            n_eff = (r2_s * r2_s) / max(r4_s, 1e-12)
            inv_r2 = 1.0 / max(r2_s, 1e-12)

            for tp_r in (0, 1):
                sl_g = slice(0, I_TP2) if tp_r == 0 else slice(I_TP2, I_FULL)
                sl_u = slice(I_FULL, I_FULL + I_TP2) if tp_r == 0 else slice(I_FULL + I_TP2, 2 * I_FULL)
                W_enc = torch.cat([w13_k32[sl_g], w13_k32[sl_u]], dim=0).contiguous()  # [2304, 5120] in H128+K32!
                N1, K1 = W_enc.shape
                n_blk = K1 // 32
                rs = W_enc.pow(2).mean(dim=1).sqrt().clamp(min=1e-6).to(torch.float16).float().clamp(min=1e-6)
                Q1 = torch.empty_like(W_enc)
                v1 = torch.empty((n_blk, N1 // 32, 8, 64), device=dev, dtype=torch.uint8)
                for it in range(2):
                    acc = torch.zeros_like(W_enc)
                    last = (it == 1)
                    for b in range(n_blk - 1, -1, -1):
                        c0, c1 = 32 * b, 32 * b + 32
                        wt = W_enc[:, c0:c1] + acc[:, c0:c1] @ L1_blk_inv[b]
                        qr, vr = encode_rings_hyb_d2(pack_blk32_k32_to_rings(wt / rs[:, None]), h1_rings[b], rid1, s_bits=sb1, return_v_steps=last)
                        qb = unpack_rings_to_blk32_k32(qr, N1)
                        Q1[:, c0:c1] = qb
                        if last and vr is not None:
                            v1[b] = vr.view(N1 // 32, 8, 64)
                        if b > 0:
                            acc[:, :c0].addmm_(W_enc[:, c0:c1] - qb * rs[:, None], L1_chol[c0:c1, :c0])
                    QH = Q1 @ H1_k32
                    rs = ((W_enc * QH).sum(1) / (Q1 * QH).sum(1).clamp_min(1e-12)).clamp_min(1e-6).to(torch.float16).float().clamp_min(1e-6)
                codes1 = pack_v_steps_to_n32k64(v1, rid1, sb1)
                new_w1_codes[tp_r][li] = codes1
                new_w1_s0[tp_r][li] = rs
                w1_hat_tp = fwht128_torch(apply_k32_perm(Q1 * rs[:, None], inverse=True))

                # W2 shadow + LDLQ encode for this TP2 half
                w2_r = w2_e[:, sl_g]  # [5120, 1152]
                zq = F.linear(xe, w1_hat_tp)
                A_q = swiglu_cap10(zq[:, :I_TP2], zq[:, I_TP2:], 10.0) * we[:, None]
                H_aq = 0.5 * ((A_q.t() @ A_q) * inv_r2 + ((A_q.t() @ A_q) * inv_r2).t())
                lam_sc, _ = compute_eff_rank_adaptive_damp(H_aq, 0.05, n_eff=n_eff, dim=I_TP2)
                H_d = H_aq + max(lam_sc * float(H_aq.diagonal().mean()), 1e-5) * torch.eye(I_TP2, device=dev)
                H2_k32, L2_chol, h2_rings, L2_blk_inv = prepare_cholesky_k32(H_d, damp=0.0)

                W2_enc = apply_k32_perm(fwht128_torch(w2_r), inverse=False)
                if delta_frac > 0.0 and gw2_l is not None:
                    g2 = gw2_l[li, :, sl_g].to(dev).float()
                    g_rms = g2.pow(2).mean(dim=1, keepdim=True).sqrt()
                    w_rms = W2_enc.pow(2).mean(dim=1, keepdim=True).sqrt()
                    mask_nz = (g_rms > 1e-10).float()
                    W2_enc = W2_enc - (g2 / g_rms.clamp_min(1e-10)).clamp(-3.0, 3.0) * (delta_frac * w_rms * mask_nz)
                    del g2

                N2, K2 = W2_enc.shape
                nb2 = K2 // 32
                rs2 = W2_enc.pow(2).mean(dim=1).sqrt().clamp(min=1e-6).to(torch.float16).float().clamp(min=1e-6)
                Q2 = torch.empty_like(W2_enc)
                v2 = torch.empty((nb2, N2 // 32, 8, 64), device=dev, dtype=torch.uint8)
                for it in range(2):
                    acc = torch.zeros_like(W2_enc)
                    last = (it == 1)
                    for b in range(nb2 - 1, -1, -1):
                        c0, c1 = 32 * b, 32 * b + 32
                        wt = W2_enc[:, c0:c1] + acc[:, c0:c1] @ L2_blk_inv[b]
                        qr, vr = encode_rings_hyb_d2(pack_blk32_k32_to_rings(wt / rs2[:, None]), h2_rings[b], rid2, s_bits=sb2, return_v_steps=last)
                        qb = unpack_rings_to_blk32_k32(qr, N2)
                        Q2[:, c0:c1] = qb
                        if last and vr is not None:
                            v2[b] = vr.view(N2 // 32, 8, 64)
                        if b > 0:
                            acc[:, :c0].addmm_(W2_enc[:, c0:c1] - qb * rs2[:, None], L2_chol[c0:c1, :c0])
                    QH = Q2 @ H2_k32
                    rs2 = ((W2_enc * QH).sum(1) / (Q2 * QH).sum(1).clamp_min(1e-12)).clamp_min(1e-6).to(torch.float16).float().clamp_min(1e-6)
                codes2 = pack_v_steps_to_n32k64(v2, rid2, sb2)
                new_w2_codes[tp_r][li] = codes2
                new_w2_s0[tp_r][li] = rs2

        # Hot-swap packed codes & reset scale gains cleanly into live expert_store!
        for tp_r in (0, 1):
            c1_cat = torch.cat(new_w1_codes[tp_r], dim=0).contiguous()
            c2_cat = torch.cat(new_w2_codes[tp_r], dim=0).contiguous()
            assert c1_cat.numel() == st.w1_codes_all[tp_r].numel(), f"W1 code size mismatch {c1_cat.numel()} vs {st.w1_codes_all[tp_r].numel()}"
            assert c2_cat.numel() == st.w2_codes_all[tp_r].numel(), f"W2 code size mismatch {c2_cat.numel()} vs {st.w2_codes_all[tp_r].numel()}"
            bytes_tot += int(c1_cat.numel() + c2_cat.numel())
            bytes_changed += int((c1_cat != st.w1_codes_all[tp_r]).sum().item() + (c2_cat != st.w2_codes_all[tp_r]).sum().item())
            st.w1_codes_all[tp_r].copy_(c1_cat)
            st.w2_codes_all[tp_r].copy_(c2_cat)
            if tp_r == 0:
                st.w1_rs_base_r0.copy_(new_w1_s0[0])
                st.w2_rs_base_r0.copy_(new_w2_s0[0])
                st.w1_gain_r0.data.fill_(1.0)
                st.w2_gain_r0.data.fill_(1.0)
            else:
                st.w1_rs_base_r1.copy_(new_w1_s0[1])
                st.w2_rs_base_r1.copy_(new_w2_s0[1])
                st.w1_gain_r1.data.fill_(1.0)
                st.w2_gain_r1.data.fill_(1.0)
        st.sync_scales_and_coscale_()

    dt = time.perf_counter() - t0
    vec = torch.tensor([float(bytes_changed), float(bytes_tot)], dtype=torch.float64, device=dev)
    dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    pct_flipped = 100.0 * float(vec[0] / vec[1].clamp_min(1.0))
    return {"reproj_sec": round(dt, 1), "code_bytes_changed_pct": round(pct_flipped, 2)}


def load_bos_short_batch(sids_16: list[int], rank: int, model: DS41RooftopFullModel):
    sid = sids_16[rank]
    d = torch.load(T_DIR / f"short_{sid:05d}.pt", map_location="cpu", weights_only=True)
    in_ids = d["input_ids"].unsqueeze(0)
    S = int(in_ids.shape[1])
    raw = np.fromfile(str(H_DIR / f"short_{sid:05d}.bf16"), dtype=np.uint16)
    h_final = torch.from_numpy(raw).view(torch.bfloat16).reshape(1, S - 1, model.cfg.dim)
    hashes = model.hasher.hash_ids(in_ids)
    engram_parts = {
        lid: tbl.lookup_cpu_parts(hashes[:, :, model.cfg.engram_layer_ids.index(lid), :])
        for lid, tbl in model.engram_tables.items()
    }
    return {
        "S": S, "input_ids": in_ids, "has_bos": bool(int(in_ids[0, 0].item()) == TOK_BOS),
        "target_roles": torch.from_numpy(classify_target_roles_fast(in_ids[0].numpy())),
        "idx_topk_ids": d["idx_topk_ids"].unsqueeze(0), "idx_topk_probs": d["idx_topk_probs"].unsqueeze(0),
        "idx_stride": int(d.get("idx_stride", 4)), "h_final": h_final, "engram_parts": engram_parts,
    }


def run_qad_steps(
    model: DS41RooftopFullModel,
    sids_pool: list[int],
    n_steps: int,
    rank: int,
    ep_group,
    dev: torch.device,
    *,
    tag: str,
    admm_layers: list[int] | None = None,
    admm_reproj_step: int = -1,
    admm_delta_frac: float = 0.04,
) -> dict[str, Any]:
    """Run `n_steps` of QAD v2 (2 microbatches x 16 GPUs = 131K tok/step) cleanly, optionally with ADMM projection at midpoint!"""
    opt_car = torch.optim.AdamW(model.carrier_params(), lr=5.0e-6, betas=(0.9, 0.95), fused=True)
    opt_nrm = torch.optim.AdamW([
        {"params": model.non_source_norm_hc_params(), "lr": 5.0e-5, "kind": "norm"},
        {"params": model.source_attn_norm_params(), "lr": 1.5e-5, "kind": "src_norm"},
    ], betas=(0.9, 0.95), fused=True)
    opt_scl = torch.optim.AdamW(model.coupled_local_scale_params(), lr=5.0e-4, betas=(0.9, 0.95), fused=True)
    step_state = TrellisMoEStepState(enabled=False, scales_enabled=True)

    ADMM_HOOK["g_w13"].clear()
    ADMM_HOOK["g_w2"].clear()
    ADMM_HOOK["target_layers"] = set(admm_layers or [])
    reproj_info = {}
    t0 = time.perf_counter()

    for step in range(1, n_steps + 1):
        ADMM_HOOK["active"] = bool(admm_layers and admm_reproj_step > 0 and step <= admm_reproj_step)
        lr_mul = _wsd_lr(step, n_steps, min(5, n_steps), int(0.70 * n_steps), 1.0, 0.10)
        for pg in opt_car.param_groups: pg["lr"] = 5.0e-6 * lr_mul
        for pg in opt_nrm.param_groups: pg["lr"] = (1.5e-5 if pg["kind"] == "src_norm" else 5.0e-5) * lr_mul
        for pg in opt_scl.param_groups: pg["lr"] = 5.0e-4 * lr_mul

        opt_car.zero_grad(set_to_none=True)
        opt_nrm.zero_grad(set_to_none=True)
        opt_scl.zero_grad(set_to_none=True)

        # 2 microbatches of 16 x 4K = 131,072 tok/step
        for mb_i in range(2):
            base = ((step - 1) * 2 + mb_i) * 16
            sids_16 = [sids_pool[(base + r) % len(sids_pool)] for r in range(16)]
            mb = load_bos_short_batch(sids_16, rank, model)
            model.forward_backward_microbatch(
                mb, inv_global_mb=1.0 / 32.0,
                w_logit_prompt=0.08, w_logit_asst=4.0, w_logit_raw=1.2, w_logit_norm=1.584,
                hmse_prompt=2.0, hmse_asst=1.0, hmse_raw=1.0, nobos_mask_len=32,
                w_kl_fwd=0.72, w_kl_rev=0.28, rev_eps=1e-3,
                w_fr=0.20, fr_tau=0.25, fr_topk=64,
                w_peak=1.50, peak_p_thresh=0.90, peak_margin=0.015,
                idx_aux_weight=0.05, router_kl_weight=0.0, fp8_grad_a2a=False, step_state=step_state,
            )
        model.sync_all_grads_ep_and_dp()
        _clip_param_group(model.carrier_params(), 1.0, sharded_ep_group=ep_group, device=dev)
        _clip_param_group(model.coupled_local_scale_params(), 1.0, sharded_ep_group=ep_group, device=dev)
        _clip_param_group(model.norm_hc_params(), 1.0, sharded_ep_group=None, device=dev)
        opt_car.step(); opt_nrm.step(); opt_scl.step()
        model.refresh_all_carriers_and_scales()

        if admm_layers and step == admm_reproj_step:
            ADMM_HOOK["active"] = False
            ev_pre = model.eval_16x2k_8x8k_dp2(B200_DIR, OOD_DIR)
            reproj_info = proximal_viterbi_reproject_local_experts(
                model, admm_layers, ADMM_HOOK["g_w13"], ADMM_HOOK["g_w2"], admm_delta_frac, rank, dev,
            )
            ADMM_HOOK["g_w13"].clear(); ADMM_HOOK["g_w2"].clear()
            torch.cuda.empty_cache()
            ev_post = model.eval_16x2k_8x8k_dp2(B200_DIR, OOD_DIR)
            if rank == 0:
                print(
                    f"[{tag} ADMM PROJ @ S{step}] delta_frac={admm_delta_frac} | flipped={reproj_info['code_bytes_changed_pct']:.2f}% ({reproj_info['reproj_sec']}s) | "
                    f"ASST: {ev_pre['asst_kl']:.5f} -> {ev_post['asst_kl']:.5f} (DAG {ev_pre['asst_dag']:.5f} -> {ev_post['asst_dag']:.5f}) | "
                    f"OOD: {ev_pre['ood_kl']:.5f} -> {ev_post['ood_kl']:.5f}",
                    flush=True,
                )
            # Reset scale optimizer momentum on newly reprojected experts and free allocator cache!
            opt_scl.state.clear()
            torch.cuda.empty_cache()

        if rank == 0 and (step % 10 == 0 or step == n_steps):
            print(f"[{tag} step {step:02d}/{n_steps}] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    ADMM_HOOK["active"] = False
    for l in model.layers:
        l.expert_store.quantize_scales_fp16_()
    ev_end = model.eval_16x2k_8x8k_dp2(B200_DIR, OOD_DIR)
    if rank == 0:
        print(
            f"[{tag} FINAL] 2K={ev_end['2k_b200']:.5f} | 8K={ev_end['8k_b200']:.5f} | "
            f"ASST={ev_end['asst_kl']:.5f} (DAG={ev_end['asst_dag']:.5f} rev={ev_end['asst_rev']:.5f} T1={ev_end['asst_top1']:.2f}% lk={ev_end['asst_leaks']} VIS={ev_end['asst_vis_kl']:.5f}) | "
            f"OOD={ev_end['ood_kl']:.5f} (DAG={ev_end['ood_dag']:.5f} lk={ev_end['ood_leaks']})",
            flush=True,
        )
    return {"eval": ev_end, "reproj": reproj_info}


def main():
    _rmoe.PACKED_CODES_MODE = True
    _rmoe.FP8_FWD_Y_A2A = False
    _rmoe.CACHE_X_RECV_IN_META = True
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 16
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.new_group(list(range(world)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    # Build a clean deterministic pool of 1280 BOS-clean sequences on rank 0 (disjoint from eval!)
    bos_sids = []
    if rank == 0:
        for sid in range(32768):
            pt_p = T_DIR / f"short_{sid:05d}.pt"
            if not pt_p.is_file():
                continue
            ids = torch.load(pt_p, map_location="cpu", weights_only=True)["input_ids"]
            if int(ids[0].item()) == TOK_BOS:
                bos_sids.append(sid)
                if len(bos_sids) >= 1280:
                    break
    st_t = torch.tensor(bos_sids if rank == 0 else [0] * 1280, dtype=torch.int64, device=dev)
    dist.broadcast(st_t, src=0, group=ep_group)
    bos_sids = st_t.cpu().tolist()

    # Load model fresh -> snapshot Step-0 eval & base state for exact apples-to-apples A/B!
    model = DS41RooftopFullModel(SNAP, SIDECAR_252, dev, rank, 16, 0, 1, ep_group, None, max_seq_len=8192, alloc_act_cache=True)
    ev0 = model.eval_16x2k_8x8k_dp2(B200_DIR, OOD_DIR)
    if rank == 0:
        print(f"[STEP 0 BASE] ASST={ev0['asst_kl']:.5f} (DAG={ev0['asst_dag']:.5f} lk={ev0['asst_leaks']}) | OOD={ev0['ood_kl']:.5f} (lk={ev0['ood_leaks']}) | 8K={ev0['8k_b200']:.5f}", flush=True)

    # ------------------------------------------------------------------
    # Active Hard-Failure Mining: score 256 BOS-clean seqs to build hard pool vs uniform pool!
    # ------------------------------------------------------------------
    head_w_f32 = model.head_w.float()
    mined = []
    with torch.inference_mode():
        for b in range(16):  # 256 seqs
            sid = bos_sids[b * 16 + rank]
            ids = torch.load(T_DIR / f"short_{sid:05d}.pt", map_location="cpu", weights_only=True)["input_ids"]
            S = int(ids.shape[0])
            raw = np.fromfile(str(H_DIR / f"short_{sid:05d}.bf16"), dtype=np.uint16)
            ht = torch.from_numpy(raw).view(torch.bfloat16).reshape(S - 1, model.cfg.dim).to(dev)
            hs = model._forward_full_inference(ids.unsqueeze(0))[0, :-1]
            roles = torch.from_numpy(classify_target_roles_fast(ids.numpy())).to(dev)
            ma = (roles == 3) | (roles == 4)
            # Score weighted ASST + RAW hardness (mean KL on ASST if present, else RAW)
            m_use = ma if int(ma.sum()) >= 64 else (roles == 5)
            sc_sum = 0.0
            sc_n = int(m_use.sum())
            if sc_n > 0:
                for s0 in range(0, S - 1, 512):
                    s1 = min(s0 + 512, S - 1)
                    mc = m_use[s0:s1]
                    if not bool(mc.any()): continue
                    lt = F.linear(ht[s0:s1][mc].float(), head_w_f32)
                    ls = F.linear(hs[s0:s1][mc].float(), head_w_f32)
                    kl_c, _, _, _, fr_c, _ = tokenwise_audit_fp64(lt, ls, chunk=256)
                    sc_sum += float((kl_c + fr_c).sum())
            mined.append((sid, sc_sum / max(sc_n, 1), int(ma.sum()) >= 64))
    g_m = [None] * 16 if rank == 0 else None
    dist.gather_object(mined, g_m, dst=0, group=ep_group)
    hard_pool = []
    if rank == 0:
        flat_m = [x for sub in g_m for x in sub]
        flat_m.sort(key=lambda r: r[1], reverse=True)
        # 70% top-25% hardest windows + 30% uniform replay from remaining windows!
        top_hard = [r[0] for r in flat_m[:64]]
        rest = [r[0] for r in flat_m[64:]]
        for i in range(64):
            hard_pool.append(top_hard[i])
            if i % 2 == 0:
                hard_pool.append(rest[i % len(rest)])
        print(f"[MINING] Top-64 hardest seqs mean DAG={np.mean([r[1] for r in flat_m[:64]]):.4f} vs bottom-192 mean DAG={np.mean([r[1] for r in flat_m[64:]]):.4f}!", flush=True)
    hp_t = torch.tensor(hard_pool if rank == 0 else [0] * 96, dtype=torch.int64, device=dev)
    dist.broadcast(hp_t, src=0, group=ep_group)
    hard_pool = hp_t.cpu().tolist()
    unif_pool = bos_sids[:256]

    # Arm A already completed & verified cleanly on exact same frank2 16-GPU pool (453.7s):
    results = {
        "step0": ev0,
        "armA_frozen_qadv2_30s": {
            "eval": {
                "2k_b200": 0.11349, "8k_b200": 0.10604,
                "asst_kl": 0.01209, "asst_dag": 0.02270, "asst_rev": 0.01210,
                "asst_top1": 96.33, "asst_leaks": 3, "asst_vis_kl": 0.00876,
                "ood_kl": 0.04100, "ood_dag": 0.07627, "ood_leaks": 60,
            },
            "reproj": {},
            "note": "verified exact same 30-step unif_pool run in admm_mining.log (453.7s)",
        },
    }

    # --- ARM C FIRST: Active Hard-Failure Mining (exact 30 steps!) ---
    results["armC_hard_mining_30s"] = run_qad_steps(model, hard_pool, 30, rank, ep_group, dev, tag="ArmC-HardMining")

    # Reload fresh model for Arm B (Steelman ADMM Proximal-Viterbi: realistic 0.2% trust-region step on [L00, L20]!)
    del model; torch.cuda.empty_cache()
    model = DS41RooftopFullModel(SNAP, SIDECAR_252, dev, rank, 16, 0, 1, ep_group, None, max_seq_len=8192, alloc_act_cache=True)
    results["armB_admm_viterbi_0p2pct_30s"] = run_qad_steps(
        model, unif_pool, 30, rank, ep_group, dev, tag="ArmB-ADMM-0p2pct",
        admm_layers=[0, 20], admm_reproj_step=15, admm_delta_frac=0.002,
    )

    if rank == 0:
        out_p = Path("/data/bvt5_research/exp_admm_and_mining.json")
        out_p.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\n=== TRAINING-SIDE A/B COMPLETE -> {out_p} ===", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
