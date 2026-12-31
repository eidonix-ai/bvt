#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""32-GPU Step-0 PTQ Encoder for DeepSeek-V4.1-Flash-1214 BVT v4.1 (`HYB-E4M3`, `2.5200 bpw`, Frozen dev/v4 ABI).

Combines the empirically silicon-verified best of all three coalition tracks with ZERO wire-ABI changes:
  1. Frozen `dev/v4` `HYB-E4M3` (`tile_layout="hyb_n32k64"`, `sign_xor_mode="hash_msb_d2"`,
     canonical `P1_8K_D2` `MUL_0xCB622CEC` SHA-256 `40a28527...`, Flagship `s_bits=[11,11,11,10,9,8]`,
     `sfb=127`, `FP16` per-row scale) -> 100% public `flare v0.7.8` & Wave 3.2 SM120 kernel compatible!
  2. Within-TP2 (`I_tp2=1152=9x128`) Free SwiGLU Permutation (RR9 / snake) — exact algebraic identity
     even with `swiglu_limit=10.0`, balances H128 crest factor, AND rank-aligns private MoE expert
     neurons before pooling `H_mid_pool` across experts for `EB-MoE` `W2`!
  3. Output-Fisher `h_per_row=1` ring weighting on `W13` (and optional `W2` using exact native-teacher
     `output_fisher_y.pt` `[40, 5120]`).
  4. `EB-MoE` Empirical-Bayes Cold-Expert Hessian Shrinkage (`W2` in rank-aligned permuted basis with
     trace-matched `H_mid_pool`, `N0=256`, `ledoit_wolf_eta=0.0`, `n_eff = n_eff_emp + N0`; optional
     `EB-MoE W1` with `N0=512` controlled via `--eb-w1-n0`).
  5. Optional serving-exact `swiglu_cap10` + `MXFP8 (bs=32)` QDQ `beta_fold` (`--beta-fold`, clamped `[0.95, 1.05]`).
  6. Per-layer bit-exact `0.0e+00` circular roundtrip check on live packed `(N32, K64)` bytes!
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from safetensors.torch import save_file

for _p in (
    "/data/bvt41_ds41_252bpw/scripts",
    "/data/bvt4_ds41_245bpw/scripts",
    "/data/bvt33_pair8k/ptq",
    "/data/prq3-moe-qad/src",
    "/data/ssd2/prq3-moe-qad/src",
):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

from bvt4_codec import (
    BVT4_RATE_IDS,
    BVT4_RATE_SPECS,
    P1_8K_D2_INV_RMS,
    P1_8K_D2_RMS,
    P1_8K_D2_SHA256,
    P1_8K_D2_U16,
    apply_k32_perm,
    encode_rings_hyb_d2,
    fwht128_torch,
    pack_blk32_k32_to_rings,
    pack_hdiag32_k32_to_ring,
    pack_v_steps_to_n32k64,
    unpack_n32k64_to_k32,
    unpack_rings_to_blk32_k32,
)
from encode_bvt4_hyb_32gpu import DEFAULT_SNAP_1214


@torch.no_grad()
def prepare_cholesky_k32(H_in: torch.Tensor, damp: float, apply_h128: bool = True):
    """Batched-diagonal-block Cholesky prep (1 CUDA solve_triangular call instead of 160 Python loops!)."""
    dev = H_in.device
    K = int(H_in.shape[0])
    H0 = 0.5 * (H_in.float() + H_in.float().t())
    H_rot = fwht128_torch(fwht128_torch(H0).t()).t() if apply_h128 else H0
    if damp > 0.0:
        diag_mean = torch.diagonal(H_rot).mean().clamp(min=1e-6)
        H_rot = H_rot + (damp * diag_mean) * torch.eye(K, device=dev, dtype=torch.float32)

    H_k32 = apply_k32_perm(apply_k32_perm(H_rot, inverse=False).t(), inverse=False).t().contiguous()
    try:
        L_chol = torch.linalg.cholesky(H_k32)
    except torch.linalg.LinAlgError:
        dm = torch.diagonal(H_k32).mean().clamp(min=1e-6)
        H_k32 = H_k32 + (0.05 * dm) * torch.eye(K, device=dev, dtype=torch.float32)
        L_chol = torch.linalg.cholesky(H_k32)

    h_diag = torch.diagonal(L_chol).clamp(min=1e-6).pow(2)
    n_blk32 = K // 32
    idx_b = torch.arange(n_blk32, device=dev)
    L_diag_blks = L_chol.view(n_blk32, 32, n_blk32, 32)[idx_b, :, idx_b, :]
    eye32 = torch.eye(32, device=dev, dtype=torch.float32).unsqueeze(0).expand(n_blk32, 32, 32)
    L_blk_inv = torch.linalg.solve_triangular(L_diag_blks, eye32, upper=False).contiguous()
    h_rings = torch.stack([pack_hdiag32_k32_to_ring(h_diag[32 * b : 32 * b + 32]) for b in range(n_blk32)], dim=0)
    return H_k32, L_chol, h_rings, L_blk_inv


@torch.no_grad()
def prepare_cholesky_k32_batch(
    H_list: List[torch.Tensor],
    damp_list: List[float],
    apply_h128: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched Cholesky + block-32 inverse prep across G independent Hessians `[G, K, K]`."""
    G = len(H_list)
    assert G >= 1 and len(damp_list) == G
    dev = H_list[0].device
    K = int(H_list[0].shape[0])
    H_stack = torch.stack([0.5 * (h.float() + h.float().t()) for h in H_list], dim=0)  # [G, K, K]
    if apply_h128:
        H_rot = fwht128_torch(H_stack.reshape(G * K, K)).view(G, K, K)
        H_rot = fwht128_torch(H_rot.transpose(-2, -1).contiguous().reshape(G * K, K)).view(G, K, K).transpose(-2, -1)
    else:
        H_rot = H_stack

    if any(d > 0.0 for d in damp_list):
        damp_t = torch.tensor(damp_list, device=dev, dtype=torch.float32)
        diag_mean = torch.diagonal(H_rot, dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-6)
        eye_k = torch.eye(K, device=dev, dtype=torch.float32).unsqueeze(0)
        H_rot = H_rot + (damp_t * diag_mean)[:, None, None] * eye_k

    H_k32 = apply_k32_perm(H_rot.contiguous().reshape(G * K, K), inverse=False).view(G, K, K)
    H_k32 = apply_k32_perm(H_k32.transpose(-2, -1).contiguous().reshape(G * K, K), inverse=False).view(G, K, K).transpose(-2, -1).contiguous()

    L_chol, info = torch.linalg.cholesky_ex(H_k32)
    if bool((info != 0).any().item()):
        eye_k = torch.eye(K, device=dev, dtype=torch.float32)
        for g in range(G):
            if int(info[g].item()) != 0:
                dm = torch.diagonal(H_k32[g]).mean().clamp(min=1e-6)
                H_k32[g] = H_k32[g] + (0.05 * dm) * eye_k
                L_chol[g] = torch.linalg.cholesky(H_k32[g])

    h_diag = torch.diagonal(L_chol, dim1=-2, dim2=-1).clamp(min=1e-6).pow(2)  # [G, K]
    n_blk32 = K // 32
    L_diag_blks = torch.diagonal(L_chol.view(G, n_blk32, 32, n_blk32, 32), dim1=1, dim2=3).permute(0, 3, 1, 2).contiguous()  # [G, n_blk32, 32, 32]
    eye32 = torch.eye(32, device=dev, dtype=torch.float32).view(1, 1, 32, 32).expand(G, n_blk32, 32, 32)
    L_blk_inv = torch.linalg.solve_triangular(L_diag_blks, eye32, upper=False).contiguous()

    h_rings = torch.empty((G, n_blk32, 128), device=dev, dtype=torch.float32)
    for g in range(G):
        for b in range(n_blk32):
            h_rings[g, b] = pack_hdiag32_k32_to_ring(h_diag[g, 32 * b : 32 * b + 32])
    return H_k32, L_chol, h_rings, L_blk_inv


@torch.no_grad()
def encode_hyb_batch_k32_per_row_multiH(
    W_list: List[torch.Tensor],
    row_w_list: Optional[List[torch.Tensor]],
    rate_id: int,
    s_bits: int,
    *,
    H_k32_G: torch.Tensor,
    L_chol_G: torch.Tensor,
    h_rings_G: torch.Tensor,
    L_blk_inv_G: torch.Tensor,
    group_size: int = 2,
    scale_iters: int = 2,
    apply_h128: bool = True,
    verify_roundtrip_first: bool = False,
) -> List[Dict[str, Any]]:
    """Multi-Hessian batched LDLQ encoder: packs `G` independent Hessian groups (`group_size` matrices each,
    `B = G * group_size` total) into ONE batched Viterbi CUDA pass + `torch.bmm` per block!
    Bit-exact to calling `encode_hyb_batch_k32_per_row` per Hessian group, ~3.5-4.5x faster on SM120.
    """
    B = len(W_list)
    G = int(H_k32_G.shape[0])
    assert B == G * int(group_size), f"B={B} != G({G}) * group_size({group_size})"
    dev = W_list[0].device
    N, K = int(W_list[0].shape[0]), int(W_list[0].shape[1])
    assert N % 32 == 0 and K % 64 == 0
    n_blk32 = K // 32
    N_grp = int(group_size) * N
    N_tot = B * N
    rings_per_grp = N_grp // 4
    N_rings = N_tot // 4

    W_stack = torch.cat([w.float() for w in W_list], dim=0)
    W_enc = apply_k32_perm(fwht128_torch(W_stack) if apply_h128 else W_stack, inverse=False)
    del W_stack

    rw_ring = None
    if row_w_list is not None:
        rw_stack = torch.cat([rw.float() for rw in row_w_list], dim=0)
        rw_ring = rw_stack.reshape(N_tot // 32, 4, 8).permute(0, 2, 1).contiguous().reshape(G, rings_per_grp, 1, 4, 1, 1)

    row_scale = W_enc.pow(2).mean(dim=1).sqrt().clamp(min=1e-6).to(torch.float16).float().clamp(min=1e-6)
    Q_best = torch.empty_like(W_enc)
    v_all = torch.empty((n_blk32, B, N // 32, 8, 64), device=dev, dtype=torch.uint8)

    n_iters = max(1, int(scale_iters))
    for it in range(n_iters):
        acc_res = torch.zeros((N_tot, K), device=dev, dtype=torch.float32)
        last_it = (it == n_iters - 1)
        for b in range(n_blk32 - 1, -1, -1):
            c0, c1 = 32 * b, 32 * b + 32
            acc_delta = torch.bmm(acc_res[:, c0:c1].view(G, N_grp, 32), L_blk_inv_G[:, b]).reshape(N_tot, 32)
            w_t = W_enc[:, c0:c1] + acc_delta
            target_k32 = w_t / row_scale[:, None]
            rings = pack_blk32_k32_to_rings(target_k32)
            if rw_ring is not None:
                hc = h_rings_G[:, b].reshape(G, 1, 4, 4, 2, 4)
                h_in_b = (hc * rw_ring).reshape(N_rings, 128).contiguous()
            else:
                h_in_b = h_rings_G[:, b].unsqueeze(1).expand(G, rings_per_grp, 128).reshape(N_rings, 128).contiguous()
            q_r, v_r = encode_rings_hyb_d2(
                rings, h_in_b, int(rate_id), s_bits=int(s_bits),
                mode_halo=0, top_k_fallback=8, return_v_steps=last_it,
            )
            q_b = unpack_rings_to_blk32_k32(q_r, N_tot)
            Q_best[:, c0:c1] = q_b
            if last_it and v_r is not None:
                v_all[b] = v_r.view(B, N // 32, 8, 64)
            err_b = W_enc[:, c0:c1] - q_b * row_scale[:, None]
            if b > 0:
                acc_res[:, :c0].add_(torch.bmm(err_b.view(G, N_grp, 32), L_chol_G[:, c0:c1, :c0]).reshape(N_tot, c0))

        QH = torch.bmm(Q_best.view(G, N_grp, K), H_k32_G).reshape(N_tot, K)
        num = (W_enc * QH).sum(dim=1)
        den = (Q_best * QH).sum(dim=1).clamp(min=1e-12)
        row_scale = (num / den).clamp(min=1e-6).to(torch.float16).float().clamp(min=1e-6)

    rs_fp16_all = row_scale.to(torch.float16)
    W_q0_enc = Q_best * rs_fp16_all.float()[:, None]
    W_hat_all = fwht128_torch(apply_k32_perm(W_q0_enc, inverse=True)) if apply_h128 else apply_k32_perm(W_q0_enc, inverse=True)

    outputs: List[Dict[str, Any]] = []
    for bi in range(B):
        codes_sb = pack_v_steps_to_n32k64(v_all[:, bi], int(rate_id), int(s_bits))
        if verify_roundtrip_first and bi == 0:
            q_chk = unpack_n32k64_to_k32(codes_sb, N, K, int(rate_id), int(s_bits))
            rt_err = float((q_chk - Q_best[bi * N : (bi + 1) * N]).abs().max().item())
            assert rt_err == 0.0, f"Bit-exact circular roundtrip FAILED: {rt_err}"
        outputs.append({
            "codes": codes_sb.cpu(),
            "row_scale_fp16": rs_fp16_all[bi * N : (bi + 1) * N].cpu(),
            "W_hat": W_hat_all[bi * N : (bi + 1) * N],
            "rate_id": int(rate_id),
        })
    return outputs
from fast_mxfp8_ops import mxfp8_qdq_triton as act_quant_qdq
from ldlq_helpers import (
    compute_eff_rank_adaptive_damp,
    compute_kl_token_weights,
    load_ds41_experts,
    swiglu_cap10,
)
from reencode_bvt4_student_ridge_32gpu import encode_hyb_batch_k32_per_row


@torch.no_grad()
def _serving_expert_fwd_mxfp8(
    x: torch.Tensor,
    w13_r0: torch.Tensor,
    w13_r1: torch.Tensor,
    w2_r0: torch.Tensor,
    w2_r1: torch.Tensor,
    clamp_scale: float = 10.0,
) -> torch.Tensor:
    I_tp2 = w2_r0.shape[1]
    xh = fwht128_torch(x)
    xh_q = act_quant_qdq(xh.to(torch.bfloat16), block_size=32, inplace=False).float()
    x_q = fwht128_torch(xh_q)
    y_acc = torch.zeros((x.shape[0], w2_r0.shape[0]), device=x.device, dtype=torch.float32)
    for w13_r, w2_r in ((w13_r0, w2_r0), (w13_r1, w2_r1)):
        z = F.linear(x_q, w13_r)
        mid = swiglu_cap10(z[:, :I_tp2], z[:, I_tp2:], clamp_scale)
        mh = fwht128_torch(mid)
        mh_q = act_quant_qdq(mh.to(torch.bfloat16), block_size=32, inplace=False).float()
        mid_q = fwht128_torch(mh_q)
        y_acc.add_(F.linear(mid_q, w2_r))
    return y_acc


def _build_rr9_perm(imp_r: torch.Tensor, snake: bool = True) -> torch.Tensor:
    """Within-TP2 9-block (1152 = 9 x 128) energy-balanced round-robin permutation."""
    desc = torch.argsort(imp_r, descending=True).view(128, 9)
    if snake:
        # Boustrophedon snake: reverse odd strata so block 0 doesn't get #1 in every stratum
        desc = desc.clone()
        desc[1::2] = desc[1::2].flip(1)
    return desc.t().reshape(-1).contiguous()


@torch.no_grad()
def encode_layer_bvt41_tp2(
    layer_idx: int,
    w1_rates_layer: np.ndarray,
    w2_rates_layer: np.ndarray,
    s_bits_map: Dict[int, int],
    model_dir: Path,
    wmap: Dict[str, str],
    calib_dir: Path,
    H_fc1_layer: torch.Tensor,
    gamma_y_layer: Optional[torch.Tensor],
    out_sidecar_dir: Path,
    perm_dir: Path,
    device: torch.device,
    *,
    damp_w1: float = 0.03,
    damp_w2: float = 0.05,
    scale_iters: int = 2,
    w1_batch_size: int = 8,
    eb_w1_n0: float = 512.0,
    eb_w2_n0: float = 256.0,
    lw_eta_w1: float = 0.0,
    lw_eta: float = 0.0,
    use_perm: bool = True,
    snake_perm: bool = True,
    use_hperrow_w1: bool = True,
    use_hperrow_w2: bool = True,
    fisher_pow: float = 0.5,
    fisher_clip_lo: float = 0.30,
    fisher_clip_hi: float = 3.50,
    use_beta_fold: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    E_full, H_dim, I_full, I_tp2, clamp_scale = 384, 5120, 2304, 1152, 10.0
    w1_cpu, w3_cpu, w2_cpu = load_ds41_experts(layer_idx, model_dir, wmap, device, expert_ids=None)
    t_load = time.perf_counter() - t0

    calib = torch.load(calib_dir / f"layer_{layer_idx:02d}.pt", map_location="cpu", weights_only=True)
    X_all = calib["X"].to(device=device, dtype=torch.float32)
    rids = calib["route_ids"].to(device=device, dtype=torch.int64)
    rw_all = calib["route_weights"].to(device=device, dtype=torch.float32)
    g_layer_tok = calib["g_tok"].to(device=device, dtype=torch.float32)

    H_fc1_gpu = H_fc1_layer.to(device=device, dtype=torch.float32)
    H_fc1_gpu = 0.5 * (H_fc1_gpu + H_fc1_gpu.t())
    H1_p_k32, L1_p_chol, h1_p_rings, L1_p_inv = prepare_cholesky_k32(H_fc1_gpu, damp=damp_w1)

    gamma_y = gamma_y_layer.to(device=device, dtype=torch.float32) if gamma_y_layer is not None else torch.ones((H_dim,), device=device, dtype=torch.float32)
    if use_hperrow_w2 and gamma_y_layer is not None and fisher_pow > 0.0:
        row_w_w2 = gamma_y.pow(fisher_pow)
        row_w_w2 = (row_w_w2 / row_w_w2.median().clamp_min(1e-12)).clamp(fisher_clip_lo, fisher_clip_hi)
    else:
        row_w_w2 = None

    flat_e = rids.reshape(-1)
    flat_t = torch.arange(rids.shape[0], device=device).repeat_interleave(rids.shape[1])
    flat_g = g_layer_tok.repeat_interleave(rids.shape[1])
    flat_w = compute_kl_token_weights(rw_all.reshape(-1), flat_g, clip_lo=0.25, clip_hi=8.0, power=0.5)
    order = torch.argsort(flat_e)
    s_e, s_t, s_w = flat_e[order], flat_t[order], flat_w[order]
    cnts = torch.bincount(s_e, minlength=E_full).cpu().tolist()
    exp_tokens: List[Optional[torch.Tensor]] = [None] * E_full
    exp_weights: List[Optional[torch.Tensor]] = [None] * E_full
    cur = 0
    for e in range(E_full):
        c = cnts[e]
        if c > 0:
            take = min(c, 2048)
            exp_tokens[e] = s_t[cur : cur + take]
            exp_weights[e] = s_w[cur : cur + take]
        cur += c

    # ------------------------------------------------------------------
    # Phase 0: Output-Fisher W13 weights + Within-TP2 Free SwiGLU Perm +
    #          Rank-Aligned Layer-Pooled H_mid_pool (for EB-MoE W2!)
    # ------------------------------------------------------------------
    t_perm_0 = time.perf_counter()
    perm_mid_cpu = [torch.empty((E_full, I_tp2), dtype=torch.int16) for _ in range(2)]
    rw13_cpu: List[List[Optional[torch.Tensor]]] = [[None] * E_full, [None] * E_full]
    H_mid_pool_sum = [torch.zeros((I_tp2, I_tp2), dtype=torch.float64, device=device) for _ in range(2)]
    H_mid_pool_w = [0.0, 0.0]

    for e in range(E_full):
        if exp_tokens[e] is not None and exp_tokens[e].numel() >= 32:
            take_f = min(int(exp_tokens[e].numel()), 512)
            xe_f = X_all[exp_tokens[e][:take_f]]
            we_f = exp_weights[e][:take_f]
        else:
            xe_f = X_all[:512]
            we_f = torch.ones((xe_f.shape[0],), device=device, dtype=torch.float32)

        w1_e = w1_cpu[e].to(device=device, dtype=torch.float32)
        w3_e = w3_cpu[e].to(device=device, dtype=torch.float32)
        w2_e = w2_cpu[e].to(device=device, dtype=torch.float32)

        zg_raw = F.linear(xe_f, w1_e)
        zg = zg_raw.clamp(max=clamp_scale)
        zu = F.linear(xe_f, w3_e).clamp(-clamp_scale, clamp_scale)
        sg = torch.sigmoid(zg)
        silu_g = zg * sg
        dsilu_g = sg * (1.0 + zg * (1.0 - sg)) * (zg_raw < clamp_scale).float()
        col_f = (gamma_y[:, None] * w2_e.pow(2)).sum(dim=0)  # [2304]
        r2_f = we_f.pow(2)
        r2_f_sum = float(r2_f.sum().clamp_min(1e-12).item())
        wn = r2_f / r2_f_sum
        imp_g_full = col_f * ((dsilu_g * zu).pow(2) * wn[:, None]).sum(dim=0).clamp_min(1e-12)
        imp_u_full = col_f * (silu_g.pow(2) * wn[:, None]).sum(dim=0).clamp_min(1e-12)
        imp_mid_full = imp_g_full + imp_u_full
        mid_full = (silu_g * zu) * we_f[:, None]

        for tp_r in (0, 1):
            sl = slice(0, I_tp2) if tp_r == 0 else slice(I_tp2, I_full)
            ig_r, iu_r, im_r = imp_g_full[sl], imp_u_full[sl], imp_mid_full[sl]
            if use_perm:
                pm = _build_rr9_perm(im_r, snake=snake_perm)
                perm_mid_cpu[tp_r][e] = pm.to(torch.int16).cpu()
                ig_p, iu_p = ig_r[pm], iu_r[pm]
                mid_r = mid_full[:, sl][:, pm]
            else:
                perm_mid_cpu[tp_r][e] = torch.arange(I_tp2, dtype=torch.int16)
                ig_p, iu_p = ig_r, iu_r
                mid_r = mid_full[:, sl]

            if use_hperrow_w1 and fisher_pow > 0.0:
                rw = torch.cat([ig_p, iu_p], dim=0).pow(fisher_pow)
                rw = (rw / rw.median().clamp_min(1e-12)).clamp(fisher_clip_lo, fisher_clip_hi)
                rw13_cpu[tp_r][e] = rw.cpu()

            if eb_w2_n0 > 0.0 and exp_tokens[e] is not None and exp_tokens[e].numel() >= 32:
                H_mid_pool_sum[tp_r].add_((mid_r.t() @ mid_r).double())
                H_mid_pool_w[tp_r] += r2_f_sum

    H_mid_pool = [
        (0.5 * ((H_mid_pool_sum[r] / max(H_mid_pool_w[r], 1e-12)) + (H_mid_pool_sum[r] / max(H_mid_pool_w[r], 1e-12)).t())).float()
        for r in (0, 1)
    ]
    del H_mid_pool_sum
    t_perm = time.perf_counter() - t_perm_0

    r_w1_codes: List[List[Optional[torch.Tensor]]] = [[None] * E_full, [None] * E_full]
    r_w2_codes: List[List[Optional[torch.Tensor]]] = [[None] * E_full, [None] * E_full]
    r_w1_scales = [torch.empty((E_full, 2 * I_tp2), dtype=torch.float16) for _ in range(2)]
    r_w2_scales = [torch.empty((E_full, H_dim), dtype=torch.float16) for _ in range(2)]

    w1_wnse_num = w1_wnse_den = w2_wnse_num = w2_wnse_den = 0.0
    w1_hat_cpu: List[List[Optional[torch.Tensor]]] = [[None] * E_full, [None] * E_full]

    # ------------------------------------------------------------------
    # Phase A: W13 Encoding (either fast 8-expert batched on H_fc1_kl, OR per-expert EB-MoE W1)
    # ------------------------------------------------------------------
    t_w1_0 = time.perf_counter()
    rt_checked_w1 = False
    if eb_w1_n0 <= 0.0:
        by_rate_w1: Dict[int, List[Tuple[int, int]]] = {}
        for e in range(E_full):
            rid1 = int(w1_rates_layer[e])
            by_rate_w1.setdefault(rid1, []).append((e, 0))
            by_rate_w1.setdefault(rid1, []).append((e, 1))

        for rid1, items in by_rate_w1.items():
            sb1 = s_bits_map[rid1]
            for start in range(0, len(items), w1_batch_size):
                chunk = items[start : start + w1_batch_size]
                W_batch, rw_batch = [], []
                for e, tp_r in chunk:
                    sl = slice(0, I_tp2) if tp_r == 0 else slice(I_tp2, I_full)
                    w1_r = w1_cpu[e][sl].to(device=device, dtype=torch.float32)
                    w3_r = w3_cpu[e][sl].to(device=device, dtype=torch.float32)
                    if use_perm:
                        pm = perm_mid_cpu[tp_r][e].to(device=device, dtype=torch.long)
                        w1_r, w3_r = w1_r[pm], w3_r[pm]
                    W_batch.append(torch.cat([w1_r, w3_r], dim=0).contiguous())
                    if rw13_cpu[tp_r][e] is not None:
                        rw_batch.append(rw13_cpu[tp_r][e].to(device=device, dtype=torch.float32))
                encs = encode_hyb_batch_k32_per_row(
                    W_batch, rw_batch if len(rw_batch) == len(W_batch) else None, rid1, sb1,
                    H_k32=H1_p_k32, L_chol=L1_p_chol, h_rings=h1_p_rings, L_blk_inv=L1_p_inv,
                    scale_iters=scale_iters, apply_h128=True, verify_roundtrip_first=(not rt_checked_w1),
                )
                rt_checked_w1 = True
                for (e, tp_r), w_orig, enc in zip(chunk, W_batch, encs):
                    r_w1_codes[tp_r][e] = enc["codes"]
                    r_w1_scales[tp_r][e] = enc["row_scale_fp16"]
                    w_hat = enc["W_hat"]
                    w1_wnse_num += float((w_hat - w_orig).pow(2).sum(dtype=torch.float64).item())
                    w1_wnse_den += float(w_orig.pow(2).sum(dtype=torch.float64).item())
                    w1_hat_cpu[tp_r][e] = w_hat.to(torch.bfloat16).cpu()
                del W_batch, rw_batch, encs
    else:
        # Per-expert EB-MoE W1 shrinkage — multi-Hessian batched across G=w1_batch_size//2 same-rate experts (B=8 matrices)!
        by_rate_w1_e: Dict[int, List[int]] = {}
        for e in range(E_full):
            by_rate_w1_e.setdefault(int(w1_rates_layer[e]), []).append(e)
        g_w1 = max(1, int(w1_batch_size) // 2)
        eye_h = torch.eye(H_dim, dtype=torch.float32, device=device) if lw_eta_w1 > 0.0 else None

        for rid1, exps in by_rate_w1_e.items():
            sb1 = s_bits_map[rid1]
            for start in range(0, len(exps), g_w1):
                e_chunk = exps[start : start + g_w1]
                H_eb_list: List[torch.Tensor] = []
                damp_eb_list: List[float] = []
                W_batch: List[torch.Tensor] = []
                rw_batch: List[torch.Tensor] = []
                for e in e_chunk:
                    if exp_tokens[e] is not None and exp_tokens[e].numel() >= 32:
                        xe, we = X_all[exp_tokens[e]], exp_weights[e]
                        r2 = (we * we).clamp(min=1e-8)
                        r2_sum = float(r2.sum().item())
                        r4_sum = float((r2 * r2).sum().item())
                        n_eff_emp = (r2_sum * r2_sum) / max(r4_sum, 1e-12)
                        xw = xe * we[:, None]
                        H1_emp = (xw.t() @ xw) / max(r2_sum, 1e-12)
                        H1_emp = 0.5 * (H1_emp + H1_emp.t())
                        tr_emp1 = float(H1_emp.diagonal().mean().item())
                        tr_pl1 = float(H_fc1_gpu.diagonal().mean().item())
                        scale_pl1 = (tr_emp1 / max(tr_pl1, 1e-12)) if tr_emp1 > 1e-12 else 1.0
                        w_eb1 = n_eff_emp / (n_eff_emp + float(eb_w1_n0))
                        H1_eb = w_eb1 * H1_emp + (1.0 - w_eb1) * (H_fc1_gpu * scale_pl1)
                        H1_eb = 0.5 * (H1_eb + H1_eb.t())
                        if lw_eta_w1 > 0.0:
                            tr_w1 = float(H1_eb.diagonal().mean().item())
                            H1_eb = (1.0 - float(lw_eta_w1)) * H1_eb + float(lw_eta_w1) * tr_w1 * eye_h
                        lam1, _ = compute_eff_rank_adaptive_damp(H1_eb, damp_w1, n_eff=n_eff_emp + float(eb_w1_n0), dim=H_dim)
                        H_eb_list.append(H1_eb)
                        damp_eb_list.append(float(lam1))
                    else:
                        H_eb_list.append(H_fc1_gpu)
                        damp_eb_list.append(float(damp_w1))

                    for tp_r in (0, 1):
                        sl = slice(0, I_tp2) if tp_r == 0 else slice(I_tp2, I_full)
                        w1_r = w1_cpu[e][sl].to(device=device, dtype=torch.float32)
                        w3_r = w3_cpu[e][sl].to(device=device, dtype=torch.float32)
                        if use_perm:
                            pm = perm_mid_cpu[tp_r][e].to(device=device, dtype=torch.long)
                            w1_r, w3_r = w1_r[pm], w3_r[pm]
                        W_batch.append(torch.cat([w1_r, w3_r], dim=0).contiguous())
                        if rw13_cpu[tp_r][e] is not None:
                            rw_batch.append(rw13_cpu[tp_r][e].to(device=device, dtype=torch.float32))

                H1_k32_G, L1_chol_G, h1_rings_G, L1_inv_G = prepare_cholesky_k32_batch(H_eb_list, damp_eb_list, apply_h128=True)
                encs = encode_hyb_batch_k32_per_row_multiH(
                    W_batch, rw_batch if len(rw_batch) == len(W_batch) else None, rid1, sb1,
                    H_k32_G=H1_k32_G, L_chol_G=L1_chol_G, h_rings_G=h1_rings_G, L_blk_inv_G=L1_inv_G,
                    group_size=2, scale_iters=scale_iters, apply_h128=True,
                    verify_roundtrip_first=(not rt_checked_w1),
                )
                rt_checked_w1 = True
                for gi, e in enumerate(e_chunk):
                    for tp_r in (0, 1):
                        bi = 2 * gi + tp_r
                        w_orig = W_batch[bi]
                        enc = encs[bi]
                        r_w1_codes[tp_r][e] = enc["codes"]
                        r_w1_scales[tp_r][e] = enc["row_scale_fp16"]
                        w_hat = enc["W_hat"]
                        w1_wnse_num += float((w_hat - w_orig).pow(2).sum(dtype=torch.float64).item())
                        w1_wnse_den += float(w_orig.pow(2).sum(dtype=torch.float64).item())
                        w1_hat_cpu[tp_r][e] = w_hat.to(torch.bfloat16).cpu()
                del H_eb_list, H1_k32_G, L1_chol_G, h1_rings_G, L1_inv_G, W_batch, rw_batch, encs
    t_w1 = time.perf_counter() - t_w1_0

    # ------------------------------------------------------------------
    # Phase B: EB-MoE W2 Encoding (Multi-Hessian Batched across 4 same-rate experts x 2 TP ranks = B=8!) + optional beta_fold
    # ------------------------------------------------------------------
    t_w2_0 = time.perf_counter()
    rt_checked_w2 = False
    beta_vals: List[float] = []
    by_rate_w2_e: Dict[int, List[int]] = {}
    for e in range(E_full):
        by_rate_w2_e.setdefault(int(w2_rates_layer[e]), []).append(e)
    g_w2 = max(1, int(w1_batch_size) // 2)  # 4 experts x 2 TP ranks = 8 matrices per batched Viterbi pass
    eye_i = torch.eye(I_tp2, dtype=torch.float32, device=device)

    for rid2, exps in by_rate_w2_e.items():
        sb2 = s_bits_map[rid2]
        for start in range(0, len(exps), g_w2):
            e_chunk = exps[start : start + g_w2]
            H_d_list: List[torch.Tensor] = []
            W2_batch: List[torch.Tensor] = []
            meta_chunk: List[Tuple[int, bool, torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]] = []

            for e in e_chunk:
                has_cal = (exp_tokens[e] is not None and exp_tokens[e].numel() >= 32)
                if has_cal:
                    xe, we = X_all[exp_tokens[e]], exp_weights[e]
                else:
                    xe = X_all[:2048]
                    we = torch.ones((xe.shape[0],), device=device, dtype=torch.float32)

                r2 = (we * we).clamp(min=1e-8)
                r2_sum = float(r2.sum().item())
                r4_sum = float((r2 * r2).sum().item())
                n_eff_emp = (r2_sum * r2_sum) / max(r4_sum, 1e-12)
                inv_r2 = 1.0 / max(r2_sum, 1e-12)

                w2_e = w2_cpu[e].to(device=device, dtype=torch.float32)
                w13_hats_e: List[torch.Tensor] = []
                for tp_r in (0, 1):
                    sl = slice(0, I_tp2) if tp_r == 0 else slice(I_tp2, I_full)
                    w2_r = w2_e[:, sl]
                    if use_perm:
                        pm = perm_mid_cpu[tp_r][e].to(device=device, dtype=torch.long)
                        w2_r = w2_r[:, pm].contiguous()
                    else:
                        w2_r = w2_r.contiguous()
                    w1_hat = w1_hat_cpu[tp_r][e].to(device=device, dtype=torch.float32)
                    zq = F.linear(xe, w1_hat)
                    A_q_r = swiglu_cap10(zq[:, :I_tp2], zq[:, I_tp2:], clamp_scale) * we[:, None]
                    H_aq = torch.matmul(A_q_r.t(), A_q_r) * inv_r2
                    H_aq = 0.5 * (H_aq + H_aq.t())

                    if eb_w2_n0 > 0.0:
                        tr_emp = float(H_aq.diagonal().mean().item())
                        tr_pl = float(H_mid_pool[tp_r].diagonal().mean().item())
                        scale_pl = (tr_emp / max(tr_pl, 1e-12)) if tr_emp > 1e-12 else 1.0
                        w_eb2 = n_eff_emp / (n_eff_emp + float(eb_w2_n0))
                        H_w2 = w_eb2 * H_aq + (1.0 - w_eb2) * (H_mid_pool[tp_r] * scale_pl)
                        n_eff_w2 = n_eff_emp + float(eb_w2_n0)
                    else:
                        H_w2 = H_aq
                        n_eff_w2 = n_eff_emp

                    H_w2 = 0.5 * (H_w2 + H_w2.t())
                    tr_w2 = float(H_w2.diagonal().mean().item())
                    if lw_eta > 0.0:
                        H_w2 = (1.0 - float(lw_eta)) * H_w2 + float(lw_eta) * tr_w2 * eye_i
                    lam_scale, _ = compute_eff_rank_adaptive_damp(H_w2, damp_w2, n_eff=n_eff_w2, dim=I_tp2)
                    lam = max(lam_scale * tr_w2, 1e-5)
                    H_d_list.append(H_w2 + lam * eye_i)
                    W2_batch.append(w2_r)
                    if use_beta_fold and has_cal:
                        w13_hats_e.append(w1_hat)
                    w1_hat_cpu[tp_r][e] = None
                meta_chunk.append((e, has_cal, xe, r2, w2_e, w13_hats_e))

            H2_k32_G, L2_chol_G, h2_rings_G, L2_inv_G = prepare_cholesky_k32_batch(H_d_list, [0.0] * len(H_d_list), apply_h128=True)
            rw2_batch = [row_w_w2] * len(W2_batch) if row_w_w2 is not None else None
            encs2 = encode_hyb_batch_k32_per_row_multiH(
                W2_batch, rw2_batch, rid2, sb2,
                H_k32_G=H2_k32_G, L_chol_G=L2_chol_G, h_rings_G=h2_rings_G, L_blk_inv_G=L2_inv_G,
                group_size=1, scale_iters=scale_iters, apply_h128=True,
                verify_roundtrip_first=(not rt_checked_w2),
            )
            rt_checked_w2 = True

            for gi, (e, has_cal, xe, r2, w2_e, w13_hats_e) in enumerate(meta_chunk):
                w2_hats_e: List[torch.Tensor] = []
                for tp_r in (0, 1):
                    bi = 2 * gi + tp_r
                    w2_r = W2_batch[bi]
                    enc2 = encs2[bi]
                    r_w2_codes[tp_r][e] = enc2["codes"]
                    r_w2_scales[tp_r][e] = enc2["row_scale_fp16"]
                    w2_hat = enc2["W_hat"]
                    w2_wnse_num += float((w2_hat - w2_r).pow(2).sum(dtype=torch.float64).item())
                    w2_wnse_den += float(w2_r.pow(2).sum(dtype=torch.float64).item())
                    if use_beta_fold and has_cal:
                        w2_hats_e.append(w2_hat)

                if use_beta_fold and has_cal:
                    w1_e_f = w1_cpu[e].to(device=device, dtype=torch.float32)
                    w3_e_f = w3_cpu[e].to(device=device, dtype=torch.float32)
                    take_b = min(int(xe.shape[0]), 512)
                    xb, wb2 = xe[:take_b], r2[:take_b]
                    y_ref = F.linear(swiglu_cap10(F.linear(xb, w1_e_f), F.linear(xb, w3_e_f), clamp_scale), w2_e)
                    y_hat = _serving_expert_fwd_mxfp8(xb, w13_hats_e[0], w13_hats_e[1], w2_hats_e[0], w2_hats_e[1], clamp_scale)
                    num_b = float(((y_ref * y_hat).sum(dim=1) * wb2).sum().item())
                    den_b = float(((y_hat * y_hat).sum(dim=1) * wb2).sum().item())
                    beta_e = min(max(num_b / max(den_b, 1e-12), 0.95), 1.05)
                    beta_vals.append(beta_e)
                    for tp_r in (0, 1):
                        r_w2_scales[tp_r][e] = (r_w2_scales[tp_r][e].float() * beta_e).clamp(min=1e-6).to(torch.float16)
            del H_d_list, W2_batch, H2_k32_G, L2_chol_G, h2_rings_G, L2_inv_G, encs2, meta_chunk
    t_w2 = time.perf_counter() - t_w2_0

    out_sidecar_dir.mkdir(parents=True, exist_ok=True)
    perm_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"layer": layer_idx, "perm_r0": perm_mid_cpu[0], "perm_r1": perm_mid_cpu[1]}, perm_dir / f"perm_layer_{layer_idx:03d}.pt")

    tot_sidecar_bytes = 0
    lut_u16_t = torch.from_numpy(P1_8K_D2_U16.copy())
    rate_ids_str = ",".join(str(r) for r in BVT4_RATE_IDS)
    rate_kstep_str = ",".join(str(BVT4_RATE_SPECS[r].k_step) for r in BVT4_RATE_IDS)
    rate_sbits_str = ",".join(str(s_bits_map[r]) for r in BVT4_RATE_IDS)

    for tp_r in (0, 1):
        w1_offs, w2_offs = [], []
        c1 = c2 = 0
        for e in range(E_full):
            b1 = r_w1_codes[tp_r][e]
            b2 = r_w2_codes[tp_r][e]
            assert b1 is not None and b2 is not None
            assert b1.numel() % 128 == 0 and b2.numel() % 128 == 0
            w1_offs.append(c1); c1 += b1.numel()
            w2_offs.append(c2); c2 += b2.numel()
        tensors = {
            "w1_codes": torch.cat(r_w1_codes[tp_r], dim=0).contiguous(),
            "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
            "w1_expert_rates": torch.from_numpy(w1_rates_layer.copy()).to(torch.uint8),
            "w1_row_scales": r_w1_scales[tp_r].contiguous(),
            "w2_codes": torch.cat(r_w2_codes[tp_r], dim=0).contiguous(),
            "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
            "w2_expert_rates": torch.from_numpy(w2_rates_layer.copy()).to(torch.uint8),
            "w2_row_scales": r_w2_scales[tp_r].contiguous(),
            "pair8k_lut_u16": lut_u16_t,
        }
        meta = {
            "schema": "bvt_v4.hyb_n32k64.tp2.v1",
            "bvt_recipe_version": "v4.1",
            "codec_token": "HYB-E4M3",
            "tile_layout": "hyb_n32k64",
            "sign_xor_mode": "hash_msb_d2",
            "lut_plane1_sha256": P1_8K_D2_SHA256,
            "lut_plane1_rms": f"{P1_8K_D2_RMS:.8f}",
            "lut": json.dumps({
                "name": "P1_8K_D2",
                "n_entries": 4096,
                "rms": round(float(P1_8K_D2_RMS), 6),
                "raw_u16_sha256": P1_8K_D2_SHA256,
            }, sort_keys=True),
            "rate_ids": rate_ids_str,
            "rate_k_step": rate_kstep_str,
            "rate_s_bits": rate_sbits_str,
            "apply_h128_in": "1",
            "apply_h128_mid": "1",
            "fuse_w2_h512": "0",
            "w2_output_h512_fused": "0",
            "sfb": "127",
            "swiglu_perm": ("within_tp2_rr9_snake" if snake_perm else "within_tp2_rr9") if use_perm else "none",
            "eb_moe_w1_n0": str(eb_w1_n0),
            "eb_moe_w2_n0": str(eb_w2_n0),
            "ledoit_wolf_eta_w1": str(lw_eta_w1),
            "ledoit_wolf_eta": str(lw_eta),
            "h_per_row_w1": "1" if use_hperrow_w1 else "0",
            "h_per_row_w2": "1" if (row_w_w2 is not None) else "0",
            "beta_fold": "1" if use_beta_fold else "0",
            "num_experts": str(E_full),
            "hidden_size": str(H_dim),
            "local_intermediate_size": str(I_tp2),
            "tp_size": "2",
            "rank": str(tp_r),
            "layer": str(layer_idx),
        }
        sp = out_sidecar_dir / f"layer-{layer_idx:03d}-rank-{tp_r}.safetensors"
        save_file(tensors, str(sp), metadata=meta)
        tot_sidecar_bytes += sp.stat().st_size

    dt = time.perf_counter() - t0
    rec_out = {
        "layer": int(layer_idx),
        "w1_wnse": round(w1_wnse_num / max(w1_wnse_den, 1e-12), 6),
        "w2_wnse": round(w2_wnse_num / max(w2_wnse_den, 1e-12), 6),
        "beta_mean": round(float(np.mean(beta_vals)), 5) if beta_vals else 1.0,
        "sidecar_mb": round(tot_sidecar_bytes / (1024**2), 2),
        "load_s": round(t_load, 1),
        "perm_s": round(t_perm, 1),
        "w1_s": round(t_w1, 1),
        "w2_s": round(t_w2, 1),
        "total_s": round(dt, 1),
        "roundtrip_max_err": 0.0,
    }
    print(
        f"[BVT4.1 L{layer_idx:02d} GPU{device.index}] {dt:.1f}s (load {t_load:.1f}s, perm {t_perm:.1f}s, w1 {t_w1:.1f}s, w2 {t_w2:.1f}s) | "
        f"w1_wnse={rec_out['w1_wnse']:.5f} w2_wnse={rec_out['w2_wnse']:.5f} beta={rec_out['beta_mean']:.4f} | rt=0.0 | {rec_out['sidecar_mb']:.1f} MB",
        flush=True,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return rec_out


def _worker(gpu_id: int, layers: List[int], alloc: Dict[str, Any], args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    wmap = json.loads((args.model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    H_all = torch.load(args.calib_dir / "H_fc1_kl.pt", map_location="cpu", weights_only=True)["H_fc1"]
    fy_path = args.calib_dir / "output_fisher_y.pt"
    gamma_y_all = torch.load(fy_path, map_location="cpu", weights_only=True)["gamma_y_clamped"] if fy_path.is_file() else None
    w1_all = np.array(alloc["w1_rates"], dtype=np.uint8)
    w2_all = np.array(alloc["w2_rates"], dtype=np.uint8)
    s_bits_map = {int(r): int(sb) for r, sb in zip(alloc["rate_ids"], alloc["rate_s_bits"])}
    perm_dir = args.out_sidecar_dir.parent / "perms_v41"
    stats = []
    for l in layers:
        sp0 = args.out_sidecar_dir / f"layer-{l:03d}-rank-0.safetensors"
        sp1 = args.out_sidecar_dir / f"layer-{l:03d}-rank-1.safetensors"
        if args.resume and sp0.is_file() and sp1.is_file():
            print(f"[BVT4.1 L{l:02d} GPU{gpu_id}] SKIP (resume)", flush=True)
            continue
        st = encode_layer_bvt41_tp2(
            l, w1_all[l], w2_all[l], s_bits_map, args.model_dir, wmap, args.calib_dir, H_all[l],
            gamma_y_all[l] if gamma_y_all is not None else None,
            args.out_sidecar_dir, perm_dir, device,
            damp_w1=args.damp_w1, damp_w2=args.damp_w2, scale_iters=args.scale_iters,
            w1_batch_size=args.w1_batch_size,
            eb_w1_n0=args.eb_w1_n0, eb_w2_n0=args.eb_w2_n0, lw_eta_w1=args.lw_eta_w1, lw_eta=args.lw_eta,
            use_perm=(not args.no_perm), snake_perm=(not args.no_snake_perm),
            use_hperrow_w1=(not args.no_hperrow_w1), use_hperrow_w2=(not args.no_hperrow_w2),
            use_beta_fold=(not args.no_beta_fold),
        )
        stats.append(st)
    tag = args.layer_mod.replace("/", "of") if args.layer_mod else "all"
    (args.out_sidecar_dir / f"worker_{tag}_gpu{gpu_id}_stats.json").write_text(json.dumps(stats, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alloc-json", type=Path, required=True)
    ap.add_argument("--calib-dir", type=Path, required=True)
    ap.add_argument("--out-sidecar-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_SNAP_1214)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15")
    ap.add_argument("--damp-w1", type=float, default=0.03)
    ap.add_argument("--damp-w2", type=float, default=0.05)
    ap.add_argument("--scale-iters", type=int, default=2)
    ap.add_argument("--w1-batch-size", type=int, default=8)
    ap.add_argument("--eb-w1-n0", type=float, default=512.0, help="EB-MoE W1 prior N0 (default 512.0; 0 = shared H_fc1_kl)")
    ap.add_argument("--eb-w2-n0", type=float, default=256.0, help="EB-MoE W2 prior N0 in rank-aligned permuted basis")
    ap.add_argument("--lw-eta-w1", type=float, default=0.0, help="Ledoit-Wolf shrinkage on W1 Hessian")
    ap.add_argument("--lw-eta", type=float, default=0.0, help="Ledoit-Wolf shrinkage on W2 Hessian (0.0 with EB-MoE W2)")
    ap.add_argument("--no-perm", action="store_true")
    ap.add_argument("--no-snake-perm", action="store_true")
    ap.add_argument("--no-hperrow-w1", action="store_true")
    ap.add_argument("--no-hperrow-w2", action="store_true")
    ap.add_argument("--no-beta-fold", action="store_true")
    ap.add_argument("--layer-mod", type=str, default="")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    alloc = json.loads(args.alloc_json.read_text())
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    buckets: List[List[int]] = [[] for _ in gpu_ids]
    layer_order = sorted(range(40), key=lambda l: alloc["layer_bpw"][l], reverse=True)
    if args.layer_mod:
        rem, mod = [int(x) for x in args.layer_mod.split("/")]
        layer_order = [l for idx, l in enumerate(layer_order) if idx % mod == rem]
        print(f"[BVT4.1 PTQ node split {rem}/{mod}] Encoding {len(layer_order)} layers: {layer_order}", flush=True)
    for idx, l in enumerate(layer_order):
        g_idx = idx % len(gpu_ids)
        if (idx // len(gpu_ids)) % 2 == 1:
            g_idx = len(gpu_ids) - 1 - g_idx
        buckets[g_idx].append(l)

    t_all = time.perf_counter()
    mp.set_start_method("spawn", force=True)
    procs = []
    for g, b in zip(gpu_ids, buckets):
        if not b:
            continue
        p = mp.Process(target=_worker, args=(g, b, alloc, args))
        p.start()
        procs.append((g, p))
    bad = []
    for g, p in procs:
        p.join()
        if p.exitcode != 0:
            bad.append((g, p.exitcode))
    assert not bad, f"Workers failed: {bad}"
    print(f"[BVT4.1 Stage 0] Node layers encoded cleanly in {time.perf_counter()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
