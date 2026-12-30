#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rolling 4-GPU Streaming GLM-5.4 (754B GlmLoop) BVT v4.1 (HYB-E4M3 N32K64 + EB-MoE W1+W2) 3.30bpw Pipeline.

Upgrades the frozen BVT v4 GLM-5.4 encoder with ALL silicon-locked v4.1 wins while keeping
peak local NVMe footprint <= 185 GB (vs. 1.3 TB monolithic Phase 1 banks):
  1. Calibration corpus: EidoCal-PTQ v1.2.0 (`36/36` code langs, balanced Py/Rust/Java/Go/C++/TS,
     `16/16` human langs, native GLM-5.4 chat_template.jinja, exact pad-masking, seq_len=2048).
  2. Frozen BVT v4 HYB-E4M3 `hyb_n32k64` codec (`libbvt4_ultra_encoder_sm120a.so`) + Coupled Vernier
     4.5/5.0 on top hot W2 / L09 slots -> drop-in FLARE 0.7.11 TP=4 DCP=4 MTP-5 compatibility.
  3. Locked v4.1 Allocator:
     - Exact Empirical-Bayes EB-MoE Hessian shrinkage on BOTH W1 (`n0_w1=512`) and W2 (`n0_w2=256`)
       toward each layer's full-rank pooled Hessian (curing cold-expert Wishart noise with zero floor).
     - Sublinear square-root within-layer allocation `rc^0.50` (`c_min = 0.0`) combined with
       loop-aware 106-pass `layer_sensitivity.json` (`target_bpw = 3.30`, `w2_mult = 0.80`).
  4. Rolling 4-layer streaming waves:
     - Prelude L3..L25: capture 4 layers -> 4-GPU parallel encode -> verify -> delete banks (`25.6 GB` peak).
     - Loop L26..L53: Cycle 0 capture (`28 x 6.4 GB = 179 GB`) -> gate_1_0 -> Cycle 1 in 4-layer waves
       merging C0+C1 -> 4-GPU encode -> immediately unlink C0+merged banks (`179 GB -> 0 GB`) -> gate_1_1.
     - Coda L54..L77 + MTP L78: rolling 4-layer waves (`25.6 GB` peak).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import heapq
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

# GLM-5.4 Exact Architecture Constants
H_DIM = 6144
I_FULL = 2048
TP_SIZE = 4
I_LOCAL = I_FULL // TP_SIZE  # 512
NUM_EXPERTS = 256
MAIN_MOE_LAYERS = tuple(range(3, 78))
LOOP_LAYERS = set(range(26, 54))
MTP_LAYER = 78

V4_N01_MSE = {
    0: 0.13745,
    1: 0.06939,
    3: 0.03525,
    5: 0.01775,
    6: 0.00920,
    7: 0.00483,
    12: 0.00259,
    8: 0.00132,
}


def compute_hessian_eff_rank(H: torch.Tensor) -> float:
    hf = H.detach().float()
    tr = float(hf.diagonal().sum().item())
    tr2 = float((hf * hf).sum().item())
    if tr <= 1e-18 or tr2 <= 1e-30:
        return 1.0
    return max(1.0, (tr * tr) / tr2)


@torch.no_grad()
def dequant_mxfp8_tensor(w_fp8: torch.Tensor, sc_u8: torch.Tensor, device: torch.device) -> torch.Tensor:
    w = w_fp8.to(device=device, dtype=torch.float32)
    sc = sc_u8.view(torch.uint8).to(device=device, dtype=torch.int32)
    scale = torch.ldexp(torch.ones_like(sc, dtype=torch.float32), sc - 127)
    r, c = w.shape
    return (w.view(r, c // 32, 32) * scale.unsqueeze(-1)).view(r, c)


@torch.no_grad()
def load_glm54_layer_experts(
    layer: int,
    model_dir: Path,
    wmap: Dict[str, str],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w_gate = torch.empty((NUM_EXPERTS, I_FULL, H_DIM), dtype=torch.bfloat16, device="cpu")
    w_up = torch.empty((NUM_EXPERTS, I_FULL, H_DIM), dtype=torch.bfloat16, device="cpu")
    w_down = torch.empty((NUM_EXPERTS, H_DIM, I_FULL), dtype=torch.bfloat16, device="cpu")
    by_file: Dict[str, List[Tuple[int, str]]] = {}
    for e in range(NUM_EXPERTS):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            kw = f"model.language_model.layers.{layer}.mlp.experts.{e}.{proj}.weight"
            by_file.setdefault(wmap[kw], []).append((e, proj))
    for fname, items in by_file.items():
        with safe_open(str(model_dir / fname), framework="pt", device="cpu") as f:
            keys_in_file = set(f.keys())
            for e, proj in items:
                kw = f"model.language_model.layers.{layer}.mlp.experts.{e}.{proj}.weight"
                ks = f"model.language_model.layers.{layer}.mlp.experts.{e}.{proj}.weight_scale_inv"
                wt = f.get_tensor(kw)
                if ks in keys_in_file:
                    sc = f.get_tensor(ks)
                    w_bf16 = dequant_mxfp8_tensor(wt, sc, device).to(torch.bfloat16).cpu()
                else:
                    w_bf16 = wt.to(torch.bfloat16)
                if proj == "gate_proj":
                    w_gate[e].copy_(w_bf16)
                elif proj == "up_proj":
                    w_up[e].copy_(w_bf16)
                else:
                    w_down[e].copy_(w_bf16)
    return w_gate, w_up, w_down


def solve_global_v4_allocation(
    layers: Sequence[int],
    sens_w1: np.ndarray,
    sens_w2: np.ndarray,
    target_bpw: float,
    v4_code_bpw: Dict[int, float],
    *,
    w2_mult: float = 0.80,
    min_rate_outer: int = 3,
    min_rate_loop: int = 5,
    max_vernier_frac: float = 0.06,
    allow_w1_vernier_layers: Tuple[int, ...] = (9,),
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    L, E = sens_w1.shape
    ladder_single = [3, 5, 6, 7]
    ladder_vern = [3, 5, 6, 7, 12, 8]
    w1_idx = np.zeros((L, E), dtype=np.int32)
    w2_idx = np.zeros((L, E), dtype=np.int32)
    for li, lay in enumerate(layers):
        floor_r = min_rate_loop if (lay in LOOP_LAYERS or lay in (8, 9)) else min_rate_outer
        fi = ladder_single.index(floor_r)
        w1_idx[li, :] = fi
        w2_idx[li, :] = fi

    scale_overhead = (2.0 * (16.0 / H_DIM) + 1.0 * (16.0 / I_FULL)) / 3.0
    target_code_bpw = float(target_bpw) - scale_overhead
    budget_units = target_code_bpw * (3.0 * L * E)

    def _rate_of(kind: int, li: int, idx: int) -> int:
        lad = ladder_vern if (kind == 1 or layers[li] in allow_w1_vernier_layers) else ladder_single
        return lad[idx]

    cur_units = 0.0
    for li in range(L):
        for e in range(E):
            cur_units += 2.0 * v4_code_bpw[_rate_of(0, li, w1_idx[li, e])]
            cur_units += 1.0 * v4_code_bpw[_rate_of(1, li, w2_idx[li, e])]

    max_vern_slots = int(round(max_vernier_frac * L * E))
    vern_slots_used = 0
    heap: List[Tuple[float, int, int, int, int, float]] = []

    def push_next(kind: int, li: int, e: int, cur_i: int) -> None:
        lad = ladder_vern if (kind == 1 or layers[li] in allow_w1_vernier_layers) else ladder_single
        if cur_i + 1 >= len(lad):
            return
        r0, r1 = lad[cur_i], lad[cur_i + 1]
        db = (2.0 if kind == 0 else 1.0) * (v4_code_bpw[r1] - v4_code_bpw[r0])
        dmse = V4_N01_MSE[r0] - V4_N01_MSE[r1]
        s_val = float(sens_w1[li, e]) if kind == 0 else float(sens_w2[li, e]) * float(w2_mult)
        gain_per_bit = (s_val * dmse) / max(db, 1e-9)
        heapq.heappush(heap, (-gain_per_bit, kind, li, e, cur_i + 1, db))

    for li in range(L):
        for e in range(E):
            push_next(0, li, e, int(w1_idx[li, e]))
            push_next(1, li, e, int(w2_idx[li, e]))

    while heap and cur_units < budget_units:
        _neg_g, kind, li, e, nxt_i, db = heapq.heappop(heap)
        if cur_units + db > budget_units + 1e-6:
            continue
        lad = ladder_vern if (kind == 1 or layers[li] in allow_w1_vernier_layers) else ladder_single
        r_prev, r_new = lad[nxt_i - 1], lad[nxt_i]
        entering_vern = (r_new in (8, 12)) and (r_prev not in (8, 12))
        if entering_vern and vern_slots_used >= max_vern_slots:
            continue
        if entering_vern:
            vern_slots_used += 1
        if kind == 0:
            w1_idx[li, e] = nxt_i
        else:
            w2_idx[li, e] = nxt_i
        cur_units += db
        push_next(kind, li, e, nxt_i)

    w1_rates = np.zeros((L, E), dtype=np.int32)
    w2_rates = np.zeros((L, E), dtype=np.int32)
    for li in range(L):
        for e in range(E):
            w1_rates[li, e] = _rate_of(0, li, int(w1_idx[li, e]))
            w2_rates[li, e] = _rate_of(1, li, int(w2_idx[li, e]))

    w1_hist = {int(r): int((w1_rates == r).sum()) for r in sorted(set(w1_rates.ravel().tolist()))}
    w2_hist = {int(r): int((w2_rates == r).sum()) for r in sorted(set(w2_rates.ravel().tolist()))}
    w1_bpw = float(np.mean([v4_code_bpw[int(r)] for r in w1_rates.ravel()]))
    w2_bpw = float(np.mean([v4_code_bpw[int(r)] for r in w2_rates.ravel()]))
    eff_bpw = (2.0 * w1_bpw + 1.0 * w2_bpw) / 3.0 + scale_overhead
    vern_layers = [int(layers[li]) for li in range(L) if bool(np.any(np.isin(w1_rates[li], [8, 12])) or np.any(np.isin(w2_rates[li], [8, 12])))]
    return w1_rates, w2_rates, {
        "target_bpw": float(target_bpw),
        "achieved_eff_bpw": round(eff_bpw, 6),
        "w1_mean_code_bpw": round(w1_bpw, 4),
        "w2_mean_code_bpw": round(w2_bpw, 4),
        "vernier_w2_frac": round(float(np.isin(w2_rates, [8, 12]).mean()), 4),
        "vernier_w1_frac": round(float(np.isin(w1_rates, [8, 12]).mean()), 4),
        "vernier_slots_used": vern_slots_used,
        "vernier_layers_count": len(vern_layers),
        "vernier_layers": vern_layers,
        "w1_hist": w1_hist,
        "w2_hist": w2_hist,
    }


def _import_deps(ref_dir: Path) -> Dict[str, Any]:
    sys.path.insert(0, str(ref_dir))
    import capture_glm54_phase1_loop as cap  # type: ignore
    import bvt_v4_codec as codec  # type: ignore
    return {"cap": cap, "codec": codec}


def _finalize_eb_hessian(
    H_emp: torch.Tensor,
    w_emp: float,
    H_pool: torch.Tensor,
    n0_prior: float,
    damp: float,
    compute_eff_rank_fn: Any,
    max_damp: float = 0.50,
) -> torch.Tensor:
    """Empirical-Bayes EB-MoE shrinkage toward full-rank layer-pooled Hessian + adaptive ridge."""
    D = int(H_pool.shape[0])
    lam_eb = float(w_emp) / (float(w_emp) + float(n0_prior)) if (w_emp + n0_prior) > 0.0 else 0.0
    if w_emp > 0.0:
        H = lam_eb * (H_emp / float(w_emp)) + (1.0 - lam_eb) * H_pool
    else:
        H = H_pool.clone()
    H = 0.5 * (H + H.t())
    diag_mean = float(H.diagonal().mean().item())
    if diag_mean <= 0.0 or not math.isfinite(diag_mean):
        return torch.eye(D, device=H_pool.device, dtype=torch.float32)
    eff_rank = compute_eff_rank_fn(H)
    w_eff = float(w_emp) + float(n0_prior)
    denom = max(min(w_eff, float(eff_rank) * 4.0), 1.0)
    lam_r = min(float(damp) * (1.0 + 2.0 * float(D) / denom), float(max_damp))
    H.diagonal().add_(lam_r * diag_mean)
    return H


@torch.no_grad()
def encode_layer_tp4_v41_ebmoe(
    layer: int,
    w1_rates: np.ndarray,
    w2_rates: np.ndarray,
    raw_weights: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    bank_path: Path,
    out_dir: Path,
    ctx: Any,
    lut_p2_np: np.ndarray,
    lut_p2_g: torch.Tensor,
    rms_p2: float,
    deps: Dict[str, Any],
    *,
    rd_weights: Optional[Tuple[float, float]] = None,
    eb_n0_w1: float = 512.0,
    eb_n0_w2: float = 256.0,
    scale_iters: int = 2,
    mode_halo: int = 1,
    chunk_size: int = 4096,
    damp_w1: float = 0.05,
    damp_w2: float = 0.08,
) -> Dict[str, Any]:
    """Encode 1 GLM-5.4 MoE layer with frozen HYB-E4M3 ABI + exact EB-MoE shrinkage on W1 & W2."""
    t0 = time.time()
    codec = deps["codec"]

    device = ctx.device
    w_gate, w_up, w_down = raw_weights
    layer_has_vernier = bool(np.any(np.isin(w1_rates, [8, 12])) or np.any(np.isin(w2_rates, [8, 12])))
    layer_sign_xor = codec.SIGN_XOR_D4 if layer_has_vernier else codec.SIGN_XOR_D2

    bank = torch.load(bank_path, map_location="cpu", weights_only=True)
    X_cpu = bank["X"]
    rids = bank["route_ids"]
    N_all = int(X_cpu.shape[0])
    is_loop = (layer in LOOP_LAYERS) and ("is_loop_merged" in bank or N_all > 750_000)
    half_n = int(bank.get("c0_tokens", N_all // 2)) if is_loop else N_all
    use_reld = (layer == 53) and is_loop and (rd_weights is not None)
    w_c0, w_c1 = rd_weights if use_reld else (1.0, 1.0)

    # 0. Compute exact layer-pooled full-rank input Hessian H_layer_pool_in (once per layer!)
    H_pool_in = torch.zeros((H_DIM, H_DIM), device=device, dtype=torch.float32)
    pool_w_in = 0.0
    for s in range(0, N_all, chunk_size):
        xc = X_cpu[s:s + chunk_size].to(device=device, dtype=torch.float32)
        if use_reld:
            idx_c = torch.arange(s, s + xc.shape[0])
            cw = torch.where(idx_c < half_n, float(w_c0), float(w_c1)).to(device=device, dtype=torch.float32)
            H_pool_in.addmm_(xc.t(), xc * cw[:, None])
            pool_w_in += float(cw.sum().item())
        else:
            H_pool_in.addmm_(xc.t(), xc)
            pool_w_in += float(xc.shape[0])
    H_pool_in.div_(max(pool_w_in, 1.0))
    H_pool_in = 0.5 * (H_pool_in + H_pool_in.t())

    flat_e = rids.reshape(-1).numpy()
    flat_tok = np.repeat(np.arange(N_all, dtype=np.int64), rids.shape[1])
    order = np.argsort(flat_e, kind="mergesort")
    sorted_e = flat_e[order]
    sorted_tok = flat_tok[order]
    bounds = np.searchsorted(sorted_e, np.arange(NUM_EXPERTS + 1))

    tp_w1_codes = [[] for _ in range(TP_SIZE)]
    tp_w1_offs = [[] for _ in range(TP_SIZE)]
    tp_w1_sc = [torch.empty((NUM_EXPERTS, 2 * I_LOCAL), dtype=torch.float16) for _ in range(TP_SIZE)]
    tp_w2_codes = [[] for _ in range(TP_SIZE)]
    tp_w2_offs = [[] for _ in range(TP_SIZE)]
    tp_w2_sc = [torch.empty((NUM_EXPERTS, H_DIM), dtype=torch.float16) for _ in range(TP_SIZE)]
    cur_o1 = [0] * TP_SIZE
    cur_o2 = [0] * TP_SIZE

    H_in_acc = torch.empty((H_DIM, H_DIM), device=device, dtype=torch.float32)
    # Exact EB-MoE W2 pool: store raw H_mid sums [256, 4, 512, 512] in VRAM (~1.07 GB on 96 GB GPU!)
    H_mid_all = torch.zeros((NUM_EXPERTS, TP_SIZE, I_LOCAL, I_LOCAL), device=device, dtype=torch.float32)
    w_tot_all = np.zeros(NUM_EXPERTS, dtype=np.float64)
    H_mid_pool = torch.zeros((TP_SIZE, I_LOCAL, I_LOCAL), device=device, dtype=torch.float32)
    pool_w_mid = 0.0

    # Store quantized W1_hat on CPU BF16 (~19 GB host RAM, we have 491 GB!) for Pass 2 (W2 + beta_e)
    wg_h_bank = torch.empty((NUM_EXPERTS, I_FULL, H_DIM), dtype=torch.bfloat16)
    wu_h_bank = torch.empty((NUM_EXPERTS, I_FULL, H_DIM), dtype=torch.bfloat16)

    w1_nses, w2_nses, betas = [], [], []
    wg_h_cur = torch.empty((I_FULL, H_DIM), device=device, dtype=torch.float32)
    wu_h_cur = torch.empty((I_FULL, H_DIM), device=device, dtype=torch.float32)
    wd_h_cur = torch.empty((H_DIM, I_FULL), device=device, dtype=torch.float32)
    n_n32_g, n_n32_loc = I_FULL // 32, I_LOCAL // 32

    # PASS 1: Encode W13 with EB-MoE W1 shrinkage + accumulate exact Uncoupled H_mid_all + H_mid_pool
    for e in range(NUM_EXPERTS):
        rid1 = int(w1_rates[e])
        tok_e_np = sorted_tok[bounds[e]:bounds[e + 1]]
        n_e = int(tok_e_np.size)
        t_idx = torch.from_numpy(tok_e_np) if n_e > 0 else None

        H_in_acc.zero_()
        w_tot = 0.0
        if n_e > 0:
            for s in range(0, n_e, chunk_size):
                idx_c = t_idx[s:s + chunk_size]
                xc = X_cpu.index_select(0, idx_c).to(device=device, dtype=torch.float32)
                if use_reld:
                    cw = torch.where(idx_c < half_n, float(w_c0), float(w_c1)).to(device=device, dtype=torch.float32)
                    H_in_acc.addmm_(xc.t(), xc * cw[:, None])
                    w_tot += float(cw.sum().item())
                else:
                    H_in_acc.addmm_(xc.t(), xc)
                    w_tot += float(xc.shape[0])
        H_w1_eb = _finalize_eb_hessian(
            H_in_acc, w_tot, H_pool_in, eb_n0_w1, damp_w1, compute_hessian_eff_rank
        )
        ldlq_in = ctx.prep_ldlq(H_w1_eb)

        wg_e = w_gate[e].to(device=device, dtype=torch.float32)
        wu_e = w_up[e].to(device=device, dtype=torch.float32)
        w13_all = torch.cat([wg_e, wu_e], dim=0).contiguous()
        if rid1 in (8, 12):
            enc1 = codec.encode_coupled_vernier_n32k64(
                ctx, w13_all, rid1, ldlq_in, lut_p2_g, rms_p2,
                scale_iters=scale_iters, mode_halo=mode_halo,
            )
        else:
            enc1 = ctx.encode_matrix_n32k64(
                w13_all, rid1, ldlq_prepped=ldlq_in,
                scale_iters=scale_iters, mode_halo=mode_halo,
                sign_xor_mode=layer_sign_xor,
            )
        b1_all = enc1["codes_u8"]
        sc1_all = enc1["row_scale_fp16"]
        wg_h_cur.copy_(enc1["W_hat"][:I_FULL])
        wu_h_cur.copy_(enc1["W_hat"][I_FULL:])
        wg_h_bank[e].copy_(wg_h_cur.to(torch.bfloat16).cpu())
        wu_h_bank[e].copy_(wu_h_cur.to(torch.bfloat16).cpu())
        w1_nses.append(float(((w13_all - enc1["W_hat"]).pow(2).sum() / w13_all.pow(2).sum().clamp(min=1e-12)).item()))

        for r in range(TP_SIZE):
            s0, s1 = r * I_LOCAL, (r + 1) * I_LOCAL
            b_r = np.ascontiguousarray(np.concatenate([
                b1_all[r * n_n32_loc:(r + 1) * n_n32_loc],
                b1_all[n_n32_g + r * n_n32_loc:n_n32_g + (r + 1) * n_n32_loc],
            ], axis=0)).reshape(-1)
            tp_w1_offs[r].append(cur_o1[r])
            tp_w1_codes[r].append(torch.from_numpy(b_r))
            cur_o1[r] += int(b_r.size)
            tp_w1_sc[r][e][:I_LOCAL].copy_(sc1_all[s0:s1])
            tp_w1_sc[r][e][I_LOCAL:].copy_(sc1_all[I_FULL + s0:I_FULL + s1])

        # Accumulate exact Uncoupled H_mid_all[e, r] & global layer pool H_mid_pool[r]
        w_tot_mid = 0.0
        if n_e > 0:
            for s in range(0, n_e, chunk_size):
                idx_c = t_idx[s:s + chunk_size]
                xc = X_cpu.index_select(0, idx_c).to(device=device, dtype=torch.float32)
                mid_q = F.silu(xc @ wg_h_cur.t()) * (xc @ wu_h_cur.t())
                if use_reld:
                    cw = torch.where(idx_c < half_n, float(w_c0), float(w_c1)).to(device=device, dtype=torch.float32)
                    w_tot_mid += float(cw.sum().item())
                    for r in range(TP_SIZE):
                        s0, s1 = r * I_LOCAL, (r + 1) * I_LOCAL
                        mr = mid_q[:, s0:s1]
                        H_mid_all[e, r].addmm_(mr.t(), mr * cw[:, None])
                else:
                    w_tot_mid += float(xc.shape[0])
                    for r in range(TP_SIZE):
                        s0, s1 = r * I_LOCAL, (r + 1) * I_LOCAL
                        mr = mid_q[:, s0:s1]
                        H_mid_all[e, r].addmm_(mr.t(), mr)
            H_mid_pool.add_(H_mid_all[e])
            pool_w_mid += w_tot_mid
        w_tot_all[e] = w_tot_mid

    if pool_w_mid > 0.0:
        H_mid_pool.div_(pool_w_mid)
    else:
        for r in range(TP_SIZE):
            H_mid_pool[r].copy_(torch.eye(I_LOCAL, device=device, dtype=torch.float32))

    # PASS 2: Encode W2 with exact EB-MoE W2 shrinkage (`n0_w2=256`) + 1-scalar beta_e gain fold
    for e in range(NUM_EXPERTS):
        rid2 = int(w2_rates[e])
        wd_e = w_down[e].to(device=device, dtype=torch.float32)
        w_tot_e = float(w_tot_all[e])

        for r in range(TP_SIZE):
            s0, s1 = r * I_LOCAL, (r + 1) * I_LOCAL
            w2_r = wd_e[:, s0:s1].contiguous()
            H_w2_eb = _finalize_eb_hessian(
                H_mid_all[e, r], w_tot_e, H_mid_pool[r], eb_n0_w2, damp_w2, compute_hessian_eff_rank
            )
            ldlq_mid = ctx.prep_ldlq(H_w2_eb)
            if rid2 in (8, 12):
                enc2 = codec.encode_coupled_vernier_n32k64(
                    ctx, w2_r, rid2, ldlq_mid, lut_p2_g, rms_p2,
                    scale_iters=scale_iters, mode_halo=mode_halo,
                )
            else:
                enc2 = ctx.encode_matrix_n32k64(
                    w2_r, rid2, ldlq_prepped=ldlq_mid,
                    scale_iters=scale_iters, mode_halo=mode_halo,
                    sign_xor_mode=layer_sign_xor,
                )
            b2 = np.ascontiguousarray(enc2["codes_u8"]).reshape(-1)
            tp_w2_offs[r].append(cur_o2[r])
            tp_w2_codes[r].append(torch.from_numpy(b2))
            cur_o2[r] += int(b2.size)
            tp_w2_sc[r][e].copy_(enc2["row_scale_fp16"])
            wd_h_cur[:, s0:s1].copy_(enc2["W_hat"])
            if r == 0:
                w2_nses.append(float(((w2_r - enc2["W_hat"]).pow(2).sum() / w2_r.pow(2).sum().clamp(min=1e-12)).item()))

        beta_e = 1.0
        tok_e_np = sorted_tok[bounds[e]:bounds[e + 1]]
        if tok_e_np.size >= 64:
            sub_idx = torch.from_numpy(tok_e_np[: min(tok_e_np.size, 2048)])
            xs = X_cpu.index_select(0, sub_idx).to(device=device, dtype=torch.float32)
            wg_e = w_gate[e].to(device=device, dtype=torch.float32)
            wu_e = w_up[e].to(device=device, dtype=torch.float32)
            wg_h_cur.copy_(wg_h_bank[e].to(device=device, dtype=torch.float32))
            wu_h_cur.copy_(wu_h_bank[e].to(device=device, dtype=torch.float32))
            y_ref = (F.silu(xs @ wg_e.t()) * (xs @ wu_e.t())) @ wd_e.t()
            y_hat = (F.silu(xs @ wg_h_cur.t()) * (xs @ wu_h_cur.t())) @ wd_h_cur.t()
            num = float((y_ref * y_hat).sum().item())
            den = float((y_hat * y_hat).sum().item())
            if den > 1e-12 and math.isfinite(num):
                beta_e = max(0.95, min(1.05, num / den))
                if abs(beta_e - 1.0) > 1e-4:
                    for r in range(TP_SIZE):
                        tp_w2_sc[r][e].copy_((tp_w2_sc[r][e].float() * beta_e).to(torch.float16))
        betas.append(beta_e)

    if layer_has_vernier:
        lut_np = np.concatenate([ctx.luts["p1_4k_d4_u16"], lut_p2_np]).astype(np.uint16)
        lut_p1_sha = codec.SHA256_P1_4K_D4
        lut_p2_sha = codec.SHA256_P2_4K_D4
    else:
        lut_np = ctx.luts["p1_8k_d2_u16"].copy()
        lut_p1_sha = codec.SHA256_P1_8K_D2
        lut_p2_sha = None
    lut_sha = hashlib.sha256(lut_np.tobytes()).hexdigest()
    lut_t = torch.from_numpy(lut_np.view(np.int16).copy()).view(torch.uint16)

    w1_rates_u8 = torch.tensor(w1_rates.tolist(), dtype=torch.uint8)
    w2_rates_u8 = torch.tensor(w2_rates.tolist(), dtype=torch.uint8)
    tot_bytes = 0
    for r in range(TP_SIZE):
        st_tensors = {
            "w1_codes": torch.cat(tp_w1_codes[r]).contiguous(),
            "w1_expert_offsets": torch.tensor(tp_w1_offs[r], dtype=torch.int64),
            "w1_expert_rates": w1_rates_u8,
            "w1_row_scales": tp_w1_sc[r].contiguous(),
            "w2_codes": torch.cat(tp_w2_codes[r]).contiguous(),
            "w2_expert_offsets": torch.tensor(tp_w2_offs[r], dtype=torch.int64),
            "w2_expert_rates": w2_rates_u8,
            "w2_row_scales": tp_w2_sc[r].contiguous(),
            "codebook_lut_u16": lut_t,
        }
        tot_bytes += sum(t.numel() * t.element_size() for t in st_tensors.values())
        st_path = out_dir / f"layer_{layer:02d}_r{r}.safetensors"
        tmp_path = out_dir / f".tmp_layer_{layer:02d}_r{r}.safetensors"
        save_file(st_tensors, str(tmp_path))
        os.replace(tmp_path, st_path)
        meta = {
            "codec": "HYB-E4M3",
            "codec_contract": "bvt_pair_e4m3_v1",
            "format": "bvt_v33_pair8k",
            "codebook": "e4m3_pair8k",
            "tile_layout": codec.TILE_LAYOUT_N32K64,
            "sign_xor_mode": layer_sign_xor,
            "rate_ids": list(codec.RATE_IDS),
            "rate_k_step": [codec.RATE_KSTEP[x] for x in codec.RATE_IDS],
            "rate_s_bits": [codec.RATE_SBITS_FLAGSHIP[x] for x in codec.RATE_IDS],
            "lut_plane1_sha256": lut_p1_sha,
            "lut_plane2_sha256": lut_p2_sha,
            "vernier_delta": 2 if layer_has_vernier else None,
            "eidocal_ptq_version": "1.2.0",
            "bvt_allocator": "v4.1_ebmoe_w1w2_sqrt_rc_cmin0",
            "eb_n0_w1": float(eb_n0_w1),
            "eb_n0_w2": float(eb_n0_w2),
            "gated": True,
            "activation": "silu",
            "clamp_scale": 0.0,
            "apply_h128_in": True,
            "apply_h128_mid": True,
            "w2_output_h512_fused": False,
            "num_experts": NUM_EXPERTS,
            "hidden_in": H_DIM,
            "intermediate": I_LOCAL,
            "tp_degree": TP_SIZE,
            "tp_rank": r,
            "layer": layer,
            "lut": {
                "tensor_name": "codebook_lut_u16",
                "lut_entries": 4096,
                "num_luts": 1,
                "sign_xor_mode": layer_sign_xor,
                "sha256": lut_sha,
            },
        }
        (out_dir / f"layer_{layer:02d}_r{r}.json").write_text(json.dumps(meta, indent=2) + "\n")

    del bank, X_cpu, rids, H_mid_all, wg_h_bank, wu_h_bank
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "layer": layer,
        "is_loop": is_loop,
        "use_reld": use_reld,
        "sign_xor_mode": layer_sign_xor,
        "t_total_s": round(time.time() - t0, 2),
        "mean_w1_nse": round(float(np.mean(w1_nses)), 6),
        "mean_w2_nse": round(float(np.mean(w2_nses)), 6),
        "mean_beta": round(float(np.mean(betas)), 5),
        "shard_total_bytes": tot_bytes,
    }


def _wave_worker(
    gpu_id: int,
    layer: int,
    w1_rates: np.ndarray,
    w2_rates: np.ndarray,
    bank_path: str,
    rd_w: Optional[Tuple[float, float]],
    cfg: Dict[str, Any],
    result_q: Any,
) -> None:
    try:
        torch.cuda.set_device(gpu_id)
        dev = torch.device(f"cuda:{gpu_id}")
        deps = _import_deps(Path(cfg["ref_dir"]))
        model_dir = Path(cfg["model_dir"])
        out_dir = Path(cfg["out_dir"])
        wmap = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        ctx = deps["codec"].BvtV4EncoderContext(dev, so_path=cfg["so_path"], luts_dir=cfg["luts_dir"])
        lut_p2_np, rms_p2, _ = deps["codec"].load_p2_4k_d4_lut(cfg["p2_lut_npy"])
        lut_p2_g = torch.from_numpy(lut_p2_np.view(np.int16)).to(device=dev).view(torch.uint16).contiguous()
        raw_w = load_glm54_layer_experts(layer, model_dir, wmap, dev)
        rec = encode_layer_tp4_v41_ebmoe(
            layer, w1_rates, w2_rates, raw_w, Path(bank_path), out_dir,
            ctx, lut_p2_np, lut_p2_g, rms_p2, deps,
            rd_weights=rd_w,
            eb_n0_w1=cfg["eb_n0_w1"],
            eb_n0_w2=cfg["eb_n0_w2"],
            scale_iters=cfg["scale_iters"],
            mode_halo=cfg["mode_halo"],
        )
        print(
            f"[GPU {gpu_id}] L{layer:02d} ({'LOOP' if rec['is_loop'] else 'OUT '}/"
            f"{'VERN' if rec['sign_xor_mode']==deps['codec'].SIGN_XOR_D4 else 'D2  '}): "
            f"{rec['t_total_s']:5.1f}s | w1={rec['mean_w1_nse']:.5f} w2={rec['mean_w2_nse']:.5f} beta={rec['mean_beta']:.4f}",
            flush=True,
        )
        # Hard fail-fast sanity gate: abort immediately if any layer produces anomalous NSE/beta
        if not (
            0.0 < rec["mean_w1_nse"] < 0.04
            and 0.0 < rec["mean_w2_nse"] < 0.04
            and 0.94 <= rec["mean_beta"] <= 1.06
        ):
            raise RuntimeError(
                f"FAIL-FAST GATE TRIGGERED on L{layer:02d}: "
                f"w1_nse={rec['mean_w1_nse']:.6f}, w2_nse={rec['mean_w2_nse']:.6f}, "
                f"beta={rec['mean_beta']:.4f}"
            )
        result_q.put(rec)
    except Exception as exc:
        result_q.put({"layer": layer, "error": f"{exc}\n{traceback.format_exc()}"})


def _run_wave_encode(
    wave_items: List[Tuple[int, Path]],
    w1_all: np.ndarray,
    w2_all: np.ndarray,
    layer_to_idx: Dict[int, int],
    rd_map: Dict[int, Tuple[float, float]],
    gpus: List[int],
    cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Encode up to len(gpus) layers in parallel, verify outputs, and immediately delete temp banks!"""
    if not wave_items:
        return []
    mp_ctx = mp.get_context("spawn")
    q = mp_ctx.Queue()
    procs = []
    for gi, (lay, bpath) in enumerate(wave_items):
        li = layer_to_idx[lay]
        p = mp_ctx.Process(
            target=_wave_worker,
            args=(gpus[gi], lay, w1_all[li], w2_all[li], str(bpath), rd_map.get(lay), cfg, q),
        )
        p.start()
        procs.append(p)
    recs = []
    for _ in wave_items:
        r = q.get()
        if "error" in r:
            for p in procs:
                p.terminate()
            raise RuntimeError(f"Wave encode failed on L{r.get('layer')}: {r['error']}")
        recs.append(r)
    for p in procs:
        p.join()
    # Delete temporary layer banks immediately after all 4 TP shards exist!
    out_dir = Path(cfg["out_dir"])
    for lay, bpath in wave_items:
        for r in range(4):
            assert (out_dir / f"layer_{lay:02d}_r{r}.safetensors").is_file()
        if bpath.is_file():
            bpath.unlink()
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--tokens-pt", type=Path, required=True)
    ap.add_argument("--sens-json", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--freeze-dir", type=Path, default=Path("/home/agent/bvt_v4_freeze"))
    ap.add_argument("--ref-dir", type=Path, required=True)
    ap.add_argument("--target-bpw", type=float, default=3.30)
    ap.add_argument("--route-exp", type=float, default=0.50, help="Locked v4.1 sqrt(rc) law (c_min=0)")
    ap.add_argument("--layer-sens-power", type=float, default=0.50)
    ap.add_argument("--w2-mult", type=float, default=0.80)
    ap.add_argument("--max-vernier-frac", type=float, default=0.06)
    ap.add_argument("--eb-n0-w1", type=float, default=512.0)
    ap.add_argument("--eb-n0-w2", type=float, default=256.0)
    ap.add_argument("--batch-seqs", type=int, default=8)
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--resume", action="store_true", default=True)
    args = ap.parse_args()

    deps = _import_deps(args.ref_dir)
    cap = deps["cap"]
    codec = deps["codec"]
    v4_code_bpw = {**codec.RATE_CODE_BPW, 12: 4.5, 8: 5.0}

    gpus = [int(g) for g in args.gpus.split(",")]
    cap_dev = torch.device(f"cuda:{gpus[0]}")
    out_dir = args.work_dir / "shards_tp4"
    tmp_banks = args.work_dir / "rolling_banks"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_banks.mkdir(parents=True, exist_ok=True)

    reader = cap.ShardReader(args.model_dir)
    tok_obj = torch.load(args.tokens_pt, map_location="cpu", weights_only=False)
    input_ids = tok_obj["input_ids"].long()
    N_seq, T = input_ids.shape
    rl = tok_obj["real_token_lengths"][:N_seq].long().clamp(min=0, max=T)
    valid_mask_cpu = torch.arange(T).unsqueeze(0) < rl.unsqueeze(1)
    active_tok = int(valid_mask_cpu.sum().item())
    cos, sin = cap.build_interleaved_rope(T, cap_dev)
    print(f"=== GLM-5.4 v4.1 STREAMING 3.30BPW: N_seq={N_seq}, T={T}, active_tok={active_tok:,} ===", flush=True)

    # Phase 1a: Fast routing count capture (0 GB bank disk!) if not already cached
    rc_cache_path = args.work_dir / "route_counts_v12.json"
    if rc_cache_path.is_file():
        cached_rc = json.loads(rc_cache_path.read_text())
        print(f"Loaded cached EidoCal v1.2.0 route_counts from {rc_cache_path}", flush=True)
    else:
        print("=== PHASE 1a: Lightweight EidoCal v1.2.0 route_counts pass (0 GB disk) ===", flush=True)
        t_rc = time.time()
        emb_w = reader.load_tensor("model.language_model.embed_tokens.weight", torch.device("cpu"), torch.bfloat16)
        H_rc = F.embedding(input_ids, emb_w).contiguous()
        del emb_w
        gc.collect()
        rc_acc: Dict[int, np.ndarray] = {L: np.zeros(cap.NUM_EXPERTS, dtype=np.int64) for L in MAIN_MOE_LAYERS}

        def _add_rc(layer: int, bank: Optional[Dict[str, torch.Tensor]]) -> None:
            if bank is not None and layer in rc_acc:
                cnt = torch.bincount(bank["route_ids"].reshape(-1), minlength=cap.NUM_EXPERTS).numpy()
                rc_acc[layer] += cnt

        for L in range(0, cap.LOOP_START):
            H_rc, bk = cap.run_physical_layer(reader, L, H_rc, cos, sin, cap_dev, batch_seqs=args.batch_seqs, valid_mask_cpu=valid_mask_cpu)
            _add_rc(L, bk)
            del bk
        x_in0 = H_rc.clone()
        kv_a: Dict[int, List] = {}
        for L in range(cap.LOOP_START, cap.LOOP_END):
            kvl: List = []
            H_rc, bk = cap.run_physical_layer(reader, L, H_rc, cos, sin, cap_dev, batch_seqs=args.batch_seqs, save_kv_out=kvl, valid_mask_cpu=valid_mask_cpu)
            kv_a[L] = kvl
            _add_rc(L, bk)
            del bk
        gw0 = reader.load_tensor("loop_region_gate_1_0.weight", cap_dev)
        gb0 = reader.load_tensor("loop_region_gate_1_0.bias", cap_dev)
        for b0 in range(0, N_seq, args.batch_seqs):
            b1 = min(N_seq, b0 + args.batch_seqs)
            H_rc[b0:b1] = cap.apply_loop_gate(x_in0[b0:b1].to(cap_dev), H_rc[b0:b1].to(cap_dev), gw0, gb0).cpu()
        del x_in0, gw0, gb0
        x_in1 = H_rc.clone()
        for L in range(cap.LOOP_START, cap.LOOP_END):
            H_rc, bk = cap.run_physical_layer(reader, L, H_rc, cos, sin, cap_dev, batch_seqs=args.batch_seqs, bank_a_kv_list=kv_a.pop(L), valid_mask_cpu=valid_mask_cpu)
            _add_rc(L, bk)
            del bk
        gw1 = reader.load_tensor("loop_region_gate_1_1.weight", cap_dev)
        gb1 = reader.load_tensor("loop_region_gate_1_1.bias", cap_dev)
        for b0 in range(0, N_seq, args.batch_seqs):
            b1 = min(N_seq, b0 + args.batch_seqs)
            H_rc[b0:b1] = cap.apply_loop_gate(x_in1[b0:b1].to(cap_dev), H_rc[b0:b1].to(cap_dev), gw1, gb1).cpu()
        del x_in1, gw1, gb1
        for L in range(cap.LOOP_END, cap.NUM_LAYERS):
            H_rc, bk = cap.run_physical_layer(reader, L, H_rc, cos, sin, cap_dev, batch_seqs=args.batch_seqs, valid_mask_cpu=valid_mask_cpu)
            _add_rc(L, bk)
            del bk
        del H_rc
        gc.collect()
        cached_rc = {str(L): rc_acc[L].tolist() for L in MAIN_MOE_LAYERS}
        rc_cache_path.write_text(json.dumps(cached_rc))
        print(f"=== PHASE 1a COMPLETE in {(time.time()-t_rc)/60:.1f} min -> {rc_cache_path} ===", flush=True)

    # Solve locked v4.1 global 3.30 bpw allocation (sqrt(rc), c_min=0!)
    sens_d = json.loads(args.sens_json.read_text())
    raw_lw = np.array([float(sens_d["layers"][str(lay)]["weight"]) for lay in MAIN_MOE_LAYERS], dtype=np.float64)
    rd_map: Dict[int, Tuple[float, float]] = {}
    for lay in LOOP_LAYERS:
        pp = sens_d["layers"][str(lay)].get("per_pass", {})
        if "loop_c0" in pp and "loop_c1" in pp:
            rd_map[lay] = (float(pp["loop_c0"]["rel_delta"]), float(pp["loop_c1"]["rel_delta"]))

    rc_mat = np.stack([np.asarray(cached_rc[str(lay)], dtype=np.float64) for lay in MAIN_MOE_LAYERS], axis=0)
    rc_norm = rc_mat / np.maximum(rc_mat.mean(axis=1, keepdims=True), 1.0)
    lw = np.power(np.maximum(raw_lw, 1e-6), float(args.layer_sens_power))
    lw = lw / lw.mean()
    # Zero artificial c_min floor: pure sqrt(rc_norm) (`route_exp = 0.50`)!
    sens = lw[:, None] * np.power(np.maximum(rc_norm, 0.0), float(args.route_exp))

    w1_main, w2_main, alloc_info = solve_global_v4_allocation(
        MAIN_MOE_LAYERS, sens, sens, args.target_bpw, v4_code_bpw,
        w2_mult=args.w2_mult, max_vernier_frac=args.max_vernier_frac,
    )
    print("=== GLM-5.4 BVT v4.1 (HYB-E4M3 + EB-MoE W1+W2 + sqrt(rc) c_min=0) 3.30BPW ALLOCATION ===", flush=True)
    print(json.dumps(alloc_info, indent=2), flush=True)

    all_layers = list(MAIN_MOE_LAYERS) + [MTP_LAYER]
    w1_all = np.concatenate([w1_main, np.full((1, NUM_EXPERTS), 3, dtype=np.int32)], axis=0)
    w2_all = np.concatenate([w2_main, np.full((1, NUM_EXPERTS), 3, dtype=np.int32)], axis=0)
    layer_to_idx = {lay: i for i, lay in enumerate(all_layers)}
    (out_dir / "alloc_summary.json").write_text(json.dumps({
        "alloc_info": alloc_info,
        "route_exp": args.route_exp,
        "eb_n0_w1": args.eb_n0_w1,
        "eb_n0_w2": args.eb_n0_w2,
        "per_layer_w1_bpw": {str(lay): round(float(np.mean([v4_code_bpw[int(r)] for r in w1_all[i]])), 4) for i, lay in enumerate(all_layers)},
        "per_layer_w2_bpw": {str(lay): round(float(np.mean([v4_code_bpw[int(r)] for r in w2_all[i]])), 4) for i, lay in enumerate(all_layers)},
    }, indent=2) + "\n")

    cfg = {
        "model_dir": str(args.model_dir),
        "out_dir": str(out_dir),
        "freeze_dir": str(args.freeze_dir),
        "ref_dir": str(args.ref_dir),
        "so_path": str(args.freeze_dir / "libbvt4_ultra_encoder_sm120a.so"),
        "luts_dir": str(args.freeze_dir / "encoder_4989ee3/experiments/bvt4_abi_v1/luts"),
        "p2_lut_npy": str(args.freeze_dir / "canonical_p2_4k_d4_u16.npy"),
        "eb_n0_w1": args.eb_n0_w1,
        "eb_n0_w2": args.eb_n0_w2,
        "scale_iters": 2,
        "mode_halo": 1,
    }

    def _is_done(lay: int) -> bool:
        return args.resume and all((out_dir / f"layer_{lay:02d}_r{r}.safetensors").is_file() for r in range(4))

    # PHASE 1b + PHASE 2: Fused Rolling 4-GPU Streaming Capture + Encode
    print("=== PHASE 1b+2: Fused Rolling 4-GPU Streaming Capture + Encode ===", flush=True)
    t_enc = time.time()
    all_recs: List[Dict[str, Any]] = []
    emb_w = reader.load_tensor("model.language_model.embed_tokens.weight", torch.device("cpu"), torch.bfloat16)
    H_cpu = F.embedding(input_ids, emb_w).contiguous()
    H_next_emb = F.embedding(torch.roll(input_ids, shifts=-1, dims=1), emb_w).contiguous()
    del emb_w
    gc.collect()

    wave: List[Tuple[int, Path]] = []

    def _flush_wave() -> None:
        nonlocal wave
        if not wave:
            return
        torch.cuda.empty_cache()
        all_recs.extend(_run_wave_encode(wave, w1_all, w2_all, layer_to_idx, rd_map, gpus, cfg))
        wave = []

    # 1. Prelude L0..L25
    for L in range(0, cap.LOOP_START):
        need = (L >= cap.FIRST_MOE) and (not _is_done(L))
        H_cpu, bk = cap.run_physical_layer(reader, L, H_cpu, cos, sin, cap_dev, batch_seqs=args.batch_seqs, collect_moe_bank=need, valid_mask_cpu=valid_mask_cpu)
        if need and bk is not None:
            bp = tmp_banks / f"layer_{L:02d}.pt"
            torch.save(bk, bp)
            del bk
            wave.append((L, bp))
            if len(wave) >= len(gpus):
                _flush_wave()
    _flush_wave()

    # 2. Loop Cycle 0 (L26..L53)
    x_loop_in0 = H_cpu.clone()
    bank_a_kv: Dict[int, List] = {}
    for L in range(cap.LOOP_START, cap.LOOP_END):
        need = not _is_done(L)
        kvl: List = []
        H_cpu, bk_c0 = cap.run_physical_layer(reader, L, H_cpu, cos, sin, cap_dev, batch_seqs=args.batch_seqs, save_kv_out=kvl, collect_moe_bank=need, valid_mask_cpu=valid_mask_cpu)
        bank_a_kv[L] = kvl
        if need and bk_c0 is not None:
            torch.save(bk_c0, tmp_banks / f"layer_{L:02d}_c0.pt")
            del bk_c0
    gw0 = reader.load_tensor("loop_region_gate_1_0.weight", cap_dev)
    gb0 = reader.load_tensor("loop_region_gate_1_0.bias", cap_dev)
    for b0 in range(0, N_seq, args.batch_seqs):
        b1 = min(N_seq, b0 + args.batch_seqs)
        H_cpu[b0:b1] = cap.apply_loop_gate(x_loop_in0[b0:b1].to(cap_dev), H_cpu[b0:b1].to(cap_dev), gw0, gb0).cpu()
    del x_loop_in0, gw0, gb0

    # 3. Loop Cycle 1 (L26..L53) -> merge C0+C1 -> rolling 4-GPU waves -> immediate unlink!
    x_loop_in1 = H_cpu.clone()
    for L in range(cap.LOOP_START, cap.LOOP_END):
        need = not _is_done(L)
        H_cpu, bk_c1 = cap.run_physical_layer(reader, L, H_cpu, cos, sin, cap_dev, batch_seqs=args.batch_seqs, bank_a_kv_list=bank_a_kv.pop(L), collect_moe_bank=need, valid_mask_cpu=valid_mask_cpu)
        if need and bk_c1 is not None:
            c0_p = tmp_banks / f"layer_{L:02d}_c0.pt"
            bk_c0 = torch.load(c0_p, map_location="cpu", weights_only=True)
            merged = {
                "X": torch.cat([bk_c0["X"], bk_c1["X"]], dim=0),
                "route_ids": torch.cat([bk_c0["route_ids"], bk_c1["route_ids"]], dim=0),
                "route_weights": torch.cat([bk_c0["route_weights"], bk_c1["route_weights"]], dim=0),
                "is_loop_merged": True,
                "c0_tokens": int(bk_c0["X"].shape[0]),
            }
            bp = tmp_banks / f"layer_{L:02d}.pt"
            torch.save(merged, bp)
            c0_p.unlink()
            del bk_c0, bk_c1, merged
            wave.append((L, bp))
            if len(wave) >= len(gpus):
                _flush_wave()
    _flush_wave()

    gw1 = reader.load_tensor("loop_region_gate_1_1.weight", cap_dev)
    gb1 = reader.load_tensor("loop_region_gate_1_1.bias", cap_dev)
    for b0 in range(0, N_seq, args.batch_seqs):
        b1 = min(N_seq, b0 + args.batch_seqs)
        H_cpu[b0:b1] = cap.apply_loop_gate(x_loop_in1[b0:b1].to(cap_dev), H_cpu[b0:b1].to(cap_dev), gw1, gb1).cpu()
    del x_loop_in1, gw1, gb1

    # 4. Coda L54..L77
    for L in range(cap.LOOP_END, cap.NUM_LAYERS):
        need = not _is_done(L)
        H_cpu, bk = cap.run_physical_layer(reader, L, H_cpu, cos, sin, cap_dev, batch_seqs=args.batch_seqs, collect_moe_bank=need, valid_mask_cpu=valid_mask_cpu)
        if need and bk is not None:
            bp = tmp_banks / f"layer_{L:02d}.pt"
            torch.save(bk, bp)
            del bk
            wave.append((L, bp))
            if len(wave) >= len(gpus):
                _flush_wave()
    _flush_wave()

    # 5. MTP Layer 78
    if not _is_done(78):
        enorm = reader.load_tensor("model.language_model.layers.78.enorm.weight", cap_dev, torch.bfloat16)
        hnorm = reader.load_tensor("model.language_model.layers.78.hnorm.weight", cap_dev, torch.bfloat16)
        eh_proj = reader.load_linear_bf16("model.language_model.layers.78.eh_proj", cap_dev)
        H_mtp = torch.empty_like(H_cpu)
        for b0 in range(0, N_seq, args.batch_seqs):
            b1 = min(N_seq, b0 + args.batch_seqs)
            en = cap.rms_norm(H_next_emb[b0:b1].to(cap_dev), enorm)
            hn = cap.rms_norm(H_cpu[b0:b1].to(cap_dev), hnorm)
            H_mtp[b0:b1] = F.linear(torch.cat([en, hn], dim=-1), eh_proj).cpu()
        del enorm, hnorm, eh_proj, H_next_emb
        _, bk78 = cap.run_physical_layer(reader, 78, H_mtp, cos, sin, cap_dev, batch_seqs=args.batch_seqs, collect_moe_bank=True)
        bp78 = tmp_banks / "layer_78.pt"
        torch.save(bk78, bp78)
        del bk78, H_mtp
        wave.append((78, bp78))
        _flush_wave()

    elapsed = time.time() - t_enc
    (out_dir / "encode_summary.json").write_text(json.dumps({
        "elapsed_s": round(elapsed, 2),
        "alloc_info": alloc_info,
        "layers": sorted(all_recs, key=lambda x: x["layer"]),
    }, indent=2) + "\n")
    print(f"=== GLM-5.4 BVT v4.1 (HYB-E4M3 + EB-MoE W1+W2 + EidoCal v1.2.0) 3.30BPW COMPLETE in {elapsed/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
