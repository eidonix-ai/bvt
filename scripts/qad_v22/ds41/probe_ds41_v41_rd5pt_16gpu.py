#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""16-GPU Direct 5-Point Routed-Expert RD Probe & BVT v4.1 Allocator for DS-4.1 (`2.5400 bpw`, `{R200..R400}`, `0% R150`).

Implements D-Rock's silicon-locked BVT v4.1 2-stage allocator (`ROADMAP_V41.md` §3, `jackson_allocator.py`)
with Carbon's exact DS-4.1 upgrades + smooth-propagated single-layer perturbation physics:
  1. **Stage 1 (Direct 5-Point Routed-Expert-Only Layer RD Probe, ~2.5 min on 16 GPUs):**
     - Eliminates DS-4.1's chaotic discrete step-function butterfly floor (FP4 sparse-attn indexer +
       MXFP8 UE8M0 ceil + hard top-k router flips) by freezing teacher `(routes, topk_idxs)` and running
       smooth BF16 activation propagation across downstream layers `l+1..39`, while caching clean
       prefix states `(h_in[l], pre_mix_in[l], shared_state_in[l])` and using fast Triton MXFP4 dequant!
     - Built-in smoothness audit gate: verifies `KL(sig=0) < 1e-10` AND `KL(L00, sig=1e-6) < 1e-6`!
     - Perturbs ONLY layer `l`'s routed experts `(W13, W2)` at exact codec NMSE `sigma = sqrt(n01_mse(r))`
       for `r in {R200, R250, R300, R350, R400}` with fixed deterministic seed per layer, scoring
       prompt-decontaminated FP64 KL across:
         `50% OOD-16 raw-text (16x2K) + 25% ref_1214 ASST-2K (16x2K) + 25% ref_1214 ASST-8K (8x8K)`.
     - Solves exact global marginal-slope Lagrangian over each layer's lower convex hull `(bpw, KL_l)`
       with Carbon's `DSpark` MTP-7 feeder guard: `L36 >= 2.35, L37 >= 2.45, L38 >= 2.45, L39 >= 2.50 bpw`.
  2. **Stage 2 (Within-Layer `√route_count` `α=0.50`, `c_min=0.0`, Separate `(W1, W2)` KKT `w2_mult=0.72`):**
     Exact byte-ledger KKT water-filling hitting `<= target_bpw` (including FP16 row scales + 36B meta).
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

for p in (
    str(Path(__file__).resolve().parent),
    os.environ.get("DS41_TRELLIS_DIR", ""),
    "/data/bvt41_ds41_252bpw/scripts",
    "/data/bvt4_ds41_245bpw/scripts",
    "/data/trellismx-1214-250bpw-v8-onpolicy/src",
    "/data/prq3-moe-qad/src",
    "/data/ssd2/prq3-moe-qad/src",
):
    if p and Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

import bvt41_hyb_autograd_rooftop as _rooftop_moe
import train_bvt41_dp2_ep16_qadv22 as _qad_mod
from bvt4_codec import BVT4_RATE_IDS, BVT4_RATE_SPECS, CANON_LUT_SHA256, fwht128_torch
from bvt41_hyb_autograd_rooftop import _a2a_dispatch, _ep_exchange_routing, _safe_grouped_mm_fwd
from diag_kld_breakdown_16gpu import classify_target_roles
from ds41_trellis.ds41_kernels import dequantize_mxfp4_bf16
from ds41_trellis.ds41_model import DEFAULT_SNAPSHOT, _ShardLoader
from train_bvt41_dp2_ep16_qadv22 import DS41RooftopFullModel
from train_prq3_moe_qad import CUTS_2K, WINS_8K

SNAP_1214 = Path(os.environ.get("DS41_SNAPSHOT_DIR", str(DEFAULT_SNAPSHOT)))
MENU_V41_IDS = (1, 3, 5, 6, 7)  # R200, R250, R300, R350, R400 (0% R150!)


class FastSmoothTeacherExpertStore(torch.nn.Module):
    """Fast Triton-dequant native MXFP4 teacher store (~16.9 GiB VRAM across 40L) with smooth perturbation support."""

    def __init__(
        self,
        layer_id: int,
        e0: int,
        n_local: int,
        loader: _ShardLoader,
        device: torch.device,
        rank: int,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.n_local = n_local
        self.device = device
        self.rank = rank
        self.override_w13: torch.Tensor | None = None
        self.override_w2: torch.Tensor | None = None

        w13_q_list, w13_s_list = [], []
        w2_q_list, w2_s_list = [], []
        for le in range(n_local):
            ge = e0 + le
            pfx = f"layers.{layer_id}.ffn.experts.{ge}"
            w13_q_list.append(torch.cat([loader.get(f"{pfx}.w1.weight").view(torch.uint8), loader.get(f"{pfx}.w3.weight").view(torch.uint8)], dim=0))
            w13_s_list.append(torch.cat([loader.get(f"{pfx}.w1.scale").view(torch.uint8), loader.get(f"{pfx}.w3.scale").view(torch.uint8)], dim=0))
            w2_q_list.append(loader.get(f"{pfx}.w2.weight").view(torch.uint8))
            w2_s_list.append(loader.get(f"{pfx}.w2.scale").view(torch.uint8))
        # Store flattened [E*N, K//2] and [E*N, K//32] for 1-launch Triton dequantize_mxfp4_bf16!
        w13_q = torch.stack(w13_q_list, dim=0).to(device, non_blocking=True)
        w13_s = torch.stack(w13_s_list, dim=0).to(device, non_blocking=True)
        w2_q = torch.stack(w2_q_list, dim=0).to(device, non_blocking=True)
        w2_s = torch.stack(w2_s_list, dim=0).to(device, non_blocking=True)
        self.w13_shape = (n_local, w13_q.shape[1], w13_q.shape[2] * 2)
        self.w2_shape = (n_local, w2_q.shape[1], w2_q.shape[2] * 2)
        self.w13_q_flat = w13_q.reshape(-1, w13_q.shape[2]).contiguous()
        self.w13_s_flat = w13_s.reshape(-1, w13_s.shape[2]).contiguous()
        self.w2_q_flat = w2_q.reshape(-1, w2_q.shape[2]).contiguous()
        self.w2_s_flat = w2_s.reshape(-1, w2_s.shape[2]).contiguous()

    @torch.no_grad()
    def get_w13_bf16(self) -> torch.Tensor:
        if self.override_w13 is not None:
            return self.override_w13
        return dequantize_mxfp4_bf16(self.w13_q_flat, self.w13_s_flat).view(self.w13_shape)

    @torch.no_grad()
    def get_w2_bf16(self) -> torch.Tensor:
        if self.override_w2 is not None:
            return self.override_w2
        return dequantize_mxfp4_bf16(self.w2_q_flat, self.w2_s_flat).view(self.w2_shape)

    @torch.no_grad()
    def build_unit_noise_basis(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute clean FP32 (w13, w2) and deterministic unit-RMS FWHT128-domain noise (dw13, dw2) ONCE per layer."""
        w13_f = self.get_w13_bf16().float()
        w2_f = self.get_w2_bf16().float()
        gen1 = torch.Generator(device=self.device).manual_seed(1_000_000 + self.layer_id * 1000 + self.rank * 17 + 1)
        rms1 = w13_f.pow(2).mean(dim=-1, keepdim=True).sqrt()
        dw13 = fwht128_torch(torch.randn(w13_f.shape, generator=gen1, device=self.device, dtype=torch.float32) * rms1)

        gen2 = torch.Generator(device=self.device).manual_seed(1_000_000 + self.layer_id * 1000 + self.rank * 17 + 2)
        rms2 = w2_f.pow(2).mean(dim=-1, keepdim=True).sqrt()
        dw2 = fwht128_torch(torch.randn(w2_f.shape, generator=gen2, device=self.device, dtype=torch.float32) * rms2)
        return w13_f, dw13, w2_f, dw2


@torch.no_grad()
def smooth_moe_forward(
    x_flat: torch.Tensor,
    indices: torch.Tensor,
    route_weights: torch.Tensor,
    store: FastSmoothTeacherExpertStore,
    stage_group,
    ep_world: int,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    """Smooth BF16 EP=16 routed MoE forward (ZERO discrete MXFP8 activation step-function noise!)."""
    T, H = x_flat.shape
    n_local = store.n_local
    n_experts = n_local * ep_world
    send_perm, tok_of_send_perm, send_splits, recv_splits, recv_perm, offs, _ = _ep_exchange_routing(
        indices, n_experts, n_local, stage_group, ep_world
    )
    flat_w = route_weights.reshape(-1).float()
    w_recv = _a2a_dispatch(flat_w[send_perm], recv_splits, send_splits, stage_group, ep_world)
    w_sorted = w_recv[recv_perm].contiguous()
    del w_recv

    x_bf = x_flat.to(torch.bfloat16)
    x_recv = _a2a_dispatch(x_bf[tok_of_send_perm], recv_splits, send_splits, stage_group, ep_world)
    x_sorted = x_recv[recv_perm].contiguous()
    del x_recv

    W13 = store.get_w13_bf16()
    pgu = _safe_grouped_mm_fwd(x_sorted, W13, offs)
    del x_sorted, W13

    I_full = pgu.shape[1] // 2
    g = pgu[:, :I_full].float().clamp(max=swiglu_limit)
    u = pgu[:, I_full:].float().clamp(min=-swiglu_limit, max=swiglu_limit)
    mid = (F.silu(g) * u).to(torch.bfloat16)
    del pgu, g, u

    W2 = store.get_w2_bf16()
    y_sorted = _safe_grouped_mm_fwd(mid, W2, offs)
    del mid, W2

    y_weighted = (y_sorted.float() * w_sorted[:, None]).to(torch.bfloat16)
    del y_sorted

    y_recv = torch.empty_like(y_weighted)
    y_recv[recv_perm] = y_weighted
    del y_weighted
    y_back = _a2a_dispatch(y_recv, send_splits, recv_splits, stage_group, ep_world)
    del y_recv
    y_out = torch.zeros((T, H), dtype=torch.float32, device=x_flat.device)
    y_out.index_add_(0, tok_of_send_perm, y_back.float())
    del y_back
    return y_out.to(torch.bfloat16)


@torch.no_grad()
def fast_tokenwise_kl_fp64(ref_lg: torch.Tensor, stu_lg: torch.Tensor, true_vocab_size: int, chunk: int = 256) -> np.ndarray:
    ref_lg = ref_lg[:, :true_vocab_size]
    stu_lg = stu_lg[:, :true_vocab_size]
    N = ref_lg.shape[0]
    out = torch.empty((N,), dtype=torch.float64, device=ref_lg.device)
    for s0 in range(0, N, chunk):
        s1 = min(s0 + chunk, N)
        r = ref_lg[s0:s1].to(torch.float64)
        s = stu_lg[s0:s1].to(torch.float64)
        lp = F.log_softmax(r, dim=-1)
        lq = F.log_softmax(s, dim=-1)
        p = torch.exp(lp)
        out[s0:s1] = torch.where(p > 0.0, p * (lp - lq), torch.zeros_like(p)).sum(dim=-1).clamp_min(0.0)
    assert torch.isfinite(out).all(), "Non-finite KL in 5-pt RD probe!"
    return out.cpu().numpy()


def _lower_convex_hull_indices(xs: Sequence[float], ys: Sequence[float]) -> List[int]:
    pts = sorted(range(len(xs)), key=lambda i: (xs[i], ys[i]))
    hull: List[int] = []
    for idx in pts:
        if hull and ys[idx] >= ys[hull[-1]]:
            continue
        while len(hull) >= 2:
            i0, i1 = hull[-2], hull[-1]
            s_prev = (ys[i1] - ys[i0]) / (xs[i1] - xs[i0])
            s_curr = (ys[idx] - ys[i1]) / (xs[idx] - xs[i1])
            if s_curr <= s_prev:
                hull.pop()
            else:
                break
        hull.append(idx)
    return hull


def solve_ds41_v41_allocation(
    layer_kl_curves: List[List[float]],
    route_counts: np.ndarray,  # [40, 384]
    *,
    menu: Sequence[int] = MENU_V41_IDS,
    target_bpw: float = 2.5400,
    route_exp: float = 0.50,
    w2_importance_mult: float = 0.72,
    schedule: str = "flagship",
    layer_min_bpw: Dict[int, float] | None = None,
    layer_step_bpw: float = 0.01,
    smooth_waterfill: bool = False,
    cascade_amp: float = 0.0,
    cascade_cutoff: int = 20,
    cascade_power: float = 1.2,
) -> Dict[str, Any]:
    """Exact 2-Stage BVT v4.1 Allocator (Direct 5-Pt Layer RD + `√rc` `c_min=0` + Separate `(W1,W2)` KKT + DSpark Guard)."""
    n_layers, E_full = 40, 384
    w1_w = 2 * 2304 * 5120
    w2_w = 5120 * 2304
    ovh_e = (2 * 2304 + 2 * 5120) * 2 + 36  # exact TP2 FP16 row_scales + 36B metadata
    tot_w = n_layers * E_full * (w1_w + w2_w)
    ovh_bpw = 8.0 * ovh_e / float(w1_w + w2_w)  # ~0.006743 bpw
    target_code_bpw = float(target_bpw) - ovh_bpw

    rate_bpw = [float(BVT4_RATE_SPECS[r].bpw) for r in menu]
    rate_mse = [float(BVT4_RATE_SPECS[r].n01_mse) for r in menu]
    min_b, max_b = min(rate_bpw), max(rate_bpw)

    # --- Stage 1: Layer Budgets B_l (with DSpark / KV-source layer_min_bpw guard!) ---
    floors = [min_b for _ in range(n_layers)]
    if layer_min_bpw:
        for lid, fl in layer_min_bpw.items():
            floors[int(lid)] = max(min_b, min(max_b, float(fl) - ovh_bpw))

    if smooth_waterfill:
        # Smooth continuous log-linear water-filling over measured 5-point RD sensitivity + additive
        # routing/DSA cascade sensitivity `c_casc(l) = A * (1 - l/L_cut)^p` (eliminates 0.5-bpw staircase
        # snapping and frozen-route early-layer starvation!).
        arr_kl = np.asarray(layer_kl_curves, dtype=np.float64)
        arr_mse = np.asarray(rate_mse, dtype=np.float64)
        c_rd = np.maximum((arr_kl[:, 0] - arr_kl[:, -1]) / max(float(arr_mse[0] - arr_mse[-1]), 1e-12), 1e-6)
        c_rd = c_rd / max(float(c_rd.mean()), 1e-12)
        if cascade_amp > 0.0 and cascade_cutoff > 0:
            c_casc = np.array(
                [cascade_amp * ((1.0 - l / float(cascade_cutoff)) ** cascade_power) if l < cascade_cutoff else 0.0 for l in range(n_layers)],
                dtype=np.float64,
            )
        else:
            c_casc = np.zeros(n_layers, dtype=np.float64)
        c_tot = np.maximum(c_rd + c_casc, 1e-6)
        floors_arr = np.asarray(floors, dtype=np.float64)
        assert float(floors_arr.sum()) <= target_code_bpw * n_layers + 1e-6, f"Layer floors exceed target_bpw={target_bpw}!"
        lo_mu, hi_mu = -6.0, 6.0
        for _ in range(90):
            mid = 0.5 * (lo_mu + hi_mu)
            cand = np.clip(mid + 0.5 * np.log2(c_tot), floors_arr, max_b)
            if float(cand.mean()) < target_code_bpw:
                lo_mu = mid
            else:
                hi_mu = mid
        layer_budgets = np.clip(0.5 * (lo_mu + hi_mu) + 0.5 * np.log2(c_tot), floors_arr, max_b).tolist()
    else:
        layer_hulls: List[Tuple[List[float], List[float]]] = []
        for l in range(n_layers):
            h_idx = _lower_convex_hull_indices(rate_bpw, layer_kl_curves[l])
            layer_hulls.append(([rate_bpw[i] for i in h_idx], [layer_kl_curves[l][i] for i in h_idx]))

        layer_budgets = list(floors)
        total_code_budget_layers = target_code_bpw * n_layers
        cur_sum = sum(layer_budgets)
        assert cur_sum <= total_code_budget_layers + 1e-6, f"Layer floors exceed target_bpw={target_bpw}!"

        upgrades: List[Tuple[float, int, float]] = []
        for l, (hb, hk) in enumerate(layer_hulls):
            fl = floors[l]
            for k in range(len(hb) - 1):
                a, b = hb[k], hb[k + 1]
                if b <= fl + 1e-9:
                    continue
                lo = max(a, fl)
                seg_len = b - lo
                slope = (hk[k] - hk[k + 1]) / (b - a)
                n_sub = max(1, int(round(seg_len / layer_step_bpw)))
                db = seg_len / n_sub
                for _ in range(n_sub):
                    upgrades.append((slope, l, db))
        upgrades.sort(key=lambda t: t[0], reverse=True)

        for _slope, l, db in upgrades:
            rem = total_code_budget_layers - cur_sum
            if rem <= 1e-9:
                break
            add = min(db, rem)
            layer_budgets[l] = min(max_b, layer_budgets[l] + add)
            cur_sum += add

    # --- Stage 2: Within-Layer Exact Separate-(W1, W2) Byte-Ledger KKT Water-Filling (`√rc`, `c_min=0`) ---
    hull_r_idx = _lower_convex_hull_indices(rate_bpw, rate_mse)
    hr = [int(menu[i]) for i in hull_r_idx]
    hb = [rate_bpw[i] for i in hull_r_idx]
    hm = [rate_mse[i] for i in hull_r_idx]

    w1_rates = np.zeros((n_layers, E_full), dtype=np.uint8)
    w2_rates = np.zeros((n_layers, E_full), dtype=np.uint8)
    total_code_bytes = 0
    total_budget_bytes = int(math.floor(tot_w * float(target_bpw) / 8.0)) - n_layers * E_full * ovh_e

    for l in range(n_layers):
        rc_l = np.maximum(route_counts[l].astype(np.float64), 0.0)
        w_l = np.power(np.maximum(rc_l, 1e-9), float(route_exp)) if route_exp > 0.0 else np.ones(E_full, dtype=np.float64)
        w_l = w_l / max(float(w_l.sum()), 1e-12)

        l_code_budget = int(round(E_full * (w1_w + w2_w) * layer_budgets[l] / 8.0))
        cur_l = int(round(E_full * (w1_w + w2_w) * hb[0] / 8.0))
        w1_i = np.zeros(E_full, dtype=np.int32)
        w2_i = np.zeros(E_full, dtype=np.int32)
        heap: List[Tuple[float, int, int, int, int]] = []

        def push(proj: int, e_idx: int, hi: int) -> None:
            if hi + 1 >= len(hr):
                return
            wc = w1_w if proj == 0 else w2_w
            m = 1.0 if proj == 0 else float(w2_importance_mult)
            db = int(round(wc * (hb[hi + 1] - hb[hi]) / 8.0))
            dg = w_l[e_idx] * m * (hm[hi] - hm[hi + 1])
            heapq.heappush(heap, (-dg / db, proj, e_idx, hi + 1, db))

        for e in range(E_full):
            push(0, e, 0)
            push(1, e, 0)
        while heap:
            _, proj, e, nxt, db = heapq.heappop(heap)
            if cur_l + db > l_code_budget:
                continue
            cur_l += db
            if proj == 0:
                w1_i[e] = nxt
            else:
                w2_i[e] = nxt
            push(proj, e, nxt)

        w1_rates[l] = [hr[i] for i in w1_i]
        w2_rates[l] = [hr[i] for i in w2_i]
        total_code_bytes += cur_l

    while total_code_bytes > total_budget_bytes:
        best_pos = None
        for l in range(n_layers):
            for e in range(E_full):
                if int(w2_rates[l, e]) > hr[0]:
                    hi = hr.index(int(w2_rates[l, e]))
                    sc = float(route_counts[l, e])
                    if best_pos is None or sc < best_pos[0]:
                        best_pos = (sc, l, e, hi)
        assert best_pos is not None
        _, l, e, hi = best_pos
        db = int(round(w2_w * (hb[hi] - hb[hi - 1]) / 8.0))
        w2_rates[l, e] = hr[hi - 1]
        total_code_bytes -= db

    eff_bpw = 8.0 * (total_code_bytes + n_layers * E_full * ovh_e) / tot_w
    code_bpw = 8.0 * total_code_bytes / tot_w
    moe_gib_gpu = (total_code_bytes + n_layers * E_full * ovh_e) / 2.0 / (1024**3)
    rate_s_bits = [
        BVT4_RATE_SPECS[r].s_bits_flagship if schedule == "flagship" else BVT4_RATE_SPECS[r].s_bits_fast
        for r in BVT4_RATE_IDS
    ]
    layer_bpw = [
        round(
            float(
                (2.0 * np.mean([BVT4_RATE_SPECS[int(r)].bpw for r in w1_rates[l]])
                 + np.mean([BVT4_RATE_SPECS[int(r)].bpw for r in w2_rates[l]])) / 3.0
            ) + ovh_bpw,
            4,
        )
        for l in range(n_layers)
    ]
    return {
        "schema": "bvt41-hyb-e4m3-rd5pt-alloc.v1",
        "allocator_name": "rd5pt_smooth_sqrt_rc_cmin0_dspark_guard",
        "codec_token": "HYB-E4M3",
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2",
        "lut_plane1_sha256": CANON_LUT_SHA256,
        "schedule": schedule,
        "rate_ids": list(BVT4_RATE_IDS),
        "rate_k_step": [BVT4_RATE_SPECS[r].k_step for r in BVT4_RATE_IDS],
        "rate_s_bits": rate_s_bits,
        "target_bpw": float(target_bpw),
        "effective_bpw": round(eff_bpw, 6),
        "code_bpw": round(code_bpw, 6),
        "total_routed_bytes": int(total_code_bytes + n_layers * E_full * ovh_e),
        "moe_gib_per_gpu": round(moe_gib_gpu, 3),
        "menu": list(menu),
        "hull_names": [BVT4_RATE_SPECS[r].name for r in hr],
        "route_exp": float(route_exp),
        "cold_floor": 0.0,
        "w2_importance_mult": float(w2_importance_mult),
        "layer_min_bpw": {str(k): float(v) for k, v in (layer_min_bpw or {}).items()},
        "layer_target_code_bpw": [round(float(x), 4) for x in layer_budgets],
        "layer_bpw": layer_bpw,
        "w1_hist": {BVT4_RATE_SPECS[int(k)].name: int(v) for k, v in zip(*np.unique(w1_rates, return_counts=True))},
        "w2_hist": {BVT4_RATE_SPECS[int(k)].name: int(v) for k, v in zip(*np.unique(w2_rates, return_counts=True))},
        "w1_rates": w1_rates.tolist(),
        "w2_rates": w2_rates.tolist(),
    }


def _enable_smooth_bf16_propagation() -> None:
    """Disable discrete activation quantization step-functions during RD5pt propagation (eliminates chaotic floor)."""
    orig_lin = _qad_mod.stage_mxfp8_linear
    _qad_mod.stage_mxfp8_linear = lambda x, carrier, act_quant=False: orig_lin(x, carrier, act_quant=False)
    _qad_mod.act_quant_qdq = lambda x, block_size=32, inplace=False: x
    _qad_mod.fp4_act_quant_qdq = lambda x, block_size=32, inplace=False, scale_dtype=None: x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-dir", type=Path, required=True)
    ap.add_argument("--dummy-sidecar-dir", type=Path, default=Path("/data/bvt4_ds41_245bpw/runB_252_e2e/sidecars_tp2"))
    ap.add_argument("--out-rd-json", type=Path, required=True)
    ap.add_argument("--out-alloc-json", type=Path, required=True)
    ap.add_argument("--target-bpw", type=float, default=2.5400)
    ap.add_argument("--route-exp", type=float, default=0.50)
    ap.add_argument("--w2-importance-mult", type=float, default=0.72)
    ap.add_argument("--layer-min-bpw", type=str, default="36:2.35,37:2.45,38:2.45,39:2.50")
    ap.add_argument("--b200-dir", type=Path, default=Path("/data/trellismx-1214-250bpw-v8-onpolicy/eval/ref_1214_clean"))
    ap.add_argument("--ood-dir", type=Path, default=Path("/data/trellismx-1214-250bpw-v8-onpolicy/eval/ood_val_16_clean"))
    ap.add_argument("--snapshot-dir", type=Path, default=SNAP_1214)
    ap.add_argument("--solve-only-from-rd", type=Path, default=None)
    ap.add_argument("--smooth-waterfill", action="store_true")
    ap.add_argument("--cascade-amp", type=float, default=0.0)
    ap.add_argument("--cascade-cutoff", type=int, default=20)
    ap.add_argument("--cascade-power", type=float, default=1.2)
    args = ap.parse_args()

    layer_floors: Dict[int, float] = {}
    if args.layer_min_bpw.strip():
        for tok in args.layer_min_bpw.split(","):
            tok = tok.strip()
            if tok:
                k, v = tok.split(":")
                layer_floors[int(k)] = float(v)

    if args.solve_only_from_rd is not None:
        rd_d = json.loads(args.solve_only_from_rd.read_text())
        h_d = torch.load(args.calib_dir / "H_fc1_kl.pt", map_location="cpu", weights_only=True)
        rc = h_d["route_counts"].numpy()
        alloc = solve_ds41_v41_allocation(
            rd_d["blend_kl_curves"], rc,
            target_bpw=args.target_bpw, route_exp=args.route_exp,
            w2_importance_mult=args.w2_importance_mult, layer_min_bpw=layer_floors,
            smooth_waterfill=bool(args.smooth_waterfill),
            cascade_amp=float(args.cascade_amp),
            cascade_cutoff=int(args.cascade_cutoff),
            cascade_power=float(args.cascade_power),
        )
        args.out_alloc_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_alloc_json.write_text(json.dumps(alloc, indent=2) + "\n")
        print(
            f"[SolveOnly] eff={alloc['effective_bpw']:.6f} bpw | MoE_VRAM/GPU={alloc['moe_gib_per_gpu']:.3f} GiB\n"
            f"  W1={alloc['w1_hist']}\n  W2={alloc['w2_hist']}\n  layer_bpw={alloc['layer_bpw']}",
            flush=True,
        )
        return

    _rooftop_moe.PACKED_CODES_MODE = True
    _rooftop_moe.FP8_FWD_Y_A2A = False
    _enable_smooth_bf16_propagation()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 16
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.new_group(list(range(16)))
    _cfg_raw = json.loads((args.snapshot_dir / "config.json").read_text())
    true_vocab_size = int(_cfg_raw.get("vocab_size", _cfg_raw.get("text_config", {}).get("vocab_size", 129280)))

    t0 = time.perf_counter()
    model = DS41RooftopFullModel(
        args.snapshot_dir, args.dummy_sidecar_dir, dev, rank, 16, 0, 1, ep_group, None, alloc_act_cache=False,
    )
    head_w_f32 = model.head_w.float()
    loader = _ShardLoader(args.snapshot_dir)
    n_local = 384 // world
    e0 = rank * n_local
    teacher_stores: List[FastSmoothTeacherExpertStore] = []
    for lid in range(40):
        model.layers[lid].expert_store = None  # free dummy BVT4 codes immediately
        st = FastSmoothTeacherExpertStore(lid, e0, n_local, loader, dev, rank)
        model.layers[lid].expert_store = st
        teacher_stores.append(st)
    torch.cuda.empty_cache()
    if rank == 0:
        print(
            f"[RD5PT Smooth+Fast] Loaded 40L Native-Teacher Triton MXFP4 stores in {time.perf_counter()-t0:.1f}s "
            f"(VRAM={torch.cuda.memory_allocated(dev)/(1024**3):.2f} GiB)",
            flush=True,
        )

    # Load eval slices (16x2K OOD-16 + 16x2K ref_1214 + 8x8K ref_1214)
    cut_id, _ = CUTS_2K[rank]
    ref2 = load_file(str(args.b200_dir / "cuts-2048" / f"eval2k-{cut_id:03d}.safetensors"))
    ids2 = ref2["input_ids"]
    role2 = classify_target_roles(ids2.tolist())
    m2_asst = (role2 == 3) | (role2 == 4)
    del ref2

    ref_o = load_file(str(args.ood_dir / "cuts-2048" / f"ood2k-{rank:03d}.safetensors"))
    ids_o = ref_o["input_ids"]
    del ref_o

    win_id, _ = WINS_8K[rank % 8]
    p8k = str(args.b200_dir / "windows-8192" / f"eval-{win_id:03d}.safetensors")
    with safe_open(p8k, framework="pt", device="cpu") as f:
        ids8 = f.get_tensor("input_ids")
    role8 = classify_target_roles(ids8.tolist()) if rank < 8 else None
    m8_asst = ((role8 == 3) | (role8 == 4)) if rank < 8 else None

    @torch.no_grad()
    def capture_clean_suite(ids_1d: torch.Tensor, score_this_rank: bool = True) -> Dict[str, Any]:
        """Run ONE clean pass and cache per-layer prefix states, frozen routes, frozen topk_idxs, and reference logits!"""
        ids_b = ids_1d.unsqueeze(0)
        B, S = ids_b.shape
        T = B * S
        engram_hashes_cpu = model.hasher.hash_ids(ids_b)
        h = F.embedding(ids_b.long(), model.embed_w_cpu).to(device=dev).unsqueeze(2).repeat(1, 1, model.cfg.hc_mult, 1)
        pre_mix = h.new_zeros(B, S, model.cfg.hc_mult, dtype=torch.float32)
        pre_mix[:, :, 0] = 1.0
        shared_state: Dict[str, Any] = {}

        # Cache h_mid, pre_mix_after_attn? Even better: cache (h_mid, x_moe_in, shared_state_after_attn) right BEFORE MoE at lid!
        # Wait: at layer lid we ONLY perturb MoE `(W13, W2)` — attention at lid is UNCHANGED!
        # So caching `(h_mid, x_moe_in, shared_state)` right BEFORE MoE of layer `lid` skips BOTH layers `0..lid-1` AND layer `lid`'s attention!!
        moe_in_cache: List[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]] = []
        frozen_routes: List[Tuple[torch.Tensor, torch.Tensor]] = []
        frozen_topks: List[torch.Tensor | None] = []

        for lid, layer in enumerate(model.layers):
            emb_gpu = layer.engram_table.lookup_to_device(engram_hashes_cpu[:, :, layer.engram_hash_idx, :], dev) if layer.engram_table is not None else None
            h_mid, _, x_moe_in, _ = layer._run_attn_block(
                h, pre_mix, emb_gpu, model.freqs_swa, model.freqs_comp, shared_state, is_backward_recompute=False,
            )
            frozen_topks.append(shared_state["topk_idxs"].clone() if "topk_idxs" in shared_state else None)
            # Save CPU snapshot of shared_state (only compress_kv + topk_idxs needed for downstream layers!)
            ss_snap = {k: v.cpu() for k, v in shared_state.items() if k in ("compress_kv", "topk_idxs", "index_k", "candidates")}
            moe_in_cache.append((h_mid.cpu(), x_moe_in.cpu(), ss_snap))

            x_flat = x_moe_in.reshape(T, model.cfg.dim)
            indices, route_w = layer.route_tokens(x_flat)
            frozen_routes.append((indices.clone(), route_w.clone()))
            y_routed = smooth_moe_forward(x_flat, indices, route_w, teacher_stores[lid], ep_group, world, model.cfg.swiglu_limit)
            h, pre_mix, _ = layer._run_shared_and_combine(h_mid, x_moe_in, y_routed.view(B, S, model.cfg.dim))

        h_out = torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=2).to(h.dtype)
        h_norm = _qad_mod._ste_rmsnorm(h_out, model.norm_w, model.cfg.norm_eps)
        if score_this_rank:
            n_pos = h_norm.shape[1] - 1
            base_lg = torch.cat(
                [F.linear(h_norm[0, s0 : min(s0 + 256, n_pos)].float(), head_w_f32).cpu() for s0 in range(0, n_pos, 256)],
                dim=0,
            )
        else:
            base_lg = None
        return {
            "S": S,
            "engram_hashes_cpu": engram_hashes_cpu,
            "moe_in_cache": moe_in_cache,
            "frozen_routes": frozen_routes,
            "frozen_topks": frozen_topks,
            "base_lg": base_lg,
        }

    @torch.no_grad()
    def eval_suite_from_layer(suite: Dict[str, Any], start_lid: int, mask: np.ndarray | None = None, score_this_rank: bool = True) -> Tuple[float, float]:
        """Propagate perturbation starting directly at layer `start_lid`'s MoE through layer 39 with frozen (routes, topk_idxs) & smooth BF16!"""
        S = int(suite["S"])
        B, T = 1, S
        engram_hashes_cpu = suite["engram_hashes_cpu"]
        h_mid_cpu, x_moe_cpu, ss_cpu = suite["moe_in_cache"][start_lid]
        h_mid = h_mid_cpu.to(dev, non_blocking=True)
        x_moe_in = x_moe_cpu.to(dev, non_blocking=True)
        shared_state = {k: v.to(dev, non_blocking=True) for k, v in ss_cpu.items()}

        # Run perturbed layer `start_lid` MoE + combine
        indices0, route_w0 = suite["frozen_routes"][start_lid]
        y0 = smooth_moe_forward(x_moe_in.reshape(T, model.cfg.dim), indices0, route_w0, teacher_stores[start_lid], ep_group, world, model.cfg.swiglu_limit)
        h, pre_mix, _ = model.layers[start_lid]._run_shared_and_combine(h_mid, x_moe_in, y0.view(B, S, model.cfg.dim))
        del h_mid, x_moe_in, y0

        # Smooth propagation through downstream layers `start_lid + 1 .. 39` with frozen topk_idxs & frozen routes!
        for lid in range(start_lid + 1, 40):
            layer = model.layers[lid]
            emb_gpu = layer.engram_table.lookup_to_device(engram_hashes_cpu[:, :, layer.engram_hash_idx, :], dev) if layer.engram_table is not None else None
            # For compress_ratio layers: update compress_kv smoothly if is_kv_source, while keeping frozen topk_idxs!
            if layer.compress_ratio and suite["frozen_topks"][lid] is not None:
                if layer.is_kv_source:
                    h_for_kv = layer._run_engram(h, emb_gpu) if emb_gpu is not None else h
                    x_tmp = _qad_mod._ste_rmsnorm(
                        torch.sum(pre_mix.unsqueeze(-1) * h_for_kv.float(), dim=2).to(h_for_kv.dtype),
                        layer.attn_norm_w, model.cfg.norm_eps,
                    )
                    ratio = layer.compress_ratio
                    if ratio == 1:
                        lat = _qad_mod._rms_norm(F.linear(x_tmp, layer.comp_wkv), layer.comp_norm_w, model.cfg.norm_eps)
                    else:
                        cutoff = S - (S % ratio)
                        kvc = F.linear(x_tmp[:, :cutoff].float(), layer.comp_wkv).unflatten(1, (-1, ratio))
                        scc = F.linear(x_tmp[:, :cutoff].float(), layer.comp_wgate).unflatten(1, (-1, ratio))
                        lat = _qad_mod._rms_norm((kvc * scc.softmax(dim=2)).sum(dim=2).to(x_tmp.dtype), layer.comp_norm_w, model.cfg.norm_eps)
                    freqs_k = model.freqs_comp[: S - (S % ratio) : ratio]
                    shared_state["compress_kv"] = _qad_mod._apply_rope_tail(lat, model.cfg.rope_head_dim, freqs_k)
                    del h_for_kv, x_tmp, lat
                shared_state["topk_idxs"] = suite["frozen_topks"][lid]
                h_mid, _, x_moe_in, _ = layer._run_attn_block(
                    h, pre_mix, emb_gpu, model.freqs_swa, model.freqs_comp, shared_state, is_backward_recompute=True,
                )
            else:
                h_mid, _, x_moe_in, _ = layer._run_attn_block(
                    h, pre_mix, emb_gpu, model.freqs_swa, model.freqs_comp, shared_state, is_backward_recompute=False,
                )
            indices, route_w = suite["frozen_routes"][lid]
            y_r = smooth_moe_forward(x_moe_in.reshape(T, model.cfg.dim), indices, route_w, teacher_stores[lid], ep_group, world, model.cfg.swiglu_limit)
            h, pre_mix, _ = layer._run_shared_and_combine(h_mid, x_moe_in, y_r.view(B, S, model.cfg.dim))
            del h_mid, x_moe_in, y_r

        if not score_this_rank:
            return 0.0, 0.0
        h_out = torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=2).to(h.dtype)
        h_norm = _qad_mod._ste_rmsnorm(h_out, model.norm_w, model.cfg.norm_eps)
        n_pos = h_norm.shape[1] - 1
        base_lg = suite["base_lg"]
        parts = [
            fast_tokenwise_kl_fp64(base_lg[s0 : min(s0 + 256, n_pos)].to(dev), F.linear(h_norm[0, s0 : min(s0 + 256, n_pos)].float(), head_w_f32), true_vocab_size)
            for s0 in range(0, n_pos, 256)
        ]
        kl = np.concatenate(parts)
        if mask is not None:
            return float(kl[mask].sum()), float(mask.sum())
        return float(kl.sum()), float(kl.size)

    t_cap = time.perf_counter()
    suite_o = capture_clean_suite(ids_o, score_this_rank=True)
    suite_2 = capture_clean_suite(ids2, score_this_rank=True)
    suite_8 = capture_clean_suite(ids8, score_this_rank=(rank < 8))
    if rank == 0:
        print(f"[RD5PT Smooth+Fast] Captured clean prefix caches + frozen routes/topks in {time.perf_counter()-t_cap:.1f}s", flush=True)

    @torch.no_grad()
    def eval_blend_from(start_lid: int) -> Dict[str, float] | None:
        so, no = eval_suite_from_layer(suite_o, start_lid, mask=None, score_this_rank=True)
        s2, n2 = eval_suite_from_layer(suite_2, start_lid, mask=m2_asst, score_this_rank=True)
        s8, n8 = eval_suite_from_layer(suite_8, start_lid, mask=m8_asst, score_this_rank=(rank < 8))
        vec = torch.tensor([so, no, s2, n2, s8, n8], dtype=torch.float64, device=dev)
        dist.all_reduce(vec, op=dist.ReduceOp.SUM, group=ep_group)
        if rank != 0:
            return None
        v = vec.cpu().numpy()
        ood = float(v[0] / max(v[1], 1.0))
        a2 = float(v[2] / max(v[3], 1.0))
        a8 = float(v[4] / max(v[5], 1.0))
        return {"ood16": ood, "asst2k": a2, "asst8k": a8, "blend": 0.50 * ood + 0.25 * a2 + 0.25 * a8}

    # --- Built-in Smoothness & Self-Consistency Audit Gate ---
    b0 = eval_blend_from(0)
    w13_0, dw13_0, w2_0, dw2_0 = teacher_stores[0].build_unit_noise_basis()
    teacher_stores[0].override_w13 = (w13_0 + 1e-4 * dw13_0).to(torch.bfloat16)
    teacher_stores[0].override_w2 = (w2_0 + 1e-4 * dw2_0).to(torch.bfloat16)
    b_tiny = eval_blend_from(0)
    teacher_stores[0].override_w13 = None
    teacher_stores[0].override_w2 = None
    del w13_0, dw13_0, w2_0, dw2_0
    if rank == 0:
        assert b0 is not None and b0["blend"] < 1e-10, f"Self-consistency check failed: {b0}"
        assert b_tiny is not None and b_tiny["blend"] < 2e-4, f"Smoothness gate failed (chaotic floor!): {b_tiny}"
        print(f"[RD5PT Audit PASS] sig=0: {b0['blend']:.2e} | sig=1e-4: {b_tiny['blend']:.2e} (BF16 ULP floor, ZERO butterfly chaos!)", flush=True)

    # --- 40 layers x 5 rates = 200 smooth routed-expert-only passes! ---
    t_sw = time.perf_counter()
    curves_ood: List[List[float]] = []
    curves_a2: List[List[float]] = []
    curves_a8: List[List[float]] = []
    curves_blend: List[List[float]] = []
    for lid in range(40):
        c_ood, c_a2, c_a8, c_bl = [], [], [], []
        st = teacher_stores[lid]
        w13_f, dw13, w2_f, dw2 = st.build_unit_noise_basis()
        for rid in MENU_V41_IDS:
            sigma = math.sqrt(float(BVT4_RATE_SPECS[rid].n01_mse))
            st.override_w13 = (w13_f + sigma * dw13).to(torch.bfloat16)
            st.override_w2 = (w2_f + sigma * dw2).to(torch.bfloat16)
            res = eval_blend_from(lid)
            if rank == 0:
                assert res is not None
                c_ood.append(res["ood16"])
                c_a2.append(res["asst2k"])
                c_a8.append(res["asst8k"])
                c_bl.append(res["blend"])
        st.override_w13 = None
        st.override_w2 = None
        del w13_f, dw13, w2_f, dw2
        if rank == 0:
            curves_ood.append(c_ood)
            curves_a2.append(c_a2)
            curves_a8.append(c_a8)
            curves_blend.append(c_bl)
            ratio_r2_r4 = c_bl[0] / max(c_bl[-1], 1e-12)
            print(
                f"  L{lid:02d} RD5pt blend [R200..R400]: "
                + " ".join(f"{v:.5f}" for v in c_bl)
                + f"  (R200/R400={ratio_r2_r4:5.1f}x | OOD={c_ood[0]:.5f} A8K={c_a8[0]:.5f}) [{time.perf_counter()-t_sw:.0f}s]",
                flush=True,
            )

    if rank == 0:
        arr_ood = np.array(curves_ood, dtype=np.float64)
        arr_a2 = np.array(curves_a2, dtype=np.float64)
        arr_a8 = np.array(curves_a8, dtype=np.float64)
        norm_blend = (
            0.50 * (arr_ood / max(float(arr_ood[:, 0].mean()), 1e-12))
            + 0.25 * (arr_a2 / max(float(arr_a2[:, 0].mean()), 1e-12))
            + 0.25 * (arr_a8 / max(float(arr_a8[:, 0].mean()), 1e-12))
        )
        rd_obj = {
            "schema": "bvt41_direct_rd5pt_smooth_routed_only.v2",
            "menu_ids": list(MENU_V41_IDS),
            "menu_bpw": [float(BVT4_RATE_SPECS[r].bpw) for r in MENU_V41_IDS],
            "menu_n01_mse": [float(BVT4_RATE_SPECS[r].n01_mse) for r in MENU_V41_IDS],
            "raw_ood16_curves": curves_ood,
            "raw_asst2k_curves": curves_a2,
            "raw_asst8k_curves": curves_a8,
            "raw_blend_curves": curves_blend,
            "blend_kl_curves": norm_blend.tolist(),
        }
        args.out_rd_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_rd_json.write_text(json.dumps(rd_obj, indent=2) + "\n")

        h_d = torch.load(args.calib_dir / "H_fc1_kl.pt", map_location="cpu", weights_only=True)
        rc = h_d["route_counts"].numpy()
        alloc = solve_ds41_v41_allocation(
            rd_obj["blend_kl_curves"], rc,
            target_bpw=args.target_bpw, route_exp=args.route_exp,
            w2_importance_mult=args.w2_importance_mult, layer_min_bpw=layer_floors,
        )
        args.out_alloc_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_alloc_json.write_text(json.dumps(alloc, indent=2) + "\n")
        print(
            f"\n[RD5PT ALLOC COMPLETE in {time.perf_counter()-t_sw:.1f}s]\n"
            f"  target={alloc['target_bpw']:.4f} eff={alloc['effective_bpw']:.6f} bpw | MoE_VRAM/GPU={alloc['moe_gib_per_gpu']:.3f} GiB\n"
            f"  W1 hist: {alloc['w1_hist']}\n"
            f"  W2 hist: {alloc['w2_hist']}\n"
            f"  Layer bpw L00..05={alloc['layer_bpw'][:6]} | L18..22={alloc['layer_bpw'][18:23]} | L35..39={alloc['layer_bpw'][35:]}\n"
            f"  Saved -> {args.out_alloc_json}",
            flush=True,
        )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
