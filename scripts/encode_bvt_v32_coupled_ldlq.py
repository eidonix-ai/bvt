#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Production Multi-GPU BVT v3.2 + Coupled Down-Projection LDLQ + Joint w2 Expert Gain Encoder & Verifier.

Pure `src/trellis_residual/` upgrade of BVT v3.1 (100% self-contained, zero external codec dependencies):
  - Feature 1: Coalesced 2-bit `delta-UE8M0` per-32 `sfb` (`+0.0625 bpw`, 0 B SMEM, 0 `base_ue8m0` array:
               per-row base folded into FP16 `row_scale` so `sfb = 127 + delta2` -> exact `{1,2,4,8}x`).
  - Feature 2: Hybrid `R400_DUAL2` (`RATE = 8`: `2x R200_S32`, `shift = 2`, `4.00 + 0.0625 bpw`, 0 extra
               scale bits; `sfb_lo = 125 + delta2` -> exact `0.25x` in same FP32 accumulator).
  - Feature 3: Baked-in PDL barrier fixes, all 22 kernels `0` spills / `0` stack / `0` `.bss`,
               `flare_bvt_v32_moe` + `DS41-BVT-V3-MEGA` Stage-2 FP16 ABI + `--save-w-ldlq-dir` ready!

Modes:
  - `--mode encode`       : Multi-GPU (`--gpus 0,1,...`) full-model or layer-subset encoder -> Flare-ready
                            `layer_XX_r{0,1}.{safetensors,json}` BVT v3.2 shards (`format="bvt_v32"`).
  - `--mode smoke-layer`  : End-to-end real DS41 `L00` shard encode (exercising ALL 9 rates incl. `R400_DUAL2`
                            + real `delta2`) -> `flare_bvt_v32_moe` reload -> `flare::bvt_v32_moe_forward`
                            + `DS41-BVT-V3-MEGA` Stage-2 FP16 ABI + `H512` Stage-3 cancellation + `3x` CUDA-graph
                            determinism (`0.0`) + `-1` masked slot == `0.0`.
"""
from __future__ import annotations

import argparse
import csv
import gc
import heapq
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.flare_bvt_v32_moe._prepared import PreparedBVTv32MoE
from src.flare_bvt_v32_moe._weights import (
    BVTv32MoEWeights,
    expert_code_bytes_v32,
    expert_sfb_delta_bytes_v32,
    load_bvt_v32_layer_from_dir,
    make_bvt_v32_moe_weights,
    save_bvt_v32_layer_dir,
)
from src.trellis_residual.bvt_v32 import (
    BVT32_RATE_SPECS,
    K32_PERM,
    QMMA_LANE128_TO_H128,
    encode_bvt32_matrix,
    fuse_w2_h512_left,
    fwht128_torch,
    fwht512_torch,
    permute_h128_to_lane128,
    prepare_bvt32_hpack_chol,
    quant_blk32_viterbi_exact_v32,
    unpermute_lane128_to_h128,
)
from src.trellis_residual.bvt_v32_cuda import load_bvt32_lib, pack_bvt32_from_enc
from src.trellis_residual.calibration_qc import (
    build_allocation_qc,
    format_allocation_qc,
    load_layer_sensitivity,
    write_allocation_qc,
)


# =============================================================================
# 1. Model Geometry & Rate Menus
# =============================================================================

FLASH_MOE_LAYERS: Tuple[int, ...] = (
    5, 7, 9, 12, 14, 16, 19, 21, 23, 26, 28, 30, 33, 35, 37, 40, 42, 44,
    47, 49, 51, 53, 56, 58, 60, 63, 65, 67, 70, 72, 74, 77, 79, 81, 84, 86,
)
DS41_MOE_LAYERS: Tuple[int, ...] = tuple(range(40))

MXFP4_LUT_16 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

RATE_MENUS: Dict[str, Tuple[int, ...]] = {
    "v32_dual2": (1, 2, 3, 4, 5, 6, 8),       # {2.00..3.50, 4.00_DUAL2} + 0.0625 delta2 (DEFAULT!)
    "v32_all9": (0, 1, 2, 3, 4, 5, 6, 7, 8),  # All 9 rates incl. 1.75 & 4.00_DUAL2
    "v32_ldg2_dual2": (1, 3, 5, 8),           # Fastest 2-LDG {2.00, 2.50, 3.00} + 4.00_DUAL2
    "v32_d2_only": (1, 2, 3, 4, 5, 6),        # Single-plane {2.00..3.50} + delta2 (<=+3.8% latency everywhere!)
    "v32_ldg2_d2": (1, 3, 5),                 # Fastest 2-LDG single-plane + delta2
}


@dataclass(frozen=True)
class ModelConfig:
    key: str
    num_experts: int
    hidden_in: int
    inter_full: int
    inter_tp2: int
    fc1_tp2: int
    top_k: int
    moe_layers: Tuple[int, ...]
    activation: str
    clamp_scale: float
    fuse_w2_h512: bool
    default_bpw: float
    index_filename: str


MODEL_CONFIGS: Dict[str, ModelConfig] = {
    "ds41": ModelConfig(
        key="ds41",
        num_experts=384,
        hidden_in=5120,
        inter_full=2304,
        inter_tp2=1152,
        fc1_tp2=2304,
        top_k=6,
        moe_layers=DS41_MOE_LAYERS,
        activation="silu",
        clamp_scale=10.0,
        fuse_w2_h512=True,
        default_bpw=2.50,
        index_filename="model.safetensors.index.json",
    ),
    "flash422b": ModelConfig(
        key="flash422b",
        num_experts=512,
        hidden_in=1536,
        inter_full=7168,
        inter_tp2=3584,
        fc1_tp2=3584,
        top_k=10,
        moe_layers=FLASH_MOE_LAYERS,
        activation="clamped_relu2",
        clamp_scale=16.0,
        fuse_w2_h512=False,
        default_bpw=2.42,
        index_filename="consolidated.safetensors.index.json",
    ),
}


def swiglu_cap10(g: torch.Tensor, u: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
    gf = g.float().clamp(max=limit)
    uf = u.float().clamp(min=-limit, max=limit)
    return F.silu(gf) * uf


def clamped_relu2_16(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    return torch.relu(clamp_scale * torch.tanh(x.float() / clamp_scale)).square()


# =============================================================================
# 2. Native MXFP4 Loaders
# =============================================================================

@torch.no_grad()
def load_ds41_experts(
    layer: int,
    model_dir: Path,
    wmap: Dict[str, str],
    device: torch.device,
    expert_ids: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from safetensors import safe_open

    ids = list(range(384)) if expert_ids is None else [int(e) for e in expert_ids]
    lut = torch.from_numpy(MXFP4_LUT_16).to(device)
    w1 = torch.empty((len(ids), 2304, 5120), dtype=torch.bfloat16, device="cpu")
    w3 = torch.empty((len(ids), 2304, 5120), dtype=torch.bfloat16, device="cpu")
    w2 = torch.empty((len(ids), 5120, 2304), dtype=torch.bfloat16, device="cpu")

    by_file: Dict[str, List[Tuple[int, int, str]]] = {}
    for pos_i, e in enumerate(ids):
        for proj in ("w1", "w3", "w2"):
            kw = f"layers.{layer}.ffn.experts.{e}.{proj}.weight"
            by_file.setdefault(wmap[kw], []).append((pos_i, e, proj))

    for fname, items in by_file.items():
        with safe_open(str(model_dir / fname), framework="pt", device="cpu") as f:
            for pos_i, e, proj in items:
                kw = f"layers.{layer}.ffn.experts.{e}.{proj}.weight"
                ks = f"layers.{layer}.ffn.experts.{e}.{proj}.scale"
                wu8 = f.get_tensor(kw).view(torch.uint8).to(device)
                su8 = f.get_tensor(ks).view(torch.uint8).to(device)
                codes = torch.stack((wu8 & 15, wu8 >> 4), dim=-1).flatten(-2).long()
                vals = lut[codes].reshape(wu8.shape[0], -1, 32)
                sc = torch.ldexp(torch.ones_like(su8, dtype=torch.float32), su8.int() - 127)
                deq = (vals * sc.unsqueeze(-1)).flatten(-2).to(torch.bfloat16).cpu()
                if proj == "w1":
                    w1[pos_i] = deq
                elif proj == "w3":
                    w3[pos_i] = deq
                else:
                    w2[pos_i] = deq
    return w1, w3, w2


@torch.no_grad()
def load_flash422b_experts(
    layer: int,
    model_dir: Path,
    wmap: Dict[str, str],
    device: torch.device,
    expert_ids: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    from safetensors import safe_open

    ids = list(range(512)) if expert_ids is None else [int(e) for e in expert_ids]
    lut = torch.from_numpy(MXFP4_LUT_16).to(device)
    w1 = torch.empty((len(ids), 7168, 1536), dtype=torch.bfloat16, device="cpu")
    w2 = torch.empty((len(ids), 1536, 7168), dtype=torch.bfloat16, device="cpu")

    by_file: Dict[str, List[Tuple[int, int, str]]] = {}
    for pos_i, e in enumerate(ids):
        for proj in ("w1", "w2"):
            kw = f"layers.{layer}.experts.{e}.{proj}.weight"
            by_file.setdefault(wmap[kw], []).append((pos_i, e, proj))

    for fname, items in by_file.items():
        with safe_open(str(model_dir / fname), framework="pt", device="cpu") as f:
            for pos_i, e, proj in items:
                kw = f"layers.{layer}.experts.{e}.{proj}.weight"
                ks = f"layers.{layer}.experts.{e}.{proj}.weight_scale"
                wu8 = f.get_tensor(kw).view(torch.uint8).to(device)
                su8 = f.get_tensor(ks).view(torch.uint8).to(device)
                codes = torch.stack((wu8 & 15, wu8 >> 4), dim=-1).flatten(-2).long()
                vals = lut[codes].reshape(wu8.shape[0], -1, 32)
                sc = torch.ldexp(torch.ones_like(su8, dtype=torch.float32), su8.int() - 127)
                deq = (vals * sc.unsqueeze(-1)).flatten(-2).to(torch.bfloat16).cpu()
                if proj == "w1":
                    w1[pos_i] = deq
                else:
                    w2[pos_i] = deq
    return w1, w2


# =============================================================================
# 3. Exact BVT v3.2 Convex Water-Filling Allocator (incl. +0.0625 bpw delta2!)
# =============================================================================

def solve_bvt32_rate_allocation(
    importance: np.ndarray,
    *,
    target_bpw: float,
    w1_weights_per_exp: int,
    w2_weights_per_exp: int,
    row_scale_bytes_per_exp: int,
    meta_bytes_per_exp: int = 18,
    allowed_rates: Sequence[int] = (1, 2, 3, 4, 5, 6, 8),
    min_rate: int = 0,
    w2_importance_mult: float = 0.70,
    include_delta2_overhead: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Exact greedy marginal-distortion-per-byte water-filling over BVT v3.2 rates (incl. R400_DUAL2 & +0.0625 delta2)."""
    imp = np.asarray(importance, dtype=np.float64).reshape(-1)
    n_exp = imp.size
    imp = np.maximum(imp, np.mean(imp) * 0.05 + 1e-12)
    # Deduplicate same-bpw rates (prefer lower MSE: R400_DUAL2 beats R400_RAW at 4.00 bpw!)
    by_bpw: Dict[float, Tuple[float, int]] = {}
    for r in allowed_rates:
        ri = int(r)
        if ri < int(min_rate):
            continue
        sp = BVT32_RATE_SPECS[ri]
        if sp.code_bpw not in by_bpw or sp.n01_mse < by_bpw[sp.code_bpw][0]:
            by_bpw[sp.code_bpw] = (sp.n01_mse, ri)
    pts = [(bpw, mse, r) for bpw, (mse, r) in sorted(by_bpw.items())]
    assert len(pts) >= 1

    # Convex lower hull of (bpw, n01_mse)
    hull: List[Tuple[float, float, int]] = []
    for p in pts:
        while len(hull) >= 2:
            x1, y1, _ = hull[-2]
            x2, y2, _ = hull[-1]
            x3, y3, _ = p
            if (y2 - y1) * (x3 - x2) >= (y3 - y2) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append(p)
    hull_rates = [p[2] for p in hull]
    hull_bpw = [p[0] for p in hull]
    hull_mse = [p[1] for p in hull]

    total_w = n_exp * (w1_weights_per_exp + w2_weights_per_exp)
    budget_bytes = int(math.floor(total_w * float(target_bpw) / 8.0))
    d2_bytes = (total_w // 128) if include_delta2_overhead else 0  # 2 bits per 32 weights = 1 byte per 128 weights
    overhead_bytes = n_exp * (row_scale_bytes_per_exp + meta_bytes_per_exp) + d2_bytes
    code_budget = budget_bytes - overhead_bytes

    w1_idx = np.zeros(n_exp, dtype=np.int32)
    w2_idx = np.zeros(n_exp, dtype=np.int32)
    cur_code_bytes = int(round(total_w * hull_bpw[0] / 8.0))

    heap: List[Tuple[float, int, int, int, int]] = []

    def _push(proj: int, e: int, idx: int) -> None:
        if idx + 1 >= len(hull_rates):
            return
        w_cnt = w1_weights_per_exp if proj == 0 else w2_weights_per_exp
        mult = 1.0 if proj == 0 else w2_importance_mult
        db = int(round(w_cnt * (hull_bpw[idx + 1] - hull_bpw[idx]) / 8.0))
        dg = imp[e] * mult * (hull_mse[idx] - hull_mse[idx + 1])
        heapq.heappush(heap, (-dg / max(db, 1), proj, e, idx + 1, db))

    for e in range(n_exp):
        _push(0, e, 0)
        _push(1, e, 0)

    while heap:
        neg_slope, proj, e, nxt, db = heapq.heappop(heap)
        if cur_code_bytes + db > code_budget:
            continue
        cur_code_bytes += db
        if proj == 0:
            w1_idx[e] = nxt
        else:
            w2_idx[e] = nxt
        _push(proj, e, nxt)

    w1_rates = np.array([hull_rates[i] for i in w1_idx], dtype=np.uint8)
    w2_rates = np.array([hull_rates[i] for i in w2_idx], dtype=np.uint8)
    total_res = cur_code_bytes + overhead_bytes
    stats = {
        "target_bpw": float(target_bpw),
        "code_bpw": round(8.0 * cur_code_bytes / total_w, 6),
        "sfb_delta_bpw": round(8.0 * d2_bytes / total_w, 6),
        "effective_bpw": round(8.0 * total_res / total_w, 6),
        "code_bytes": int(cur_code_bytes),
        "sfb_delta_bytes": int(d2_bytes),
        "overhead_bytes": int(overhead_bytes),
        "total_bytes": int(total_res),
        "budget_bytes": int(budget_bytes),
        "hull_rates": hull_rates,
        "w1_hist": {str(int(k)): int(v) for k, v in zip(*np.unique(w1_rates, return_counts=True))},
        "w2_hist": {str(int(k)): int(v) for k, v in zip(*np.unique(w2_rates, return_counts=True))},
    }
    return w1_rates, w2_rates, stats


# =============================================================================
# 4. KL-LDLQ Weighting, eff_rank Damping, Coupled W2, Joint Gain b & W_ldlq
# =============================================================================

def compute_kl_token_weights(
    w_e: torch.Tensor,
    g_tok: Optional[torch.Tensor] = None,
    *,
    clip_lo: float = 0.25,
    clip_hi: float = 8.0,
    power: float = 0.5,
) -> torch.Tensor:
    if g_tok is None:
        return w_e
    gf = g_tok.to(device=w_e.device, dtype=torch.float32).clamp(min=1e-12)
    g_mean = gf.mean().clamp(min=1e-12)
    g_norm = (gf / g_mean).clamp(min=float(clip_lo), max=float(clip_hi))
    return w_e * g_norm.pow(0.5 * float(power))


def compute_hessian_eff_rank(H: torch.Tensor) -> float:
    hf = H.detach().float()
    tr = float(hf.diagonal().sum().item())
    tr2 = float((hf * hf).sum().item())
    if tr <= 1e-18 or tr2 <= 1e-30:
        return 1.0
    return max(1.0, (tr * tr) / tr2)


def compute_eff_rank_adaptive_damp(
    H: torch.Tensor,
    base_damp: float,
    *,
    n_eff: float,
    dim: int,
    max_damp: float = 0.50,
) -> Tuple[float, float]:
    eff_rank = compute_hessian_eff_rank(H)
    denom = max(min(float(n_eff), float(eff_rank) * 4.0), 1.0)
    lam_scale = float(base_damp) * (1.0 + 2.0 * float(dim) / denom)
    return min(lam_scale, float(max_damp)), float(eff_rank)


def _unpack_d2_nk32(d2_packed_nk: torch.Tensor) -> torch.Tensor:
    """Unpack `[N, K//128]` packed 2-bit delta2 -> `[N, K//32]` uint8 in `{0,1,2,3}` (`[n_k128, 4_ks]`)."""
    N, n_k128 = d2_packed_nk.shape
    return torch.stack([(d2_packed_nk >> (2 * ks)) & 3 for ks in range(4)], dim=-1).reshape(N, n_k128 * 4).to(torch.uint8)


def _d2_nk32_to_lane128_mult(delta2_nk32: torch.Tensor, dev: torch.device) -> torch.Tensor:
    """Broadcast `[N, K//32]` (`[N, K//128, 4_ks]`) delta2 -> `[N, K]` in `lane128` (`[n_k128, 4_t, 4_ks, 8_j]`) order."""
    N, n_k32 = delta2_nk32.shape
    n_k128 = n_k32 // 4
    d2_f = torch.exp2(delta2_nk32.to(device=dev, dtype=torch.float32)).reshape(N, n_k128, 1, 4, 1)
    return d2_f.expand(N, n_k128, 4, 4, 8).reshape(N, n_k128 * 128)


@torch.no_grad()
def recover_bvt32_w_ldlq_exact(
    W_target: torch.Tensor,
    Q_eff_lane: torch.Tensor,     # [M, K] FP32 effective lattice values (already incl. 0.25*q_lo for DUAL2, pre-delta2)
    rs_final_fp16: torch.Tensor,  # [M] FP16 exported row scale (incl. folded beta_e * b_e)
    delta2_nk32: torch.Tensor,    # [M, K // 32] uint8 delta2 in {0,1,2,3}
    H_in: torch.Tensor,
    rate_id: int,
    *,
    gain_total: float = 1.0,
    fuse_w2_h512: bool = False,
    bisect_steps: int = 6,
    boundary_backoff: float = 0.96,
    max_resid_abs: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Recover continuous pre-rounding `W_ldlq` (BF16) for BVT v3.2 QAT/QAD warm-start (supports delta2 + DUAL2)."""
    dev = W_target.device
    M, K = W_target.shape
    rs_f32 = rs_final_fp16.to(device=dev, dtype=torch.float16).float().clamp(min=1e-6)
    d2_mult = _d2_nk32_to_lane128_mult(delta2_nk32, dev)
    eff_scale = rs_f32[:, None] * d2_mult

    W_work = fuse_w2_h512_left(W_target.float()) if fuse_w2_h512 else W_target.float()
    W_enc = permute_h128_to_lane128(fwht128_torch(W_work))
    x_0 = (W_enc * float(gain_total)) / eff_scale.clamp(min=1e-12)
    q_cal = Q_eff_lane.to(device=dev, dtype=torch.float32)

    H0 = 0.5 * (H_in.to(device=dev, dtype=torch.float32) + H_in.to(device=dev, dtype=torch.float32).t())
    H_rot = fwht128_torch(fwht128_torch(H0).t()).t()
    perm_full = (
        torch.arange(K // 128, device=dev)[:, None] * 128
        + torch.from_numpy(QMMA_LANE128_TO_H128).to(dev)[None, :]
    ).reshape(-1)
    H_enc = H_rot.index_select(0, perm_full).index_select(1, perm_full)

    G = (q_cal - x_0) @ H_enc
    n_blk32 = K // 32
    r_ldlq = torch.empty_like(q_cal)
    eye32 = torch.eye(32, dtype=torch.float32, device=dev)
    for b in range(n_blk32):
        c0, c1 = 32 * b, 32 * b + 32
        H_bb = H_enc[c0:c1, c0:c1]
        tr_b = float(H_bb.diagonal().mean().item())
        H_reg = H_bb + max(1e-6 * max(tr_b, 1e-6), 1e-10) * eye32
        try:
            L_bb = torch.linalg.cholesky(H_reg)
            step_b = torch.cholesky_solve(G[:, c0:c1].T, L_bb).T
        except RuntimeError:
            step_b = torch.linalg.lstsq(H_reg, G[:, c0:c1].T).solution.T
        r_ldlq[:, c0:c1] = (-step_b).clamp(-max_resid_abs, max_resid_abs)

    W_hat_work = fwht128_torch(unpermute_lane128_to_h128(q_cal * eff_scale))
    W_hat_cal = (fuse_w2_h512_left(W_hat_work) if fuse_w2_h512 else W_hat_work).to(torch.bfloat16)
    h_unit = torch.ones((32,), device=dev, dtype=torch.float32)
    is_dual = BVT32_RATE_SPECS[int(rate_id)].is_dual2

    def _quant_check(v_flat: torch.Tensor) -> torch.Tensor:
        if is_dual:
            q_hi, _ = quant_blk32_viterbi_exact_v32(v_flat, h_unit, 1, return_u_steps=False)
            q_lo, _ = quant_blk32_viterbi_exact_v32(4.0 * (v_flat - q_hi), h_unit, 1, return_u_steps=False)
            return q_hi + 0.25 * q_lo
        q_chk, _ = quant_blk32_viterbi_exact_v32(v_flat, h_unit, int(rate_id), return_u_steps=False)
        return q_chk

    def _eval_alpha(alpha_blk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a_exp = alpha_blk.repeat_interleave(32, dim=1)
        w_cand_work = fwht128_torch(unpermute_lane128_to_h128((q_cal + a_exp * r_ldlq) * eff_scale))
        w_cand = (fuse_w2_h512_left(w_cand_work) if fuse_w2_h512 else w_cand_work).to(torch.bfloat16)
        w_cand_in = fuse_w2_h512_left(w_cand.float()) if fuse_w2_h512 else w_cand.float()
        v_cand = permute_h128_to_lane128(fwht128_torch(w_cand_in)) / eff_scale.clamp(min=1e-12)
        q_chk = _quant_check(v_cand.reshape(-1, 32))
        ok = (q_chk.reshape(M, n_blk32, 32) == q_cal.reshape(M, n_blk32, 32)).all(dim=2)
        return w_cand, ok

    alpha_one = torch.ones((M, n_blk32), dtype=torch.float32, device=dev)
    W_ldlq_bf16, ok_one = _eval_alpha(alpha_one)
    if not ok_one.all():
        alpha_lo = torch.where(ok_one, alpha_one, torch.zeros_like(alpha_one))
        alpha_hi = torch.ones_like(alpha_one)
        active = ~ok_one
        for _ in range(bisect_steps):
            alpha_mid = torch.where(active, 0.5 * (alpha_lo + alpha_hi), alpha_lo)
            _, ok_mid = _eval_alpha(alpha_mid)
            alpha_lo = torch.where(active & ok_mid, alpha_mid, alpha_lo)
            alpha_hi = torch.where(active & (~ok_mid), alpha_mid, alpha_hi)
        alpha_final = torch.where(ok_one, alpha_one, alpha_lo * float(boundary_backoff))
        W_ldlq_bf16, ok_final = _eval_alpha(alpha_final)
        for _ in range(6):
            if ok_final.all():
                break
            alpha_final = torch.where(ok_final, alpha_final, alpha_final * 0.5)
            W_ldlq_bf16, ok_final = _eval_alpha(alpha_final)
        if not ok_final.all():
            alpha_final = torch.where(ok_final, alpha_final, torch.zeros_like(alpha_final))
            W_ldlq_bf16, ok_final = _eval_alpha(alpha_final)
    else:
        alpha_final = alpha_one
        ok_final = ok_one

    mismatches = int((~ok_final).sum().item())
    stats = {
        "mismatches": mismatches,
        "frac_alpha_1": round(float(ok_one.float().mean().item()), 4),
        "mean_alpha": round(float(alpha_final.mean().item()), 4),
    }
    return W_ldlq_bf16.contiguous(), W_hat_cal.contiguous(), stats


@torch.no_grad()
def solve_coupled_w2_bvt32(
    A_0: torch.Tensor,
    A_q: torch.Tensor,
    D_0: torch.Tensor,
    w_e: torch.Tensor,
    rate_id: int,
    *,
    Y_0_override: Optional[torch.Tensor] = None,
    damp_down: float = 0.05,
    eff_rank_adaptive_damp: bool = False,
    scale_iters: int = 2,
    fuse_w2_h512: bool = False,
    enable_delta2: bool = True,
    final_h_scale: bool = True,
    use_wava: bool = False,
    wava_revs: int = 2,
    accept_only_if_better: bool = True,
) -> Dict[str, Any]:
    """Coupled Down-Projection Ridge Refit + BVT v3.2 GPU Viterbi + Block-32 LDLQ (with delta2 + R400_DUAL2)."""
    dev = A_q.device
    m = int(A_q.shape[0])
    H_dim, I_dim = int(D_0.shape[0]), int(D_0.shape[1])
    Y_0 = torch.matmul(A_0, D_0.t()) if Y_0_override is None else Y_0_override

    if m >= 128:
        m_fit = int(round(0.85 * m))
        A_0_fit, A_q_fit, Y_0_fit, w_fit = A_0[:m_fit], A_q[:m_fit], Y_0[:m_fit], w_e[:m_fit]
        A_q_val, Y_0_val = A_q[m_fit:], Y_0[m_fit:]
    else:
        A_0_fit, A_q_fit, Y_0_fit, w_fit = A_0, A_q, Y_0, w_e
        A_q_val, Y_0_val = A_q, Y_0

    r2 = (w_fit * w_fit).clamp(min=1e-8)
    r2_sum = float(r2.sum().item())
    r4_sum = float((r2 * r2).sum().item())
    n_eff = (r2_sum * r2_sum) / max(r4_sum, 1e-12)
    inv_r2 = 1.0 / max(r2_sum, 1e-12)

    H_a0 = torch.matmul(A_0_fit.t(), A_0_fit) * inv_r2
    H_a0 = 0.5 * (H_a0 + H_a0.t())
    enc_std = encode_bvt32_matrix(
        D_0,
        rate_id=int(rate_id),
        H_in=H_a0,
        damp=0.03,
        scale_iters=int(scale_iters),
        apply_h128=True,
        fuse_w2_h512=fuse_w2_h512,
        qmma_col_order=True,
        verify_e2m1=False,
        enable_delta2=enable_delta2,
        final_h_scale=final_h_scale,
        use_wava=use_wava,
        wava_revs=wava_revs,
    )

    H_aq = torch.matmul(A_q_fit.t(), A_q_fit) * inv_r2
    H_aq = 0.5 * (H_aq + H_aq.t())
    tr_aq = float(H_aq.diagonal().mean().item())
    if eff_rank_adaptive_damp:
        lam_scale, eff_rank_aq = compute_eff_rank_adaptive_damp(H_aq, damp_down, n_eff=n_eff, dim=I_dim)
    else:
        eff_rank_aq = compute_hessian_eff_rank(H_aq)
        lam_scale = float(damp_down) * (1.0 + 2.0 * float(I_dim) / max(n_eff, 1.0))
    lam = max(lam_scale * tr_aq, 1e-5)
    H_d = H_aq + lam * torch.eye(I_dim, dtype=torch.float32, device=dev)

    rhs_T = torch.matmul(A_q_fit.t(), Y_0_fit) * inv_r2 + lam * D_0.t()
    try:
        L_ch = torch.linalg.cholesky(H_d)
        D_star = torch.cholesky_solve(rhs_T, L_ch).t().contiguous()
    except torch.linalg.LinAlgError:
        H_d64 = H_aq.double() + max(lam * 4.0, 1e-4) * torch.eye(I_dim, dtype=torch.float64, device=dev)
        L_ch = torch.linalg.cholesky(H_d64)
        D_star = torch.cholesky_solve(rhs_T.double(), L_ch).t().float().contiguous()
        H_d = H_d64.float()

    enc_cpl = encode_bvt32_matrix(
        D_star,
        rate_id=int(rate_id),
        H_in=H_d,
        damp=0.0,
        scale_iters=int(scale_iters),
        apply_h128=True,
        fuse_w2_h512=fuse_w2_h512,
        qmma_col_order=True,
        verify_e2m1=False,
        enable_delta2=enable_delta2,
        final_h_scale=final_h_scale,
        use_wava=use_wava,
        wava_revs=wava_revs,
    )

    en_val = max(float(Y_0_val.pow(2).sum(dtype=torch.float64).item()), 1e-12)
    sse_std = float((Y_0_val - torch.matmul(A_q_val, enc_std["W_hat"].t())).pow(2).sum(dtype=torch.float64).item())
    sse_cpl = float((Y_0_val - torch.matmul(A_q_val, enc_cpl["W_hat"].t())).pow(2).sum(dtype=torch.float64).item())
    nse_std = sse_std / en_val
    nse_cpl = sse_cpl / en_val

    accepted = (not accept_only_if_better) or (nse_cpl <= nse_std)
    return {
        "accepted": bool(accepted),
        "enc_chosen": enc_cpl if accepted else enc_std,
        "enc_std": enc_std,
        "enc_cpl": enc_cpl,
        "nse_std_val": nse_std,
        "nse_cpl_val": nse_cpl,
        "lam": float(lam),
        "eff_rank": float(eff_rank_aq),
        "D_star": D_star,
        "H_d": H_d,
        "H_a0": H_a0,
    }


@torch.no_grad()
def solve_joint_expert_gain(
    G_b: torch.Tensor,
    rhs_b: torch.Tensor,
    *,
    gain_damp: float = 0.05,
    gain_clip: Tuple[float, float] = (0.90, 1.10),
) -> torch.Tensor:
    E = int(G_b.shape[0])
    dev = G_b.device
    G_sym = 0.5 * (G_b + G_b.t())
    diag = G_sym.diagonal()
    pos_diag = diag[diag > 0]
    tr_gb = float(pos_diag.mean().item()) if pos_diag.numel() > 0 else 1.0
    lam_b = float(gain_damp) * max(tr_gb, 1e-6)
    eye_e = torch.eye(E, dtype=torch.float64, device=dev)
    ones_e = torch.ones((E,), dtype=torch.float64, device=dev)
    b_vec = torch.linalg.solve(G_sym + lam_b * eye_e, rhs_b + lam_b * ones_e)
    return b_vec.clamp(gain_clip[0], gain_clip[1]).float()


def _sample_cov_activations(H_in: torch.Tensor, n_tokens: int, seed: int, device: torch.device) -> torch.Tensor:
    Hs = 0.5 * (H_in.to(device=device, dtype=torch.float32) + H_in.to(device=device, dtype=torch.float32).t())
    evals, evecs = torch.linalg.eigh(Hs)
    evals = evals.clamp(min=0.0)
    F_mat = evecs * evals.sqrt().unsqueeze(0)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    half = n_tokens // 2
    z = torch.randn((half, Hs.shape[0]), generator=gen, device=device, dtype=torch.float32)
    z = torch.cat([z, -z], dim=0)
    if z.shape[0] < n_tokens:
        z = torch.cat([z, torch.randn((n_tokens - z.shape[0], Hs.shape[0]), generator=gen, device=device)], dim=0)
    return (z @ F_mat.t()).contiguous()


def _build_structured_hessian(H_dim: int, layer_idx: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(20261221 + layer_idx * 97)
    U, _ = torch.linalg.qr(torch.randn((H_dim, H_dim), generator=gen, dtype=torch.float32))
    idx = torch.arange(1, H_dim + 1, dtype=torch.float32)
    eig = idx.pow(-0.85)
    eig[:16] *= 4.0
    eig = eig * (H_dim / eig.sum())
    H_mat = (U * eig.unsqueeze(0)) @ U.t()
    return (0.5 * (H_mat + H_mat.t())).to(device)


# =============================================================================
# 5. Production Multi-GPU Layer Encoder (BVT v3.2)
# =============================================================================

@torch.no_grad()
def encode_single_layer_tp2_v32(
    cfg: ModelConfig,
    layer_idx: int,
    w1_rates_layer: np.ndarray,
    w2_rates_layer: np.ndarray,
    model_dir: Path,
    wmap: Dict[str, str],
    out_dir: Path,
    device: torch.device,
    *,
    H_fc1: Optional[torch.Tensor] = None,
    calib_dir: Optional[Path] = None,
    kl_grad_dir: Optional[Path] = None,
    use_kl_grad: bool = True,
    kl_grad_clip: Tuple[float, float] = (0.25, 8.0),
    kl_grad_power: float = 0.5,
    damp_w1: float = 0.03,
    damp_w2: float = 0.05,
    damp_down: float = 0.05,
    eff_rank_adaptive_damp: bool = True,
    beta_clip: Tuple[float, float] = (0.92, 1.08),
    joint_gain_damp: float = 0.05,
    save_w_ldlq_dir: Optional[Path] = None,
    scale_iters: int = 2,
    n_syn_tokens: int = 8192,
    enable_coupled: bool = True,
    enable_joint_gain: bool = True,
    enable_per_expert_beta: bool = True,
    enable_delta2: bool = True,
    final_h_scale: bool = True,
    use_wava: bool = False,
    wava_revs: int = 2,
    max_experts: Optional[int] = None,
    verify_reload: bool = True,
) -> Dict[str, Any]:
    """Encode one full MoE layer into TP2 Flare-ready `layer_XX_r{0,1}.{safetensors,json}` BVT v3.2 shards."""
    t0 = time.perf_counter()
    E_full = cfg.num_experts
    n_exp = E_full if max_experts is None else min(E_full, int(max_experts))
    expert_ids = list(range(n_exp))

    if cfg.key == "ds41":
        w1_cpu, w3_cpu, w2_cpu = load_ds41_experts(layer_idx, model_dir, wmap, device, expert_ids=expert_ids)
    else:
        w1_cpu, w2_cpu = load_flash422b_experts(layer_idx, model_dir, wmap, device, expert_ids=expert_ids)
        w3_cpu = None
    t_load = time.perf_counter() - t0

    bank_path = (calib_dir / f"layer_{layer_idx:02d}.pt") if calib_dir is not None else None
    exp_tokens: List[Optional[torch.Tensor]] = [None] * n_exp
    exp_weights: List[Optional[torch.Tensor]] = [None] * n_exp
    mix_X: Optional[torch.Tensor] = None
    mix_idx: Optional[torch.Tensor] = None
    mix_rw: Optional[torch.Tensor] = None

    g_layer_tok: Optional[torch.Tensor] = None
    if use_kl_grad and kl_grad_dir is not None:
        gp = kl_grad_dir / f"layer_{layer_idx:02d}_g_tok.pt"
        if gp.is_file():
            gd = torch.load(gp, map_location="cpu", weights_only=True)
            g_layer_tok = (gd["g_tok"] if isinstance(gd, dict) else gd).to(device=device, dtype=torch.float32)

    if bank_path is not None and bank_path.is_file():
        calib = torch.load(bank_path, map_location="cpu", weights_only=True)
        X_all = calib["X"].to(device=device, dtype=torch.float32)
        if use_kl_grad and g_layer_tok is None and "g_tok" in calib:
            g_layer_tok = calib["g_tok"].to(device=device, dtype=torch.float32)
        rids = calib["route_ids"].to(device=device, dtype=torch.int64)
        rw_all = calib.get("route_weights")
        if rw_all is None:
            rw_all = torch.full((rids.shape[0], rids.shape[1]), 1.0 / cfg.top_k, device=device, dtype=torch.float32)
        else:
            rw_all = rw_all.to(device=device, dtype=torch.float32)
        if H_fc1 is None:
            if g_layer_tok is not None and g_layer_tok.numel() == X_all.shape[0]:
                gw_in = compute_kl_token_weights(
                    torch.ones((X_all.shape[0],), device=device, dtype=torch.float32),
                    g_layer_tok, clip_lo=kl_grad_clip[0], clip_hi=kl_grad_clip[1], power=kl_grad_power,
                )
                Xw = X_all * gw_in[:, None]
                H1_dev = (Xw.t() @ Xw) / max(float((gw_in * gw_in).sum().item()), 1e-12)
            else:
                H1_dev = (X_all.t() @ X_all) / max(X_all.shape[0], 1)
        else:
            H1_dev = H_fc1.to(device=device, dtype=torch.float32)
        flat_e = rids.reshape(-1)
        flat_t = torch.arange(rids.shape[0], device=device).repeat_interleave(rids.shape[1])
        flat_w = rw_all.reshape(-1)
        if g_layer_tok is not None and g_layer_tok.numel() == X_all.shape[0]:
            flat_g = g_layer_tok.repeat_interleave(rids.shape[1])
            flat_w = compute_kl_token_weights(
                flat_w, flat_g, clip_lo=kl_grad_clip[0], clip_hi=kl_grad_clip[1], power=kl_grad_power,
            )
        order = torch.argsort(flat_e)
        s_e, s_t, s_w = flat_e[order], flat_t[order], flat_w[order]
        cnts = torch.bincount(s_e, minlength=E_full).cpu().tolist()
        cur = 0
        for e in range(n_exp):
            c = cnts[e]
            if c > 0:
                take = min(c, 2048)
                exp_tokens[e] = s_t[cur : cur + take]
                exp_weights[e] = s_w[cur : cur + take]
            cur += c
        mix_take = min(4096, int(X_all.shape[0]))
        mix_X, mix_idx, mix_rw = X_all[:mix_take], rids[:mix_take], rw_all[:mix_take]
        if g_layer_tok is not None and g_layer_tok.numel() >= mix_take:
            g_m = compute_kl_token_weights(
                torch.ones((mix_take,), device=device, dtype=torch.float32),
                g_layer_tok[:mix_take], clip_lo=kl_grad_clip[0], clip_hi=kl_grad_clip[1], power=kl_grad_power,
            )
            mix_rw = mix_rw * g_m[:, None]
        act_source = "real_layer_bank_kl_weighted" if g_layer_tok is not None else "real_layer_bank"
    else:
        if H_fc1 is not None:
            H1_dev = H_fc1.to(device=device, dtype=torch.float32)
            act_source = "H_fc1_cov_matched"
        else:
            H1_dev = _build_structured_hessian(cfg.hidden_in, layer_idx, device)
            act_source = "structured_spiked_cov"
        X_all = _sample_cov_activations(H1_dev, n_tokens=n_syn_tokens, seed=20261221 + layer_idx * 17, device=device)
        gen = torch.Generator(device=device).manual_seed(20261221 + layer_idx * 31)
        mix_n = min(1024, n_syn_tokens)
        mix_X = X_all[:mix_n]
        mix_idx = torch.randint(0, n_exp, (mix_n, min(cfg.top_k, n_exp)), generator=gen, device=device, dtype=torch.int64)
        mix_rw = torch.rand((mix_n, mix_idx.shape[1]), generator=gen, device=device, dtype=torch.float32) + 0.1
        mix_rw = mix_rw / mix_rw.sum(dim=1, keepdim=True)

    w1_d2_exp_bytes = expert_sfb_delta_bytes_v32(cfg.fc1_tp2, cfg.hidden_in)
    w2_d2_exp_bytes = expert_sfb_delta_bytes_v32(cfg.hidden_in, cfg.inter_tp2)
    # Precompute shared W1 Hessian Cholesky + batched triangular inverses once per layer
    # instead of recomputing 2 * num_experts times across experts and TP ranks.
    H1_chol = prepare_bvt32_hpack_chol(
        H1_dev,
        cfg.hidden_in,
        device,
        damp=damp_w1,
        apply_h128=True,
        qmma_col_order=True,
        need_k128_inv=enable_delta2,
    )
    r_w1_slabs: List[List[np.ndarray]] = [[], []]
    r_w2_slabs: List[List[np.ndarray]] = [[], []]
    r_w1_d2 = [np.empty((n_exp, w1_d2_exp_bytes), dtype=np.uint8), np.empty((n_exp, w1_d2_exp_bytes), dtype=np.uint8)]
    r_w2_d2 = [np.empty((n_exp, w2_d2_exp_bytes), dtype=np.uint8), np.empty((n_exp, w2_d2_exp_bytes), dtype=np.uint8)]
    r_w1_scales = [np.empty((n_exp, cfg.fc1_tp2), dtype=np.float16), np.empty((n_exp, cfg.fc1_tp2), dtype=np.float16)]
    r_w2_scales = [np.empty((n_exp, cfg.hidden_in), dtype=np.float16), np.empty((n_exp, cfg.hidden_in), dtype=np.float16)]

    w1_hat_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
    w2_hat_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
    coupled_accepted = 0
    coupled_tested = 0
    sse_std_sum = 0.0
    sse_cpl_sum = 0.0
    w1_wnse_num = 0.0
    w1_wnse_den = 0.0
    w2_wnse_num = 0.0
    w2_wnse_den = 0.0
    d2_hist = np.zeros((4,), dtype=np.float64)
    d2_mats = 0
    d2_clip_sum = 0.0
    betas_applied: List[float] = []

    w_ldlq_enabled = save_w_ldlq_dir is not None and cfg.key == "ds41"
    w1_q_cache_ldlq: List[Tuple[torch.Tensor, torch.Tensor]] = []
    w2_q_cache_ldlq: List[Tuple[torch.Tensor, torch.Tensor]] = []
    w1_d2_cache_ldlq: List[Tuple[torch.Tensor, torch.Tensor]] = []
    w2_d2_cache_ldlq: List[Tuple[torch.Tensor, torch.Tensor]] = []
    w2_target_cache_ldlq: List[Tuple[torch.Tensor, torch.Tensor]] = []
    w2_h_cache_ldlq: List[Tuple[torch.Tensor, torch.Tensor]] = []

    for e in range(n_exp):
        rid1 = int(w1_rates_layer[e])
        rid2 = int(w2_rates_layer[e])
        if act_source.startswith("real_layer_bank") and exp_tokens[e] is not None and exp_tokens[e].numel() >= 32:
            xe = X_all[exp_tokens[e]]
            we = exp_weights[e]
        else:
            xe = X_all
            we = torch.ones((X_all.shape[0],), device=device, dtype=torch.float32)

        w2_e = w2_cpu[e].to(device=device, dtype=torch.float32)
        if cfg.key == "ds41":
            w1_e = w1_cpu[e].to(device=device, dtype=torch.float32)
            assert w3_cpu is not None
            w3_e = w3_cpu[e].to(device=device, dtype=torch.float32)
            w1_r_list = [
                torch.cat([w1_e[: cfg.inter_tp2], w3_e[: cfg.inter_tp2]], dim=0),
                torch.cat([w1_e[cfg.inter_tp2 :], w3_e[cfg.inter_tp2 :]], dim=0),
            ]
        else:
            w1_e = w1_cpu[e].to(device=device, dtype=torch.float32)
            w1_r_list = [w1_e[: cfg.inter_tp2], w1_e[cfg.inter_tp2 :]]
        w2_r_list = [w2_e[:, : cfg.inter_tp2], w2_e[:, cfg.inter_tp2 :]]

        w1_hats_r: List[torch.Tensor] = []
        w2_hats_r: List[torch.Tensor] = []
        w1_q_r_pair: List[torch.Tensor] = []
        w2_q_r_pair: List[torch.Tensor] = []
        w1_d2_r_pair: List[torch.Tensor] = []
        w2_d2_r_pair: List[torch.Tensor] = []
        w2_tgt_r_pair: List[torch.Tensor] = []
        w2_h_r_pair: List[torch.Tensor] = []

        for tp_r in (0, 1):
            w1_r = w1_r_list[tp_r]
            enc1 = encode_bvt32_matrix(
                w1_r,
                rate_id=rid1,
                H_in=H1_dev,
                hpack_chol=H1_chol,
                damp=damp_w1,
                scale_iters=scale_iters,
                apply_h128=True,
                fuse_w2_h512=False,
                qmma_col_order=True,
                verify_e2m1=False,
                enable_delta2=enable_delta2,
                final_h_scale=final_h_scale,
                use_wava=use_wava,
                wava_revs=wava_revs,
            )
            pk1 = pack_bvt32_from_enc(enc1)
            r_w1_slabs[tp_r].append(pk1["codes"])
            r_w1_d2[tp_r][e] = pk1["sfb_delta"].reshape(w1_d2_exp_bytes)
            r_w1_scales[tp_r][e] = pk1["row_scale_fp16"].numpy()
            w1_hat = enc1["W_hat"]
            w1_hats_r.append(w1_hat)
            d2_hist += np.asarray(enc1["d2_hist"], dtype=np.float64)
            d2_clip_sum += float(enc1["d2_clip_frac"])
            d2_mats += 1
            if w_ldlq_enabled:
                d2_u8 = _unpack_d2_nk32(enc1["d2_packed_nk"])
                d2_m = _d2_nk32_to_lane128_mult(d2_u8, device)
                w1_q_r_pair.append((enc1["Q_eff"].to(device) / d2_m).to(torch.float16).cpu())
                w1_d2_r_pair.append(d2_u8.cpu())
            w1_wnse_num += float((w1_hat - w1_r).pow(2).sum(dtype=torch.float64).item())
            w1_wnse_den += float(w1_r.pow(2).sum(dtype=torch.float64).item())

            w2_r = w2_r_list[tp_r]
            if enable_coupled:
                if cfg.key == "ds41":
                    z0 = F.linear(xe, w1_r)
                    zq = F.linear(xe, w1_hat)
                    A_0_r = swiglu_cap10(z0[:, : cfg.inter_tp2], z0[:, cfg.inter_tp2 :], cfg.clamp_scale) * we[:, None]
                    A_q_r = swiglu_cap10(zq[:, : cfg.inter_tp2], zq[:, cfg.inter_tp2 :], cfg.clamp_scale) * we[:, None]
                else:
                    A_0_r = clamped_relu2_16(F.linear(xe, w1_r), cfg.clamp_scale) * we[:, None]
                    A_q_r = clamped_relu2_16(F.linear(xe, w1_hat), cfg.clamp_scale) * we[:, None]
                res2 = solve_coupled_w2_bvt32(
                    A_0_r, A_q_r, w2_r, we, rid2,
                    damp_down=damp_down,
                    eff_rank_adaptive_damp=eff_rank_adaptive_damp,
                    scale_iters=scale_iters,
                    fuse_w2_h512=cfg.fuse_w2_h512,
                    enable_delta2=enable_delta2,
                    final_h_scale=final_h_scale,
                    use_wava=use_wava,
                    wava_revs=wava_revs,
                    accept_only_if_better=True,
                )
                enc2 = res2["enc_chosen"]
                if w_ldlq_enabled:
                    d2_u8 = _unpack_d2_nk32(enc2["d2_packed_nk"])
                    d2_m = _d2_nk32_to_lane128_mult(d2_u8, device)
                    w2_q_r_pair.append((enc2["Q_eff"].to(device) / d2_m).to(torch.float16).cpu())
                    w2_d2_r_pair.append(d2_u8.cpu())
                    w2_tgt_r_pair.append((res2["D_star"] if res2["accepted"] else w2_r).to(torch.bfloat16).cpu())
                    w2_h_r_pair.append((res2["H_d"] if res2["accepted"] else res2["H_a0"]).to(torch.float32).cpu())
                coupled_tested += 1
                if res2["accepted"]:
                    coupled_accepted += 1
                sse_std_sum += res2["nse_std_val"]
                sse_cpl_sum += res2["nse_cpl_val"] if res2["accepted"] else res2["nse_std_val"]
            else:
                r2_vec = (we * we).clamp(min=1e-8)
                r2_s = max(float(r2_vec.sum().item()), 1e-12)
                r4_s = max(float((r2_vec * r2_vec).sum().item()), 1e-12)
                n_eff_u = (r2_s * r2_s) / r4_s
                H_mid_acc = torch.zeros((cfg.inter_tp2, cfg.inter_tp2), device=device, dtype=torch.float32)
                for c0 in range(0, int(xe.shape[0]), 2048):
                    xc = xe[c0 : c0 + 2048]
                    wc = we[c0 : c0 + 2048]
                    if cfg.key == "ds41":
                        zqc = F.linear(xc, w1_hat)
                        aqc = swiglu_cap10(zqc[:, : cfg.inter_tp2], zqc[:, cfg.inter_tp2 :], cfg.clamp_scale) * wc[:, None]
                    else:
                        aqc = clamped_relu2_16(F.linear(xc, w1_hat), cfg.clamp_scale) * wc[:, None]
                    H_mid_acc.addmm_(aqc.t(), aqc)
                H_a0 = H_mid_acc.div_(r2_s)
                H_a0 = 0.5 * (H_a0 + H_a0.t())
                if eff_rank_adaptive_damp:
                    d2_use, _ = compute_eff_rank_adaptive_damp(H_a0, damp_w2, n_eff=n_eff_u, dim=cfg.inter_tp2)
                else:
                    d2_use = float(damp_w2)
                enc2 = encode_bvt32_matrix(
                    w2_r, rate_id=rid2, H_in=H_a0, damp=d2_use, scale_iters=scale_iters,
                    apply_h128=True, fuse_w2_h512=cfg.fuse_w2_h512, qmma_col_order=True,
                    verify_e2m1=False, enable_delta2=enable_delta2,
                    final_h_scale=final_h_scale, use_wava=use_wava, wava_revs=wava_revs,
                )
                if w_ldlq_enabled:
                    d2_u8 = _unpack_d2_nk32(enc2["d2_packed_nk"])
                    d2_m = _d2_nk32_to_lane128_mult(d2_u8, device)
                    w2_q_r_pair.append((enc2["Q_eff"].to(device) / d2_m).to(torch.float16).cpu())
                    w2_d2_r_pair.append(d2_u8.cpu())
                    w2_tgt_r_pair.append(w2_r.to(torch.bfloat16).cpu())
                    w2_h_r_pair.append(H_a0.to(torch.float32).cpu())

            pk2 = pack_bvt32_from_enc(enc2)
            r_w2_slabs[tp_r].append(pk2["codes"])
            r_w2_d2[tp_r][e] = pk2["sfb_delta"].reshape(w2_d2_exp_bytes)
            r_w2_scales[tp_r][e] = pk2["row_scale_fp16"].numpy()
            w2_hat = enc2["W_hat"]
            w2_hats_r.append(w2_hat)
            d2_hist += np.asarray(enc2["d2_hist"], dtype=np.float64)
            d2_clip_sum += float(enc2["d2_clip_frac"])
            d2_mats += 1
            w2_wnse_num += float((w2_hat - w2_r).pow(2).sum(dtype=torch.float64).item())
            w2_wnse_den += float(w2_r.pow(2).sum(dtype=torch.float64).item())

        if enable_per_expert_beta:
            n_beta = min(int(xe.shape[0]), 2048)
            y_ref_all = torch.zeros((n_beta, cfg.hidden_in), device=device, dtype=torch.float32)
            y_pre_all = torch.zeros((n_beta, cfg.hidden_in), device=device, dtype=torch.float32)
            xc = xe[:n_beta]
            wc = we[:n_beta]
            for tp_r in (0, 1):
                if cfg.key == "ds41":
                    z0c = F.linear(xc, w1_r_list[tp_r])
                    a0c = swiglu_cap10(z0c[:, : cfg.inter_tp2], z0c[:, cfg.inter_tp2 :], cfg.clamp_scale)
                    zqc = F.linear(xc, w1_hats_r[tp_r])
                    aqc = swiglu_cap10(zqc[:, : cfg.inter_tp2], zqc[:, cfg.inter_tp2 :], cfg.clamp_scale)
                else:
                    a0c = clamped_relu2_16(F.linear(xc, w1_r_list[tp_r]), cfg.clamp_scale)
                    aqc = clamped_relu2_16(F.linear(xc, w1_hats_r[tp_r]), cfg.clamp_scale)
                y_ref_all.add_(F.linear(a0c, w2_r_list[tp_r]))
                y_pre_all.add_(F.linear(aqc, w2_hats_r[tp_r]))
            w2_all = (wc * wc).unsqueeze(-1)
            if n_beta >= 128:
                mb_fit = int(round(0.85 * n_beta))
                num_b = float((y_pre_all[:mb_fit] * y_ref_all[:mb_fit] * w2_all[:mb_fit]).sum(dtype=torch.float64).item())
                den_b = float((y_pre_all[:mb_fit] * y_pre_all[:mb_fit] * w2_all[:mb_fit]).sum(dtype=torch.float64).item())
                reg_b = 0.10 if not act_source.startswith("real_layer_bank") else 0.05
                lo_b, hi_b = float(beta_clip[0]), float(beta_clip[1])
                beta_cand = float(np.clip((num_b + reg_b * den_b) / ((1.0 + reg_b) * den_b + 1e-12), lo_b, hi_b)) if den_b > 1e-12 else 1.0
                sse_val_1 = float(((y_ref_all[mb_fit:] - y_pre_all[mb_fit:]).pow(2) * w2_all[mb_fit:]).sum(dtype=torch.float64).item())
                sse_val_b = float(((y_ref_all[mb_fit:] - y_pre_all[mb_fit:] * beta_cand).pow(2) * w2_all[mb_fit:]).sum(dtype=torch.float64).item())
                beta_e = beta_cand if sse_val_b < sse_val_1 else 1.0
            else:
                num_b = float((y_pre_all * y_ref_all * w2_all).sum(dtype=torch.float64).item())
                den_b = float((y_pre_all * y_pre_all * w2_all).sum(dtype=torch.float64).item())
                reg_b = 0.10
                lo_b, hi_b = float(beta_clip[0]), float(beta_clip[1])
                beta_e = float(np.clip((num_b + reg_b * den_b) / ((1.0 + reg_b) * den_b + 1e-12), lo_b, hi_b)) if den_b > 1e-12 else 1.0
            for tp_r in (0, 1):
                r_w2_scales[tp_r][e] = (r_w2_scales[tp_r][e].astype(np.float32) * beta_e).astype(np.float16)
                w2_hats_r[tp_r] = w2_hats_r[tp_r] * beta_e
            betas_applied.append(beta_e)

        if enable_joint_gain:
            w1_hat_cache.append((w1_hats_r[0].to(torch.bfloat16).cpu(), w1_hats_r[1].to(torch.bfloat16).cpu()))
            w2_hat_cache.append((w2_hats_r[0].to(torch.bfloat16).cpu(), w2_hats_r[1].to(torch.bfloat16).cpu()))
        if w_ldlq_enabled:
            w1_q_cache_ldlq.append((w1_q_r_pair[0], w1_q_r_pair[1]))
            w2_q_cache_ldlq.append((w2_q_r_pair[0], w2_q_r_pair[1]))
            w1_d2_cache_ldlq.append((w1_d2_r_pair[0], w1_d2_r_pair[1]))
            w2_d2_cache_ldlq.append((w2_d2_r_pair[0], w2_d2_r_pair[1]))
            w2_target_cache_ldlq.append((w2_tgt_r_pair[0], w2_tgt_r_pair[1]))
            w2_h_cache_ldlq.append((w2_h_r_pair[0], w2_h_r_pair[1]))

    joint_gain_applied = False
    gain_stats: Dict[str, Any] = {"enabled": bool(enable_joint_gain), "applied": False}
    b_vec: Optional[torch.Tensor] = None
    if enable_joint_gain and mix_X is not None and mix_idx is not None and mix_rw is not None:
        m_tot = int(mix_X.shape[0])
        m_fit = int(round(0.75 * m_tot))
        G_b = torch.zeros((n_exp, n_exp), dtype=torch.float64, device=device)
        rhs_b = torch.zeros((n_exp,), dtype=torch.float64, device=device)

        def _eval_tokens(x_tok: torch.Tensor, idx_tok: torch.Tensor, rw_tok: torch.Tensor):
            nt, kk = int(idx_tok.shape[0]), int(idx_tok.shape[1])
            y_ref = torch.zeros((nt, cfg.hidden_in), dtype=torch.float32, device=device)
            y_hat_k = torch.zeros((nt, kk, cfg.hidden_in), dtype=torch.float32, device=device)
            for eid in torch.unique(idx_tok).cpu().tolist():
                if eid < 0 or eid >= n_exp:
                    continue
                t_pos, k_pos = (idx_tok == eid).nonzero(as_tuple=True)
                if t_pos.numel() == 0:
                    continue
                xt = x_tok[t_pos]
                wt = rw_tok[t_pos, k_pos].unsqueeze(-1)
                w2_0 = w2_cpu[eid].to(device=device, dtype=torch.float32)
                if cfg.key == "ds41":
                    assert w3_cpu is not None
                    a0 = swiglu_cap10(
                        F.linear(xt, w1_cpu[eid].to(device=device, dtype=torch.float32)),
                        F.linear(xt, w3_cpu[eid].to(device=device, dtype=torch.float32)),
                        cfg.clamp_scale,
                    )
                else:
                    a0 = clamped_relu2_16(F.linear(xt, w1_cpu[eid].to(device=device, dtype=torch.float32)), cfg.clamp_scale)
                y_ref.index_add_(0, t_pos, F.linear(a0, w2_0) * wt)
                yq = torch.zeros((t_pos.numel(), cfg.hidden_in), dtype=torch.float32, device=device)
                for tp_r in (0, 1):
                    w1h = w1_hat_cache[eid][tp_r].to(device=device, dtype=torch.float32)
                    w2h = w2_hat_cache[eid][tp_r].to(device=device, dtype=torch.float32)
                    if cfg.key == "ds41":
                        zq = F.linear(xt, w1h)
                        aq = swiglu_cap10(zq[:, : cfg.inter_tp2], zq[:, cfg.inter_tp2 :], cfg.clamp_scale)
                    else:
                        aq = clamped_relu2_16(F.linear(xt, w1h), cfg.clamp_scale)
                    yq.add_(F.linear(aq, w2h))
                y_hat_k[t_pos, k_pos] = yq * wt
            return y_ref, y_hat_k

        y_ref_fit, y_hat_k_fit = _eval_tokens(mix_X[:m_fit], mix_idx[:m_fit], mix_rw[:m_fit])
        kk = int(mix_idx.shape[1])
        gram_k = torch.bmm(y_hat_k_fit, y_hat_k_fit.transpose(1, 2)).double()
        dot_k = (y_hat_k_fit * y_ref_fit[:, None, :]).sum(dim=-1).double()
        idx_fit = mix_idx[:m_fit]
        for ka in range(kk):
            ea = idx_fit[:, ka]
            rhs_b.index_add_(0, ea, dot_k[:, ka])
            for kb in range(kk):
                G_b.index_put_((ea, idx_fit[:, kb]), gram_k[:, ka, kb], accumulate=True)

        b_vec = solve_joint_expert_gain(G_b, rhs_b, gain_damp=float(joint_gain_damp), gain_clip=(0.90, 1.10))
        y_ref_val, y_hat_k_val = _eval_tokens(mix_X[m_fit:], mix_idx[m_fit:], mix_rw[m_fit:])
        y_pre_val = y_hat_k_val.sum(dim=1)
        y_post_val = (y_hat_k_val * b_vec[mix_idx[m_fit:]].unsqueeze(-1)).sum(dim=1)
        en_mix = max(float(y_ref_val.pow(2).sum(dtype=torch.float64).item()), 1e-12)
        nse_before = float((y_ref_val - y_pre_val).pow(2).sum(dtype=torch.float64).item() / en_mix)
        nse_after = float((y_ref_val - y_post_val).pow(2).sum(dtype=torch.float64).item() / en_mix)
        if nse_after < nse_before:
            b_np = b_vec.cpu().numpy()
            for tp_r in (0, 1):
                r_w2_scales[tp_r] = (r_w2_scales[tp_r].astype(np.float32) * b_np[:, None]).astype(np.float16)
            joint_gain_applied = True
        gain_stats = {
            "enabled": True,
            "applied": joint_gain_applied,
            "mix_nse_before": round(nse_before, 6),
            "mix_nse_after": round(nse_after, 6),
            "b_min": round(float(b_vec.min().item()), 5),
            "b_mean": round(float(b_vec.mean().item()), 5),
            "b_max": round(float(b_vec.max().item()), 5),
        }

    w_ldlq_stats: Optional[Dict[str, Any]] = None
    if w_ldlq_enabled and save_w_ldlq_dir is not None:
        save_w_ldlq_dir.mkdir(parents=True, exist_ok=True)
        gate_ldlq = torch.empty((n_exp, cfg.inter_full, cfg.hidden_in), dtype=torch.bfloat16, device="cpu")
        up_ldlq = torch.empty((n_exp, cfg.inter_full, cfg.hidden_in), dtype=torch.bfloat16, device="cpu")
        down_ldlq = torch.empty((n_exp, cfg.hidden_in, cfg.inter_full), dtype=torch.bfloat16, device="cpu")
        gate_hat_out = torch.empty_like(gate_ldlq)
        up_hat_out = torch.empty_like(up_ldlq)
        down_hat_out = torch.empty_like(down_ldlq)
        gate_rs_out = torch.empty((n_exp, cfg.inter_full), dtype=torch.float16, device="cpu")
        up_rs_out = torch.empty((n_exp, cfg.inter_full), dtype=torch.float16, device="cpu")
        down_rs_out = torch.empty((n_exp, 2, cfg.hidden_in), dtype=torch.float16, device="cpu")
        gate_d2_out = torch.empty((n_exp, cfg.inter_full, cfg.hidden_in // 32), dtype=torch.uint8, device="cpu")
        up_d2_out = torch.empty((n_exp, cfg.inter_full, cfg.hidden_in // 32), dtype=torch.uint8, device="cpu")
        down_d2_out = torch.empty((n_exp, cfg.hidden_in, cfg.inter_full // 32), dtype=torch.uint8, device="cpu")
        total_mm = 0
        for e in range(n_exp):
            rid1, rid2 = int(w1_rates_layer[e]), int(w2_rates_layer[e])
            beta_e = float(betas_applied[e]) if e < len(betas_applied) else 1.0
            b_e = float(b_vec[e].item()) if (joint_gain_applied and b_vec is not None) else 1.0
            for tp_r in (0, 1):
                i0, i1 = tp_r * cfg.inter_tp2, (tp_r + 1) * cfg.inter_tp2
                assert w3_cpu is not None
                w1_tgt = torch.cat([w1_cpu[e, i0:i1], w3_cpu[e, i0:i1]], dim=0).to(device=device, dtype=torch.float32)
                rs1_e = torch.from_numpy(r_w1_scales[tp_r][e]).to(device=device, dtype=torch.float16)
                d2_1 = w1_d2_cache_ldlq[e][tp_r].to(device)
                w1_l, w1_h, st1 = recover_bvt32_w_ldlq_exact(
                    w1_tgt, w1_q_cache_ldlq[e][tp_r].to(device), rs1_e, d2_1, H1_dev, rid1
                )
                total_mm += st1["mismatches"]
                gate_ldlq[e, i0:i1] = w1_l[: cfg.inter_tp2].cpu()
                up_ldlq[e, i0:i1] = w1_l[cfg.inter_tp2 :].cpu()
                gate_hat_out[e, i0:i1] = w1_h[: cfg.inter_tp2].cpu()
                up_hat_out[e, i0:i1] = w1_h[cfg.inter_tp2 :].cpu()
                gate_rs_out[e, i0:i1] = rs1_e[: cfg.inter_tp2].cpu()
                up_rs_out[e, i0:i1] = rs1_e[cfg.inter_tp2 :].cpu()
                gate_d2_out[e, i0:i1] = d2_1[: cfg.inter_tp2].cpu()
                up_d2_out[e, i0:i1] = d2_1[cfg.inter_tp2 :].cpu()

                rs2_e = torch.from_numpy(r_w2_scales[tp_r][e]).to(device=device, dtype=torch.float16)
                d2_2 = w2_d2_cache_ldlq[e][tp_r].to(device)
                w2_l, w2_h, st2 = recover_bvt32_w_ldlq_exact(
                    w2_target_cache_ldlq[e][tp_r].to(device=device, dtype=torch.float32),
                    w2_q_cache_ldlq[e][tp_r].to(device),
                    rs2_e, d2_2,
                    w2_h_cache_ldlq[e][tp_r].to(device),
                    rid2, gain_total=beta_e * b_e, fuse_w2_h512=cfg.fuse_w2_h512,
                )
                total_mm += st2["mismatches"]
                down_ldlq[e, :, i0:i1] = w2_l.cpu()
                down_hat_out[e, :, i0:i1] = w2_h.cpu()
                down_d2_out[e, :, i0 // 32 : i1 // 32] = d2_2.cpu()
                down_rs_out[e, tp_r] = rs2_e.cpu()
        w_ldlq_path = save_w_ldlq_dir / f"layer_{layer_idx:02d}_w_ldlq.pt"
        torch.save(
            {
                "format": "bvt_v32",
                "gate_w_ldlq": gate_ldlq, "up_w_ldlq": up_ldlq, "down_w_ldlq": down_ldlq,
                "gate_w_hat_cal": gate_hat_out, "up_w_hat_cal": up_hat_out, "down_w_hat_cal": down_hat_out,
                "gate_row_scales": gate_rs_out, "up_row_scales": up_rs_out, "down_row_scales": down_rs_out,
                "gate_delta2": gate_d2_out, "up_delta2": up_d2_out, "down_delta2": down_d2_out,
                "gate_rate_ids": torch.from_numpy(w1_rates_layer[:n_exp].copy()).to(torch.uint8),
                "up_rate_ids": torch.from_numpy(w1_rates_layer[:n_exp].copy()).to(torch.uint8),
                "down_rate_ids": torch.from_numpy(w2_rates_layer[:n_exp].copy()).to(torch.uint8),
            },
            w_ldlq_path,
        )
        w_ldlq_stats = {"path": str(w_ldlq_path), "step0_mismatches": int(total_mm)}

    shard_summaries = []
    for tp_r in (0, 1):
        w_obj = make_bvt_v32_moe_weights(
            w1_slabs=r_w1_slabs[tp_r],
            w1_row_scales=r_w1_scales[tp_r],
            w1_rate_ids=w1_rates_layer[:n_exp].tolist(),
            w1_sfb_deltas=r_w1_d2[tp_r] if enable_delta2 else None,
            w2_slabs=r_w2_slabs[tp_r],
            w2_row_scales=r_w2_scales[tp_r],
            w2_rate_ids=w2_rates_layer[:n_exp].tolist(),
            w2_sfb_deltas=r_w2_d2[tp_r] if enable_delta2 else None,
            hidden_in=cfg.hidden_in,
            intermediate=cfg.inter_tp2,
            activation=cfg.activation,
            clamp_scale=cfg.clamp_scale,
            apply_h128_in=True,
            apply_h128_mid=True,
            w2_output_h512_fused=cfg.fuse_w2_h512,
            enable_delta2=enable_delta2,
        )
        led = w_obj.byte_accounting()
        assert led["align_pad_bytes"] == 0
        st_p, meta_p = save_bvt_v32_layer_dir(
            w_obj, out_dir, layer_idx, rank=tp_r,
            extra_meta={
                "model": cfg.key,
                "coupled_ldlq": bool(enable_coupled),
                "enable_delta2": bool(enable_delta2),
                "joint_gain": gain_stats,
                "act_source": act_source,
            },
        )
        if verify_reload:
            reloaded = load_bvt_v32_layer_from_dir(out_dir, layer_idx, rank=tp_r, verify_sha256=True)
            assert reloaded.nbytes == w_obj.nbytes
            assert reloaded.w2_output_h512_fused == cfg.fuse_w2_h512
        shard_summaries.append({
            "rank": tp_r, "safetensors": str(st_p), "meta_json": str(meta_p), "byte_ledger": led,
        })

    d2_tot = max(d2_mats, 1)
    return {
        "layer": int(layer_idx),
        "num_experts": int(n_exp),
        "act_source": act_source,
        "w2_output_h512_fused": bool(cfg.fuse_w2_h512),
        "w1_wnse": round(w1_wnse_num / max(w1_wnse_den, 1e-12), 6),
        "w2_wnse": round(w2_wnse_num / max(w2_wnse_den, 1e-12), 6),
        "coupled_accepted": coupled_accepted,
        "coupled_tested": coupled_tested,
        "mean_val_nse_std": round(sse_std_sum / max(coupled_tested, 1), 6),
        "mean_val_nse_coupled": round(sse_cpl_sum / max(coupled_tested, 1), 6),
        "beta_mean": round(float(np.mean(betas_applied)), 5) if betas_applied else 1.0,
        "delta2_hist_pct": [round(100.0 * float(x) / d2_tot, 2) for x in d2_hist],
        "delta2_clip_pct": round(100.0 * d2_clip_sum / d2_tot, 6),
        "joint_gain": gain_stats,
        "w_ldlq": w_ldlq_stats,
        "load_s": round(t_load, 2),
        "total_s": round(time.perf_counter() - t0, 2),
        "shards": shard_summaries,
    }


def _worker_encode_layers(rank_idx: int, gpu_ids: List[int], layers_by_worker: List[List[int]], args_dict: Dict[str, Any]) -> None:
    gpu_id = gpu_ids[rank_idx]
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    cfg = MODEL_CONFIGS[args_dict["model"]]
    model_dir = Path(args_dict["model_dir"])
    wmap = json.loads((model_dir / cfg.index_filename).read_text(encoding="utf-8"))["weight_map"]
    out_dir = Path(args_dict["out_dir"])
    calib_dir = Path(args_dict["calib_dir"]) if args_dict["calib_dir"] else None
    kl_grad_dir = Path(args_dict["kl_grad_weights"]) if args_dict.get("kl_grad_weights") else None
    kl_grad_clip = tuple(args_dict.get("kl_grad_clip", (0.25, 8.0)))
    kl_grad_power = float(args_dict.get("kl_grad_power", 0.5))

    H_fc1_all = None
    if args_dict["h_fc1_path"] and Path(args_dict["h_fc1_path"]).is_file():
        hd = torch.load(args_dict["h_fc1_path"], map_location="cpu", weights_only=True)
        H_fc1_all = hd["H_fc1"] if isinstance(hd, dict) else hd

    alloc = json.loads(Path(args_dict["alloc_resolved_path"]).read_text(encoding="utf-8"))
    results = []
    for li in layers_by_worker[rank_idx]:
        slot = cfg.moe_layers.index(li)
        h_l = H_fc1_all[slot] if (H_fc1_all is not None and slot < H_fc1_all.shape[0]) else None
        w1_r = np.array(alloc[str(li)]["w1_rates"], dtype=np.uint8)
        w2_r = np.array(alloc[str(li)]["w2_rates"], dtype=np.uint8)
        rec = encode_single_layer_tp2_v32(
            cfg, li, w1_r, w2_r, model_dir, wmap, out_dir, device,
            H_fc1=h_l, calib_dir=calib_dir, kl_grad_dir=kl_grad_dir,
            use_kl_grad=not args_dict.get("no_kl_grad", False),
            kl_grad_clip=kl_grad_clip, kl_grad_power=kl_grad_power,
            damp_w1=args_dict["damp_w1"], damp_w2=args_dict["damp_w2"], damp_down=args_dict["damp_down"],
            eff_rank_adaptive_damp=bool(args_dict.get("eff_rank_adaptive_damp", True)),
            beta_clip=tuple(args_dict.get("beta_clip", (0.92, 1.08))),
            joint_gain_damp=float(args_dict.get("joint_gain_damp", 0.05)),
            save_w_ldlq_dir=Path(args_dict["save_w_ldlq_dir"]) if args_dict.get("save_w_ldlq_dir") else None,
            scale_iters=args_dict["scale_iters"], n_syn_tokens=args_dict["n_syn_tokens"],
            enable_coupled=not args_dict["no_coupled"],
            enable_joint_gain=not args_dict["no_joint_gain"],
            enable_per_expert_beta=not args_dict["no_per_expert_beta"],
            enable_delta2=not args_dict.get("no_delta2", False),
            final_h_scale=not args_dict.get("no_final_h_scale", False),
            use_wava=bool(args_dict.get("use_wava", False)),
            wava_revs=int(args_dict.get("wava_revs", 2)),
            max_experts=args_dict["max_experts"],
            verify_reload=True,
        )
        print(
            f"[GPU {gpu_id}] L{li:02d} DONE in {rec['total_s']:.1f}s | w1_wNSE={rec['w1_wnse']:.5f} "
            f"w2_wNSE={rec['w2_wnse']:.5f} | coupled={rec['coupled_accepted']}/{rec['coupled_tested']} "
            f"| d2={rec['delta2_hist_pct']} | bpw={rec['shards'][0]['byte_ledger']['effective_bpw']:.4f}",
            flush=True,
        )
        results.append(rec)
        gc.collect()
        torch.cuda.empty_cache()

    (out_dir / f"_worker_{rank_idx}_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


# =============================================================================
# 6. Real-Shard FLARE Custom-Op & DS41-BVT-V3-MEGA Stage-2 Smoke (`--mode smoke-layer`)
# =============================================================================

@torch.no_grad()
def run_real_shard_flare_v32_smoke(
    *,
    ds41_model_dir: Path,
    work_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Encode real DS41 `layer_00_r0.safetensors` (ALL 9 rates incl. R400_DUAL2 + real delta2 + W2_rot=H512@W2),
    reload via `src/flare_bvt_v32_moe`, and verify `flare::bvt_v32_moe_forward` + `DS41-BVT-V3-MEGA` Stage-2 FP16 ABI!
    """
    lib = load_bvt32_lib()

    def _sim_mxfp8(x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        xb = x.float().reshape(-1, 32)
        bmax = xb.abs().amax(dim=-1, keepdim=True)
        raw = torch.clamp(bmax / 448.0, min=2.0 ** -126)
        exp = torch.ceil(torch.log2(raw))
        scale = torch.where(bmax <= 1e-30, torch.ones_like(bmax), torch.exp2(exp))
        q = (xb / scale).to(torch.float8_e4m3fn).float() * scale
        return q.reshape(orig)

    ds_cfg = MODEL_CONFIGS["ds41"]
    ds_wmap = json.loads((ds41_model_dir / ds_cfg.index_filename).read_text(encoding="utf-8"))["weight_map"]
    # Exercise ALL 9 rates (0..8, including 4 experts with R400_DUAL2=8!) across 16 real DS41 L00 experts!
    ds_rates = np.array([8, 8, 8, 8, 0, 1, 2, 3, 4, 5, 6, 7, 1, 3, 5, 8], dtype=np.uint8)
    ds_dir = work_dir / "smoke_ds41_v32_shards"
    w_ldlq_dir = work_dir / "smoke_ds41_v32_w_ldlq"
    enc_ds = encode_single_layer_tp2_v32(
        ds_cfg, 0, ds_rates, ds_rates, ds41_model_dir, ds_wmap, ds_dir, device,
        H_fc1=None, n_syn_tokens=512, enable_coupled=True, enable_joint_gain=True,
        enable_delta2=True, save_w_ldlq_dir=w_ldlq_dir, max_experts=16,
    )

    w_gpu = load_bvt_v32_layer_from_dir(ds_dir, 0, rank=0, device=device, verify_sha256=True)
    led = w_gpu.byte_accounting()
    assert led["align_pad_bytes"] == 0 and led["sfb_delta_bytes"] > 0

    E, H, I, FC1, K = w_gpu.num_experts, w_gpu.hidden_in, w_gpu.intermediate, w_gpu.fc1_out, min(ds_cfg.top_k, w_gpu.num_experts)
    w1_c_np = w_gpu.w1_codes.cpu().numpy()
    w1_o_np = w_gpu.w1_expert_offsets.cpu().numpy()
    w1_r_np = w_gpu.w1_expert_rates.cpu().numpy()
    w1_s_np = w_gpu.w1_row_scales.cpu().numpy()
    w1_d_np = w_gpu.w1_sfb_delta.cpu().numpy().reshape(E, -1)
    w2_c_np = w_gpu.w2_codes.cpu().numpy()
    w2_o_np = w_gpu.w2_expert_offsets.cpu().numpy()
    w2_r_np = w_gpu.w2_expert_rates.cpu().numpy()
    w2_s_np = w_gpu.w2_row_scales.cpu().numpy()
    w2_d_np = w_gpu.w2_sfb_delta.cpu().numpy().reshape(E, -1)
    w1_ref = np.empty((E, FC1, H), dtype=np.float32)
    w2_ref = np.empty((E, H, I), dtype=np.float32)
    for e in range(E):
        c1 = np.ascontiguousarray(w1_c_np[w1_o_np[e] : w1_o_np[e] + expert_code_bytes_v32(int(w1_r_np[e]), FC1, H)])
        c2 = np.ascontiguousarray(w2_c_np[w2_o_np[e] : w2_o_np[e] + expert_code_bytes_v32(int(w2_r_np[e]), H, I)])
        d1 = np.ascontiguousarray(w1_d_np[e])
        d2 = np.ascontiguousarray(w2_d_np[e])
        lib.bvt_v32_decode_host(c1.ctypes.data, d1.ctypes.data, int(w1_r_np[e]), w1_s_np[e].view(np.uint16).ctypes.data, w1_ref[e].ctypes.data, FC1, H)
        lib.bvt_v32_decode_host(c2.ctypes.data, d2.ctypes.data, int(w2_r_np[e]), w2_s_np[e].view(np.uint16).ctypes.data, w2_ref[e].ctypes.data, H, I)
    w1_ref_t = torch.from_numpy(w1_ref).to(device)
    w2_ref_t = torch.from_numpy(w2_ref).to(device)
    k32_p = torch.from_numpy(K32_PERM).to(device)

    def _ref_forward(x_bf16: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor, per_route: bool) -> torch.Tensor:
        M = int(x_bf16.shape[0])
        xf = fwht128_torch(x_bf16.float())
        xf_k32 = _sim_mxfp8(xf.reshape(M, H // 32, 32)[..., k32_p].reshape(M, H))
        routes = torch.zeros((M, K, H), dtype=torch.float32, device=device)
        for m in range(M):
            for k in range(K):
                eid = int(topk_ids[m, k].item())
                if eid < 0 or eid >= E:
                    continue
                z = xf_k32[m] @ w1_ref_t[eid].t()
                act = fwht128_torch(swiglu_cap10(z[:I], z[I:], ds_cfg.clamp_scale))
                act_k32 = act.reshape(I // 32, 32)[..., k32_p].reshape(I)
                act_k32 = _sim_mxfp8(act_k32) if (M * K > 24) else act_k32.to(torch.float16).float()
                routes[m, k] = act_k32 @ w2_ref_t[eid].t()
        return routes if per_route else (routes * topk_w[:, :, None].float()).sum(dim=1)

    case_results = []
    for M, per_route, fp16_route in (
        (1, False, False),
        (8, False, False),
        (32, False, False),
        (128, False, False),
        (1, True, True),
        (16, True, True),
        (64, True, True),
    ):
        gen = torch.Generator(device=device).manual_seed(9200 + M * 7 + int(per_route))
        x = (torch.randn((M, H), generator=gen, device=device, dtype=torch.float32) * 0.35).to(torch.bfloat16)
        ids = torch.randint(0, E, (M, K), generator=gen, device=device, dtype=torch.int32)
        if M >= 2:
            ids[-1, -1] = -1
        rw = torch.rand((M, K), generator=gen, device=device, dtype=torch.float32) + 0.1
        rw = rw / rw.sum(dim=1, keepdim=True)
        out_shape = (M, K, H) if per_route else (M, H)
        out_dt = (torch.float16 if fp16_route else torch.float32) if per_route else torch.bfloat16
        out = torch.empty(out_shape, dtype=out_dt, device=device)

        prep = PreparedBVTv32MoE(x, w_gpu, ids, rw, out, per_route_out=per_route, route_out_fp16=fp16_route, enable_pdl=True)
        if per_route:
            prep.run_per_route_into(x, ids, rw, out, route_out_fp16=fp16_route)
        else:
            prep(x, ids, rw)
        torch.cuda.synchronize(device)

        ref = _ref_forward(x, ids, rw, per_route=per_route)
        if per_route:
            y_got_post = fwht512_torch((out.float() * rw[:, :, None]).sum(dim=1))
            y_ref_post = fwht512_torch((ref.float() * rw[:, :, None]).sum(dim=1))
            rf, gf = y_ref_post.reshape(-1), y_got_post.reshape(-1)
        else:
            ref_post = fwht512_torch(ref) if w_gpu.w2_output_h512_fused else ref
            rf, gf = ref_post.float().reshape(-1), out.float().reshape(-1)

        cos = float(F.cosine_similarity(rf[None, :], gf[None, :]).item())
        rel_l2 = float((rf - gf).norm().item() / max(rf.norm().item(), 1e-8))
        masked_ok = (float(out[-1, -1].abs().max().item()) == 0.0) if (per_route and M >= 2) else True

        out_g = torch.empty_like(out)
        g = torch.cuda.CUDAGraph()
        if per_route:
            prep.run_per_route_into(x, ids, rw, out_g, route_out_fp16=fp16_route)
        else:
            prep(x, ids, rw, output=out_g)
        torch.cuda.synchronize(device)
        with torch.cuda.graph(g):
            if per_route:
                prep.run_per_route_into(x, ids, rw, out_g, route_out_fp16=fp16_route)
            else:
                prep(x, ids, rw, output=out_g)
        g.replay()
        ref_g = out_g.clone()
        gdiff = 0.0
        for _ in range(3):
            out_g.zero_()
            g.replay()
            gdiff = max(gdiff, float((out_g.float() - ref_g.float()).abs().max().item()))
        torch.cuda.synchronize(device)

        assert cos > 0.9999, f"DS41_v32 M={M} per_route={per_route}: cos={cos}"
        assert rel_l2 < 0.008, f"DS41_v32 M={M} per_route={per_route}: rel_l2={rel_l2}"
        assert gdiff == 0.0, f"DS41_v32 M={M}: 3x graph diff={gdiff}"
        assert masked_ok, f"DS41_v32 M={M}: -1 masked slot non-zero!"
        case_results.append({
            "M": M, "per_route_out": per_route, "fp16_route_output": fp16_route,
            "h512_stage3_cancelled": bool(per_route), "cos": round(cos, 6),
            "rel_l2": round(rel_l2, 6), "graph_3x_max_diff": gdiff, "masked_slot_zero": masked_ok,
        })

    return {
        "ds41_layer00_v32_smoke": {
            "encode": enc_ds,
            "byte_ledger": led,
            "w_ldlq_step0_mismatches": enc_ds["w_ldlq"]["step0_mismatches"] if enc_ds.get("w_ldlq") else None,
            "cases": case_results,
            "mega_tag_preserved": "DS41-BVT-V3-MEGA",
        }
    }


# =============================================================================
# 7. CLI Entrypoint
# =============================================================================

def _parse_layers(spec: Optional[str], default_layers: Tuple[int, ...]) -> List[int]:
    if not spec:
        return list(default_layers)
    out: List[int] = []
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            lo, hi = p.split("-", 1)
            out.extend(x for x in range(int(lo), int(hi) + 1) if x in default_layers)
        else:
            out.append(int(p))
    return sorted(set(out))


def main() -> None:
    ap = argparse.ArgumentParser(description="Production Multi-GPU BVT v3.2 + Coupled-LDLQ + Joint-Gain Encoder")
    ap.add_argument("--mode", choices=("encode", "smoke-layer"), default="encode")
    ap.add_argument("--model", choices=("ds41", "flash422b"), default="ds41")
    ap.add_argument("--rate-menu", choices=tuple(RATE_MENUS.keys()), default="v32_dual2")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--target-bpw", type=float, default=None)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--layers", default=None)
    ap.add_argument("--h-fc1-path", type=Path, default=None)
    ap.add_argument("--route-counts-path", type=Path, default=None)
    ap.add_argument("--eb-routing-stats", type=Path, default=None)
    ap.add_argument("--calib-dir", type=Path, default=None)
    ap.add_argument("--kl-grad-weights", type=Path, default=None)
    ap.add_argument("--kl-grad-clip", default="0.25,8.0")
    ap.add_argument("--kl-grad-power", type=float, default=0.5)
    ap.add_argument("--alloc-csv", type=Path, default=None)
    ap.add_argument(
        "--layer-sensitivity",
        "--layer-sensitivity-csv",
        dest="layer_sensitivity",
        type=Path,
        default=None,
        help="Path to layer_sensitivity.json (auto-discovered in --calib-dir if omitted) or legacy sensitivity CSV.",
    )
    ap.add_argument("--layer-sens-col", default="dkl_deps_onpolicy_all")
    ap.add_argument("--layer-sens-power", type=float, default=1.0)
    ap.add_argument(
        "--allow-flat-layer-weights",
        action="store_true",
        help="Explicitly allow flat per-layer sensitivity weights (1.0) when no layer_sensitivity.json/CSV is present.",
    )
    ap.add_argument("--w2-importance-mult", type=float, default=0.70)
    ap.add_argument("--alloc-json", type=Path, default=None)
    ap.add_argument("--damp-w1", type=float, default=0.03)
    ap.add_argument("--damp-w2", type=float, default=0.05)
    ap.add_argument("--damp-down", type=float, default=0.05)
    ap.add_argument("--beta-clip", default="0.92,1.08")
    ap.add_argument("--joint-gain-damp", type=float, default=0.05)
    ap.add_argument("--eff-rank-adaptive-damp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--save-w-ldlq-dir", type=Path, default=None)
    ap.add_argument("--scale-iters", type=int, default=2)
    ap.add_argument("--no-final-h-scale", action="store_true", help="Disable final closed-form H-weighted row_scale refit.")
    ap.add_argument("--use-wava", action="store_true", help="Use O(S) circular WAVA CUDA encoder (same v3.2 bitstream).")
    ap.add_argument("--wava-revs", type=int, default=2, help="Number of WAVA forward revolutions when --use-wava is enabled.")
    ap.add_argument("--n-syn-tokens", type=int, default=8192)
    ap.add_argument("--max-experts", type=int, default=None)
    ap.add_argument("--no-coupled", action="store_true")
    ap.add_argument("--no-joint-gain", action="store_true")
    ap.add_argument("--no-per-expert-beta", action="store_true")
    ap.add_argument("--no-delta2", action="store_true")
    ap.add_argument("--no-kl-grad", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--ds41-model-dir", type=Path, default=Path("./models/DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    gpu_ids = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    device = torch.device(f"cuda:{gpu_ids[0]}")

    if args.mode == "smoke-layer":
        work_dir = args.out_dir or Path("./out/bvt_v32_smoke")
        work_dir.mkdir(parents=True, exist_ok=True)
        res = run_real_shard_flare_v32_smoke(ds41_model_dir=args.ds41_model_dir, work_dir=work_dir, device=device)
        out_json = args.out_json or (work_dir / "flare_smoke_v32.json")
        out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"[SMOKE-LAYER v3.2 PASSED] Wrote {out_json}", flush=True)
        return

    # Mode == encode
    cfg = MODEL_CONFIGS[args.model]
    model_dir = args.model_dir or args.ds41_model_dir
    out_dir = args.out_dir or Path(f"./out/bvt_v32_shards_{args.model}")
    out_dir.mkdir(parents=True, exist_ok=True)
    target_bpw = float(args.target_bpw) if args.target_bpw is not None else cfg.default_bpw
    layers = _parse_layers(args.layers, cfg.moe_layers)

    if args.resume:
        layers = [
            li for li in layers
            if not ((out_dir / f"layer_{li:02d}_r0.safetensors").is_file() and (out_dir / f"layer_{li:02d}_r1.safetensors").is_file())
        ]
        if not layers:
            print("[ENCODE v3.2] All target layers already exist (--resume). Nothing to do.", flush=True)
            return

    load_bvt32_lib()
    alloc_resolved: Dict[str, Dict[str, Any]] = {}
    if args.alloc_json and args.alloc_json.is_file():
        alloc_resolved = json.loads(args.alloc_json.read_text(encoding="utf-8"))
    else:
        layer_sens, sens_meta = load_layer_sensitivity(
            args.layer_sensitivity,
            calib_dir=args.calib_dir,
            layers=cfg.moe_layers,
            power=float(args.layer_sens_power),
            csv_col=args.layer_sens_col,
            allow_flat=bool(args.allow_flat_layer_weights),
        )
        eb_imp = None
        if args.eb_routing_stats and args.eb_routing_stats.is_file():
            eb_d = torch.load(args.eb_routing_stats, map_location="cpu", weights_only=True)
            eb_imp = (eb_d["importance"] if isinstance(eb_d, dict) and "importance" in eb_d else eb_d).numpy().astype(np.float64)
        rc_all = None
        if eb_imp is None and args.route_counts_path and args.route_counts_path.is_file():
            rc_all = torch.load(args.route_counts_path, map_location="cpu", weights_only=True).numpy().astype(np.float64)
        alloc_csv_map: Optional[Dict[Tuple[int, int], float]] = None
        if eb_imp is None and rc_all is None and args.alloc_csv and args.alloc_csv.is_file():
            alloc_csv_map = {}
            with args.alloc_csv.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    alloc_csv_map[(int(row["layer"]), int(row["expert"]))] = float(row["imp_score"])

        all_imp = []
        for li in cfg.moe_layers:
            slot = cfg.moe_layers.index(li)
            if eb_imp is not None:
                e_imp = eb_imp[slot].copy()
            elif rc_all is not None:
                e_imp = rc_all[slot].copy()
            elif alloc_csv_map is not None:
                e_imp = np.array([alloc_csv_map.get((li, e), 1e-4) for e in range(cfg.num_experts)], dtype=np.float64)
            else:
                e_imp = np.ones((cfg.num_experts,), dtype=np.float64)
            e_imp = np.maximum(e_imp, np.mean(e_imp) * 0.05 + 1e-12)
            # Normalize per layer before applying layer_sens so raw route counts never double-skew layers.
            if rc_all is not None and sens_meta.get("source") == "file":
                e_imp = e_imp / max(float(np.mean(e_imp)), 1e-12)
            all_imp.append(e_imp * layer_sens.get(li, 1.0))
        flat_imp = np.concatenate(all_imp, axis=0)
        w1_all, w2_all, astat = solve_bvt32_rate_allocation(
            flat_imp,
            target_bpw=target_bpw,
            w1_weights_per_exp=2 * cfg.fc1_tp2 * cfg.hidden_in,
            w2_weights_per_exp=2 * cfg.hidden_in * cfg.inter_tp2,
            row_scale_bytes_per_exp=2 * (cfg.fc1_tp2 + cfg.hidden_in) * 2,
            meta_bytes_per_exp=2 * 18,
            allowed_rates=RATE_MENUS[args.rate_menu],
            w2_importance_mult=args.w2_importance_mult,
            include_delta2_overhead=not args.no_delta2,
        )
        print(
            f"[ALLOC v3.2 {args.model} {args.rate_menu}] target={target_bpw:.4f} -> eff={astat['effective_bpw']:.6f} "
            f"(code={astat['code_bpw']:.6f} + d2={astat['sfb_delta_bpw']:.6f}) w1={astat['w1_hist']} w2={astat['w2_hist']}",
            flush=True,
        )
        layer_bpws = []
        w1_w_e = 2 * cfg.fc1_tp2 * cfg.hidden_in
        w2_w_e = 2 * cfg.hidden_in * cfg.inter_tp2
        ov_e = 2 * (cfg.fc1_tp2 + cfg.hidden_in) * 2 + 2 * 18
        d2_e = ((w1_w_e + w2_w_e) // 128) if (not args.no_delta2) else 0
        for slot, li in enumerate(cfg.moe_layers):
            s0, s1 = slot * cfg.num_experts, (slot + 1) * cfg.num_experts
            w1_l = w1_all[s0:s1]
            w2_l = w2_all[s0:s1]
            cb_l = sum(int(round(w1_w_e * BVT32_RATE_SPECS[int(r)].code_bpw / 8.0)) for r in w1_l)
            cb_l += sum(int(round(w2_w_e * BVT32_RATE_SPECS[int(r)].code_bpw / 8.0)) for r in w2_l)
            l_bpw = 8.0 * (cb_l + cfg.num_experts * (ov_e + d2_e)) / (cfg.num_experts * (w1_w_e + w2_w_e))
            layer_bpws.append((li, round(l_bpw, 4)))
            alloc_resolved[str(li)] = {
                "w1_rates": w1_l.tolist(),
                "w2_rates": w2_l.tolist(),
                "layer_bpw": round(l_bpw, 4),
            }
        min_l = min(layer_bpws, key=lambda t: t[1])
        max_l = max(layer_bpws, key=lambda t: t[1])
        print(
            f"[ALLOC v3.2 LAYERS] sens_src={sens_meta.get('source')} ({sens_meta.get('method')}) "
            f"sens_pow={args.layer_sens_power:.2f} | min=L{min_l[0]:02d}({min_l[1]:.4f}) "
            f"| max=L{max_l[0]:02d}({max_l[1]:.4f})",
            flush=True,
        )
        qc = build_allocation_qc(
            layer_ids=cfg.moe_layers,
            layer_sensitivity=layer_sens,
            layer_bpws=dict(layer_bpws),
            target_bpw=target_bpw,
            route_counts=rc_all,
            sensitivity_meta=sens_meta,
        )
        qc_path = write_allocation_qc(out_dir / "allocation_qc.json", qc)
        print(format_allocation_qc(qc), flush=True)
        print(f"[ALLOC QC] Wrote {qc_path}", flush=True)

    alloc_path = out_dir / "_alloc_resolved_v32.json"
    alloc_path.write_text(json.dumps(alloc_resolved, indent=2) + "\n", encoding="utf-8")

    clip_parts = [float(x.strip()) for x in args.kl_grad_clip.split(",")]
    beta_parts = [float(x.strip()) for x in args.beta_clip.split(",")]
    args_dict = {
        "model": args.model,
        "model_dir": str(model_dir),
        "out_dir": str(out_dir),
        "h_fc1_path": str(args.h_fc1_path) if args.h_fc1_path else "",
        "calib_dir": str(args.calib_dir) if args.calib_dir else "",
        "kl_grad_weights": str(args.kl_grad_weights) if args.kl_grad_weights else "",
        "kl_grad_clip": (clip_parts[0], clip_parts[1]),
        "kl_grad_power": args.kl_grad_power,
        "alloc_resolved_path": str(alloc_path),
        "damp_w1": args.damp_w1,
        "damp_w2": args.damp_w2,
        "damp_down": args.damp_down,
        "eff_rank_adaptive_damp": args.eff_rank_adaptive_damp,
        "beta_clip": (beta_parts[0], beta_parts[1]),
        "joint_gain_damp": args.joint_gain_damp,
        "save_w_ldlq_dir": str(args.save_w_ldlq_dir) if args.save_w_ldlq_dir else "",
        "scale_iters": args.scale_iters,
        "no_final_h_scale": args.no_final_h_scale,
        "use_wava": args.use_wava,
        "wava_revs": args.wava_revs,
        "n_syn_tokens": args.n_syn_tokens,
        "max_experts": args.max_experts,
        "no_coupled": args.no_coupled,
        "no_joint_gain": args.no_joint_gain,
        "no_per_expert_beta": args.no_per_expert_beta,
        "no_delta2": args.no_delta2,
        "no_kl_grad": args.no_kl_grad,
    }

    n_workers = min(len(gpu_ids), len(layers))
    layers_by_worker = [layers[i::n_workers] for i in range(n_workers)]
    if n_workers == 1:
        _worker_encode_layers(0, gpu_ids, layers_by_worker, args_dict)
    else:
        mp.spawn(_worker_encode_layers, args=(gpu_ids, layers_by_worker, args_dict), nprocs=n_workers, join=True)

    all_res = []
    for r in range(n_workers):
        rp = out_dir / f"_worker_{r}_results.json"
        if rp.is_file():
            all_res.extend(json.loads(rp.read_text(encoding="utf-8")))
            rp.unlink()
    all_res.sort(key=lambda x: x["layer"])
    summary_path = out_dir / "encode_summary_v32.json"
    summary_path.write_text(json.dumps({"format": "bvt_v32", "layers": all_res}, indent=2) + "\n", encoding="utf-8")
    print(f"[ENCODE v3.2 COMPLETE] {len(all_res)} layers -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
