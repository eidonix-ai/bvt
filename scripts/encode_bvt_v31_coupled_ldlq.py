#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Production Multi-GPU BVT v3.1 + Coupled Down-Projection LDLQ + Joint w2 Expert Gain Encoder & Verifier.

Supports BOTH target models for Derek's Option A (`TP2 RTX PRO 6000 @gb202`):
  1. `--model ds41` (`DeepSeek-V4.1-Flash-1214`, 40L x 384E, H=5120, I_tp2=1152, K=6, SwiGLU cap=10.0):
     - Target bitrate `2.42 bpw` (same byte tier as current BVT22 core, under new `BVT3` tag)
     - `BVT v3.1` (`100% 1x e2m1`, zero SMEM, `64 B`-aligned SBs, `sfb=127`, `block8_actorder=False`, `0 B` pad/q256/log_g)
     - Coupled Down-Projection LDLQ (`w1/w3` -> quantized `A_q` -> ridge `D_*` -> `BVT v3` GPU Viterbi + Block-32 LDLQ)
     - Joint per-layer expert gain `b` folded directly into `w2` FP16 row scales (`0` extra bytes)
     - **`W2_rot = H512 @ W2` pre-fused** -> native FP16 40-layer `DS41-LAYER-MEGA` Stage-2 (`fp16_route_output=True`, ZERO `h512_inplace`!)
  2. `--model flash422b` (`NemoChonk-Flash-422B-A24B-Preview`, 36 MoE L x 512E, H=1536, I_tp2=3584, K=10):
     - Exact Flash-422B activation `clamped_relu2(x) = relu(16 * tanh(x / 16))^2` (`squared_relu_tanh_clamp_scale = 16.0`)
     - Target bitrate in `[2.30, 2.40]` (default `2.35 bpw`; `--mode verify-quality` audits `2.30 / 2.35 / 2.40 bpw` + exact TP2 VRAM/KV math!)
     - Coupled Down-Projection LDLQ + joint `w2` expert gain `b` folded into FP16 row scales (`0` extra bytes)
     - `w2_output_h512_fused=False`, ready for `MXFP8` spine + Pixtral Vision `[IMG]` (`DCP=2`)!

Modes:
  - `--mode encode`          : Multi-GPU (`--gpus 0,1,...`) full-model or layer-subset encoder -> Flare-ready `layer_XX_r{0,1}.{safetensors,json}`
  - `--mode verify-quality`  : Real-expert silicon A/B (`BVT v3.1` Standard LDLQ vs Coupled-LDLQ + Joint `b`) on DS41 (36 exp @ 2.42) & Flash-422B (24 exp @ 2.30/2.35/2.40) + exact TP2 VRAM/KV ledger
  - `--mode smoke-layer`     : End-to-end real-shard encode -> `flare_bvt_v3_moe` reload -> `flare::bvt_v3_moe_forward` + `DS41-LAYER-MEGA` Stage-2 FP16 ABI parity + `3x` CUDA-graph determinism check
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

from src.flare_bvt_v3_moe._prepared import PreparedBVTv3MoE
from src.flare_bvt_v3_moe._weights import (
    BVTv3MoEWeights,
    expert_code_bytes_v3,
    load_bvt_v3_layer_from_dir,
    make_bvt_v3_moe_weights,
    save_bvt_v3_layer_dir,
)
from src.trellis_residual.bvt_v3 import fwht128_torch
from src.trellis_residual.bvt_v3 import (
    BVT3_RATE_SPECS,
    K32_PERM,
    compute_bvt3_byte_ledger,
    encode_bvt3_matrix,
    fwht512_torch,
    rate_sb_bytes,
)
from src.trellis_residual.bvt_v3_cuda import load_bvt3_lib, pack_bvt3_from_enc


# =============================================================================
# 1. Exact Model Geometry & Live TP2 RTX PRO 6000 Anchors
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

# Live TP2 RTX PRO 6000 Blackwell (97,887 MiB = 95.5928 GiB/GPU) Flash-422B v2.7 Spine MXFP8 anchor
# Source: data/rev7/flash422b_v27_spine_gb202/REPORT.md
FLASH_TP2_ANCHOR = {
    "source_report": "data/rev7/flash422b_v27_spine_gb202/REPORT.md",
    "anchor_bpw": 2.5500,
    "total_routed_weights_36L": 36 * 512 * 2 * (3584 * 1536 + 1536 * 3584),  # 405,874,409,472
    "anchor_static_device_gib_per_rank": 82.3652,
    "anchor_loaded_mtp5_gib_per_gpu": 82.48,
    "anchor_loaded_mtp0_gib_per_gpu": 82.37,
    "anchor_kv_tokens_mtp5_dcp2": 2_669_056,   # 20,852 pages * 128 tok/pg (23.7 GiB total / 11.88 GiB/GPU)
    "anchor_kv_tokens_mtp0_dcp2": 2_686_976,   # 20,992 pages * 128 tok/pg (23.9 GiB total / 11.99 GiB/GPU)
    "kv_page_tokens_dcp2": 128,
    "kv_page_bytes_per_rank_mtp5": 580_864,    # exact from flare_prs/flash422b_spine_mxfp8.patch:1290
    "kv_page_bytes_per_rank_mtp0": 580_864,
    # Exact M=4096 tight-union scratch vs BVT v2.7 (218.08 MiB): bvt_v3_scratch_bytes(4096,10,512,1536,3584) = 271.56 MiB -> -0.052 GiB/rank
    "bvt31_extra_scratch_savings_gib_per_rank": (218.08 * 1024 * 1024 - 284_751_104) / (1024.0 ** 3),
}

# Live TP2 RTX PRO 6000 DS41 v2.7 Mega DCP=2 anchor
# Source: data/rev7/ds41_bvt27_mega_gb202/REPORT.md
DS41_TP2_ANCHOR = {
    "source_report": "data/rev7/ds41_bvt27_mega_gb202/REPORT.md",
    "anchor_bpw": 2.4200,
    "total_routed_weights_40L": 40 * 384 * 2 * (2304 * 5120 + 5120 * 1152),  # 543,581,798,400
    "anchor_static_device_gib_per_rank": 86.137,
    "anchor_kv_tokens_dcp2": 19_120_896,        # 74,691 pages * 256 tok/pg (16.0 GiB total / 7.98 GiB/GPU)
    "kv_page_tokens_dcp2": 256,
    "kv_bytes_per_page_per_rank": 114_688,      # ~7.98 GiB / 74,691 pages -> ~114.7 KiB/rank/page
    # Exact M=8192 tight-union scratch vs BVT v2.7 (577.6 MiB): bvt_v3_scratch_bytes(8192,6,384,5120,1152) = 577.9 MiB (0 B LUTs!)
    "bvt31_extra_scratch_savings_gib_per_rank": (577.6 * 1024 * 1024 - 605_978_624) / (1024.0 ** 3),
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
    activation: str           # "silu" or "clamped_relu2"
    clamp_scale: float        # 10.0 (DS41) or 16.0 (Flash-422B)
    fuse_w2_h512: bool        # True for DS41, False for Flash-422B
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
        default_bpw=2.42,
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
        default_bpw=2.35,
        index_filename="consolidated.safetensors.index.json",
    ),
}


def swiglu_cap10(g: torch.Tensor, u: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
    """Bit-exact DS41 clamped SwiGLU matching `bvt_v3_kernels.cu::b3_swiglu_cap10`."""
    gf = g.float().clamp(max=limit)
    uf = u.float().clamp(min=-limit, max=limit)
    return F.silu(gf) * uf


def clamped_relu2_16(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    """Bit-exact Flash-422B activation matching `bvt_v3_kernels.cu::b3_clamped_relu2` & `flash422b_spine_mxfp8.patch`."""
    return torch.relu(clamp_scale * torch.tanh(x.float() / clamp_scale)).square()


# =============================================================================
# 2. Native MXFP4 Loaders (DS41 & Flash-422B)
# =============================================================================

@torch.no_grad()
def load_ds41_experts(
    layer: int,
    model_dir: Path,
    wmap: Dict[str, str],
    device: torch.device,
    expert_ids: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load & dequantize native MXFP4 DeepSeek-V4.1-Flash-1214 routed experts -> CPU BF16."""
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
    """Load & dequantize native MXFP4 NemoChonk-Flash-422B routed experts -> CPU BF16."""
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
# 3. Exact 8-Rate BVT v3.1 Convex Water-Filling Allocator (0 B Pad!)
# =============================================================================

RATE_MENUS: Dict[str, Tuple[int, ...]] = {
    "all8": (0, 1, 2, 3, 4, 5, 6, 7),   # {1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.50, 4.00}
    "all7": (1, 2, 3, 4, 5, 6, 7),      # {2.00, 2.25, 2.50, 2.75, 3.00, 3.50, 4.00} — ZERO 1.75 OOD cliff, hot experts up to 4.00!
    "ldg2_4": (1, 2, 3, 5),             # {2.00, 2.25, 2.50, 3.00} — 1-2 LDG only, <=3.00 cap (zero 3-LDG tax!)
    "ldg2_3": (1, 3, 5),                # {2.00, 2.50, 3.00} — fastest 3-rate 2-LDG menu
    "floor225": (2, 3, 5),              # {2.25, 2.50, 3.00} — 100% 2-LDG, ZERO 2.00 floor & ZERO 3-LDG tax!
    "floor225_350": (2, 3, 4, 5, 6),    # {2.25, 2.50, 2.75, 3.00, 3.50}
}


def solve_bvt3_rate_allocation(
    importance: np.ndarray,
    *,
    target_bpw: float,
    w1_weights_per_exp: int,
    w2_weights_per_exp: int,
    row_scale_bytes_per_exp: int,
    meta_bytes_per_exp: int = 18,
    allowed_rates: Sequence[int] = (0, 1, 2, 3, 4, 5, 6, 7),
    min_rate: int = 0,
    w2_importance_mult: float = 1.15,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Exact greedy marginal-distortion-per-byte water-filling over BVT v3.1's 8 rates `{1.75..4.00}`.

    Allocates independent per-expert-matrix `(w1_rate[e], w2_rate[e])` strictly within `target_bpw`
    (counting ALL codes + FP16 row scales + offsets + rate tags; `0 B` q256/log_g/pad!).
    """
    imp = np.asarray(importance, dtype=np.float64).reshape(-1)
    n_exp = imp.size
    imp = np.maximum(imp, np.mean(imp) * 0.05 + 1e-12)
    rates_sorted = sorted(int(r) for r in allowed_rates if int(r) >= int(min_rate))
    assert len(rates_sorted) >= 1

    # Convex lower hull of (bpw, n01_mse) over allowed_rates
    pts = [(BVT3_RATE_SPECS[r].bpw, BVT3_RATE_SPECS[r].n01_mse, r) for r in rates_sorted]
    hull: List[Tuple[float, float, int]] = []
    for p in pts:
        while len(hull) >= 2:
            x1, y1, _ = hull[-2]
            x2, y2, _ = hull[-1]
            x3, y3, _ = p
            # Slope (y2-y1)/(x2-x1) should become less negative (convex)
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
    overhead_bytes = n_exp * (row_scale_bytes_per_exp + meta_bytes_per_exp)
    code_budget = budget_bytes - overhead_bytes

    r0 = hull_rates[0]
    w1_idx = np.zeros(n_exp, dtype=np.int32)
    w2_idx = np.zeros(n_exp, dtype=np.int32)
    cur_code_bytes = int(round(n_exp * (w1_weights_per_exp + w2_weights_per_exp) * hull_bpw[0] / 8.0))

    # Max-heap of (-gain_per_byte, proj_type, exp_idx, next_hull_idx, delta_bytes)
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
        "payload_bpw": round(8.0 * cur_code_bytes / total_w, 6),
        "effective_bpw": round(8.0 * total_res / total_w, 6),
        "code_bytes": int(cur_code_bytes),
        "overhead_bytes": int(overhead_bytes),
        "total_bytes": int(total_res),
        "budget_bytes": int(budget_bytes),
        "w1_hist": {str(int(k)): int(v) for k, v in zip(*np.unique(w1_rates, return_counts=True))},
        "w2_hist": {str(int(k)): int(v) for k, v in zip(*np.unique(w2_rates, return_counts=True))},
    }
    return w1_rates, w2_rates, stats


# =============================================================================
# 4. Coupled Down-Projection LDLQ & Joint Per-Layer Expert Gain `b`
# =============================================================================

def compute_kl_token_weights(
    w_e: torch.Tensor,                      # [m] fp32 routing weights r_{t,e}
    g_tok: Optional[torch.Tensor] = None,   # [m] fp32 per-token g_{l,t} = ||dKL/dy_{l,t}||_2^2
    *,
    clip_lo: float = 0.25,
    clip_hi: float = 8.0,
    power: float = 0.5,
) -> torch.Tensor:
    """Compute effective square-root token weight `sqrt(omega_{e,t})` for KL-Weighted Coupled-LDLQ.

    Exact KL-LDLQ formula (qwen-qad breakthrough, -5.68% KLD pure PTQ, 0 extra inference bytes):
        omega_{e,t} = r_{t,e}^2 * clip(g_{l,t} / mean(g_l), clip_lo, clip_hi)^power
    Returns `w_eff = sqrt(omega_{e,t}) = r_{t,e} * clip(g_{l,t} / mean(g_l), 0.25, 8.0)^(power/2)`
    so `A_w = A * w_eff[:, None]` yields `A_w^T A_w = A^T diag(omega) A` with zero double-weighting!
    Defaults cleanly to `w_e` (`g = 1`) when `g_tok is None`.
    """
    if g_tok is None:
        return w_e
    gf = g_tok.to(device=w_e.device, dtype=torch.float32).clamp(min=1e-12)
    g_mean = gf.mean().clamp(min=1e-12)
    g_norm = (gf / g_mean).clamp(min=float(clip_lo), max=float(clip_hi))
    return w_e * g_norm.pow(0.5 * float(power))


def compute_hessian_eff_rank(H: torch.Tensor) -> float:
    """Roy-Vetterli / participation-ratio effective rank: (tr(H))^2 / tr(H^2)."""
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
    """Scale ridge damping smoothly using effective sample size and Hessian spectral effective rank."""
    eff_rank = compute_hessian_eff_rank(H)
    denom = max(min(float(n_eff), float(eff_rank) * 4.0), 1.0)
    lam_scale = float(base_damp) * (1.0 + 2.0 * float(dim) / denom)
    return min(lam_scale, float(max_damp)), float(eff_rank)


@torch.no_grad()
def recover_bvt3_w_ldlq_exact(
    W_target: torch.Tensor,        # [M, K] FP32 (pre-gain original or D_* target)
    Q_e2m1_lane: torch.Tensor,     # [M, K] FP32 exact E2M1 lattice coords in rotated lane order
    rs_final_fp16: torch.Tensor,   # [M] FP16 exported row scale (incl. folded beta_e * b_e)
    H_in: torch.Tensor,            # [K, K] FP32 symmetric PSD Hessian in original coords
    rate_id: int,
    *,
    gain_total: float = 1.0,
    bisect_steps: int = 6,
    boundary_backoff: float = 0.96,
    max_resid_abs: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Recover exact continuous pre-rounding `W_ldlq` (BF16) for BVT v3.1 QAT/QAD warm start.

    Guarantees Step-0 parity `Q_bvt3(W_ldlq_bf16, rs_final_fp16) == W_hat_cal` while keeping
    weights at the true Hessian-LDLQ block-32 continuous interior target (zero dead-zone).
    """
    from src.trellis_residual.bvt_v3 import (
        QMMA_LANE128_TO_H128,
        permute_h128_to_lane128,
        quant_blk32_viterbi_exact,
        unpermute_lane128_to_h128,
    )

    dev = W_target.device
    M, K = W_target.shape
    rs_f32 = rs_final_fp16.to(device=dev, dtype=torch.float16).float().clamp(min=1e-6)
    W_enc = permute_h128_to_lane128(fwht128_torch(W_target.float()))
    x_0 = (W_enc * float(gain_total)) / rs_f32[:, None]
    q_cal = Q_e2m1_lane.to(device=dev, dtype=torch.float32)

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

    W_hat_cal = fwht128_torch(unpermute_lane128_to_h128(q_cal * rs_f32[:, None])).to(torch.bfloat16)
    h_unit = torch.ones((32,), device=dev, dtype=torch.float32)

    def _eval_alpha(alpha_blk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a_exp = alpha_blk.repeat_interleave(32, dim=1)
        w_cand = fwht128_torch(unpermute_lane128_to_h128((q_cal + a_exp * r_ldlq) * rs_f32[:, None])).to(torch.bfloat16)
        v_cand = permute_h128_to_lane128(fwht128_torch(w_cand.float())) / rs_f32[:, None]
        q_chk, _ = quant_blk32_viterbi_exact(v_cand.reshape(-1, 32), h_unit, int(rate_id), return_u_steps=False)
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
def solve_coupled_w2_bvt3(
    A_0: torch.Tensor,         # [m, I_d] fp32 weighted native activations (already multiplied by w_e!)
    A_q: torch.Tensor,         # [m, I_d] fp32 weighted quantized activations (already multiplied by w_e!)
    D_0: torch.Tensor,         # [H, I_d] fp32 native down-projection weights (rank slice or full)
    w_e: torch.Tensor,         # [m] fp32 routing weights
    rate_id: int,
    *,
    Y_0_override: Optional[torch.Tensor] = None,
    damp_down: float = 0.05,
    eff_rank_adaptive_damp: bool = False,
    scale_iters: int = 2,
    fuse_w2_h512: bool = False,
    accept_only_if_better: bool = True,
) -> Dict[str, Any]:
    """Coupled Down-Projection Ridge Refit + `BVT v3.1` GPU Viterbi + Block-32 LDLQ.

    Exact formula:
        D_* = (Y_0^T R A_q / sum(r^2) + lam * D_0) (A_q^T R A_q / sum(r^2) + lam * I)^{-1}
    followed by `encode_bvt3_matrix(D_*, rate_id, H_in=H_d, damp=0.0, fuse_w2_h512=fuse_w2_h512)`
    and monotone validation guard against standard (uncoupled) `BVT v3.1` LDLQ on the 15% val split!
    """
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

    # 1. Standard (uncoupled) BVT v3.1 LDLQ baseline on D_0 with H_0 = A_0^T A_0 / sum(r^2)
    H_a0 = torch.matmul(A_0_fit.t(), A_0_fit) * inv_r2
    H_a0 = 0.5 * (H_a0 + H_a0.t())
    enc_std = encode_bvt3_matrix(
        D_0,
        rate_id=int(rate_id),
        H_in=H_a0,
        damp=0.03,
        scale_iters=int(scale_iters),
        apply_h128=True,
        fuse_w2_h512=fuse_w2_h512,
        qmma_col_order=True,
        verify_e2m1=False,
    )

    # 2. Coupled Ridge Refit D_* on actual quantized A_q + BVT v3.1 LDLQ with H_d = H_aq + lam*I
    H_aq = torch.matmul(A_q_fit.t(), A_q_fit) * inv_r2
    H_aq = 0.5 * (H_aq + H_aq.t())
    tr_aq = float(H_aq.diagonal().mean().item())
    if eff_rank_adaptive_damp:
        lam_scale, eff_rank_aq = compute_eff_rank_adaptive_damp(
            H_aq, damp_down, n_eff=n_eff, dim=I_dim
        )
    else:
        eff_rank_aq = compute_hessian_eff_rank(H_aq)
        lam_scale = float(damp_down) * (1.0 + 2.0 * float(I_dim) / max(n_eff, 1.0))
    lam = max(lam_scale * tr_aq, 1e-5)
    H_d = H_aq + lam * torch.eye(I_dim, dtype=torch.float32, device=dev)

    rhs_T = torch.matmul(A_q_fit.t(), Y_0_fit) * inv_r2 + lam * D_0.t()  # [I_d, H]
    try:
        L_ch = torch.linalg.cholesky(H_d)
        D_star = torch.cholesky_solve(rhs_T, L_ch).t().contiguous()
    except torch.linalg.LinAlgError:
        H_d64 = H_aq.double() + max(lam * 4.0, 1e-4) * torch.eye(I_dim, dtype=torch.float64, device=dev)
        L_ch = torch.linalg.cholesky(H_d64)
        D_star = torch.cholesky_solve(rhs_T.double(), L_ch).t().float().contiguous()
        H_d = H_d64.float()

    enc_cpl = encode_bvt3_matrix(
        D_star,
        rate_id=int(rate_id),
        H_in=H_d,
        damp=0.0,
        scale_iters=int(scale_iters),
        apply_h128=True,
        fuse_w2_h512=fuse_w2_h512,
        qmma_col_order=True,
        verify_e2m1=False,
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
    G_b: torch.Tensor,          # [E, E] fp64
    rhs_b: torch.Tensor,        # [E] fp64
    *,
    gain_damp: float = 0.05,
    gain_clip: Tuple[float, float] = (0.90, 1.10),
) -> torch.Tensor:
    """Solve damped joint `E x E` expert gain `(G_b + lam_b I) b = rhs_b + lam_b 1` -> `[E]` fp32."""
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


def _sample_cov_activations(
    H_in: torch.Tensor,
    n_tokens: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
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


def _build_structured_flash_hessian(H_dim: int, layer_idx: int, device: torch.device) -> torch.Tensor:
    """Realistic spiked + power-law heavy-tailed latent covariance H_fc1 when real layer bank is absent."""
    gen = torch.Generator(device="cpu").manual_seed(20261221 + layer_idx * 97)
    U, _ = torch.linalg.qr(torch.randn((H_dim, H_dim), generator=gen, dtype=torch.float32))
    idx = torch.arange(1, H_dim + 1, dtype=torch.float32)
    # Realistic LLM latent eigenspectrum: ~16 top outlier spikes + power-law tail (alpha=0.85)
    eig = idx.pow(-0.85)
    eig[:16] *= 4.0
    eig = eig * (H_dim / eig.sum())
    H_mat = (U * eig.unsqueeze(0)) @ U.t()
    return (0.5 * (H_mat + H_mat.t())).to(device)


# =============================================================================
# 5. Production Multi-GPU Layer Encoder (DS41 & Flash-422B)
# =============================================================================

@torch.no_grad()
def encode_single_layer_tp2(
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
    kl_grad_clip: Tuple[float, float] = (0.25, 8.0),
    kl_grad_power: float = 0.5,
    damp_w1: float = 0.03,
    damp_w2: float = 0.05,
    damp_down: float = 0.05,
    eff_rank_adaptive_damp: bool = False,
    save_w_ldlq_dir: Optional[Path] = None,
    scale_iters: int = 2,
    n_syn_tokens: int = 8192,
    enable_coupled: bool = True,
    enable_joint_gain: bool = True,
    enable_per_expert_beta: bool = True,
    max_experts: Optional[int] = None,
    verify_reload: bool = True,
) -> Dict[str, Any]:
    """Encode one full MoE layer into TP2 Flare-ready `layer_XX_r{0,1}.{safetensors,json}` BVT v3.1 shards."""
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

    # Calibration activations & H_fc1
    bank_path = (calib_dir / f"layer_{layer_idx:02d}.pt") if calib_dir is not None else None
    exp_tokens: List[Optional[torch.Tensor]] = [None] * n_exp
    exp_weights: List[Optional[torch.Tensor]] = [None] * n_exp
    mix_X: Optional[torch.Tensor] = None
    mix_idx: Optional[torch.Tensor] = None
    mix_rw: Optional[torch.Tensor] = None

    # Optional KL-LDLQ per-token output-gradient weights g_{l,t} = ||dKL/dy_{l,t}||_2^2
    g_layer_tok: Optional[torch.Tensor] = None
    if kl_grad_dir is not None:
        gp = kl_grad_dir / f"layer_{layer_idx:02d}_g_tok.pt"
        if gp.is_file():
            gd = torch.load(gp, map_location="cpu", weights_only=True)
            g_layer_tok = (gd["g_tok"] if isinstance(gd, dict) else gd).to(device=device, dtype=torch.float32)

    if bank_path is not None and bank_path.is_file():
        calib = torch.load(bank_path, map_location="cpu", weights_only=True)
        X_all = calib["X"].to(device=device, dtype=torch.float32)
        if g_layer_tok is None and "g_tok" in calib:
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
                    g_layer_tok,
                    clip_lo=kl_grad_clip[0], clip_hi=kl_grad_clip[1], power=kl_grad_power,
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
                flat_w, flat_g, clip_lo=kl_grad_clip[0], clip_hi=kl_grad_clip[1], power=kl_grad_power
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
                g_layer_tok[:mix_take],
                clip_lo=kl_grad_clip[0], clip_hi=kl_grad_clip[1], power=kl_grad_power,
            )
            mix_rw = mix_rw * g_m[:, None]
        act_source = "real_layer_bank_kl_weighted" if g_layer_tok is not None else "real_layer_bank"
    else:
        if H_fc1 is not None:
            H1_dev = H_fc1.to(device=device, dtype=torch.float32)
            act_source = "H_fc1_cov_matched"
        else:
            H1_dev = _build_structured_flash_hessian(cfg.hidden_in, layer_idx, device)
            act_source = "structured_spiked_cov"
        X_all = _sample_cov_activations(H1_dev, n_tokens=n_syn_tokens, seed=20261221 + layer_idx * 17, device=device)
        gen = torch.Generator(device=device).manual_seed(20261221 + layer_idx * 31)
        mix_n = min(1024, n_syn_tokens)
        mix_X = X_all[:mix_n]
        mix_idx = torch.randint(0, n_exp, (mix_n, min(cfg.top_k, n_exp)), generator=gen, device=device, dtype=torch.int64)
        mix_rw = torch.rand((mix_n, mix_idx.shape[1]), generator=gen, device=device, dtype=torch.float32) + 0.1
        mix_rw = mix_rw / mix_rw.sum(dim=1, keepdim=True)

    r_w1_slabs: List[List[np.ndarray]] = [[], []]
    r_w2_slabs: List[List[np.ndarray]] = [[], []]
    r_w1_scales = [
        np.empty((n_exp, cfg.fc1_tp2), dtype=np.float16),
        np.empty((n_exp, cfg.fc1_tp2), dtype=np.float16),
    ]
    r_w2_scales = [
        np.empty((n_exp, cfg.hidden_in), dtype=np.float16),
        np.empty((n_exp, cfg.hidden_in), dtype=np.float16),
    ]

    # Cache decoded per-expert tensors (CPU bf16) if joint gain b is enabled on small/medium layer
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

    betas_applied: List[float] = []
    # Optional Step-0 W_ldlq continuous pre-rounding master buffers (for QAD warm-start)
    w_ldlq_enabled = save_w_ldlq_dir is not None and cfg.key == "ds41"
    w1_q_cache_ldlq: List[Tuple[torch.Tensor, torch.Tensor]] = []
    w2_q_cache_ldlq: List[Tuple[torch.Tensor, torch.Tensor]] = []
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
        w2_tgt_r_pair: List[torch.Tensor] = []
        w2_h_r_pair: List[torch.Tensor] = []

        for tp_r in (0, 1):
            w1_r = w1_r_list[tp_r]
            enc1 = encode_bvt3_matrix(
                w1_r,
                rate_id=rid1,
                H_in=H1_dev,
                damp=damp_w1,
                scale_iters=scale_iters,
                apply_h128=True,
                fuse_w2_h512=False,
                qmma_col_order=True,
                verify_e2m1=False,
            )
            pk1 = pack_bvt3_from_enc(enc1)
            r_w1_slabs[tp_r].append(pk1["codes"])
            r_w1_scales[tp_r][e] = pk1["row_scale_fp16"].numpy()
            w1_hat = enc1["W_hat"]
            w1_hats_r.append(w1_hat)
            if w_ldlq_enabled:
                w1_q_r_pair.append(enc1["Q_e2m1"].to(torch.float16).cpu())
            w1_wnse_num += float((w1_hat - w1_r).pow(2).sum(dtype=torch.float64).item())
            w1_wnse_den += float(w1_r.pow(2).sum(dtype=torch.float64).item())

            w2_r = w2_r_list[tp_r]
            if enable_coupled:
                # Activations A_0 and quantized A_q for TP rank tp_r
                if cfg.key == "ds41":
                    z0 = F.linear(xe, w1_r)
                    zq = F.linear(xe, w1_hat)
                    A_0_r = swiglu_cap10(z0[:, : cfg.inter_tp2], z0[:, cfg.inter_tp2 :], cfg.clamp_scale) * we[:, None]
                    A_q_r = swiglu_cap10(zq[:, : cfg.inter_tp2], zq[:, cfg.inter_tp2 :], cfg.clamp_scale) * we[:, None]
                else:
                    A_0_r = clamped_relu2_16(F.linear(xe, w1_r), cfg.clamp_scale) * we[:, None]
                    A_q_r = clamped_relu2_16(F.linear(xe, w1_hat), cfg.clamp_scale) * we[:, None]
                res2 = solve_coupled_w2_bvt3(
                    A_0_r,
                    A_q_r,
                    w2_r,
                    we,
                    rid2,
                    damp_down=damp_down,
                    eff_rank_adaptive_damp=eff_rank_adaptive_damp,
                    scale_iters=scale_iters,
                    fuse_w2_h512=cfg.fuse_w2_h512,
                    accept_only_if_better=True,
                )
                enc2 = res2["enc_chosen"]
                if w_ldlq_enabled:
                    w2_q_r_pair.append(enc2["Q_e2m1"].to(torch.float16).cpu())
                    w2_tgt_r_pair.append((res2["D_star"] if res2["accepted"] else w2_r).to(torch.bfloat16).cpu())
                    w2_h_r_pair.append((res2["H_d"] if res2["accepted"] else res2["H_a0"]).to(torch.float32).cpu())
                coupled_tested += 1
                if res2["accepted"]:
                    coupled_accepted += 1
                sse_std_sum += res2["nse_std_val"]
                sse_cpl_sum += res2["nse_cpl_val"] if res2["accepted"] else res2["nse_std_val"]
            else:
                # Track B exact coupled H_mid on QUANTIZED A_hat (chunked FP32 for full SM120 throughput!)
                r2_s = max(float((we * we).sum().item()), 1e-12)
                H_mid_acc = torch.zeros((cfg.inter_tp2, cfg.inter_tp2), device=device, dtype=torch.float32)
                n_xe = int(xe.shape[0])
                for c0 in range(0, n_xe, 2048):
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
                enc2 = encode_bvt3_matrix(
                    w2_r,
                    rate_id=rid2,
                    H_in=H_a0,
                    damp=damp_w2,
                    scale_iters=scale_iters,
                    apply_h128=True,
                    fuse_w2_h512=cfg.fuse_w2_h512,
                    qmma_col_order=True,
                    verify_e2m1=False,
                )
                if w_ldlq_enabled:
                    w2_q_r_pair.append(enc2["Q_e2m1"].to(torch.float16).cpu())
                    w2_tgt_r_pair.append(w2_r.to(torch.bfloat16).cpu())
                    w2_h_r_pair.append(H_a0.to(torch.float32).cpu())

            pk2 = pack_bvt3_from_enc(enc2)
            r_w2_slabs[tp_r].append(pk2["codes"])
            r_w2_scales[tp_r][e] = pk2["row_scale_fp16"].numpy()
            w2_hat = enc2["W_hat"]
            w2_hats_r.append(w2_hat)
            w2_wnse_num += float((w2_hat - w2_r).pow(2).sum(dtype=torch.float64).item())
            w2_wnse_den += float(w2_r.pow(2).sum(dtype=torch.float64).item())

        # Track B exact damped per-expert beta_e folding into w2 FP16 row scales (0 extra bytes!)
        if enable_per_expert_beta:
            num_b = 0.0
            den_b = 0.0
            n_beta = min(int(xe.shape[0]), 2048)
            for c0 in range(0, n_beta, 2048):
                xc = xe[c0 : c0 + 2048]
                wc = we[c0 : c0 + 2048]
                y_ref_c = torch.zeros((xc.shape[0], cfg.hidden_in), device=device, dtype=torch.float32)
                y_pre_c = torch.zeros((xc.shape[0], cfg.hidden_in), device=device, dtype=torch.float32)
                for tp_r in (0, 1):
                    if cfg.key == "ds41":
                        z0c = F.linear(xc, w1_r_list[tp_r])
                        a0c = swiglu_cap10(z0c[:, : cfg.inter_tp2], z0c[:, cfg.inter_tp2 :], cfg.clamp_scale)
                        zqc = F.linear(xc, w1_hats_r[tp_r])
                        aqc = swiglu_cap10(zqc[:, : cfg.inter_tp2], zqc[:, cfg.inter_tp2 :], cfg.clamp_scale)
                    else:
                        a0c = clamped_relu2_16(F.linear(xc, w1_r_list[tp_r]), cfg.clamp_scale)
                        aqc = clamped_relu2_16(F.linear(xc, w1_hats_r[tp_r]), cfg.clamp_scale)
                    y_ref_c.add_(F.linear(a0c, w2_r_list[tp_r]))
                    y_pre_c.add_(F.linear(aqc, w2_hats_r[tp_r]))
                w2c = (wc * wc).unsqueeze(-1)
                num_b += float((y_pre_c * y_ref_c * w2c).sum(dtype=torch.float64).item())
                den_b += float((y_pre_c * y_pre_c * w2c).sum(dtype=torch.float64).item())
            is_real_bank = act_source.startswith("real_layer_bank")
            reg_b = 0.05 if is_real_bank else 0.10
            lo_b, hi_b = (0.70, 1.35) if is_real_bank else (0.90, 1.10)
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
            w2_target_cache_ldlq.append((w2_tgt_r_pair[0], w2_tgt_r_pair[1]))
            w2_h_cache_ldlq.append((w2_h_r_pair[0], w2_h_r_pair[1]))

    # Step 3: Joint Per-Layer Expert Gain `b` folded directly into `w2_row_scales` (0 extra bytes!)
    joint_gain_applied = False
    gain_stats: Dict[str, Any] = {"enabled": bool(enable_joint_gain), "applied": False}
    if enable_joint_gain and mix_X is not None and mix_idx is not None and mix_rw is not None:
        m_tot = int(mix_X.shape[0])
        m_fit = int(round(0.75 * m_tot))
        G_b = torch.zeros((n_exp, n_exp), dtype=torch.float64, device=device)
        rhs_b = torch.zeros((n_exp,), dtype=torch.float64, device=device)

        # Compute per-token routed expert outputs on fit & val splits in chunks
        def _eval_tokens(x_tok: torch.Tensor, idx_tok: torch.Tensor, rw_tok: torch.Tensor, b_vec: Optional[torch.Tensor] = None):
            nt, kk = int(idx_tok.shape[0]), int(idx_tok.shape[1])
            y_ref = torch.zeros((nt, cfg.hidden_in), dtype=torch.float32, device=device)
            y_hat_k = torch.zeros((nt, kk, cfg.hidden_in), dtype=torch.float32, device=device)
            uniq_e = torch.unique(idx_tok).cpu().tolist()
            for eid in uniq_e:
                if eid < 0 or eid >= n_exp:
                    continue
                mask = idx_tok == eid
                t_pos, k_pos = mask.nonzero(as_tuple=True)
                if t_pos.numel() == 0:
                    continue
                xt = x_tok[t_pos]
                wt = rw_tok[t_pos, k_pos].unsqueeze(-1)
                w2_0 = w2_cpu[eid].to(device=device, dtype=torch.float32)
                if cfg.key == "ds41":
                    w1_0 = w1_cpu[eid].to(device=device, dtype=torch.float32)
                    assert w3_cpu is not None
                    w3_0 = w3_cpu[eid].to(device=device, dtype=torch.float32)
                    a0 = swiglu_cap10(F.linear(xt, w1_0), F.linear(xt, w3_0), cfg.clamp_scale)
                else:
                    w1_0 = w1_cpu[eid].to(device=device, dtype=torch.float32)
                    a0 = clamped_relu2_16(F.linear(xt, w1_0), cfg.clamp_scale)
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
                if b_vec is not None:
                    yq.mul_(b_vec[eid])
                y_hat_k[t_pos, k_pos] = yq * wt
            return y_ref, y_hat_k

        y_ref_fit, y_hat_k_fit = _eval_tokens(mix_X[:m_fit], mix_idx[:m_fit], mix_rw[:m_fit])
        # Accumulate G_b[e_a, e_b] and rhs_b[e_a] via vectorized batch matmul
        kk = int(mix_idx.shape[1])
        gram_k = torch.bmm(y_hat_k_fit, y_hat_k_fit.transpose(1, 2)).double()  # [m_fit, K, K]
        dot_k = (y_hat_k_fit * y_ref_fit[:, None, :]).sum(dim=-1).double()     # [m_fit, K]
        idx_fit = mix_idx[:m_fit]
        for ka in range(kk):
            ea = idx_fit[:, ka]
            rhs_b.index_add_(0, ea, dot_k[:, ka])
            for kb in range(kk):
                eb = idx_fit[:, kb]
                G_b.index_put_((ea, eb), gram_k[:, ka, kb], accumulate=True)

        b_vec = solve_joint_expert_gain(G_b, rhs_b, gain_damp=0.05, gain_clip=(0.90, 1.10))

        # Monotone check on strictly disjoint held-out mixture tokens [m_fit:]
        y_ref_val, y_hat_k_val = _eval_tokens(mix_X[m_fit:], mix_idx[m_fit:], mix_rw[m_fit:])
        y_pre_val = y_hat_k_val.sum(dim=1)
        b_gather = b_vec[mix_idx[m_fit:]].unsqueeze(-1)
        y_post_val = (y_hat_k_val * b_gather).sum(dim=1)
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

    # Optional Step-0 W_ldlq continuous pre-rounding master recovery & save (for QAD warm-start)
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
        down_rs_out = torch.empty((n_exp, cfg.hidden_in), dtype=torch.float16, device="cpu")
        total_mm = 0
        for e in range(n_exp):
            rid1 = int(w1_rates_layer[e])
            rid2 = int(w2_rates_layer[e])
            beta_e = float(betas_applied[e]) if e < len(betas_applied) else 1.0
            b_e = float(b_vec[e].item()) if (joint_gain_applied and "b_vec" in locals()) else 1.0
            for tp_r in (0, 1):
                i0, i1 = tp_r * cfg.inter_tp2, (tp_r + 1) * cfg.inter_tp2
                w1_tgt = torch.cat([w1_cpu[e, i0:i1], w3_cpu[e, i0:i1]], dim=0).to(device=device, dtype=torch.float32)
                rs1_e = torch.from_numpy(r_w1_scales[tp_r][e]).to(device=device, dtype=torch.float16)
                w1_l, w1_h, st1 = recover_bvt3_w_ldlq_exact(
                    w1_tgt, w1_q_cache_ldlq[e][tp_r].to(device), rs1_e, H1_dev, rid1
                )
                total_mm += st1["mismatches"]
                gate_ldlq[e, i0:i1] = w1_l[: cfg.inter_tp2].cpu()
                up_ldlq[e, i0:i1] = w1_l[cfg.inter_tp2 :].cpu()
                gate_hat_out[e, i0:i1] = w1_h[: cfg.inter_tp2].cpu()
                up_hat_out[e, i0:i1] = w1_h[cfg.inter_tp2 :].cpu()
                gate_rs_out[e, i0:i1] = rs1_e[: cfg.inter_tp2].cpu()
                up_rs_out[e, i0:i1] = rs1_e[cfg.inter_tp2 :].cpu()

                rs2_e = torch.from_numpy(r_w2_scales[tp_r][e]).to(device=device, dtype=torch.float16)
                w2_l, w2_h, st2 = recover_bvt3_w_ldlq_exact(
                    w2_target_cache_ldlq[e][tp_r].to(device=device, dtype=torch.float32),
                    w2_q_cache_ldlq[e][tp_r].to(device),
                    rs2_e,
                    w2_h_cache_ldlq[e][tp_r].to(device),
                    rid2,
                    gain_total=beta_e * b_e,
                )
                total_mm += st2["mismatches"]
                down_ldlq[e, :, i0:i1] = w2_l.cpu()
                down_hat_out[e, :, i0:i1] = w2_h.cpu()
                if tp_r == 0:
                    down_rs_out[e] = rs2_e.cpu()
        w_ldlq_path = save_w_ldlq_dir / f"layer_{layer_idx:02d}_w_ldlq.pt"
        torch.save(
            {
                "gate_w_ldlq": gate_ldlq,
                "up_w_ldlq": up_ldlq,
                "down_w_ldlq": down_ldlq,
                "gate_w_hat_cal": gate_hat_out,
                "up_w_hat_cal": up_hat_out,
                "down_w_hat_cal": down_hat_out,
                "gate_row_scales": gate_rs_out,
                "up_row_scales": up_rs_out,
                "down_row_scales": down_rs_out,
                "gate_rate_ids": torch.from_numpy(w1_rates_layer[:n_exp].copy()).to(torch.uint8),
                "up_rate_ids": torch.from_numpy(w1_rates_layer[:n_exp].copy()).to(torch.uint8),
                "down_rate_ids": torch.from_numpy(w2_rates_layer[:n_exp].copy()).to(torch.uint8),
            },
            w_ldlq_path,
        )
        w_ldlq_stats = {"path": str(w_ldlq_path), "step0_mismatches": int(total_mm)}

    # Save Flare-ready TP2 shards & verify exact s0 byte ledger!
    shard_summaries = []
    for tp_r in (0, 1):
        w_obj = make_bvt_v3_moe_weights(
            w1_slabs=r_w1_slabs[tp_r],
            w1_row_scales=r_w1_scales[tp_r],
            w1_rate_ids=w1_rates_layer[:n_exp].tolist(),
            w2_slabs=r_w2_slabs[tp_r],
            w2_row_scales=r_w2_scales[tp_r],
            w2_rate_ids=w2_rates_layer[:n_exp].tolist(),
            hidden_in=cfg.hidden_in,
            intermediate=cfg.inter_tp2,
            activation=cfg.activation,
            clamp_scale=cfg.clamp_scale,
            apply_h128_in=True,
            apply_h128_mid=True,
            w2_output_h512_fused=cfg.fuse_w2_h512,
        )
        led = w_obj.byte_accounting()
        assert led["q256_bytes"] == 0 and led["log_g_bytes"] == 0 and led["align_pad_bytes"] == 0
        st_p, meta_p = save_bvt_v3_layer_dir(
            w_obj,
            out_dir,
            layer_idx,
            rank=tp_r,
            extra_meta={
                "model": cfg.key,
                "coupled_ldlq": bool(enable_coupled),
                "joint_gain": gain_stats,
                "act_source": act_source,
            },
        )
        if verify_reload:
            reloaded = load_bvt_v3_layer_from_dir(out_dir, layer_idx, rank=tp_r, verify_sha256=True)
            assert reloaded.nbytes == w_obj.nbytes
            assert reloaded.w2_output_h512_fused == cfg.fuse_w2_h512
        shard_summaries.append({
            "rank": tp_r,
            "safetensors": str(st_p),
            "meta_json": str(meta_p),
            "byte_ledger": led,
        })

    elapsed = time.perf_counter() - t0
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
        "joint_gain": gain_stats,
        "w_ldlq": w_ldlq_stats,
        "load_s": round(t_load, 2),
        "total_s": round(elapsed, 2),
        "shards": shard_summaries,
    }


def _worker_encode_layers(
    rank_idx: int,
    gpu_ids: List[int],
    layers_by_worker: List[List[int]],
    args_dict: Dict[str, Any],
) -> None:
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
        rec = encode_single_layer_tp2(
            cfg,
            li,
            w1_r,
            w2_r,
            model_dir,
            wmap,
            out_dir,
            device,
            H_fc1=h_l,
            calib_dir=calib_dir,
            kl_grad_dir=kl_grad_dir,
            kl_grad_clip=kl_grad_clip,
            kl_grad_power=kl_grad_power,
            damp_w1=args_dict["damp_w1"],
            damp_w2=args_dict["damp_w2"],
            damp_down=args_dict["damp_down"],
            eff_rank_adaptive_damp=bool(args_dict.get("eff_rank_adaptive_damp", False)),
            save_w_ldlq_dir=Path(args_dict["save_w_ldlq_dir"]) if args_dict.get("save_w_ldlq_dir") else None,
            scale_iters=args_dict["scale_iters"],
            n_syn_tokens=args_dict["n_syn_tokens"],
            enable_coupled=not args_dict["no_coupled"],
            enable_joint_gain=not args_dict["no_joint_gain"],
            enable_per_expert_beta=not args_dict["no_per_expert_beta"],
            max_experts=args_dict["max_experts"],
            verify_reload=True,
        )
        print(
            f"[GPU {gpu_id}] L{li:02d} DONE in {rec['total_s']:.1f}s | w1_wNSE={rec['w1_wnse']:.5f} "
            f"w2_wNSE={rec['w2_wnse']:.5f} | coupled={rec['coupled_accepted']}/{rec['coupled_tested']} "
            f"(std={rec['mean_val_nse_std']:.5f} -> cpl={rec['mean_val_nse_coupled']:.5f}) | "
            f"gain={rec['joint_gain'].get('applied')} beta={rec.get('beta_mean', 1.0):.4f} | bpw={rec['shards'][0]['byte_ledger']['effective_bpw']:.4f}",
            flush=True,
        )
        results.append(rec)
        gc.collect()
        torch.cuda.empty_cache()

    (out_dir / f"_worker_{rank_idx}_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


# =============================================================================
# 6. Exact TP2 RTX PRO 6000 Static VRAM & Pure-VRAM KV Token Projections
# =============================================================================

def compute_flash422b_tp2_vram_kv_table(bpw_list: Sequence[float] = (2.30, 2.35, 2.40, 2.55)) -> List[Dict[str, Any]]:
    """Exact TP2 RTX PRO 6000 (97,887 MiB/GPU, DCP=2) static VRAM & KV token math anchored to live v2.7."""
    anc = FLASH_TP2_ANCHOR
    tot_w = anc["total_routed_weights_36L"]
    anchor_moe_gib_rank = (tot_w * anc["anchor_bpw"] / 8.0) / (2.0 * (1024.0 ** 3))
    non_moe_static_gib_rank = anc["anchor_static_device_gib_per_rank"] - anchor_moe_gib_rank
    rows = []
    for bpw in bpw_list:
        is_v31 = bpw < 2.54
        moe_gib_rank = (tot_w * bpw / 8.0) / (2.0 * (1024.0 ** 3))
        scratch_save = anc["bvt31_extra_scratch_savings_gib_per_rank"] if is_v31 else 0.0
        static_gib_rank = non_moe_static_gib_rank + moe_gib_rank - scratch_save
        delta_gib_rank = anc["anchor_static_device_gib_per_rank"] - static_gib_rank
        delta_bytes_rank = delta_gib_rank * (1024.0 ** 3)
        delta_pages = int(math.floor(delta_bytes_rank / anc["kv_page_bytes_per_rank_mtp5"]))
        kv_mtp5_tok = anc["anchor_kv_tokens_mtp5_dcp2"] + delta_pages * anc["kv_page_tokens_dcp2"]
        kv_mtp0_tok = anc["anchor_kv_tokens_mtp0_dcp2"] + delta_pages * anc["kv_page_tokens_dcp2"]
        kv_gib_gpu = 11.88 + delta_gib_rank
        rows.append({
            "bpw": float(bpw),
            "codec": "BVT v3.1 (100% 1x e2m1, s0)" if is_v31 else "BVT v2.7 (anchor)",
            "routed_moe_gib_per_rank": round(moe_gib_rank, 4),
            "static_device_gib_per_rank": round(static_gib_rank, 4),
            "vram_freed_gib_per_gpu_vs_255": round(delta_gib_rank, 4),
            "proj_kv_gib_per_gpu_mtp5": round(kv_gib_gpu, 3),
            "proj_kv_tokens_mtp5_dcp2": int(kv_mtp5_tok),
            "proj_kv_tokens_mtp0_dcp2": int(kv_mtp0_tok),
            "delta_kv_tokens_vs_255": int(kv_mtp5_tok - anc["anchor_kv_tokens_mtp5_dcp2"]),
            "kv_multiplier_vs_255": round(kv_mtp5_tok / anc["anchor_kv_tokens_mtp5_dcp2"], 3),
        })
    return rows


def compute_ds41_tp2_vram_kv_summary(bpw: float = 2.42) -> Dict[str, Any]:
    anc = DS41_TP2_ANCHOR
    tot_w = anc["total_routed_weights_40L"]
    anchor_moe_gib_rank = (tot_w * anc["anchor_bpw"] / 8.0) / (2.0 * (1024.0 ** 3))
    moe_gib_rank = (tot_w * bpw / 8.0) / (2.0 * (1024.0 ** 3))
    delta_gib_rank = (anchor_moe_gib_rank - moe_gib_rank) + anc["bvt31_extra_scratch_savings_gib_per_rank"]
    delta_pages = int(math.floor(delta_gib_rank * (1024.0 ** 3) / anc["kv_bytes_per_page_per_rank"]))
    kv_tok = anc["anchor_kv_tokens_dcp2"] + delta_pages * anc["kv_page_tokens_dcp2"]
    return {
        "bpw": float(bpw),
        "routed_moe_gib_per_rank": round(moe_gib_rank, 4),
        "static_device_gib_per_rank": round(anc["anchor_static_device_gib_per_rank"] - delta_gib_rank, 4),
        "vram_freed_gib_per_gpu_vs_v27": round(delta_gib_rank, 4),
        "proj_kv_tokens_dcp2": int(kv_tok),
        "delta_kv_tokens_vs_v27": int(kv_tok - anc["anchor_kv_tokens_dcp2"]),
    }


# =============================================================================
# 7. Real-Expert Silicon Quality Verification (`--mode verify-quality`)
# =============================================================================

@torch.no_grad()
def run_real_expert_quality_verification(
    *,
    ds41_model_dir: Path,
    ds41_h_fc1_path: Path,
    ds41_route_counts_path: Path,
    flash_model_dir: Path,
    flash_alloc_csv: Path,
    out_json: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Real-expert A/B: BVT v3.1 Standard LDLQ vs Coupled Down-Proj LDLQ + Joint `w2` Gain `b`.

    Evaluates:
      - DS41 (`36` real experts: `L05, L20, L35 x 12` stratified across routing quantiles) @ `2.42 bpw` (with `W2_rot=H512@W2`!)
      - Flash-422B (`24` real experts: `L05, L42 x 12` stratified across importance quantiles) @ `2.30, 2.35, 2.40 bpw` (exact `16*tanh` `clamped_relu2`!)
      - Strictly disjoint Fit / ID-Eval / OOD_cov / OOD_iso splits + held-out routed mixture split for Joint `b`!
    """
    t0_all = time.perf_counter()
    load_bvt3_lib()  # warm CUDA Viterbi encoder

    results: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": torch.cuda.get_device_name(device),
        "bvt_v31_invariants": {
            "e2m1_1x_pct": 100.0,
            "sfb": 127,
            "scale_mode": "s0",
            "q256_bytes": 0,
            "log_g_bytes": 0,
            "align_pad_bytes": 0,
            "block8_actorder": False,
            "ds41_activation": "swiglu_cap10",
            "ds41_w2_output_h512_fused": True,
            "flash422b_activation": "clamped_relu2(16*tanh(x/16))",
        },
        "ds41_36exp_242": {},
        "flash422b_24exp_sweep": {},
        "tp2_vram_kv_projections": {
            "ds41_242": compute_ds41_tp2_vram_kv_summary(2.42),
            "flash422b_sweep": compute_flash422b_tp2_vram_kv_table((2.30, 2.35, 2.40, 2.55)),
        },
    }

    # -------------------------------------------------------------------------
    # A. DS41: 36 Real Experts (L05, L20, L35 x 12) @ 2.42 bpw
    # -------------------------------------------------------------------------
    print("\n=== [1/2] DS41 36 Real Experts (L05, L20, L35 x 12) @ 2.42 bpw (W2_rot=H512@W2) ===", flush=True)
    ds_cfg = MODEL_CONFIGS["ds41"]
    ds_wmap = json.loads((ds41_model_dir / ds_cfg.index_filename).read_text(encoding="utf-8"))["weight_map"]
    H_fc1_40 = torch.load(ds41_h_fc1_path, map_location="cpu", weights_only=True)
    rc_40 = torch.load(ds41_route_counts_path, map_location="cpu", weights_only=True).numpy().astype(np.float64)

    ds_layers = (5, 20, 35)
    # Pick 12 stratified experts per layer (36 total)
    ds_picks: List[Tuple[int, int, float]] = []
    for li in ds_layers:
        order = np.argsort(rc_40[li])
        q_idxs = np.linspace(0, 383, 12).round().astype(int)
        for qi in q_idxs:
            e = int(order[qi])
            ds_picks.append((li, e, float(rc_40[li, e])))

    ds_imp = np.array([p[2] for p in ds_picks], dtype=np.float64)
    w1_r_ds, w2_r_ds, ds_alloc_stats = solve_bvt3_rate_allocation(
        ds_imp,
        target_bpw=2.42,
        w1_weights_per_exp=2 * ds_cfg.fc1_tp2 * ds_cfg.hidden_in,
        w2_weights_per_exp=2 * ds_cfg.hidden_in * ds_cfg.inter_tp2,
        row_scale_bytes_per_exp=2 * (ds_cfg.fc1_tp2 + ds_cfg.hidden_in) * 2,
        meta_bytes_per_exp=2 * 18,
    )
    print(f"[DS41 Alloc 2.42] eff_bpw={ds_alloc_stats['effective_bpw']:.6f} w1={ds_alloc_stats['w1_hist']} w2={ds_alloc_stats['w2_hist']}", flush=True)

    ds_metrics = _eval_model_panel(
        cfg=ds_cfg,
        picks=ds_picks,
        w1_rates=w1_r_ds,
        w2_rates=w2_r_ds,
        model_dir=ds41_model_dir,
        wmap=ds_wmap,
        H_fc1_map={li: H_fc1_40[li] for li in ds_layers},
        device=device,
        damp_down=0.05,
        n_fit=1536,
        n_eval=512,
    )
    ds_metrics["alloc"] = ds_alloc_stats
    results["ds41_36exp_242"] = ds_metrics
    print(
        f"[DS41 2.42 RESULT] Std ID={ds_metrics['standard_ldlq']['id_rel_sse']:.5f} -> "
        f"Coupled ID={ds_metrics['coupled_ldlq']['id_rel_sse']:.5f} ({ds_metrics['delta_pct']['coupled_vs_std_id']:+.2f}%) -> "
        f"Coupled+Gain ID={ds_metrics['coupled_plus_gain']['id_rel_sse']:.5f} ({ds_metrics['delta_pct']['coupled_gain_vs_std_id']:+.2f}%) | "
        f"Mix: {ds_metrics['mixture_heldout']['std_mix_nse']:.5f} -> {ds_metrics['mixture_heldout']['coupled_mix_nse']:.5f} -> "
        f"{ds_metrics['mixture_heldout']['coupled_gain_mix_nse']:.5f}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # B. Flash-422B: 24 Real Experts (L05, L42 x 12) @ 2.30, 2.35, 2.40 bpw
    # -------------------------------------------------------------------------
    print("\n=== [2/2] Flash-422B 24 Real Experts (L05, L42 x 12) @ 2.30 / 2.35 / 2.40 bpw (16*tanh relu2) ===", flush=True)
    fl_cfg = MODEL_CONFIGS["flash422b"]
    fl_wmap = json.loads((flash_model_dir / fl_cfg.index_filename).read_text(encoding="utf-8"))["weight_map"]
    fl_imp_map: Dict[Tuple[int, int], float] = {}
    with flash_alloc_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fl_imp_map[(int(row["layer"]), int(row["expert"]))] = float(row["imp_score"])

    fl_layers = (5, 42)
    fl_picks: List[Tuple[int, int, float]] = []
    for li in fl_layers:
        imps = np.array([fl_imp_map.get((li, e), 1e-4) for e in range(512)], dtype=np.float64)
        order = np.argsort(imps)
        q_idxs = np.linspace(0, 511, 12).round().astype(int)
        for qi in q_idxs:
            e = int(order[qi])
            fl_picks.append((li, e, float(imps[e])))

    fl_imp = np.array([p[2] for p in fl_picks], dtype=np.float64)
    fl_H_map = {li: _build_structured_flash_hessian(fl_cfg.hidden_in, li, device="cpu") for li in fl_layers}

    for target_bpw in (2.30, 2.35, 2.40):
        tag = f"bpw_{int(round(target_bpw * 100)):03d}"
        w1_r_fl, w2_r_fl, fl_alloc_stats = solve_bvt3_rate_allocation(
            fl_imp,
            target_bpw=target_bpw,
            w1_weights_per_exp=2 * fl_cfg.fc1_tp2 * fl_cfg.hidden_in,
            w2_weights_per_exp=2 * fl_cfg.hidden_in * fl_cfg.inter_tp2,
            row_scale_bytes_per_exp=2 * (fl_cfg.fc1_tp2 + fl_cfg.hidden_in) * 2,
            meta_bytes_per_exp=2 * 18,
        )
        print(
            f"[Flash Alloc {target_bpw:.2f}] eff_bpw={fl_alloc_stats['effective_bpw']:.6f} "
            f"w1={fl_alloc_stats['w1_hist']} w2={fl_alloc_stats['w2_hist']}",
            flush=True,
        )
        fl_m = _eval_model_panel(
            cfg=fl_cfg,
            picks=fl_picks,
            w1_rates=w1_r_fl,
            w2_rates=w2_r_fl,
            model_dir=flash_model_dir,
            wmap=fl_wmap,
            H_fc1_map=fl_H_map,
            device=device,
            damp_down=0.05,
            n_fit=2048,
            n_eval=512,
        )
        fl_m["alloc"] = fl_alloc_stats
        results["flash422b_24exp_sweep"][tag] = fl_m
        print(
            f"[Flash {target_bpw:.2f} RESULT] Std ID={fl_m['standard_ldlq']['id_rel_sse']:.5f} -> "
            f"Coupled ID={fl_m['coupled_ldlq']['id_rel_sse']:.5f} ({fl_m['delta_pct']['coupled_vs_std_id']:+.2f}%) -> "
            f"Coupled+Gain ID={fl_m['coupled_plus_gain']['id_rel_sse']:.5f} ({fl_m['delta_pct']['coupled_gain_vs_std_id']:+.2f}%) | "
            f"OOD_cov: {fl_m['standard_ldlq']['ood_cov']:.5f} -> {fl_m['coupled_plus_gain']['ood_cov']:.5f} | "
            f"Mix: {fl_m['mixture_heldout']['std_mix_nse']:.5f} -> {fl_m['mixture_heldout']['coupled_gain_mix_nse']:.5f}",
            flush=True,
        )

    results["elapsed_s"] = round(time.perf_counter() - t0_all, 2)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


@torch.no_grad()
def _eval_model_panel(
    *,
    cfg: ModelConfig,
    picks: List[Tuple[int, int, float]],
    w1_rates: np.ndarray,
    w2_rates: np.ndarray,
    model_dir: Path,
    wmap: Dict[str, str],
    H_fc1_map: Dict[int, torch.Tensor],
    device: torch.device,
    damp_down: float = 0.05,
    n_fit: int = 1536,
    n_eval: int = 512,
) -> Dict[str, Any]:
    """Apples-to-apples real-expert evaluation: Standard LDLQ vs Coupled-LDLQ vs Coupled-LDLQ + Joint Gain `b`."""
    by_layer: Dict[int, List[Tuple[int, int]]] = {}
    for g_idx, (li, eid, _) in enumerate(picks):
        by_layer.setdefault(li, []).append((g_idx, eid))

    def _init_acc() -> Dict[str, float]:
        return {
            "wnse_w1_num": 0.0, "wnse_w1_den": 0.0,
            "wnse_w2_num": 0.0, "wnse_w2_den": 0.0,
            "id_num": 0.0, "id_den": 0.0,
            "ood_cov_num": 0.0, "ood_cov_den": 0.0,
            "ood_iso_num": 0.0, "ood_iso_den": 0.0,
        }

    acc_std = _init_acc()
    acc_cpl = _init_acc()
    acc_cpg = _init_acc()
    mix_std_num = mix_cpl_num = mix_cpg_num = mix_den = 0.0
    coupled_acc_cnt = 0
    coupled_tot_cnt = 0
    total_payload_bytes = 0
    total_resident_bytes = 0
    total_weights = 0
    b_vals_all: List[float] = []

    for li, items in sorted(by_layer.items()):
        eids = [eid for _, eid in items]
        n_l = len(eids)
        if cfg.key == "ds41":
            w1_cpu, w3_cpu, w2_cpu = load_ds41_experts(li, model_dir, wmap, device, expert_ids=eids)
        else:
            w1_cpu, w2_cpu = load_flash422b_experts(li, model_dir, wmap, device, expert_ids=eids)
            w3_cpu = None

        H_id = H_fc1_map[li].to(device=device, dtype=torch.float32)
        # Strictly disjoint activation splits:
        #   - X_fit   : calibration/fitting split (from H_id)
        #   - X_id    : disjoint held-out ID split (from H_id, different seed!)
        #   - X_ood_c : shifted-covariance OOD split (rotated/perturbed spectrum of H_id)
        #   - X_ood_i : isotropic OOD split (identity scaled to match tr(H_id))
        X_fit = _sample_cov_activations(H_id, n_fit, seed=1000 + li * 13, device=device)
        X_id = _sample_cov_activations(H_id, n_eval, seed=2000 + li * 13, device=device)

        # Shifted covariance OOD: shuffle eigenvalue-eigenvector pairing + boost mid-spectrum
        evals, evecs = torch.linalg.eigh(0.5 * (H_id + H_id.t()))
        evals = evals.clamp(min=0.0)
        gen_ood = torch.Generator(device=device).manual_seed(3000 + li * 13)
        perm_o = torch.randperm(cfg.hidden_in, generator=gen_ood, device=device)
        H_ood_c = (evecs * evals[perm_o].unsqueeze(0)) @ evecs.t()
        X_ood_c = _sample_cov_activations(H_ood_c, n_eval, seed=3100 + li * 13, device=device)

        rms_h = float(H_id.diagonal().mean().sqrt().item())
        X_ood_i = torch.randn((n_eval, cfg.hidden_in), generator=gen_ood, device=device, dtype=torch.float32) * rms_h

        we_fit = torch.ones((n_fit,), device=device, dtype=torch.float32)

        # Store per-expert outputs on fit & eval splits for Joint Expert Gain `b`
        y_ref_fit_list: List[torch.Tensor] = []
        y_std_fit_list: List[torch.Tensor] = []
        y_cpl_fit_list: List[torch.Tensor] = []
        y_ref_id_list: List[torch.Tensor] = []
        y_std_id_list: List[torch.Tensor] = []
        y_cpl_id_list: List[torch.Tensor] = []
        y_ref_oc_list: List[torch.Tensor] = []
        y_cpl_oc_list: List[torch.Tensor] = []
        y_ref_oi_list: List[torch.Tensor] = []
        y_cpl_oi_list: List[torch.Tensor] = []

        for pos_i, (g_idx, eid) in enumerate(items):
            rid1 = int(w1_rates[g_idx])
            rid2 = int(w2_rates[g_idx])
            total_payload_bytes += 2 * (
                expert_code_bytes_v3(rid1, cfg.fc1_tp2, cfg.hidden_in)
                + expert_code_bytes_v3(rid2, cfg.hidden_in, cfg.inter_tp2)
            )
            total_resident_bytes += 2 * (
                expert_code_bytes_v3(rid1, cfg.fc1_tp2, cfg.hidden_in)
                + expert_code_bytes_v3(rid2, cfg.hidden_in, cfg.inter_tp2)
                + (cfg.fc1_tp2 + cfg.hidden_in) * 2
                + 18
            )
            total_weights += 2 * (cfg.fc1_tp2 * cfg.hidden_in + cfg.hidden_in * cfg.inter_tp2)

            w2_e = w2_cpu[pos_i].to(device=device, dtype=torch.float32)
            if cfg.key == "ds41":
                w1_e = w1_cpu[pos_i].to(device=device, dtype=torch.float32)
                assert w3_cpu is not None
                w3_e = w3_cpu[pos_i].to(device=device, dtype=torch.float32)
                w1_r_list = [
                    torch.cat([w1_e[: cfg.inter_tp2], w3_e[: cfg.inter_tp2]], dim=0),
                    torch.cat([w1_e[cfg.inter_tp2 :], w3_e[cfg.inter_tp2 :]], dim=0),
                ]
            else:
                w1_e = w1_cpu[pos_i].to(device=device, dtype=torch.float32)
                w1_r_list = [w1_e[: cfg.inter_tp2], w1_e[cfg.inter_tp2 :]]
            w2_r_list = [w2_e[:, : cfg.inter_tp2], w2_e[:, cfg.inter_tp2 :]]

            def _act(x_in: torch.Tensor, w1m: torch.Tensor) -> torch.Tensor:
                z = F.linear(x_in, w1m)
                if cfg.key == "ds41":
                    return swiglu_cap10(z[:, : cfg.inter_tp2], z[:, cfg.inter_tp2 :], cfg.clamp_scale)
                return clamped_relu2_16(z, cfg.clamp_scale)

            y_ref_fit = torch.zeros((n_fit, cfg.hidden_in), device=device, dtype=torch.float32)
            y_std_fit = torch.zeros_like(y_ref_fit)
            y_cpl_fit = torch.zeros_like(y_ref_fit)

            y_ref_id = torch.zeros((n_eval, cfg.hidden_in), device=device, dtype=torch.float32)
            y_std_id = torch.zeros_like(y_ref_id)
            y_cpl_id = torch.zeros_like(y_ref_id)

            y_ref_oc = torch.zeros((n_eval, cfg.hidden_in), device=device, dtype=torch.float32)
            y_std_oc = torch.zeros_like(y_ref_oc)
            y_cpl_oc = torch.zeros_like(y_ref_oc)

            y_ref_oi = torch.zeros((n_eval, cfg.hidden_in), device=device, dtype=torch.float32)
            y_std_oi = torch.zeros_like(y_ref_oi)
            y_cpl_oi = torch.zeros_like(y_ref_oi)

            for tp_r in (0, 1):
                w1_r = w1_r_list[tp_r]
                w2_r = w2_r_list[tp_r]
                enc1 = encode_bvt3_matrix(
                    w1_r, rate_id=rid1, H_in=H_id, damp=0.03, scale_iters=2,
                    apply_h128=True, fuse_w2_h512=False, qmma_col_order=True, verify_e2m1=False,
                )
                w1_hat = enc1["W_hat"]
                w1_e_num = float((w1_hat - w1_r).pow(2).sum(dtype=torch.float64).item())
                w1_e_den = float(w1_r.pow(2).sum(dtype=torch.float64).item())
                for a in (acc_std, acc_cpl, acc_cpg):
                    a["wnse_w1_num"] += w1_e_num
                    a["wnse_w1_den"] += w1_e_den

                A0_fit = _act(X_fit, w1_r)
                Aq_fit = _act(X_fit, w1_hat)
                res2 = solve_coupled_w2_bvt3(
                    A0_fit, Aq_fit, w2_r, we_fit, rid2,
                    damp_down=damp_down, scale_iters=2, fuse_w2_h512=cfg.fuse_w2_h512,
                    accept_only_if_better=True,
                )
                coupled_tot_cnt += 1
                if res2["accepted"]:
                    coupled_acc_cnt += 1
                w2_std = res2["enc_std"]["W_hat"]
                w2_cpl = res2["enc_chosen"]["W_hat"]

                w2_den = float(w2_r.pow(2).sum(dtype=torch.float64).item())
                acc_std["wnse_w2_num"] += float((w2_std - w2_r).pow(2).sum(dtype=torch.float64).item())
                acc_std["wnse_w2_den"] += w2_den
                acc_cpl["wnse_w2_num"] += float((w2_cpl - w2_r).pow(2).sum(dtype=torch.float64).item())
                acc_cpl["wnse_w2_den"] += w2_den

                y_ref_fit.add_(F.linear(A0_fit, w2_r))
                y_std_fit.add_(F.linear(Aq_fit, w2_std))
                y_cpl_fit.add_(F.linear(Aq_fit, w2_cpl))

                for X_sp, yr, ys, yc in (
                    (X_id, y_ref_id, y_std_id, y_cpl_id),
                    (X_ood_c, y_ref_oc, y_std_oc, y_cpl_oc),
                    (X_ood_i, y_ref_oi, y_std_oi, y_cpl_oi),
                ):
                    a0_s = _act(X_sp, w1_r)
                    aq_s = _act(X_sp, w1_hat)
                    yr.add_(F.linear(a0_s, w2_r))
                    ys.add_(F.linear(aq_s, w2_std))
                    yc.add_(F.linear(aq_s, w2_cpl))

            # Accumulate per-expert ID / OOD_cov / OOD_iso for Standard & Coupled
            for name, yr, ys, yc in (
                ("id", y_ref_id, y_std_id, y_cpl_id),
                ("ood_cov", y_ref_oc, y_std_oc, y_cpl_oc),
                ("ood_iso", y_ref_oi, y_std_oi, y_cpl_oi),
            ):
                den = float(yr.pow(2).sum(dtype=torch.float64).item())
                acc_std[f"{name}_num"] += float((yr - ys).pow(2).sum(dtype=torch.float64).item())
                acc_std[f"{name}_den"] += den
                acc_cpl[f"{name}_num"] += float((yr - yc).pow(2).sum(dtype=torch.float64).item())
                acc_cpl[f"{name}_den"] += den

            y_ref_fit_list.append(y_ref_fit)
            y_std_fit_list.append(y_std_fit)
            y_cpl_fit_list.append(y_cpl_fit)
            y_ref_id_list.append(y_ref_id)
            y_std_id_list.append(y_std_id)
            y_cpl_id_list.append(y_cpl_id)
            y_ref_oc_list.append(y_ref_oc)
            y_cpl_oc_list.append(y_cpl_oc)
            y_ref_oi_list.append(y_ref_oi)
            y_cpl_oi_list.append(y_cpl_oi)

        # Joint Per-Layer Expert Gain `b` fit on routed mixtures of the layer's 12 experts (X_fit),
        # evaluated on strictly disjoint held-out X_id / X_ood_c / X_ood_i!
        k_mix = min(cfg.top_k, n_l)
        gen_m = torch.Generator(device=device).manual_seed(7000 + li * 19)
        y_ref_f = torch.stack(y_ref_fit_list, dim=0)   # [n_l, n_fit, H]
        y_cpl_f = torch.stack(y_cpl_fit_list, dim=0)   # [n_l, n_fit, H]

        # Build Zipf-weighted K-hot routing over n_l experts for fit tokens
        G_b = torch.zeros((n_l, n_l), dtype=torch.float64, device=device)
        rhs_b = torch.zeros((n_l,), dtype=torch.float64, device=device)
        idx_fit = torch.argsort(torch.rand((n_fit, n_l), generator=gen_m, device=device), dim=1)[:, :k_mix]
        rw_fit = torch.rand((n_fit, k_mix), generator=gen_m, device=device) + 0.15
        rw_fit = rw_fit / rw_fit.sum(dim=1, keepdim=True)
        t_ar = torch.arange(n_fit, device=device)[:, None]
        yc_k = y_cpl_f[idx_fit, t_ar] * rw_fit[:, :, None]             # [n_fit, k_mix, H]
        yr_m = (y_ref_f[idx_fit, t_ar] * rw_fit[:, :, None]).sum(1)    # [n_fit, H]
        gram_k = torch.bmm(yc_k, yc_k.transpose(1, 2)).double()
        dot_k = (yc_k * yr_m[:, None, :]).sum(dim=-1).double()
        for ka in range(k_mix):
            ea = idx_fit[:, ka]
            rhs_b.index_add_(0, ea, dot_k[:, ka])
            for kb in range(k_mix):
                eb = idx_fit[:, kb]
                G_b.index_put_((ea, eb), gram_k[:, ka, kb], accumulate=True)
        b_vec = solve_joint_expert_gain(G_b, rhs_b, gain_damp=0.05, gain_clip=(0.90, 1.10))
        b_vals_all.extend(b_vec.cpu().tolist())

        # Evaluate Coupled + Gain on held-out single-expert splits (ID, OOD_cov, OOD_iso)
        for pos_i in range(n_l):
            be = float(b_vec[pos_i].item())
            for name, yr, yc in (
                ("id", y_ref_id_list[pos_i], y_cpl_id_list[pos_i]),
                ("ood_cov", y_ref_oc_list[pos_i], y_cpl_oc_list[pos_i]),
                ("ood_iso", y_ref_oi_list[pos_i], y_cpl_oi_list[pos_i]),
            ):
                acc_cpg[f"{name}_num"] += float((yr - be * yc).pow(2).sum(dtype=torch.float64).item())
                acc_cpg[f"{name}_den"] += float(yr.pow(2).sum(dtype=torch.float64).item())

        # Evaluate held-out routed MoE layer mixture error on disjoint X_id
        idx_ev = torch.argsort(torch.rand((n_eval, n_l), generator=gen_m, device=device), dim=1)[:, :k_mix]
        rw_ev = torch.rand((n_eval, k_mix), generator=gen_m, device=device) + 0.15
        rw_ev = rw_ev / rw_ev.sum(dim=1, keepdim=True)
        te_ar = torch.arange(n_eval, device=device)[:, None]
        y_ref_e = torch.stack(y_ref_id_list, dim=0)
        y_std_e = torch.stack(y_std_id_list, dim=0)
        y_cpl_e = torch.stack(y_cpl_id_list, dim=0)
        ym_ref = (y_ref_e[idx_ev, te_ar] * rw_ev[:, :, None]).sum(1)
        ym_std = (y_std_e[idx_ev, te_ar] * rw_ev[:, :, None]).sum(1)
        ym_cpl = (y_cpl_e[idx_ev, te_ar] * rw_ev[:, :, None]).sum(1)
        ym_cpg = (y_cpl_e[idx_ev, te_ar] * (rw_ev * b_vec[idx_ev])[:, :, None]).sum(1)
        mix_den += float(ym_ref.pow(2).sum(dtype=torch.float64).item())
        mix_std_num += float((ym_ref - ym_std).pow(2).sum(dtype=torch.float64).item())
        mix_cpl_num += float((ym_ref - ym_cpl).pow(2).sum(dtype=torch.float64).item())
        mix_cpg_num += float((ym_ref - ym_cpg).pow(2).sum(dtype=torch.float64).item())

        del y_ref_f, y_cpl_f, y_ref_e, y_std_e, y_cpl_e
        torch.cuda.empty_cache()

    def _summarize(a: Dict[str, float]) -> Dict[str, float]:
        w1 = a["wnse_w1_num"] / max(a["wnse_w1_den"], 1e-12)
        w2 = a["wnse_w2_num"] / max(a["wnse_w2_den"], 1e-12) if a["wnse_w2_den"] > 0 else 0.0
        wp = (a["wnse_w1_num"] + a["wnse_w2_num"]) / max(a["wnse_w1_den"] + a["wnse_w2_den"], 1e-12) if a["wnse_w2_den"] > 0 else 0.0
        return {
            "wnse_w1": round(w1, 6),
            "wnse_w2": round(w2, 6),
            "wnse_pooled": round(wp, 6),
            "id_rel_sse": round(a["id_num"] / max(a["id_den"], 1e-12), 6),
            "ood_cov": round(a["ood_cov_num"] / max(a["ood_cov_den"], 1e-12), 6),
            "ood_iso": round(a["ood_iso_num"] / max(a["ood_iso_den"], 1e-12), 6),
        }

    s_std = _summarize(acc_std)
    s_cpl = _summarize(acc_cpl)
    s_cpg = _summarize(acc_cpg)
    s_cpg["wnse_w2"] = s_cpl["wnse_w2"]
    s_cpg["wnse_pooled"] = s_cpl["wnse_pooled"]

    m_std = mix_std_num / max(mix_den, 1e-12)
    m_cpl = mix_cpl_num / max(mix_den, 1e-12)
    m_cpg = mix_cpg_num / max(mix_den, 1e-12)

    return {
        "num_experts": len(picks),
        "payload_bytes": int(total_payload_bytes),
        "total_resident_bytes": int(total_resident_bytes),
        "payload_bpw": round(8.0 * total_payload_bytes / max(total_weights, 1), 6),
        "effective_bpw": round(8.0 * total_resident_bytes / max(total_weights, 1), 6),
        "coupled_accepted_rank_slices": f"{coupled_acc_cnt}/{coupled_tot_cnt}",
        "joint_gain_b_range": [round(min(b_vals_all), 5), round(float(np.mean(b_vals_all)), 5), round(max(b_vals_all), 5)],
        "standard_ldlq": s_std,
        "coupled_ldlq": s_cpl,
        "coupled_plus_gain": s_cpg,
        "mixture_heldout": {
            "std_mix_nse": round(m_std, 6),
            "coupled_mix_nse": round(m_cpl, 6),
            "coupled_gain_mix_nse": round(m_cpg, 6),
            "rel_reduction_pct": round(100.0 * (m_cpg - m_std) / max(m_std, 1e-12), 2),
        },
        "delta_pct": {
            "coupled_vs_std_id": round(100.0 * (s_cpl["id_rel_sse"] - s_std["id_rel_sse"]) / max(s_std["id_rel_sse"], 1e-12), 2),
            "coupled_gain_vs_std_id": round(100.0 * (s_cpg["id_rel_sse"] - s_std["id_rel_sse"]) / max(s_std["id_rel_sse"], 1e-12), 2),
            "coupled_gain_vs_std_ood_cov": round(100.0 * (s_cpg["ood_cov"] - s_std["ood_cov"]) / max(s_std["ood_cov"], 1e-12), 2),
            "coupled_gain_vs_std_ood_iso": round(100.0 * (s_cpg["ood_iso"] - s_std["ood_iso"]) / max(s_std["ood_iso"], 1e-12), 2),
        },
    }


# =============================================================================
# 8. Real-Shard Flare Custom-Op & DS41-LAYER-MEGA Stage-2 Smoke (`--mode smoke-layer`)
# =============================================================================

@torch.no_grad()
def run_real_shard_flare_smoke(
    *,
    ds41_model_dir: Path,
    ds41_h_fc1_path: Path,
    flash_model_dir: Path,
    work_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Encode real DS41 `layer_00_r0.safetensors` & Flash-422B `layer_05_r0.safetensors`, reload via
    `src/flare_bvt_v3_moe`, and verify `flare::bvt_v3_moe_forward` + `DS41-LAYER-MEGA` Stage-2 FP16 ABI!
    """
    lib = load_bvt3_lib()
    smoke_out: Dict[str, Any] = {}

    def _sim_mxfp8(x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        xb = x.float().reshape(-1, 32)
        bmax = xb.abs().amax(dim=-1, keepdim=True)
        raw = torch.clamp(bmax / 448.0, min=2.0 ** -126)
        exp = torch.ceil(torch.log2(raw))
        scale = torch.where(bmax <= 1e-30, torch.ones_like(bmax), torch.exp2(exp))
        q = (xb / scale).to(torch.float8_e4m3fn).float() * scale
        return q.reshape(orig)

    def _verify_shard_end2end(tag: str, cfg: ModelConfig, shards_dir: Path, layer_idx: int) -> Dict[str, Any]:
        w_gpu = load_bvt_v3_layer_from_dir(shards_dir, layer_idx, rank=0, device=device, verify_sha256=True)
        led = w_gpu.byte_accounting()
        assert led["q256_bytes"] == 0 and led["log_g_bytes"] == 0 and led["align_pad_bytes"] == 0

        # Decode host reference directly from packed shard bytes via bvt_v3_decode_host
        w1_c_np = w_gpu.w1_codes.cpu().numpy()
        w1_o_np = w_gpu.w1_expert_offsets.cpu().numpy()
        w1_r_np = w_gpu.w1_expert_rates.cpu().numpy()
        w1_s_np = w_gpu.w1_row_scales.cpu().numpy()
        w2_c_np = w_gpu.w2_codes.cpu().numpy()
        w2_o_np = w_gpu.w2_expert_offsets.cpu().numpy()
        w2_r_np = w_gpu.w2_expert_rates.cpu().numpy()
        w2_s_np = w_gpu.w2_row_scales.cpu().numpy()

        E, H, I, FC1, K = w_gpu.num_experts, w_gpu.hidden_in, w_gpu.intermediate, w_gpu.fc1_out, min(cfg.top_k, w_gpu.num_experts)
        w1_ref = np.empty((E, FC1, H), dtype=np.float32)
        w2_ref = np.empty((E, H, I), dtype=np.float32)
        for e in range(E):
            c1 = np.ascontiguousarray(w1_c_np[w1_o_np[e] : w1_o_np[e] + expert_code_bytes_v3(int(w1_r_np[e]), FC1, H)])
            c2 = np.ascontiguousarray(w2_c_np[w2_o_np[e] : w2_o_np[e] + expert_code_bytes_v3(int(w2_r_np[e]), H, I)])
            lib.bvt_v3_decode_host(c1.ctypes.data, int(w1_r_np[e]), w1_s_np[e].view(np.uint16).ctypes.data, w1_ref[e].ctypes.data, FC1, H)
            lib.bvt_v3_decode_host(c2.ctypes.data, int(w2_r_np[e]), w2_s_np[e].view(np.uint16).ctypes.data, w2_ref[e].ctypes.data, H, I)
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
                    if cfg.activation == "silu":
                        act = swiglu_cap10(z[:I], z[I:], cfg.clamp_scale)
                    else:
                        act = clamped_relu2_16(z, cfg.clamp_scale)
                    act = fwht128_torch(act)
                    act_k32 = act.reshape(I // 32, 32)[..., k32_p].reshape(I)
                    # Exact regime match: R <= 24 uses FP16 dec_w2 (no MXFP8 mid quant); R > 24 uses MXFP8 QMMA!
                    if M * K > 24:
                        act_k32 = _sim_mxfp8(act_k32)
                    else:
                        act_k32 = act_k32.to(torch.float16).float()
                    routes[m, k] = act_k32 @ w2_ref_t[eid].t()
            if per_route:
                return routes
            return (routes * topk_w[:, :, None].float()).sum(dim=1)

        case_results = []
        for M, per_route, fp16_route in (
            (1, False, False),
            (8, False, False),
            (32, False, False),
            (128, False, False),
            *(([(1, True, True), (16, True, True), (64, True, True)] if cfg.fuse_w2_h512 else [])),
        ):
            gen = torch.Generator(device=device).manual_seed(9000 + M * 7 + int(per_route))
            x = (torch.randn((M, H), generator=gen, device=device, dtype=torch.float32) * 0.35).to(torch.bfloat16)
            ids = torch.randint(0, E, (M, K), generator=gen, device=device, dtype=torch.int32)
            # Test -1 masked slot guard on last slot of last token
            if M >= 2:
                ids[-1, -1] = -1
            rw = torch.rand((M, K), generator=gen, device=device, dtype=torch.float32) + 0.1
            rw = rw / rw.sum(dim=1, keepdim=True)
            out_shape = (M, K, H) if per_route else (M, H)
            out_dt = (torch.float16 if fp16_route else torch.float32) if per_route else torch.bfloat16
            out = torch.empty(out_shape, dtype=out_dt, device=device)

            prep = PreparedBVTv3MoE(
                x, w_gpu, ids, rw, out,
                per_route_out=per_route, route_out_fp16=fp16_route, enable_pdl=True,
            )
            if per_route:
                prep.run_per_route_into(x, ids, rw, out, route_out_fp16=fp16_route)
            else:
                prep(x, ids, rw)
            torch.cuda.synchronize(device)

            ref = _ref_forward(x, ids, rw, per_route=per_route)
            # For DS41-LAYER-MEGA Stage-2 (per_route=True, w2_output_h512_fused=True):
            # simulate exact stock b12x PostFFN Stage-3 weighted TopKSum + H512 involution cancellation!
            if per_route and cfg.fuse_w2_h512:
                y_got_post = fwht512_torch((out.float() * rw[:, :, None]).sum(dim=1))
                y_ref_post = fwht512_torch((ref.float() * rw[:, :, None]).sum(dim=1))
                rf, gf = y_ref_post.reshape(-1), y_got_post.reshape(-1)
            else:
                rf, gf = ref.float().reshape(-1), out.float().reshape(-1)

            cos = float(F.cosine_similarity(rf[None, :], gf[None, :]).item())
            rel_l2 = float((rf - gf).norm().item() / max(rf.norm().item(), 1e-8))
            masked_ok = True
            if per_route and M >= 2:
                masked_ok = float(out[-1, -1].abs().max().item()) == 0.0

            # 3x CUDA-graph replay determinism check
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

            assert cos > 0.9999, f"{tag} M={M} per_route={per_route}: cos={cos} < 0.9999"
            assert rel_l2 < 0.008, f"{tag} M={M} per_route={per_route}: rel_l2={rel_l2}"
            assert gdiff == 0.0, f"{tag} M={M}: 3x graph diff={gdiff} != 0.0"
            assert masked_ok, f"{tag} M={M}: -1 masked slot non-zero!"
            case_results.append({
                "M": M,
                "per_route_out": per_route,
                "fp16_route_output": fp16_route,
                "h512_stage3_cancelled": bool(per_route and cfg.fuse_w2_h512),
                "cos": round(cos, 6),
                "rel_l2": round(rel_l2, 6),
                "graph_3x_max_diff": gdiff,
                "masked_slot_zero": masked_ok,
            })

        return {
            "layer": layer_idx,
            "byte_ledger": led,
            "w2_output_h512_fused": w_gpu.w2_output_h512_fused,
            "activation": w_gpu.activation,
            "cases": case_results,
        }

    # 1. Real DS41 layer_00_r0.safetensors (16 real experts, 2.42 bpw, W2_rot = H512 @ W2, Coupled-LDLQ + Gain)
    ds_cfg = MODEL_CONFIGS["ds41"]
    ds_wmap = json.loads((ds41_model_dir / ds_cfg.index_filename).read_text(encoding="utf-8"))["weight_map"]
    H_l0 = torch.load(ds41_h_fc1_path, map_location="cpu", weights_only=True)[0]
    ds_rates = np.array([1, 2, 3, 3, 4, 5, 2, 3, 1, 3, 4, 5, 2, 3, 3, 4], dtype=np.uint8)
    ds_dir = work_dir / "smoke_ds41_shards"
    enc_ds = encode_single_layer_tp2(
        ds_cfg, 0, ds_rates, ds_rates, ds41_model_dir, ds_wmap, ds_dir, device,
        H_fc1=H_l0, n_syn_tokens=512, enable_coupled=True, enable_joint_gain=True, max_experts=16,
    )
    smoke_out["ds41_layer00_r0"] = {
        "encode": enc_ds,
        "flare_op_and_mega_stage2_smoke": _verify_shard_end2end("DS41_L00_r0", ds_cfg, ds_dir, 0),
    }

    # 2. Real Flash-422B layer_05_r0.safetensors (16 real experts, 2.35 bpw, clamped_relu2 16*tanh, Coupled-LDLQ + Gain)
    fl_cfg = MODEL_CONFIGS["flash422b"]
    fl_wmap = json.loads((flash_model_dir / fl_cfg.index_filename).read_text(encoding="utf-8"))["weight_map"]
    fl_rates = np.array([1, 2, 2, 3, 3, 4, 2, 3, 1, 2, 3, 4, 2, 3, 3, 5], dtype=np.uint8)
    fl_dir = work_dir / "smoke_flash422b_shards"
    enc_fl = encode_single_layer_tp2(
        fl_cfg, 5, fl_rates, fl_rates, flash_model_dir, fl_wmap, fl_dir, device,
        H_fc1=None, n_syn_tokens=512, enable_coupled=True, enable_joint_gain=True, max_experts=16,
    )
    smoke_out["flash422b_layer05_r0"] = {
        "encode": enc_fl,
        "flare_op_smoke": _verify_shard_end2end("Flash422B_L05_r0", fl_cfg, fl_dir, 5),
    }
    return smoke_out


# =============================================================================
# 9. CLI Entrypoint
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
    ap = argparse.ArgumentParser(description="Production Multi-GPU BVT v3.1 + Coupled-LDLQ + Joint-Gain Encoder & Verifier")
    ap.add_argument("--mode", choices=("encode", "verify-quality", "verify-menus", "smoke-layer"), default="encode")
    ap.add_argument("--model", choices=("ds41", "flash422b"), default="ds41")
    ap.add_argument("--rate-menu", choices=tuple(RATE_MENUS.keys()), default="all8", help="Rate menu: all8 ({1.75..4.00}), ldg2_4 ({2.00,2.25,2.50,3.00}), ldg2_3 ({2.00,2.50,3.00})")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--target-bpw", type=float, default=None)
    ap.add_argument("--gpus", default="0", help="Comma-separated GPU IDs for multi-GPU layer sharding (e.g. 0,1,2,3)")
    ap.add_argument("--layers", default=None, help="Optional layer subset (e.g. '0-3' or '5,42')")
    ap.add_argument("--h-fc1-path", type=Path, default=None)
    ap.add_argument("--route-counts-path", type=Path, default=None)
    ap.add_argument("--eb-routing-stats", type=Path, default=None, help="Track B calib2048_routing_stats.pt for Empirical Bayes routing importance (DS41)")
    ap.add_argument("--calib-dir", type=Path, default=None)
    ap.add_argument("--kl-grad-weights", type=Path, default=None, help="Optional dir of per-layer g_{l,t}=||dKL/dy_{l,t}||_2^2 tensors (KL-LDLQ: omega=r^2*clip(g/mean,0.25,8.0)^0.5)")
    ap.add_argument("--kl-grad-clip", default="0.25,8.0", help="Min,max clip for normalized g_{l,t}/mean (default: 0.25,8.0)")
    ap.add_argument("--kl-grad-power", type=float, default=0.5, help="Exponent on clipped g_{l,t}/mean in omega_{e,t} (default: 0.5)")
    ap.add_argument("--alloc-csv", type=Path, default=None, help="Optional Flash-422B per_expert_alloc.csv with imp_score")
    ap.add_argument("--layer-sensitivity-csv", type=Path, default=None, help="Optional WaterFill-KL layer sensitivity CSV (e.g. ds41_40l_highsnr_sensitivity.csv)")
    ap.add_argument("--layer-sens-col", default="dkl_deps_onpolicy_all", help="Column in layer sensitivity CSV (default: dkl_deps_onpolicy_all; 'blend' for legacy asst+n11)")
    ap.add_argument("--w2-importance-mult", type=float, default=0.70, help="Relative w2 importance multiplier in rate allocator (default: 0.70)")
    ap.add_argument("--alloc-json", type=Path, default=None, help="Optional precomputed per-layer BVT v3 rate JSON")
    ap.add_argument("--damp-w1", type=float, default=0.03, help="LDLQ Hessian damping ratio for w1/w3 (Track B default: 0.03)")
    ap.add_argument("--damp-w2", type=float, default=0.05, help="LDLQ Hessian damping ratio for w2 H_mid (Track B default: 0.05)")
    ap.add_argument("--damp-down", type=float, default=0.05)
    ap.add_argument("--eff-rank-adaptive-damp", action="store_true", help="Scale coupled w2 ridge damping using Hessian spectral eff_rank=(tr(H))^2/tr(H^2)")
    ap.add_argument("--save-w-ldlq-dir", type=Path, default=None, help="Optional dir to save Step-0 W_ldlq continuous pre-rounding masters for QAT/QAD warm start")
    ap.add_argument("--scale-iters", type=int, default=2)
    ap.add_argument("--n-syn-tokens", type=int, default=8192)
    ap.add_argument("--max-experts", type=int, default=None)
    ap.add_argument("--no-coupled", action="store_true")
    ap.add_argument("--no-joint-gain", action="store_true")
    ap.add_argument("--no-per-expert-beta", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Skip layers whose layer_XX_r{0,1}.safetensors already exist")
    # Paths for --mode verify-quality / smoke-layer
    ap.add_argument("--ds41-model-dir", type=Path, default=Path("./models/DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--ds41-h-fc1", type=Path, default=Path("/home/agent/dsv41-gb10-prq/vq3_c16_8192/calib/calib_H_fc1_147k.pt"))
    ap.add_argument("--ds41-route-counts", type=Path, default=Path("/home/agent/dsv41-gb10-prq/vq3_c16_8192/calib/calib_route_counts.pt"))
    ap.add_argument("--flash-model-dir", type=Path, default=Path("./models/NemoChonk-Flash-422B-A24B-Preview"))
    ap.add_argument("--flash-alloc-csv", type=Path, default=Path("./assets/per_expert_alloc.csv"))
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    gpu_ids = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    device = torch.device(f"cuda:{gpu_ids[0]}")

    if args.mode == "verify-quality":
        out_json = args.out_json or (REPO_ROOT / "data/rev7/bvt_v31_runpod_prep/coupled_ldlq_bvt31_results.json")
        run_real_expert_quality_verification(
            ds41_model_dir=args.ds41_model_dir,
            ds41_h_fc1_path=args.ds41_h_fc1,
            ds41_route_counts_path=args.ds41_route_counts,
            flash_model_dir=args.flash_model_dir,
            flash_alloc_csv=args.flash_alloc_csv,
            out_json=out_json,
            device=device,
        )
        print(f"[VERIFY-QUALITY COMPLETE] Wrote {out_json}", flush=True)
        return

    if args.mode == "verify-menus":
        # Fast rate-menu Pareto ablation: all8 vs ldg2_4 ({2.00,2.25,2.50,3.00}) vs ldg2_3 ({2.00,2.50,3.00})
        # on DS41 2.42 bpw (36 real experts) and Flash-422B 2.35 bpw (24 real experts) with Coupled-LDLQ + Gain b!
        load_bvt3_lib()
        out_json = args.out_json or (REPO_ROOT / "data/rev7/bvt_v31_runpod_prep/rate_menu_pareto_results.json")
        menu_res: Dict[str, Any] = {"ds41_242": {}, "flash422b_235": {}}

        ds_cfg = MODEL_CONFIGS["ds41"]
        ds_wmap = json.loads((args.ds41_model_dir / ds_cfg.index_filename).read_text(encoding="utf-8"))["weight_map"]
        H_fc1_40 = torch.load(args.ds41_h_fc1, map_location="cpu", weights_only=True)
        rc_40 = torch.load(args.ds41_route_counts, map_location="cpu", weights_only=True).numpy().astype(np.float64)
        ds_layers = (5, 20, 35)
        ds_picks = []
        for li in ds_layers:
            order = np.argsort(rc_40[li])
            for qi in np.linspace(0, 383, 12).round().astype(int):
                e = int(order[qi])
                ds_picks.append((li, e, float(rc_40[li, e])))
        ds_imp = np.array([p[2] for p in ds_picks], dtype=np.float64)
        for mname in ("ldg2_4", "ldg2_3"):
            w1_r, w2_r, astat = solve_bvt3_rate_allocation(
                ds_imp, target_bpw=2.42,
                w1_weights_per_exp=2 * ds_cfg.fc1_tp2 * ds_cfg.hidden_in,
                w2_weights_per_exp=2 * ds_cfg.hidden_in * ds_cfg.inter_tp2,
                row_scale_bytes_per_exp=2 * (ds_cfg.fc1_tp2 + ds_cfg.hidden_in) * 2,
                meta_bytes_per_exp=2 * 18,
                allowed_rates=RATE_MENUS[mname],
            )
            m = _eval_model_panel(
                cfg=ds_cfg, picks=ds_picks, w1_rates=w1_r, w2_rates=w2_r,
                model_dir=args.ds41_model_dir, wmap=ds_wmap,
                H_fc1_map={li: H_fc1_40[li] for li in ds_layers},
                device=device, damp_down=0.05, n_fit=1536, n_eval=512,
            )
            m["alloc"] = astat
            menu_res["ds41_242"][mname] = m
            print(f"[MENU DS41 2.42 {mname}] Std ID={m['standard_ldlq']['id_rel_sse']:.5f} -> Cpl+Gain ID={m['coupled_plus_gain']['id_rel_sse']:.5f} | OODc={m['coupled_plus_gain']['ood_cov']:.5f}", flush=True)

        fl_cfg = MODEL_CONFIGS["flash422b"]
        fl_wmap = json.loads((args.flash_model_dir / fl_cfg.index_filename).read_text(encoding="utf-8"))["weight_map"]
        fl_imp_map: Dict[Tuple[int, int], float] = {}
        with args.flash_alloc_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fl_imp_map[(int(row["layer"]), int(row["expert"]))] = float(row["imp_score"])
        fl_layers = (5, 42)
        fl_picks = []
        for li in fl_layers:
            imps = np.array([fl_imp_map.get((li, e), 1e-4) for e in range(512)], dtype=np.float64)
            order = np.argsort(imps)
            for qi in np.linspace(0, 511, 12).round().astype(int):
                e = int(order[qi])
                fl_picks.append((li, e, float(imps[e])))
        fl_imp = np.array([p[2] for p in fl_picks], dtype=np.float64)
        fl_H_map = {li: _build_structured_flash_hessian(fl_cfg.hidden_in, li, device="cpu") for li in fl_layers}
        for mname in ("ldg2_4", "ldg2_3"):
            w1_r, w2_r, astat = solve_bvt3_rate_allocation(
                fl_imp, target_bpw=2.35,
                w1_weights_per_exp=2 * fl_cfg.fc1_tp2 * fl_cfg.hidden_in,
                w2_weights_per_exp=2 * fl_cfg.hidden_in * fl_cfg.inter_tp2,
                row_scale_bytes_per_exp=2 * (fl_cfg.fc1_tp2 + fl_cfg.hidden_in) * 2,
                meta_bytes_per_exp=2 * 18,
                allowed_rates=RATE_MENUS[mname],
            )
            m = _eval_model_panel(
                cfg=fl_cfg, picks=fl_picks, w1_rates=w1_r, w2_rates=w2_r,
                model_dir=args.flash_model_dir, wmap=fl_wmap, H_fc1_map=fl_H_map,
                device=device, damp_down=0.05, n_fit=2048, n_eval=512,
            )
            m["alloc"] = astat
            menu_res["flash422b_235"][mname] = m
            print(f"[MENU Flash 2.35 {mname}] Std ID={m['standard_ldlq']['id_rel_sse']:.5f} -> Cpl+Gain ID={m['coupled_plus_gain']['id_rel_sse']:.5f} | OODc={m['coupled_plus_gain']['ood_cov']:.5f}", flush=True)

        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(menu_res, indent=2) + "\n", encoding="utf-8")
        print(f"[VERIFY-MENUS COMPLETE] Wrote {out_json}", flush=True)
        return

    if args.mode == "smoke-layer":
        work_dir = args.out_dir or Path("/tmp/bvt_v31_prep/smoke")
        work_dir.mkdir(parents=True, exist_ok=True)
        res = run_real_shard_flare_smoke(
            ds41_model_dir=args.ds41_model_dir,
            ds41_h_fc1_path=args.ds41_h_fc1,
            flash_model_dir=args.flash_model_dir,
            work_dir=work_dir,
            device=device,
        )
        out_json = args.out_json or (work_dir / "flare_smoke_results.json")
        out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"[SMOKE-LAYER PASS] Wrote {out_json}", flush=True)
        return

    # Production Multi-GPU Encode Mode
    cfg = MODEL_CONFIGS[args.model]
    if args.model_dir is None or args.out_dir is None:
        raise ValueError("--mode encode requires --model-dir and --out-dir")
    target_bpw = cfg.default_bpw if args.target_bpw is None else float(args.target_bpw)
    layers = _parse_layers(args.layers, cfg.moe_layers)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Build or load global per-layer rate allocation
    if args.alloc_json is not None and args.alloc_json.is_file():
        alloc_dict = json.loads(args.alloc_json.read_text(encoding="utf-8"))
        alloc_stats = {"source": str(args.alloc_json)}
    else:
        imp_flat = np.ones((len(cfg.moe_layers) * cfg.num_experts,), dtype=np.float64)
        if cfg.key == "ds41" and args.eb_routing_stats is not None and args.eb_routing_stats.is_file():
            sys.path.insert(0, str(REPO_ROOT / "scripts/cloud/ds41_v22_pipeline"))
            from ds41_common import compute_routing_importance_ds41
            imp_eb, _, _ = compute_routing_importance_ds41(args.eb_routing_stats)
            imp_flat = imp_eb.reshape(-1)
        elif cfg.key == "ds41" and args.route_counts_path is not None and args.route_counts_path.is_file():
            rc = torch.load(args.route_counts_path, map_location="cpu", weights_only=True).numpy().astype(np.float64)
            # Optional WaterFill-KL layer sensitivity weighting (protects L00/L01/L02 + high-KL layers!)
            if args.layer_sensitivity_csv is not None and args.layer_sensitivity_csv.is_file():
                lw = np.ones((len(cfg.moe_layers),), dtype=np.float64)
                with args.layer_sensitivity_csv.open("r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        li = int(row["layer"])
                        if 0 <= li < len(cfg.moe_layers):
                            if args.layer_sens_col == "blend":
                                kl_a = float(row["dkl_deps_onpolicy_asst"])
                                kl_n11 = float(row["dkl_deps_nemotron11_all"])
                                rfr = float(row["rfr_cum_downstream_asst"])
                                lw[li] = 0.60 * kl_a + 0.40 * kl_n11 + 0.002 * rfr
                            else:
                                lw[li] = float(row[args.layer_sens_col])
                # Normalize rc per layer before applying layer sensitivity so route counts don't double-skew layers!
                rc_norm = rc / np.maximum(rc.mean(axis=1, keepdims=True), 1e-9)
                lw = lw / max(lw.mean(), 1e-12)
                if args.layer_sens_col == "blend":
                    lw = 0.80 * lw + 0.20
                rc = rc_norm * lw[:, None]
            imp_flat = rc.reshape(-1)
        elif cfg.key == "flash422b" and args.alloc_csv is not None and args.alloc_csv.is_file():
            m_imp: Dict[Tuple[int, int], float] = {}
            with args.alloc_csv.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    m_imp[(int(row["layer"]), int(row["expert"]))] = float(row["imp_score"])
            imp_flat = np.array(
                [m_imp.get((li, e), 1e-4) for li in cfg.moe_layers for e in range(cfg.num_experts)],
                dtype=np.float64,
            )
        w1_all, w2_all, alloc_stats = solve_bvt3_rate_allocation(
            imp_flat,
            target_bpw=target_bpw,
            w1_weights_per_exp=2 * cfg.fc1_tp2 * cfg.hidden_in,
            w2_weights_per_exp=2 * cfg.hidden_in * cfg.inter_tp2,
            row_scale_bytes_per_exp=2 * (cfg.fc1_tp2 + cfg.hidden_in) * 2,
            meta_bytes_per_exp=2 * 18,
            allowed_rates=RATE_MENUS[args.rate_menu],
            w2_importance_mult=float(args.w2_importance_mult),
        )
        alloc_dict = {}
        for slot, li in enumerate(cfg.moe_layers):
            s0, s1 = slot * cfg.num_experts, (slot + 1) * cfg.num_experts
            alloc_dict[str(li)] = {
                "w1_rates": w1_all[s0:s1].tolist(),
                "w2_rates": w2_all[s0:s1].tolist(),
            }
        print(
            f"[ALLOC {cfg.key} @ {target_bpw:.2f}] eff_bpw={alloc_stats['effective_bpw']:.6f} "
            f"(payload={alloc_stats['payload_bpw']:.6f}) w1={alloc_stats['w1_hist']} w2={alloc_stats['w2_hist']}",
            flush=True,
        )

    alloc_resolved_path = args.out_dir / "bvt_v31_rate_alloc.json"
    alloc_resolved_path.write_text(json.dumps(alloc_dict, indent=2) + "\n", encoding="utf-8")

    if args.resume:
        pending = []
        for li in layers:
            r0 = args.out_dir / f"layer_{li:02d}_r0.safetensors"
            r1 = args.out_dir / f"layer_{li:02d}_r1.safetensors"
            j0 = args.out_dir / f"layer_{li:02d}_r0.json"
            j1 = args.out_dir / f"layer_{li:02d}_r1.json"
            if not (r0.is_file() and r1.is_file() and j0.is_file() and j1.is_file() and r0.stat().st_size > 1_000_000):
                pending.append(li)
        if len(pending) < len(layers):
            print(f"[RESUME] Skipping {len(layers) - len(pending)} completed layers; encoding {len(pending)} remaining: {pending}", flush=True)
        layers = pending
        if not layers:
            print("[RESUME] All requested layers already complete!", flush=True)
            return

    # Round-robin shard layers across GPUs
    n_workers = min(len(gpu_ids), len(layers))
    layers_by_worker: List[List[int]] = [[] for _ in range(n_workers)]
    for i, li in enumerate(layers):
        layers_by_worker[i % n_workers].append(li)

    kl_lo, kl_hi = (float(x) for x in args.kl_grad_clip.split(","))
    args_dict = {
        "model": args.model,
        "model_dir": str(args.model_dir),
        "out_dir": str(args.out_dir),
        "calib_dir": str(args.calib_dir) if args.calib_dir else "",
        "kl_grad_weights": str(args.kl_grad_weights) if args.kl_grad_weights else "",
        "kl_grad_clip": (kl_lo, kl_hi),
        "kl_grad_power": float(args.kl_grad_power),
        "h_fc1_path": str(args.h_fc1_path) if args.h_fc1_path else "",
        "alloc_resolved_path": str(alloc_resolved_path),
        "damp_w1": float(args.damp_w1),
        "damp_w2": float(args.damp_w2),
        "damp_down": float(args.damp_down),
        "eff_rank_adaptive_damp": bool(args.eff_rank_adaptive_damp),
        "save_w_ldlq_dir": str(args.save_w_ldlq_dir) if args.save_w_ldlq_dir else "",
        "scale_iters": int(args.scale_iters),
        "n_syn_tokens": int(args.n_syn_tokens),
        "max_experts": args.max_experts,
        "no_coupled": bool(args.no_coupled),
        "no_joint_gain": bool(args.no_joint_gain),
        "no_per_expert_beta": bool(args.no_per_expert_beta),
    }

    t0 = time.perf_counter()
    if n_workers == 1:
        _worker_encode_layers(0, gpu_ids[:1], layers_by_worker, args_dict)
    else:
        mp.spawn(_worker_encode_layers, args=(gpu_ids[:n_workers], layers_by_worker, args_dict), nprocs=n_workers, join=True)

    all_recs = []
    for wi in range(n_workers):
        wp = args.out_dir / f"_worker_{wi}_results.json"
        all_recs.extend(json.loads(wp.read_text(encoding="utf-8")))
        wp.unlink(missing_ok=True)
    all_recs.sort(key=lambda r: r["layer"])

    manifest = {
        "schema": "bvt.v31.coupled_ldlq_manifest.v1",
        "model": cfg.key,
        "target_bpw": target_bpw,
        "gpus": gpu_ids[:n_workers],
        "layers_encoded": [r["layer"] for r in all_recs],
        "w2_output_h512_fused": cfg.fuse_w2_h512,
        "activation": cfg.activation,
        "clamp_scale": cfg.clamp_scale,
        "alloc_stats": alloc_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "layers": all_recs,
    }
    (args.out_dir / "encode_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[ENCODE COMPLETE] {len(all_recs)} layers in {manifest['elapsed_s']:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
