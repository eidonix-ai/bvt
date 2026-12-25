#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unified Multi-GPU BVT PTQ Safetensors Encoder (`e4m3_pair8k` 2.00-6.00 bpw & `e2m1` 1.75-4.00 bpw).

Model-agnostic, engine-agnostic PTQ encoder producing standalone Hugging Face BVT
safetensors checkpoints (`quant_method: "bvt"`, selectable `--codebook`):

  - `e4m3_pair8k` (default): BVT v3.3 8 KiB E4M3 x E4M3 Pair-LUT codebook + O(S) circular
    WAVA encoder (originally contributed by Martin Vit / @voipmonitor), supporting
    single-plane `2.00-4.00 bpw` AND Vernier dual-plane `5.00 / 5.50 / 6.00 bpw`.
  - `e2m1`: BVT v3.2 zero-SMEM FP4 E2M1 register-hash codebook (`1.75-3.50 bpw` +
    `4.00 bpw` Vernier dual-plane `R400_DUAL2`), warp-LUT exact Viterbi encoder.

Built-in PTQ optimizations (empirically verified on Blackwell `sm_120a`):
  1. Auto-detects Hugging Face MoE layout & weight format (BF16/FP16, per-32 UE8M0 MXFP8,
     128x128 block-scaled FP8, and packed MXFP4) with async background layer prefetching.
  2. Full-rank chunked `H_in` accumulation over 100% of captured calibration tokens per expert.
  3. Stacked `W1 = [gate; up]` across all TP ranks per expert with shared batched
     `prepare_*_hpack_chol()` (single Cholesky + batched triangular solve, 96x faster H prep).
  4. True uncoupled `H_mid(A_q)` computed on quantized `W1_hat` intermediates with single
     `eff_rank`-adaptive ridge damping (`damp=0.0` inside matrix encoder, zero double-damping).
  5. Single-pass `--scale-iters 1` (default) + closed-form final H-weighted `row_scale` refit
     (1.8x faster at <0.2% held-out E2E NSE delta) and zero-overhead `sfb=127` (`--no-delta2`).
  6. Fail-closed `calibration_qc` (`layer_sensitivity.json` + `allocation_qc.json`),
     SwiGLU W2-protected global convex water-filling allocation, and optional direct
     `--pack-hf-dir` standalone Hugging Face safetensors assembly.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import heapq
import json
import math
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.numpy import save_file as st_save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.trellis_residual.bvt_v32 import (
    BVT32_RATE_SPECS,
    encode_bvt32_matrix,
    prepare_bvt32_hpack_chol,
)
from src.trellis_residual.bvt_v32_cuda import load_bvt32_lib, pack_bvt32_from_enc
from src.trellis_residual.bvt_v33_pair8k import (
    PAIR8K_FULL_MENU,
    PAIR8K_MENU,
    PAIR8K_RATE_SPECS,
    compute_pair8k_byte_ledger,
    encode_bvt33_pair8k_matrix,
    pair8k_sb_bytes,
    prepare_pair8k_hpack_chol,
)
from src.trellis_residual.bvt_v33_pair8k_cuda import load_bvt33_pair8k_lib
from src.trellis_residual.calibration_qc import (
    build_allocation_qc,
    format_allocation_qc,
    load_layer_sensitivity,
    write_allocation_qc,
)


# =============================================================================
# 1. Codebook Registry (Status, Attribution, Aliases & Menus)
# =============================================================================

@dataclass(frozen=True)
class CodebookSpec:
    canonical: str
    aliases: Tuple[str, ...]
    status: str            # "RECOMMENDED" or "LEGACY (v3.2)"
    alphabet: str
    bpw_range: str
    max_bpw: float
    contributors: str
    description: str


CODEBOOK_SPECS: Dict[str, CodebookSpec] = {
    "e4m3_pair8k": CodebookSpec(
        canonical="e4m3_pair8k",
        aliases=("fp8", "pair8k"),
        status="RECOMMENDED (default)",
        alphabet="FP8 E4M3 (8 KiB Pair-LUT)",
        bpw_range="2.00-6.00 bpw",
        max_bpw=6.00,
        contributors="Martin Vit (@voipmonitor) [PAIR8K & O(S) WAVA]; Derek Yates (@yatesdr / Eidonix) [LDS.128 & Vernier 5-6 bpw]",
        description="Default for all new BVT safetensors builds: highest accuracy across 2-6 bpw + fast O(S) WAVA.",
    ),
    "e2m1": CodebookSpec(
        canonical="e2m1",
        aliases=("fp4-legacy", "v32-legacy"),
        status="LEGACY (v3.2)",
        alphabet="FP4 E2M1 (0 B SMEM register-hash)",
        bpw_range="1.75-4.00 bpw",
        max_bpw=4.00,
        contributors="Derek Yates (@yatesdr / Eidonix)",
        description="Legacy compatibility mode for existing FLARE v0.7.x zero-SMEM cores.",
    ),
}

DEFAULT_CODEBOOK = "e4m3_pair8k"

QUALITY_PRESETS: Dict[str, Dict[str, int]] = {
    "fast":     {"top_k_fallback": 2, "scale_iters": 1, "wava_revs": 2},
    "balanced": {"top_k_fallback": 4, "scale_iters": 1, "wava_revs": 2},
    "max":      {"top_k_fallback": 8, "scale_iters": 1, "wava_revs": 2},
}


def resolve_codebook_name(raw: Optional[str]) -> CodebookSpec:
    """Resolve canonical codebook or friendly alias (`fp8`, `fp4-legacy`), defaulting to `e4m3_pair8k`."""
    key = (raw or DEFAULT_CODEBOOK).strip().lower()
    if key in CODEBOOK_SPECS:
        return CODEBOOK_SPECS[key]
    for spec in CODEBOOK_SPECS.values():
        if key in spec.aliases:
            return spec
    valid = []
    for spec in CODEBOOK_SPECS.values():
        valid.append(f"{spec.canonical} ({', '.join(spec.aliases)})")
    raise ValueError(f"Unknown codebook {raw!r}. Valid options: {'; '.join(valid)}")


def format_codebook_table() -> str:
    """Render a concise terminal table of available BVT codebooks, status, and contributor attribution."""
    lines = [
        "Available BVT Codebooks:",
        f"  {'Codebook':<13} {'Aliases':<22} {'Status':<22} {'Range':<14} Contributors",
        f"  {'-'*13} {'-'*22} {'-'*22} {'-'*14} {'-'*40}",
    ]
    for spec in CODEBOOK_SPECS.values():
        lines.append(
            f"  {spec.canonical:<13} {', '.join(spec.aliases):<22} {spec.status:<22} {spec.bpw_range:<14} {spec.contributors}"
        )
        lines.append(f"      -> {spec.description}")
    lines.append("")
    lines.append("Quality presets (--quality): fast (k=2), balanced (k=4, default), max (k=8).")
    return "\n".join(lines)


CODEBOOK_MENUS: Dict[str, Dict[str, Tuple[int, ...]]] = {
    "e4m3_pair8k": {
        "single": PAIR8K_MENU,             # 2.00, 2.50, 3.00, 3.50, 4.00 bpw (1 MMA)
        "full": PAIR8K_FULL_MENU,          # 2.00..4.00 + 5.00, 5.50, 6.00 bpw (Vernier dual-plane)
        "high": (5, 6, 7, 8, 9, 10),       # 3.00..6.00 bpw
    },
    "e2m1": {
        "single": (1, 2, 3, 4, 5, 6),      # 2.00..3.50 bpw
        "full": (1, 2, 3, 4, 5, 6, 8),     # 2.00..3.50 + 4.00_DUAL2 bpw
        "high": (3, 4, 5, 6, 8),           # 2.50..4.00_DUAL2 bpw
    },
}

MXFP4_LUT_16 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _rate_spec_bpw(codebook: str, rate_id: int) -> float:
    if codebook == "e4m3_pair8k":
        return float(PAIR8K_RATE_SPECS[int(rate_id)].bpw)
    return float(BVT32_RATE_SPECS[int(rate_id)].code_bpw)


def _rate_spec_mse(codebook: str, rate_id: int) -> float:
    if codebook == "e4m3_pair8k":
        return float(PAIR8K_RATE_SPECS[int(rate_id)].n01_mse)
    return float(BVT32_RATE_SPECS[int(rate_id)].n01_mse)


def _rate_spec_name(codebook: str, rate_id: int) -> str:
    if codebook == "e4m3_pair8k":
        return PAIR8K_RATE_SPECS[int(rate_id)].name
    return BVT32_RATE_SPECS[int(rate_id)].name


def _rate_sb_bytes(codebook: str, rate_id: int) -> int:
    if codebook == "e4m3_pair8k":
        return pair8k_sb_bytes(int(rate_id))
    return int(BVT32_RATE_SPECS[int(rate_id)].B) * 32


# =============================================================================
# 2. Model-Agnostic Hugging Face MoE Geometry Auto-Detection & Weight Loader
# =============================================================================

@dataclass(frozen=True)
class DetectedMoELayout:
    prefix_template: str         # e.g. "model.language_model.layers.{layer}.mlp.experts.{expert}"
    gate_proj: Optional[str]     # "gate_proj" or "w1" (None if ungated)
    up_proj: str                 # "up_proj" or "w3" or "w1" (if ungated)
    down_proj: str               # "down_proj" or "w2"
    gated: bool
    moe_layers: Tuple[int, ...]
    num_experts: int
    hidden_in: int
    inter_full: int
    activation: str
    clamp_scale: float
    bvt_key_template: str        # canonical HF template for pack_hf_bvt_checkpoint.py
    mtp_layers: Tuple[int, ...] = ()


_EXPERT_KEY_PATTERNS: Tuple[Tuple[re.Pattern[str], str, Optional[str], str, str, str], ...] = (
    # GLM-4/5 / Qwen / Mixtral with model.language_model prefix
    (
        re.compile(r"^(model\.language_model\.layers)\.(\d+)\.(mlp)\.experts\.(\d+)\.(gate_proj)\.weight$"),
        "model.language_model.layers.{layer}.mlp.experts.{expert}",
        "gate_proj", "up_proj", "down_proj",
        "model.language_model.layers.{layer}.mlp.bvt_tp{tp}_r{rank}.{tensor}",
    ),
    # Standard HF MoE (Qwen, Mixtral, DeepSeek-V3 HF)
    (
        re.compile(r"^(model\.layers)\.(\d+)\.(mlp)\.experts\.(\d+)\.(gate_proj)\.weight$"),
        "model.layers.{layer}.mlp.experts.{expert}",
        "gate_proj", "up_proj", "down_proj",
        "model.layers.{layer}.mlp.bvt_tp{tp}_r{rank}.{tensor}",
    ),
    # DeepSeek-V4.1 style (layers.L.ffn.experts.e.{w1,w3,w2})
    (
        re.compile(r"^(layers)\.(\d+)\.(ffn)\.experts\.(\d+)\.(w1)\.weight$"),
        "layers.{layer}.ffn.experts.{expert}",
        "w1", "w3", "w2",
        "layers.{layer}.ffn.bvt_tp{tp}_r{rank}.{tensor}",
    ),
    # Ungated MoE (Flash-422B style: layers.L.experts.e.{w1,w2})
    (
        re.compile(r"^(layers)\.(\d+)\.experts\.(\d+)\.(w1)\.weight$"),
        "layers.{layer}.experts.{expert}",
        None, "w1", "w2",
        "layers.{layer}.bvt_tp{tp}_r{rank}.{tensor}",
    ),
)


def load_hf_weight_map(model_dir: Path) -> Dict[str, str]:
    for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        p = model_dir / idx_name
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))["weight_map"]
    single = model_dir / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: "model.safetensors" for k in f.keys()}
    raise FileNotFoundError(f"No safetensors index or model.safetensors found in {model_dir}")


def detect_moe_layout(model_dir: Path, wmap: Dict[str, str]) -> DetectedMoELayout:
    """Auto-detect MoE key layout, layer indices, expert count, and (H, I) from HF checkpoint."""
    matched_pat = None
    layers_set: set[int] = set()
    experts_set: set[int] = set()
    sample_gate_key = ""

    for pat, tmpl, gp, up, dp, bvt_tmpl in _EXPERT_KEY_PATTERNS:
        hits = []
        for k in wmap:
            m = pat.match(k)
            if m:
                hits.append((k, int(m.group(2)), int(m.group(4)) if gp is not None else int(m.group(3))))
        if hits:
            matched_pat = (tmpl, gp, up, dp, bvt_tmpl)
            for k, li, ei in hits:
                layers_set.add(li)
                experts_set.add(ei)
            sample_gate_key = hits[0][0]
            break

    if matched_pat is None:
        raise ValueError(
            f"Could not auto-detect routed MoE expert keys in {model_dir}. "
            "Supported layouts: *.layers.L.{mlp,ffn}.experts.E.{gate_proj/up_proj/down_proj,w1/w3/w2}.weight"
        )

    tmpl, gp, up, dp, bvt_tmpl = matched_pat
    gated = gp is not None
    # Inspect shape of first sample tensor (accounting for packed MXFP4 uint8 where cols are halved!)
    with safe_open(str(model_dir / wmap[sample_gate_key]), framework="pt", device="cpu") as f:
        t_sample = f.get_tensor(sample_gate_key)
        inter_full = int(t_sample.shape[0])
        hidden_in = int(t_sample.shape[1])
        if t_sample.dtype == torch.uint8:
            # Packed 4-bit MXFP4 (2 nibbles per uint8)
            hidden_in *= 2

    activation = "silu" if gated else "clamped_relu2"
    clamp_scale = 0.0
    num_hidden_layers: Optional[int] = None
    cfg_p = model_dir / "config.json"
    if cfg_p.is_file():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
        nhl = cfg.get("num_hidden_layers") if cfg.get("num_hidden_layers") is not None else tc.get("num_hidden_layers")
        if nhl is not None:
            num_hidden_layers = int(nhl)
        mtype = str(cfg.get("model_type", "")).lower()
        if "deepseek" in mtype and "v4" in mtype:
            clamp_scale = 10.0
        elif not gated:
            clamp_scale = 16.0

    all_layers = tuple(sorted(layers_set))
    mtp_layers = tuple(l for l in all_layers if num_hidden_layers is not None and l >= num_hidden_layers)
    return DetectedMoELayout(
        prefix_template=tmpl,
        gate_proj=gp,
        up_proj=up,
        down_proj=dp,
        gated=gated,
        moe_layers=all_layers,
        num_experts=len(experts_set),
        hidden_in=hidden_in,
        inter_full=inter_full,
        activation=activation,
        clamp_scale=clamp_scale,
        bvt_key_template=bvt_tmpl,
        mtp_layers=mtp_layers,
    )


@torch.no_grad()
def dequant_weight_tensor(
    wt: torch.Tensor,
    sc: Optional[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Dequantize BF16/FP16, per-32 UE8M0 MXFP8, 128x128 block-FP8, or packed MXFP4 -> BF16 CPU."""
    if sc is None:
        return wt.to(torch.bfloat16)

    # Case 1: Packed MXFP4 (uint8 weights, 2 nibbles/byte + UE8M0 uint8 per-32 scale)
    if wt.dtype == torch.uint8:
        lut = torch.from_numpy(MXFP4_LUT_16).to(device)
        wu8 = wt.to(device=device, dtype=torch.uint8)
        su8 = sc.view(torch.uint8).to(device=device, dtype=torch.int32)
        codes = torch.stack((wu8 & 15, wu8 >> 4), dim=-1).flatten(-2).long()
        vals = lut[codes].reshape(wu8.shape[0], -1, 32)
        scale = torch.ldexp(torch.ones_like(su8, dtype=torch.float32), su8 - 127)
        return (vals * scale.unsqueeze(-1)).flatten(-2).to(torch.bfloat16).cpu()

    # Case 2: FP8 E4M3 with per-32 UE8M0 uint8 scale (MXFP8)
    w_f32 = wt.to(device=device, dtype=torch.float32)
    R, C = int(w_f32.shape[0]), int(w_f32.shape[1])
    if sc.dtype == torch.uint8 and sc.ndim == 2 and sc.shape == (R, C // 32):
        sc_i32 = sc.to(device=device, dtype=torch.int32)
        scale = torch.ldexp(torch.ones_like(sc_i32, dtype=torch.float32), sc_i32 - 127)
        return (w_f32.view(R, C // 32, 32) * scale.unsqueeze(-1)).view(R, C).to(torch.bfloat16).cpu()

    # Case 3: FP8 E4M3 with 2D float block-128 scale_inv (DeepSeek-V3 / Qwen FP8)
    if sc.ndim == 2 and sc.dtype in (torch.float32, torch.bfloat16, torch.float16):
        sc_f = sc.to(device=device, dtype=torch.float32)
        br = (R + int(sc_f.shape[0]) - 1) // int(sc_f.shape[0])
        bc = (C + int(sc_f.shape[1]) - 1) // int(sc_f.shape[1])
        sc_full = sc_f.repeat_interleave(br, dim=0)[:R].repeat_interleave(bc, dim=1)[:, :C]
        return (w_f32 * sc_full).to(torch.bfloat16).cpu()

    # Fallback: broadcast float scale
    return (w_f32 * sc.to(device=device, dtype=torch.float32)).to(torch.bfloat16).cpu()


@torch.no_grad()
def load_layer_experts_raw_cpu(
    layout: DetectedMoELayout,
    layer: int,
    model_dir: Path,
    wmap: Dict[str, str],
    expert_ids: Sequence[int],
) -> Dict[str, List[Tuple[torch.Tensor, Optional[torch.Tensor]]]]:
    """Background-thread-safe raw disk reader (keeps GPU free while prefetching layer L+1)."""
    ids = [int(e) for e in expert_ids]
    projs = [layout.gate_proj, layout.up_proj, layout.down_proj] if layout.gated else [layout.up_proj, layout.down_proj]
    out: Dict[str, List[Tuple[torch.Tensor, Optional[torch.Tensor]]]] = {
        p: [(torch.empty(0), None)] * len(ids) for p in projs if p is not None
    }
    by_file: Dict[str, List[Tuple[int, int, str, str]]] = {}
    for pos_i, e in enumerate(ids):
        pref = layout.prefix_template.format(layer=layer, expert=e)
        for p in projs:
            assert p is not None
            kw = f"{pref}.{p}.weight"
            by_file.setdefault(wmap[kw], []).append((pos_i, e, p, pref))

    for fname, items in by_file.items():
        with safe_open(str(model_dir / fname), framework="pt", device="cpu") as f:
            keys_in_file = set(f.keys())
            for pos_i, _e, p, pref in items:
                kw = f"{pref}.{p}.weight"
                wt = f.get_tensor(kw)
                sc = None
                for sk_suf in ("weight_scale_inv", "weight_scale", "scale"):
                    ks = f"{pref}.{p}.{sk_suf}"
                    if ks in keys_in_file:
                        sc = f.get_tensor(ks)
                        break
                out[p][pos_i] = (wt, sc)
    return out


# =============================================================================
# 3. Global Convex Water-Filling Rate Allocator (2.00-6.00 bpw)
# =============================================================================

def solve_global_bvt_allocation(
    *,
    codebook: str,
    layers: Sequence[int],
    importance_le: np.ndarray,   # [L, E]
    target_bpw: float,
    w1_weights_per_exp: int,
    w2_weights_per_exp: int,
    tp_size: int,
    hidden_in: int,
    fc1_full: int,
    allowed_rates: Sequence[int],
    w2_importance_mult: float = 0.80,
    enable_delta2: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Exact global convex-hull marginal-distortion-per-byte water-filling across all layers & experts."""
    L, E = importance_le.shape
    imp = np.maximum(np.asarray(importance_le, dtype=np.float64), np.mean(importance_le) * 0.05 + 1e-12)

    # Deduplicate same-bpw rates (prefer lower MSE) and compute lower convex hull
    by_bpw: Dict[float, Tuple[float, int]] = {}
    for r in allowed_rates:
        ri = int(r)
        bpw = _rate_spec_bpw(codebook, ri)
        mse = _rate_spec_mse(codebook, ri)
        if bpw not in by_bpw or mse < by_bpw[bpw][0]:
            by_bpw[bpw] = (mse, ri)
    pts = [(bpw, mse, r) for bpw, (mse, r) in sorted(by_bpw.items())]
    assert len(pts) >= 1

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
    hr = [p[2] for p in hull]
    hb = [p[0] for p in hull]
    hm = [p[1] for p in hull]

    total_w = L * E * (w1_weights_per_exp + w2_weights_per_exp)
    # Row scale FP16 overhead: W1 has fc1_full scales across TP; W2 has tp_size * hidden_in scales
    rs_bytes_per_exp = (fc1_full + tp_size * hidden_in) * 2
    meta_bytes_per_exp = tp_size * 18
    d2_bytes = (total_w // 128) if (enable_delta2 and codebook == "e2m1") else 0
    overhead_bytes = L * E * (rs_bytes_per_exp + meta_bytes_per_exp) + d2_bytes
    budget_bytes = int(math.floor(total_w * float(target_bpw) / 8.0))
    code_budget = budget_bytes - overhead_bytes

    w1_idx = np.zeros((L, E), dtype=np.int32)
    w2_idx = np.zeros((L, E), dtype=np.int32)
    cur_code_bytes = int(round(total_w * hb[0] / 8.0))
    heap: List[Tuple[float, int, int, int, int, int]] = []

    def _push(proj: int, li: int, ei: int, idx: int) -> None:
        if idx + 1 >= len(hr):
            return
        w_cnt = w1_weights_per_exp if proj == 0 else w2_weights_per_exp
        mult = 1.0 if proj == 0 else float(w2_importance_mult)
        db = int(round(w_cnt * (hb[idx + 1] - hb[idx]) / 8.0))
        dg = imp[li, ei] * mult * (hm[idx] - hm[idx + 1])
        heapq.heappush(heap, (-dg / max(db, 1), proj, li, ei, idx + 1, db))

    for li in range(L):
        for ei in range(E):
            _push(0, li, ei, 0)
            _push(1, li, ei, 0)

    while heap:
        _, proj, li, ei, nxt, db = heapq.heappop(heap)
        if cur_code_bytes + db > code_budget:
            continue
        cur_code_bytes += db
        if proj == 0:
            w1_idx[li, ei] = nxt
        else:
            w2_idx[li, ei] = nxt
        _push(proj, li, ei, nxt)

    w1_rates = np.vectorize(lambda i: hr[int(i)])(w1_idx).astype(np.uint8)
    w2_rates = np.vectorize(lambda i: hr[int(i)])(w2_idx).astype(np.uint8)
    total_res = cur_code_bytes + overhead_bytes
    layer_bpws: Dict[int, float] = {}
    ov_e = rs_bytes_per_exp + meta_bytes_per_exp + (((w1_weights_per_exp + w2_weights_per_exp) // 128) if d2_bytes > 0 else 0)
    for li, lay in enumerate(layers):
        cb_l = sum(int(round(w1_weights_per_exp * _rate_spec_bpw(codebook, int(r)) / 8.0)) for r in w1_rates[li])
        cb_l += sum(int(round(w2_weights_per_exp * _rate_spec_bpw(codebook, int(r)) / 8.0)) for r in w2_rates[li])
        layer_bpws[int(lay)] = round(8.0 * (cb_l + E * ov_e) / (E * (w1_weights_per_exp + w2_weights_per_exp)), 4)

    stats = {
        "codebook": codebook,
        "target_bpw": float(target_bpw),
        "code_bpw": round(8.0 * cur_code_bytes / total_w, 6),
        "effective_bpw": round(8.0 * total_res / total_w, 6),
        "code_bytes": int(cur_code_bytes),
        "overhead_bytes": int(overhead_bytes),
        "total_bytes": int(total_res),
        "hull_rates": [_rate_spec_name(codebook, r) for r in hr],
        "w1_hist": {_rate_spec_name(codebook, int(k)): int(v) for k, v in zip(*np.unique(w1_rates, return_counts=True))},
        "w2_hist": {_rate_spec_name(codebook, int(k)): int(v) for k, v in zip(*np.unique(w2_rates, return_counts=True))},
        "layer_bpws": layer_bpws,
    }
    return w1_rates, w2_rates, stats


# =============================================================================
# 4. Hessian Utilities & Standalone Shard Saver
# =============================================================================

def compute_hessian_eff_rank(H: torch.Tensor) -> float:
    hf = H.detach().float()
    tr = float(hf.diagonal().sum().item())
    tr2 = float((hf * hf).sum().item())
    if tr <= 1e-18 or tr2 <= 1e-30:
        return 1.0
    return max(1.0, (tr * tr) / tr2)


def finalize_damped_hessian(
    H_sum: torch.Tensor,
    n_tok: int,
    damp: float,
    *,
    adaptive_eff_rank: bool = True,
    max_damp: float = 0.50,
) -> torch.Tensor:
    """Normalize accumulated X^T X by n_tok, symmetrize, and apply single eff_rank-adaptive damping."""
    D = int(H_sum.shape[0])
    H = H_sum / max(int(n_tok), 1)
    H = 0.5 * (H + H.t())
    diag_mean = float(H.diagonal().mean().item())
    if diag_mean <= 0.0 or not math.isfinite(diag_mean):
        return torch.eye(D, device=H_sum.device, dtype=torch.float32)
    if adaptive_eff_rank:
        eff_rank = compute_hessian_eff_rank(H)
        denom = max(min(float(n_tok), float(eff_rank) * 4.0), 1.0)
        lam = min(float(damp) * (1.0 + 2.0 * float(D) / denom), float(max_damp))
    else:
        lam = float(damp)
    H.diagonal().add_(lam * diag_mean)
    return H


def _apply_activation(z_gate: Optional[torch.Tensor], z_up: torch.Tensor, activation: str, clamp_scale: float) -> torch.Tensor:
    if z_gate is not None:
        gf = z_gate.float()
        uf = z_up.float()
        if clamp_scale > 0.0:
            gf = gf.clamp(max=clamp_scale)
            uf = uf.clamp(min=-clamp_scale, max=clamp_scale)
        return F.silu(gf) * uf
    x = z_up.float()
    if clamp_scale > 0.0:
        return torch.relu(clamp_scale * torch.tanh(x / clamp_scale)).square()
    return torch.relu(x).square()


def _slice_stacked_w1_sb(
    codes_sb: np.ndarray,
    row_scales: np.ndarray,
    rate_id: int,
    codebook: str,
    gated: bool,
    inter_full: int,
    hidden_in: int,
    tp_size: int,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Slice stacked `[2*I_full, H]` (or `[I_full, H]`) super-blocks into `tp_size` rank slabs (bit-exact)."""
    n_k128 = hidden_in // 128
    sb_b = _rate_sb_bytes(codebook, rate_id)
    i_local = inter_full // tp_size
    n16_local = i_local // 16
    if gated:
        sb = codes_sb.reshape(2 * (inter_full // 16), n_k128, sb_b)
        n16_full = inter_full // 16
        g_sb = sb[:n16_full]
        u_sb = sb[n16_full:]
        g_rs = row_scales[:inter_full]
        u_rs = row_scales[inter_full:]
        slabs_out, rs_out = [], []
        for r in range(tp_size):
            a0, a1 = r * n16_local, (r + 1) * n16_local
            r0, r1 = r * i_local, (r + 1) * i_local
            slabs_out.append(np.ascontiguousarray(np.concatenate([g_sb[a0:a1], u_sb[a0:a1]], axis=0).reshape(-1)))
            rs_out.append(np.ascontiguousarray(np.concatenate([g_rs[r0:r1], u_rs[r0:r1]], axis=0)))
        return slabs_out, rs_out
    sb = codes_sb.reshape(inter_full // 16, n_k128, sb_b)
    slabs_out, rs_out = [], []
    for r in range(tp_size):
        a0, a1 = r * n16_local, (r + 1) * n16_local
        r0, r1 = r * i_local, (r + 1) * i_local
        slabs_out.append(np.ascontiguousarray(sb[a0:a1].reshape(-1)))
        rs_out.append(np.ascontiguousarray(row_scales[r0:r1]))
    return slabs_out, rs_out


def _save_bvt_shard(
    *,
    out_dir: Path,
    layer_idx: int,
    rank: int,
    codebook: str,
    w1_slabs: List[np.ndarray],
    w1_scales: np.ndarray,
    w1_rates: np.ndarray,
    w2_slabs: List[np.ndarray],
    w2_scales: np.ndarray,
    w2_rates: np.ndarray,
    hidden_in: int,
    inter_local: int,
    gated: bool,
    activation: str,
    clamp_scale: float,
    extra_meta: Dict[str, Any],
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Save canonical `layer_XX_rY.{safetensors,json}` directly compatible with `pack_hf_bvt_checkpoint.py`."""
    E = len(w1_slabs)
    fc1_local = 2 * inter_local if gated else inter_local
    w1_offs = np.zeros((E,), dtype=np.int64)
    w2_offs = np.zeros((E,), dtype=np.int64)
    cur1, cur2 = 0, 0
    for e in range(E):
        w1_offs[e] = cur1
        cur1 += int(w1_slabs[e].nbytes)
        w2_offs[e] = cur2
        cur2 += int(w2_slabs[e].nbytes)

    w1_codes = np.ascontiguousarray(np.concatenate(w1_slabs, axis=0), dtype=np.uint8)
    w2_codes = np.ascontiguousarray(np.concatenate(w2_slabs, axis=0), dtype=np.uint8)
    w1_rates_u8 = np.ascontiguousarray(w1_rates, dtype=np.uint8)
    w2_rates_u8 = np.ascontiguousarray(w2_rates, dtype=np.uint8)
    w1_rs_f16 = np.ascontiguousarray(w1_scales, dtype=np.float16)
    w2_rs_f16 = np.ascontiguousarray(w2_scales, dtype=np.float16)

    tensors = {
        "w1_codes": w1_codes,
        "w1_expert_offsets": w1_offs,
        "w1_expert_rates": w1_rates_u8,
        "w1_row_scales": w1_rs_f16,
        "w2_codes": w2_codes,
        "w2_expert_offsets": w2_offs,
        "w2_expert_rates": w2_rates_u8,
        "w2_row_scales": w2_rs_f16,
    }
    st_path = out_dir / f"layer_{layer_idx:02d}_r{rank}.safetensors"
    meta_path = out_dir / f"layer_{layer_idx:02d}_r{rank}.json"
    st_save_file(tensors, str(st_path))

    tensor_sha256 = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in tensors.items()}
    total_weights = E * (fc1_local * hidden_in + hidden_in * inter_local)
    payload_bytes = int(w1_codes.nbytes + w2_codes.nbytes)
    row_scale_bytes = int(w1_rs_f16.nbytes + w2_rs_f16.nbytes)
    meta_bytes = int(w1_offs.nbytes + w2_offs.nbytes + w1_rates_u8.nbytes + w2_rates_u8.nbytes)
    total_resident = payload_bytes + row_scale_bytes + meta_bytes
    ledger = {
        "format": "bvt_v33_pair8k" if codebook == "e4m3_pair8k" else "bvt_v32",
        "codebook": codebook,
        "num_experts": E,
        "hidden_in": hidden_in,
        "fc1_out": fc1_local,
        "intermediate": inter_local,
        "total_weights": int(total_weights),
        "payload_bytes": payload_bytes,
        "align_pad_bytes": 0,
        "row_scale_bytes": row_scale_bytes,
        "total_resident_bytes": total_resident,
        "code_bpw": round(8.0 * payload_bytes / total_weights, 6),
        "effective_bpw": round(8.0 * total_resident / total_weights, 6),
    }

    cb_spec = CODEBOOK_SPECS[codebook]
    meta_payload = {
        "format": "bvt_v33_pair8k" if codebook == "e4m3_pair8k" else "bvt_v32",
        "version": "3.3" if codebook == "e4m3_pair8k" else "3.2",
        "codebook": codebook,
        "codebook_status": cb_spec.status,
        "codebook_contributors": cb_spec.contributors,
        "layer": int(layer_idx),
        "rank": int(rank),
        "num_experts": E,
        "hidden_in": hidden_in,
        "fc1_out": fc1_local,
        "intermediate": inter_local,
        "activation": activation,
        "clamp_scale": float(clamp_scale),
        "apply_h128_in": True,
        "apply_h128_mid": True,
        "w2_output_h512_fused": False,
        "enable_delta2": False,
        "sfb": 127,
        "byte_ledger": ledger,
        "tensor_sha256": tensor_sha256,
        **extra_meta,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
    return st_path, meta_path, ledger


# =============================================================================
# 5. Multi-GPU Layer Worker (Async Prefetch + Full-Rank H + Stacked W1)
# =============================================================================

@torch.no_grad()
def encode_single_layer(
    *,
    layout: DetectedMoELayout,
    layer_idx: int,
    raw_weights: Dict[str, List[Tuple[torch.Tensor, Optional[torch.Tensor]]]],
    w1_rates: np.ndarray,
    w2_rates: np.ndarray,
    out_dir: Path,
    device: torch.device,
    codebook: str,
    tp_size: int,
    calib_dir: Optional[Path],
    damp_w1: float,
    damp_w2: float,
    scale_iters: int,
    wava_revs: int,
    top_k_fallback: int,
    use_wava_v32: bool,
    max_experts: Optional[int],
    eval_heldout: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    n_exp = layout.num_experts if max_experts is None else min(layout.num_experts, int(max_experts))
    H_dim = layout.hidden_in
    I_full = layout.inter_full
    I_local = I_full // tp_size
    assert I_full % tp_size == 0 and I_local % 128 == 0, (
        f"Expected inter_full={I_full} divisible by tp={tp_size} with I_local={I_local}%128==0"
    )
    FC1_local = 2 * I_local if layout.gated else I_local

    # Load Phase-1 activation bank once per layer onto GPU
    X_gpu: Optional[torch.Tensor] = None
    exp_tok_idx: List[Optional[torch.Tensor]] = [None] * n_exp
    H_in_global_sum: Optional[torch.Tensor] = None
    n_tok_global = 0
    act_source = "identity_H"

    bank_path = (calib_dir / f"layer_{layer_idx:02d}.pt") if calib_dir is not None else None
    if bank_path is not None and bank_path.is_file():
        bank = torch.load(bank_path, map_location="cpu", weights_only=False)
        X_gpu = bank["X"].to(device=device, dtype=torch.bfloat16)
        rids = bank["route_ids"].to(device=device, dtype=torch.int64)
        n_tok_global = int(X_gpu.shape[0])
        H_in_global_sum = torch.zeros((H_dim, H_dim), device=device, dtype=torch.float32)
        for c0 in range(0, n_tok_global, 4096):
            xc = X_gpu[c0 : c0 + 4096].float()
            H_in_global_sum.addmm_(xc.t(), xc)
        flat_e = rids.reshape(-1)
        flat_t = torch.arange(rids.shape[0], device=device).repeat_interleave(rids.shape[1])
        order = torch.argsort(flat_e)
        s_e, s_t = flat_e[order], flat_t[order]
        cnts = torch.bincount(s_e, minlength=layout.num_experts).cpu().tolist()
        cur = 0
        for e in range(n_exp):
            c = cnts[e]
            if c > 0:
                exp_tok_idx[e] = s_t[cur : cur + c]
            cur += c
        act_source = "real_layer_bank_fullrank"

    # Precompute global fallback Cholesky once (used for rare low-token experts)
    if H_in_global_sum is not None:
        H_global = finalize_damped_hessian(H_in_global_sum, n_tok_global, damp_w1)
    else:
        H_global = torch.eye(H_dim, device=device, dtype=torch.float32)
    if codebook == "e4m3_pair8k":
        global_chol = prepare_pair8k_hpack_chol(H_global, H_dim, device, damp=0.0)
    else:
        global_chol = prepare_bvt32_hpack_chol(H_global, H_dim, device, damp=0.0, need_k128_inv=False)

    r_w1_slabs: List[List[np.ndarray]] = [[] for _ in range(tp_size)]
    r_w2_slabs: List[List[np.ndarray]] = [[] for _ in range(tp_size)]
    r_w1_scales = [np.empty((n_exp, FC1_local), dtype=np.float16) for _ in range(tp_size)]
    r_w2_scales = [np.empty((n_exp, H_dim), dtype=np.float16) for _ in range(tp_size)]

    w1_wnse_num, w1_wnse_den = 0.0, 0.0
    w2_wnse_num, w2_wnse_den = 0.0, 0.0
    ev_num, ev_den = 0.0, 0.0

    for e in range(n_exp):
        rid1 = int(w1_rates[e])
        rid2 = int(w2_rates[e])

        # Dequantize expert weights on GPU
        if layout.gated:
            assert layout.gate_proj is not None
            wt_g, sc_g = raw_weights[layout.gate_proj][e]
            wt_u, sc_u = raw_weights[layout.up_proj][e]
            wg = dequant_weight_tensor(wt_g, sc_g, device).to(device=device, dtype=torch.float32)
            wu = dequant_weight_tensor(wt_u, sc_u, device).to(device=device, dtype=torch.float32)
            w1_full = torch.cat([wg, wu], dim=0)  # [2*I_full, H_dim]
        else:
            wt_u, sc_u = raw_weights[layout.up_proj][e]
            wg = None
            wu = dequant_weight_tensor(wt_u, sc_u, device).to(device=device, dtype=torch.float32)
            w1_full = wu
        wt_d, sc_d = raw_weights[layout.down_proj][e]
        wd_full = dequant_weight_tensor(wt_d, sc_d, device).to(device=device, dtype=torch.float32)

        # Full-rank chunked per-expert H_in (using 100% of captured tokens, or 85% if eval_heldout)
        t_idx = exp_tok_idx[e]
        t_tr_idx: Optional[torch.Tensor] = None
        t_ev_idx: Optional[torch.Tensor] = None
        if X_gpu is not None and t_idx is not None and t_idx.numel() >= 64:
            if eval_heldout:
                n_tr = int(t_idx.numel() * 0.85)
                t_tr_idx, t_ev_idx = t_idx[:n_tr], t_idx[n_tr:]
            else:
                t_tr_idx = t_idx
            H_sum_e = torch.zeros((H_dim, H_dim), device=device, dtype=torch.float32)
            nt_e = int(t_tr_idx.numel())
            for c0 in range(0, nt_e, 4096):
                xc = X_gpu[t_tr_idx[c0 : c0 + 4096]].float()
                H_sum_e.addmm_(xc.t(), xc)
            H_in_e = finalize_damped_hessian(H_sum_e, nt_e, damp_w1)
            if codebook == "e4m3_pair8k":
                chol1 = prepare_pair8k_hpack_chol(H_in_e, H_dim, device, damp=0.0)
            else:
                chol1 = prepare_bvt32_hpack_chol(H_in_e, H_dim, device, damp=0.0, need_k128_inv=False)
        else:
            chol1 = global_chol

        # Encode stacked W1 across ALL TP ranks in a single GPU call!
        if codebook == "e4m3_pair8k":
            enc1 = encode_bvt33_pair8k_matrix(
                w1_full, rate_id=rid1, hpack_chol=chol1, damp=0.0,
                scale_iters=scale_iters, wava_revs=wava_revs, top_k_fallback=top_k_fallback,
            )
            w1_codes_full = enc1["codes_sb"]
            w1_rs_full = enc1["row_scale_fp16"].cpu().numpy()
        else:
            enc1 = encode_bvt32_matrix(
                w1_full, rate_id=rid1, hpack_chol=chol1, damp=0.0,
                scale_iters=scale_iters, enable_delta2=False, final_h_scale=True,
                use_wava=use_wava_v32, wava_revs=wava_revs, verify_e2m1=False,
            )
            pk1 = pack_bvt32_from_enc(enc1)
            w1_codes_full = pk1["codes"]
            w1_rs_full = pk1["row_scale_fp16"].numpy()

        w1_hat = enc1["W_hat"]
        w1_wnse_num += float((w1_hat - w1_full).pow(2).sum(dtype=torch.float64).item())
        w1_wnse_den += float(w1_full.pow(2).sum(dtype=torch.float64).item())

        w1_rank_slabs, w1_rank_rs = _slice_stacked_w1_sb(
            w1_codes_full, w1_rs_full, rid1, codebook, layout.gated, I_full, H_dim, tp_size
        )
        for r in range(tp_size):
            r_w1_slabs[r].append(w1_rank_slabs[r])
            r_w1_scales[r][e] = w1_rank_rs[r]

        # True uncoupled H_mid(A_q) on quantized W1_hat intermediates (chunked, full-rank)
        H_mid_ranks: List[Optional[torch.Tensor]] = [None] * tp_size
        if X_gpu is not None and t_tr_idx is not None and t_tr_idx.numel() >= 64:
            nt_e = int(t_tr_idx.numel())
            H_mid_acc = [torch.zeros((I_local, I_local), device=device, dtype=torch.float32) for _ in range(tp_size)]
            for c0 in range(0, nt_e, 4096):
                xc = X_gpu[t_tr_idx[c0 : c0 + 4096]].float()
                if layout.gated:
                    z = F.linear(xc, w1_hat)
                    aq = _apply_activation(z[:, :I_full], z[:, I_full:], layout.activation, layout.clamp_scale)
                else:
                    aq = _apply_activation(None, F.linear(xc, w1_hat), layout.activation, layout.clamp_scale)
                for r in range(tp_size):
                    aqr = aq[:, r * I_local : (r + 1) * I_local]
                    H_mid_acc[r].addmm_(aqr.t(), aqr)
            for r in range(tp_size):
                H_mid_ranks[r] = finalize_damped_hessian(H_mid_acc[r], nt_e, damp_w2)

        # Encode W2 per TP rank [H_dim, I_local]
        wd_hat_parts = []
        for r in range(tp_size):
            w2_r = wd_full[:, r * I_local : (r + 1) * I_local].contiguous()
            H2_r = H_mid_ranks[r]
            if codebook == "e4m3_pair8k":
                chol2 = prepare_pair8k_hpack_chol(H2_r, I_local, device, damp=0.0)
                enc2 = encode_bvt33_pair8k_matrix(
                    w2_r, rate_id=rid2, hpack_chol=chol2, damp=0.0,
                    scale_iters=scale_iters, wava_revs=wava_revs, top_k_fallback=top_k_fallback,
                )
                r_w2_slabs[r].append(enc2["codes_sb"])
                r_w2_scales[r][e] = enc2["row_scale_fp16"].cpu().numpy()
            else:
                chol2 = prepare_bvt32_hpack_chol(H2_r, I_local, device, damp=0.0, need_k128_inv=False)
                enc2 = encode_bvt32_matrix(
                    w2_r, rate_id=rid2, hpack_chol=chol2, damp=0.0,
                    scale_iters=scale_iters, enable_delta2=False, final_h_scale=True,
                    use_wava=use_wava_v32, wava_revs=wava_revs, verify_e2m1=False,
                )
                pk2 = pack_bvt32_from_enc(enc2)
                r_w2_slabs[r].append(pk2["codes"])
                r_w2_scales[r][e] = pk2["row_scale_fp16"].numpy()
            w2_hat = enc2["W_hat"]
            w2_wnse_num += float((w2_hat - w2_r).pow(2).sum(dtype=torch.float64).item())
            w2_wnse_den += float(w2_r.pow(2).sum(dtype=torch.float64).item())
            if eval_heldout:
                wd_hat_parts.append(w2_hat)

        if eval_heldout and X_gpu is not None and t_ev_idx is not None and t_ev_idx.numel() > 0:
            xev = X_gpu[t_ev_idx].float()
            if layout.gated:
                assert wg is not None
                a_ref = _apply_activation(F.linear(xev, wg), F.linear(xev, wu), layout.activation, layout.clamp_scale)
                zq = F.linear(xev, w1_hat)
                a_q = _apply_activation(zq[:, :I_full], zq[:, I_full:], layout.activation, layout.clamp_scale)
            else:
                a_ref = _apply_activation(None, F.linear(xev, wu), layout.activation, layout.clamp_scale)
                a_q = _apply_activation(None, F.linear(xev, w1_hat), layout.activation, layout.clamp_scale)
            y_ref = F.linear(a_ref, wd_full)
            y_q = F.linear(a_q, torch.cat(wd_hat_parts, dim=1))
            ev_num += float((y_q - y_ref).pow(2).sum(dtype=torch.float64).item())
            ev_den += float(y_ref.pow(2).sum(dtype=torch.float64).item())

    shards = []
    for r in range(tp_size):
        st_p, meta_p, ledger = _save_bvt_shard(
            out_dir=out_dir,
            layer_idx=layer_idx,
            rank=r,
            codebook=codebook,
            w1_slabs=r_w1_slabs[r],
            w1_scales=r_w1_scales[r],
            w1_rates=w1_rates[:n_exp],
            w2_slabs=r_w2_slabs[r],
            w2_scales=r_w2_scales[r],
            w2_rates=w2_rates[:n_exp],
            hidden_in=H_dim,
            inter_local=I_local,
            gated=layout.gated,
            activation=layout.activation,
            clamp_scale=layout.clamp_scale,
            extra_meta={"act_source": act_source, "scale_iters": scale_iters, "top_k_fallback": top_k_fallback},
        )
        shards.append({"rank": r, "safetensors": str(st_p), "meta_json": str(meta_p), "byte_ledger": ledger})

    dt = time.perf_counter() - t0
    rec: Dict[str, Any] = {
        "layer": int(layer_idx),
        "num_experts": int(n_exp),
        "codebook": codebook,
        "act_source": act_source,
        "w1_wnse": round(w1_wnse_num / max(w1_wnse_den, 1e-12), 6),
        "w2_wnse": round(w2_wnse_num / max(w2_wnse_den, 1e-12), 6),
        "effective_bpw": shards[0]["byte_ledger"]["effective_bpw"],
        "encode_s": round(dt, 2),
        "shards": shards,
    }
    if eval_heldout and ev_den > 0.0:
        rec["heldout_e2e_nse"] = round(ev_num / ev_den, 6)
    return rec


def _worker_main(
    rank_idx: int,
    gpu_ids: List[int],
    layers_by_worker: List[List[int]],
    layout: DetectedMoELayout,
    cfg_dict: Dict[str, Any],
) -> None:
    gpu_id = gpu_ids[rank_idx]
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")

    model_dir = Path(cfg_dict["model_dir"])
    out_dir = Path(cfg_dict["out_dir"])
    calib_dir = Path(cfg_dict["calib_dir"]) if cfg_dict["calib_dir"] else None
    wmap = load_hf_weight_map(model_dir)
    alloc = json.loads(Path(cfg_dict["alloc_path"]).read_text(encoding="utf-8"))
    codebook = str(cfg_dict["codebook"])
    max_exp = cfg_dict["max_experts"]
    n_exp = layout.num_experts if max_exp is None else min(layout.num_experts, int(max_exp))
    exp_ids = list(range(n_exp))

    # Warm up JIT library on this worker GPU
    if codebook == "e4m3_pair8k":
        load_bvt33_pair8k_lib()
    else:
        load_bvt32_lib()

    my_layers = layers_by_worker[rank_idx]
    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(load_layer_experts_raw_cpu, layout, my_layers[0], model_dir, wmap, exp_ids) if my_layers else None
        for idx, li in enumerate(my_layers):
            assert fut is not None
            t_wait0 = time.perf_counter()
            raw_w = fut.result()
            wait_s = time.perf_counter() - t_wait0
            if idx + 1 < len(my_layers):
                fut = pool.submit(load_layer_experts_raw_cpu, layout, my_layers[idx + 1], model_dir, wmap, exp_ids)
            else:
                fut = None

            w1_r = np.array(alloc[str(li)]["w1_rates"], dtype=np.uint8)
            w2_r = np.array(alloc[str(li)]["w2_rates"], dtype=np.uint8)
            rec = encode_single_layer(
                layout=layout,
                layer_idx=li,
                raw_weights=raw_w,
                w1_rates=w1_r,
                w2_rates=w2_r,
                out_dir=out_dir,
                device=device,
                codebook=codebook,
                tp_size=int(cfg_dict["tp"]),
                calib_dir=calib_dir,
                damp_w1=float(cfg_dict["damp_w1"]),
                damp_w2=float(cfg_dict["damp_w2"]),
                scale_iters=int(cfg_dict["scale_iters"]),
                wava_revs=int(cfg_dict["wava_revs"]),
                top_k_fallback=int(cfg_dict["top_k_fallback"]),
                use_wava_v32=bool(cfg_dict["use_wava_v32"]),
                max_experts=max_exp,
                eval_heldout=bool(cfg_dict["eval_heldout"]),
            )
            rec["prefetch_wait_s"] = round(wait_s, 2)
            ev_s = f" | heldout_NSE={rec['heldout_e2e_nse']:.6f}" if "heldout_e2e_nse" in rec else ""
            print(
                f"[GPU {gpu_id}] L{li:02d} DONE in {rec['encode_s']:.1f}s (io_wait={wait_s:.1f}s) | "
                f"w1_wNSE={rec['w1_wnse']:.5f} w2_wNSE={rec['w2_wnse']:.5f}{ev_s} | bpw={rec['effective_bpw']:.4f}",
                flush=True,
            )
            results.append(rec)
            del raw_w
            gc.collect()
            torch.cuda.empty_cache()

    (out_dir / f"_worker_{rank_idx}_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


# =============================================================================
# 6. CLI Entrypoint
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


def _load_route_counts(calib_dir: Optional[Path], layers: Tuple[int, ...], num_experts: int) -> Optional[np.ndarray]:
    if calib_dir is None:
        return None
    for name in ("route_counts_cache.json", "route_counts.json"):
        p = calib_dir / name
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            rc = np.ones((len(layers), num_experts), dtype=np.float64)
            src = data.get("counts", data) if isinstance(data, dict) else data
            if isinstance(src, dict):
                for slot, li in enumerate(layers):
                    row = src.get(str(li)) or src.get(f"layer_{li:02d}")
                    if row is not None and len(row) == num_experts:
                        rc[slot] = np.asarray(row, dtype=np.float64)
                return rc
    pt_p = calib_dir / "route_counts.pt"
    if pt_p.is_file():
        arr = torch.load(pt_p, map_location="cpu", weights_only=True).numpy().astype(np.float64)
        if arr.shape == (len(layers), num_experts):
            return arr
    return None


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Unified Multi-GPU BVT PTQ Safetensors Encoder (default codebook: e4m3_pair8k 2.00-6.00 bpw; legacy: e2m1).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=format_codebook_table(),
    )
    ap.add_argument("--list-codebooks", action="store_true", help="Print available codebooks (recommended vs. legacy + attribution) and exit.")
    ap.add_argument("--model-dir", type=Path, default=None, help="Base Hugging Face safetensors checkpoint directory.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for BVT layer shards & receipts.")
    ap.add_argument("--calib-dir", type=Path, default=None, help="Phase-1 activation banks directory (layer_XX.pt + layer_sensitivity.json).")
    ap.add_argument(
        "--codebook",
        default=DEFAULT_CODEBOOK,
        help="Codebook to encode with: 'e4m3_pair8k' / 'fp8' [RECOMMENDED, default, 2.00-6.00 bpw] or 'e2m1' / 'fp4-legacy' [LEGACY v3.2, 1.75-4.00 bpw].",
    )
    ap.add_argument(
        "--quality",
        choices=tuple(QUALITY_PRESETS.keys()),
        default="balanced",
        help="Speed/quality preset: 'fast' (k=2), 'balanced' (k=4, default), or 'max' (k=8). Overridden by explicit --top-k-fallback / --scale-iters.",
    )
    ap.add_argument("--rate-menu", choices=("single", "full", "high"), default=None, help="Rate subset (auto: 'full' if target_bpw > 3.95 else 'single').")
    ap.add_argument("--target-bpw", type=float, default=3.30)
    ap.add_argument("--tp", type=int, default=4, help="Tensor-parallel shard degree for W1/W2 slabs.")
    ap.add_argument("--gpus", default="0", help="Comma-separated GPU IDs (e.g. 0,1,2,3).")
    ap.add_argument("--layers", default=None, help="Optional layer subset (e.g. 3,10,32,77 or 3-10).")
    ap.add_argument("--layer-sensitivity", type=Path, default=None, help="Path to layer_sensitivity.json (auto-discovered in --calib-dir).")
    ap.add_argument("--layer-sens-power", type=float, default=0.50)
    ap.add_argument("--allow-flat-layer-weights", action="store_true")
    ap.add_argument("--w2-importance-mult", type=float, default=0.80, help="SwiGLU W2 protection weight in global rate allocator.")
    ap.add_argument("--damp-w1", type=float, default=0.05)
    ap.add_argument("--damp-w2", type=float, default=0.08)
    ap.add_argument("--scale-iters", type=int, default=None, help="Override LDLQ scale iterations (default from --quality: 1 w/ final H-refit).")
    ap.add_argument("--wava-revs", type=int, default=None, help="Override WAVA circular revolutions (default: 2).")
    ap.add_argument("--top-k-fallback", type=int, default=None, help="Override PAIR8K Pass-3 top-K exact cycle fallback width (default from --quality).")
    ap.add_argument("--use-wava-v32", action="store_true", help="Use O(S) WAVA when using legacy --codebook e2m1 (warp-LUT exact is faster for e2m1).")
    ap.add_argument("--max-experts", type=int, default=None, help="Optional expert cap for quick smoke benchmarks.")
    ap.add_argument("--eval-heldout", action="store_true", help="Hold out 15% of per-expert tokens to report exact held-out E2E NSE.")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pack-hf-dir", type=Path, default=None, help="Optional standalone HF safetensors output directory (runs pack_hf_bvt_checkpoint).")
    ap.add_argument("--hardlink-pure-shards", action="store_true")
    args = ap.parse_args()

    if args.list_codebooks:
        print(format_codebook_table())
        return
    if args.model_dir is None or args.out_dir is None:
        ap.error("--model-dir and --out-dir are required (or pass --list-codebooks).")

    cb_spec = resolve_codebook_name(args.codebook)
    codebook = cb_spec.canonical
    preset = QUALITY_PRESETS[args.quality]
    scale_iters = int(args.scale_iters) if args.scale_iters is not None else preset["scale_iters"]
    wava_revs = int(args.wava_revs) if args.wava_revs is not None else preset["wava_revs"]
    top_k_fallback = int(args.top_k_fallback) if args.top_k_fallback is not None else preset["top_k_fallback"]

    if float(args.target_bpw) > cb_spec.max_bpw + 1e-6:
        raise ValueError(
            f"--target-bpw={args.target_bpw:.2f} exceeds max bitrate ({cb_spec.max_bpw:.2f} bpw) for codebook '{codebook}'. "
            f"Use default --codebook e4m3_pair8k (supports 2.00-6.00 bpw)."
        )
    if "LEGACY" in cb_spec.status:
        print(
            f"[LEGACY CODEBOOK] Using '{codebook}' ({cb_spec.status}, {cb_spec.alphabet}, {cb_spec.bpw_range}). "
            f"For highest accuracy on new safetensors builds, omit --codebook to use default '{DEFAULT_CODEBOOK}'.",
            flush=True,
        )
    else:
        print(
            f"[CODEBOOK] {codebook} ({cb_spec.status}, {cb_spec.alphabet}, {cb_spec.bpw_range}) | "
            f"quality={args.quality} (k={top_k_fallback}, scale_iters={scale_iters}) | "
            f"contributors: {cb_spec.contributors}",
            flush=True,
        )

    t_wall0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    wmap = load_hf_weight_map(args.model_dir)
    layout = detect_moe_layout(args.model_dir, wmap)
    print(
        f"[BVT DETECT] layers={len(layout.moe_layers)} ({layout.moe_layers[0]}..{layout.moe_layers[-1]}) "
        f"E={layout.num_experts} H={layout.hidden_in} I={layout.inter_full} gated={layout.gated} "
        f"act={layout.activation} tp={args.tp} codebook={codebook}",
        flush=True,
    )

    menu_key = args.rate_menu or ("full" if float(args.target_bpw) > 3.95 or codebook == "e2m1" else "single")
    allowed_rates = CODEBOOK_MENUS[codebook][menu_key]

    main_layers = tuple(l for l in layout.moe_layers if l not in set(layout.mtp_layers))
    layer_sens, sens_meta = load_layer_sensitivity(
        args.layer_sensitivity,
        calib_dir=args.calib_dir,
        layers=main_layers,
        power=float(args.layer_sens_power),
        allow_flat=bool(args.allow_flat_layer_weights),
    )
    if layout.mtp_layers:
        med_sens = float(np.median(list(layer_sens.values()))) if layer_sens else 1.0
        for ml in layout.mtp_layers:
            layer_sens.setdefault(int(ml), med_sens)
        print(f"[BVT MTP] Layer(s) {list(layout.mtp_layers)} assigned median main-layer sensitivity ({med_sens:.4f}).", flush=True)
    rc_all = _load_route_counts(args.calib_dir, layout.moe_layers, layout.num_experts)
    imp_le = np.ones((len(layout.moe_layers), layout.num_experts), dtype=np.float64)
    for slot, li in enumerate(layout.moe_layers):
        e_imp = rc_all[slot].copy() if rc_all is not None else np.ones((layout.num_experts,), dtype=np.float64)
        e_imp = np.maximum(e_imp, np.mean(e_imp) * 0.05 + 1e-12)
        if rc_all is not None and sens_meta.get("source") == "file":
            e_imp = e_imp / max(float(np.mean(e_imp)), 1e-12)
        imp_le[slot] = e_imp * float(layer_sens.get(li, 1.0))

    fc1_full = 2 * layout.inter_full if layout.gated else layout.inter_full
    w1_all, w2_all, astat = solve_global_bvt_allocation(
        codebook=codebook,
        layers=layout.moe_layers,
        importance_le=imp_le,
        target_bpw=float(args.target_bpw),
        w1_weights_per_exp=fc1_full * layout.hidden_in,
        w2_weights_per_exp=layout.hidden_in * layout.inter_full,
        tp_size=int(args.tp),
        hidden_in=layout.hidden_in,
        fc1_full=fc1_full,
        allowed_rates=allowed_rates,
        w2_importance_mult=float(args.w2_importance_mult),
        enable_delta2=False,
    )
    print(
        f"[ALLOC {codebook}/{menu_key}] target={args.target_bpw:.4f} -> eff={astat['effective_bpw']:.6f} "
        f"(code={astat['code_bpw']:.6f}) w1={astat['w1_hist']} w2={astat['w2_hist']}",
        flush=True,
    )

    qc = build_allocation_qc(
        layer_ids=main_layers,
        layer_sensitivity={l: layer_sens[l] for l in main_layers},
        layer_bpws={l: astat["layer_bpws"][l] for l in main_layers},
        target_bpw=float(args.target_bpw),
        route_counts=rc_all[: len(main_layers)] if rc_all is not None else None,
        sensitivity_meta=sens_meta,
    )
    qc_path = write_allocation_qc(args.out_dir / "allocation_qc.json", qc)
    print(format_allocation_qc(qc), flush=True)

    alloc_resolved: Dict[str, Any] = {}
    for slot, li in enumerate(layout.moe_layers):
        alloc_resolved[str(li)] = {
            "w1_rates": w1_all[slot].tolist(),
            "w2_rates": w2_all[slot].tolist(),
            "layer_bpw": astat["layer_bpws"][int(li)],
        }
    alloc_path = args.out_dir / "_alloc_resolved.json"
    alloc_path.write_text(json.dumps(alloc_resolved, indent=2) + "\n", encoding="utf-8")

    target_layers = _parse_layers(args.layers, layout.moe_layers)
    if args.resume:
        target_layers = [
            li for li in target_layers
            if not all((args.out_dir / f"layer_{li:02d}_r{r}.safetensors").is_file() for r in range(int(args.tp)))
        ]
        if not target_layers:
            print("[ENCODE BVT] All target layers already exist (--resume).", flush=True)
            return

    gpu_ids = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    # Precompile CUDA lib once in parent before spawning workers
    if codebook == "e4m3_pair8k":
        load_bvt33_pair8k_lib()
    else:
        load_bvt32_lib()

    cfg_dict = {
        "model_dir": str(args.model_dir),
        "out_dir": str(args.out_dir),
        "calib_dir": str(args.calib_dir) if args.calib_dir else "",
        "alloc_path": str(alloc_path),
        "codebook": codebook,
        "tp": int(args.tp),
        "damp_w1": float(args.damp_w1),
        "damp_w2": float(args.damp_w2),
        "scale_iters": scale_iters,
        "wava_revs": wava_revs,
        "top_k_fallback": top_k_fallback,
        "use_wava_v32": bool(args.use_wava_v32),
        "max_experts": args.max_experts,
        "eval_heldout": bool(args.eval_heldout),
    }

    n_workers = min(len(gpu_ids), len(target_layers))
    layers_by_worker = [target_layers[i::n_workers] for i in range(n_workers)]
    if n_workers == 1:
        _worker_main(0, gpu_ids, layers_by_worker, layout, cfg_dict)
    else:
        mp.spawn(_worker_main, args=(gpu_ids, layers_by_worker, layout, cfg_dict), nprocs=n_workers, join=True)

    all_res: List[Dict[str, Any]] = []
    for r in range(n_workers):
        rp = args.out_dir / f"_worker_{r}_results.json"
        if rp.is_file():
            all_res.extend(json.loads(rp.read_text(encoding="utf-8")))
            rp.unlink()
    all_res.sort(key=lambda x: x["layer"])
    wall_s = time.perf_counter() - t_wall0

    summary = {
        "codebook": codebook,
        "codebook_status": cb_spec.status,
        "codebook_contributors": cb_spec.contributors,
        "quality_preset": args.quality,
        "target_bpw": float(args.target_bpw),
        "effective_bpw": astat["effective_bpw"],
        "tp_degree": int(args.tp),
        "gpus": gpu_ids,
        "layers_encoded": len(all_res),
        "total_wall_s": round(wall_s, 2),
        "mean_layer_s": round(float(np.mean([r["encode_s"] for r in all_res])), 2) if all_res else 0.0,
        "allocation": astat,
        "layers": all_res,
    }
    summary_path = args.out_dir / "encode_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ENCODE BVT COMPLETE] {len(all_res)} layers ({codebook}) on {len(gpu_ids)} GPU(s) in "
        f"{wall_s:.1f}s (mean {summary['mean_layer_s']:.1f}s/layer) -> {summary_path}",
        flush=True,
    )

    if args.pack_hf_dir is not None:
        from scripts.pack_hf_bvt_checkpoint import pack_standalone_checkpoint
        pack_res = pack_standalone_checkpoint(
            base_model_dir=args.model_dir,
            bvt_shards_dir=args.out_dir,
            out_dir=args.pack_hf_dir,
            bvt_key_template=layout.bvt_key_template,
            hardlink_pure_shards=bool(args.hardlink_pure_shards),
            allocation_qc_path=qc_path,
        )
        print(f"[PACK HF COMPLETE] Standalone safetensors -> {pack_res['out_dir']} ({pack_res['bvt_shards']} BVT shards)", flush=True)


if __name__ == "__main__":
    main()
