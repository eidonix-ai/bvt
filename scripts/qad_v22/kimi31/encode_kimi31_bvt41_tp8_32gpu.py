#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""32-GPU Dynamic-Queue Step-0 PTQ Encoder for Kimi-K3.1-Pro TP=8 BVT v4.1 (`HYB-E4M3`, frozen `bvt_pair_e4m3_v1` ABI).

Algorithmic & numerical guarantees (verified on SM120 against Kimi-K3.1-Pro `L01..L92` landmine audit):
  1. Frozen `dev/v4` `HYB-E4M3` wire ABI: canonical 8 KiB `P1_8K_D2` LUT (`MUL_0xCB622CEC`, SHA-256 `40a28527...`),
     warp-striped `(N32, K64)` (`tile_layout="hyb_n32k64"`), `sign_xor_mode="hash_msb_d2"`, `sfb=127`,
     `codec_contract="bvt_pair_e4m3_v1"`, `activation="situ"`, `gated="1"`, `clamp_scale="0.0"`,
     Flagship header-driven `rate_s_bits=[11,11,11,10,9,8]` (or `--schedule fast` `[11,11,10,10,9,8]`).
  2. Strict FP64 relative LDLQ Cholesky (`prepare_cholesky_k32_fp64`): normalizes `H_rot / max(tr, 1e-30)` in FP64
     BEFORE adding `lam_rel * I` — ZERO fixed `1e-5` / `1e-6` damping floor! Immune to Kimi-K3.1-Pro's `1,321x`
     `H_fc1` swing (`3.36e-4` L12 .. `4.44e-1` L83) and `249,041x` `H_mid` swing (`6.64e-7` L12 .. `1.65e-1` L89;
     `1.69e-5` on L36 where a fixed `1e-5` floor swamps `H_mid` by 59% and by 1,506% on L12!).
  3. 0-ULP FLARE raw-E4M3 (`sfb=127`) FP16 `row_scales` with `1e-7` floor (NEVER `1e-5`! Protects L01..L04/L24/L36
     near-dead `w1`/`w3` rows down to `9.88e-7`, strictly above `FP16_MIN_SUBNORMAL=5.96e-8`, zero double-rounding!).
     NO `routed_expert_norm` folding (proven mathematically & numerically on L36: `W2` has `0.00%` subnormals with
     `min=7.86e-4 = 12.9x` normal floor, whereas `eps/E[latent_sum^2]=1.38` on L36 destroys RMSNorm under scaling!).
  4. Within-TP8 (`I_tp8 = 384 = 3 * 128`) Free SiTU Permutation (`RR3 snake`) + exact analytical SiTU Output-Fisher
     (`h_per_row=1`) on `W13`.
  5. `EB-MoE` Empirical-Bayes Cold-Expert Hessian Shrinkage:
     - `W1` (`eb_w1_n0=512.0`): per-expert empirical `H1_emp` shrunk toward layer-pooled `H_fc1` in FP64.
     - `W2` (`eb_w2_n0=256.0`): per-expert post-SiTU `H_aq` shrunk toward trace-matched rank-aligned permuted
       layer-pooled `H_mid_pool` in FP64 + Ledoit-Wolf shrinkage (`lw_eta=0.28`) + strictly relative FP64 Cholesky.
  6. Serving-exact `SiTU` + `MXFP8 (bs=32, zero 1e-4 floor)` `beta_fold` (`[0.95, 1.05]`), bit-exact `0.0e+00` circular
     roundtrip check on every active rate per layer, and LPT dynamic NFS work queue across 32 GPUs (2x16-GPU cluster).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from safetensors.torch import save_file

for _p in (
    str(Path(__file__).resolve().parent),
    "/data/kimi31_bvt_hyb_int8",
    "/data/bvt4_ds41_245bpw/scripts",
    "/data/bvt33_pair8k/ptq",
):
    if _p not in sys.path and Path(_p).is_dir():
        sys.path.insert(0, _p)

from bvt4_codec import (
    BVT4_RATE_IDS,
    BVT4_RATE_SPECS,
    CANON_LUT_SHA256,
    K32_PERM_LIST,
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
from reencode_bvt4_student_ridge_32gpu import build_h_rings_per_row

TP_SIZE = 8
I_LOC = I_FULL // TP_SIZE  # 384 = 3 * 128
# Safe raw-E4M3 FP16 floor: ~1.7x FP16_MIN_SUBNORMAL (5.96e-8) -> strictly positive in FP16,
# NEVER corrupts L01..L04/L24/L36 near-dead w1/w3 rows (min=9.88e-7)!
FLARE_RS_MIN = 1.0e-7


def get_s_bits_map(schedule: str = "flagship") -> Dict[int, int]:
    if schedule == "flagship":
        return {r: int(BVT4_RATE_SPECS[r].s_bits_flagship) for r in BVT4_RATE_IDS}
    if schedule == "fast":
        return {r: int(BVT4_RATE_SPECS[r].s_bits_fast) for r in BVT4_RATE_IDS}
    raise ValueError(f"Unknown schedule {schedule!r}; expected 'flagship' or 'fast'")


@torch.no_grad()
def fwht128_f64(x: torch.Tensor) -> torch.Tensor:
    """Exact normalized FWHT-128 in FP64 along the last dimension."""
    orig = x.shape
    assert orig[-1] % 128 == 0
    y = x.contiguous().reshape(-1, orig[-1] // 128, 128).to(torch.float64)
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, 128)
        h <<= 1
    return (y * (128.0 ** -0.5)).reshape(orig)


@torch.no_grad()
def apply_k32_perm_f64(x: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    p = torch.tensor(K32_PERM_LIST, dtype=torch.long, device=x.device)
    if inverse:
        p = torch.argsort(p)
    orig = x.shape
    return x.contiguous().reshape(*orig[:-1], orig[-1] // 32, 32)[..., p].reshape(orig)


@torch.no_grad()
def prepare_cholesky_k32_fp64(
    H_in: torch.Tensor,
    lam_scale: float,
    apply_h128: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Strictly relative FP64 LDLQ Cholesky prep (ZERO fixed 1e-5 / 1e-6 damping floor!).

    Normalizes `H_rot` to unit mean diagonal in FP64 BEFORE damping & Cholesky so LDLQ and
    closed-form row-scale polish are 100% scale-invariant across Kimi-K3.1-Pro's 249,041x H_mid swing.
    """
    dev = H_in.device
    K = int(H_in.shape[0])
    Hf = H_in.to(device=dev, dtype=torch.float64)
    H0 = 0.5 * (Hf + Hf.t())
    H_rot = fwht128_f64(fwht128_f64(H0).t()).t() if apply_h128 else H0
    tr = float(torch.diagonal(H_rot).mean().item())
    tr_safe = max(tr, 1e-30)

    H_unit = H_rot / tr_safe
    lam_rel = max(float(lam_scale), 1e-12)
    eye_k = torch.eye(K, device=dev, dtype=torch.float64)
    H_damped = H_unit + lam_rel * eye_k
    H_k32_f64 = apply_k32_perm_f64(apply_k32_perm_f64(H_damped, inverse=False).t(), inverse=False).t().contiguous()

    L_chol_f64 = None
    for extra_rel in (0.0, 0.02, 0.05, 0.15, 0.50, 1.0):
        try:
            cand = H_k32_f64 if extra_rel == 0.0 else (H_k32_f64 + extra_rel * eye_k)
            L_chol_f64 = torch.linalg.cholesky(cand)
            if extra_rel > 0.0:
                H_k32_f64 = cand
            break
        except torch.linalg.LinAlgError:
            continue
    assert L_chol_f64 is not None, f"FP64 Cholesky failed (K={K}, tr={tr:.3e}, lam_rel={lam_rel:.3e})"

    h_diag_f64 = torch.diagonal(L_chol_f64).clamp(min=1e-12).pow(2)
    h_diag_norm_f32 = (h_diag_f64 / max(float(h_diag_f64.mean().item()), 1e-30)).float()

    n_blk32 = K // 32
    idx_b = torch.arange(n_blk32, device=dev)
    L_diag_blks = L_chol_f64.view(n_blk32, 32, n_blk32, 32)[idx_b, :, idx_b, :].contiguous()
    eye32 = torch.eye(32, device=dev, dtype=torch.float64).unsqueeze(0).expand(n_blk32, 32, 32)
    L_blk_inv_f32 = torch.linalg.solve_triangular(L_diag_blks, eye32, upper=False).float().contiguous()
    h_rings_f32 = torch.stack(
        [pack_hdiag32_k32_to_ring(h_diag_norm_f32[32 * b : 32 * b + 32]) for b in range(n_blk32)], dim=0
    )
    return H_k32_f64.float(), L_chol_f64.float(), h_rings_f32, L_blk_inv_f32, tr


@torch.no_grad()
def prepare_cholesky_k32_fp64_batch(
    H_list: List[torch.Tensor],
    lam_list: List[float],
    apply_h128: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched strictly-relative FP64 Cholesky prep across `G` independent Hessians `[G, K, K]`."""
    G = len(H_list)
    assert G >= 1 and len(lam_list) == G
    H_out, L_out, hr_out, Lbi_out = [], [], [], []
    for h, lam in zip(H_list, lam_list):
        hk, lc, hr, lbi, _ = prepare_cholesky_k32_fp64(h, lam_scale=float(lam), apply_h128=apply_h128)
        H_out.append(hk)
        L_out.append(lc)
        hr_out.append(hr)
        Lbi_out.append(lbi)
    return (
        torch.stack(H_out, dim=0),
        torch.stack(L_out, dim=0),
        torch.stack(hr_out, dim=0),
        torch.stack(Lbi_out, dim=0),
    )


@torch.no_grad()
def _snap_rs_unit_to_flare_fp16(rs_unit_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Snap unit-RMS row_scale directly to the 0-ULP FLARE raw-E4M3 FP16 grid (ZERO double-rounding!).

    Returns `(rs_flare_fp16, rs_unit_exact_f32)` where `rs_unit_exact_f32 = rs_flare_fp16.float() * P1_8K_D2_RMS`.
    """
    rs_flare_fp16 = (rs_unit_f32 * float(P1_8K_D2_INV_RMS)).clamp(min=FLARE_RS_MIN).to(torch.float16)
    rs_unit_exact = (rs_flare_fp16.float() * float(P1_8K_D2_RMS)).clamp(min=FLARE_RS_MIN * float(P1_8K_D2_RMS))
    return rs_flare_fp16, rs_unit_exact


@torch.no_grad()
def encode_hyb_e4m3_multiH_batch(
    W_list: List[torch.Tensor],
    row_w_list: Optional[List[torch.Tensor]],
    rate_id: int,
    s_bits: int,
    *,
    H_norm_G: torch.Tensor,      # [G, K, K] fp32 (unit-trace K32-permuted!)
    L_chol_G: torch.Tensor,      # [G, K, K] fp32
    h_rings_G: torch.Tensor,     # [G, K//32, 128] fp32
    L_blk_inv_G: torch.Tensor,   # [G, K//32, 32, 32] fp32
    group_size: int = 8,
    scale_iters: int = 2,
    mode_halo: int = 0,
    top_k_fallback: int = 8,
    apply_h128: bool = True,
    verify_roundtrip_first: bool = False,
) -> List[Dict[str, Any]]:
    """Multi-Hessian batched HYB-E4M3 LDLQ encoder with FP64 scale polish & 0-ULP FLARE raw-E4M3 FP16 scales."""
    B = len(W_list)
    G = int(H_norm_G.shape[0])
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

    rs_flare_fp16, row_scale = _snap_rs_unit_to_flare_fp16(W_enc.pow(2).mean(dim=1).sqrt())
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
                mode_halo=int(mode_halo), top_k_fallback=int(top_k_fallback), return_v_steps=last_it,
            )
            q_b = unpack_rings_to_blk32_k32(q_r, N_tot)
            Q_best[:, c0:c1] = q_b
            if last_it and v_r is not None:
                v_all[b] = v_r.view(B, N // 32, 8, 64)
            err_b = W_enc[:, c0:c1] - q_b * row_scale[:, None]
            if b > 0:
                acc_res[:, :c0].add_(torch.bmm(err_b.view(G, N_grp, 32), L_chol_G[:, c0:c1, :c0]).reshape(N_tot, c0))

        # Exact closed-form H-optimal row-scale polish in FP64 using unit-trace H_norm_G
        QH = torch.bmm(Q_best.view(G, N_grp, K), H_norm_G).reshape(N_tot, K)
        num = (W_enc * QH).sum(dim=1, dtype=torch.float64)
        den = (Q_best * QH).sum(dim=1, dtype=torch.float64).clamp(min=1e-30)
        rs_opt = (num / den).float()
        # Keep strictly positive even on pathological all-zero rows
        rs_opt = torch.where(rs_opt > 0.0, rs_opt, row_scale)
        rs_flare_fp16, row_scale = _snap_rs_unit_to_flare_fp16(rs_opt)

    W_q0_enc = Q_best * row_scale[:, None]
    W_hat_all = fwht128_torch(apply_k32_perm(W_q0_enc, inverse=True)) if apply_h128 else apply_k32_perm(W_q0_enc, inverse=True)

    outputs: List[Dict[str, Any]] = []
    for bi in range(B):
        codes_sb = pack_v_steps_to_n32k64(v_all[:, bi], int(rate_id), int(s_bits))
        if verify_roundtrip_first and bi == 0:
            q_chk = unpack_n32k64_to_k32(codes_sb, N, K, int(rate_id), int(s_bits))
            rt_err = float((q_chk - Q_best[bi * N : (bi + 1) * N]).abs().max().item())
            assert rt_err == 0.0, f"HYB-E4M3 circular roundtrip FAILED (rate={rate_id}): {rt_err}"
        outputs.append({
            "codes": codes_sb.cpu(),
            "row_scale_flare_fp16": rs_flare_fp16[bi * N : (bi + 1) * N].cpu(),
            "W_hat": W_hat_all[bi * N : (bi + 1) * N],
        })
    return outputs


@torch.no_grad()
def mxfp8_qdq_bs32_exact(x_f32: torch.Tensor) -> torch.Tensor:
    """Exact serving-faithful MXFP8 (bs=32, UE8M0 power-of-2 ceil, E4M3FN) QDQ with ZERO 1e-4 clamp floor!

    Matches FLARE `Bvt33` and `kimi31_butterfly_cuda.cu` (`clamp_min_amax = 0.0f`, safe down to `1e-38`
    for Kimi-K3.1-Pro L12/L24/L36 small post-SiTU activations!).
    """
    orig = x_f32.shape
    assert orig[-1] % 32 == 0
    xb = x_f32.float().reshape(-1, 32)
    bmax = xb.abs().amax(dim=-1)  # [B]
    zero_mask = (bmax == 0.0)
    val = (bmax * (1.0 / 448.0)).clamp(min=1.17549435e-38)
    bits = val.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    man = bits & 0x7FFFFF
    cexp = (exp + (man != 0).to(torch.int32)).clamp(max=254)
    scale = (cexp << 23).view(torch.float32)
    scale_safe = torch.where(zero_mask, torch.ones_like(scale), scale)
    q = (xb / scale_safe[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    deq = torch.where(zero_mask[:, None], torch.zeros_like(q), q * scale_safe[:, None])
    return deq.reshape(orig)


@torch.no_grad()
def serving_kimi31_expert_fwd_mxfp8(
    x: torch.Tensor,
    w13_hats_tp8: List[torch.Tensor],   # 8 x [768, 3584] f32 (in permuted basis)
    w2_hats_tp8: List[torch.Tensor],    # 8 x [3584, 384] f32 (in permuted basis)
) -> torch.Tensor:
    """Serving-exact TP=8 HYB-E4M3 forward: H128 + MXFP8(bs=32) on `x_lat` and per-rank `SiTU(z_g, z_u)`!

    Note: `K32_PERM` permutes strictly within each 32-element block, so block-32 MXFP8 amax and
    elementwise E4M3 quantization commute identically with `K32_PERM`.
    """
    xh = fwht128_torch(x)
    xh_q = mxfp8_qdq_bs32_exact(xh)
    x_q = fwht128_torch(xh_q)

    y_acc = torch.zeros((x.shape[0], H_MOE), device=x.device, dtype=torch.float32)
    for r in range(TP_SIZE):
        z = F.linear(x_q, w13_hats_tp8[r])
        mid = situ_f32(z[:, :I_LOC], z[:, I_LOC:])
        mh = fwht128_torch(mid)
        mh_q = mxfp8_qdq_bs32_exact(mh)
        mid_q = fwht128_torch(mh_q)
        y_acc.add_(F.linear(mid_q, w2_hats_tp8[r]))
    return y_acc


def build_rr3_snake_perm(imp_r: torch.Tensor, snake: bool = True) -> torch.Tensor:
    """Within-TP8 3-block (`384 = 3 x 128`) energy-balanced round-robin snake permutation."""
    desc = torch.argsort(imp_r, descending=True).view(128, 3)
    if snake:
        desc = desc.clone()
        desc[1::2] = desc[1::2].flip(1)
    return desc.t().reshape(-1).contiguous()


def _atomic_save_safetensors(tensors: Dict[str, torch.Tensor], path: Path, metadata: Dict[str, str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{socket.gethostname()}.{os.getpid()}")
    save_file(tensors, str(tmp), metadata=metadata)
    tmp.replace(path)
    return path.stat().st_size


@torch.no_grad()
def encode_kimi31_bvt41_layer_tp8(
    layer_idx: int,
    w1_rates_layer: np.ndarray,
    w2_rates_layer: np.ndarray,
    s_bits_map: Dict[int, int],
    model_dir: Path,
    wmap: Dict[str, str],
    cal_dir: Path,
    val_acts_dir: Path,
    out_sidecar_dir: Path,
    perm_dir: Path,
    device: torch.device,
    *,
    damp_w1: float = 0.03,
    damp_w2: float = 0.05,
    scale_iters: int = 2,
    mode_halo: int = 0,
    top_k_fallback: int = 8,
    eb_w1_n0: float = 512.0,
    eb_w2_n0: float = 256.0,
    lw_eta_w1: float = 0.0,
    lw_eta: float = 0.28,
    use_perm: bool = True,
    snake_perm: bool = True,
    use_hperrow_w1: bool = True,
    use_beta_fold: bool = True,
    expert_chunk: int = 64,
    w1_expert_batch: int = 4,   # 4 experts x 8 TP ranks = 32 matrices/Viterbi launch
    w2_batch_size: int = 16,    # 16 independent W2 matrices/Viterbi launch
) -> Dict[str, Any]:
    t0 = time.perf_counter()

    # Load layer-pooled H_fc1 in FP64 (strictly relative Cholesky!)
    Hd = torch.load(cal_dir / f"H_fc1_L{layer_idx:02d}.pt", map_location="cpu", weights_only=False)
    H_fc1_raw = (Hd["H_fc1"] if isinstance(Hd, dict) else Hd).to(device=device, dtype=torch.float64)
    H_fc1_f64 = 0.5 * (H_fc1_raw + H_fc1_raw.t())
    H1_pool_norm, L1_pool_chol, h1_pool_rings, L1_pool_inv, h1_tr = prepare_cholesky_k32_fp64(
        H_fc1_f64, lam_scale=damp_w1, apply_h128=True
    )

    va_path = val_acts_dir / f"val_acts_L{layer_idx:02d}.pt"
    if not va_path.is_file():
        va_path = cal_dir / f"val_acts_L{layer_idx:02d}.pt"
    va = torch.load(va_path, map_location="cpu", weights_only=False)
    X_all = va["X"].to(device=device, dtype=torch.float32)
    rids = va["route_ids"].to(device=device, dtype=torch.int64)
    rw_all = va["route_weights"].to(device=device, dtype=torch.float32)
    T_val = int(X_all.shape[0])

    flat_e = rids.reshape(-1)
    flat_t = torch.arange(T_val, device=device).repeat_interleave(rids.shape[1])
    flat_w = rw_all.reshape(-1).clamp(min=1e-4)
    order = torch.argsort(flat_e)
    s_e, s_t, s_w = flat_e[order], flat_t[order], flat_w[order]
    cnts = torch.bincount(s_e, minlength=NUM_EXPERTS).cpu().tolist()
    exp_tokens: List[Optional[torch.Tensor]] = [None] * NUM_EXPERTS
    exp_weights: List[Optional[torch.Tensor]] = [None] * NUM_EXPERTS
    cur = 0
    for e in range(NUM_EXPERTS):
        c = cnts[e]
        if c > 0:
            take = min(c, 512)
            exp_tokens[e] = s_t[cur : cur + take]
            exp_weights[e] = s_w[cur : cur + take]
        cur += c
    fallback_idx = torch.linspace(0, T_val - 1, steps=min(256, T_val), dtype=torch.long, device=device)

    def _get_expert_cal(e: int) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        if exp_tokens[e] is not None and exp_tokens[e].numel() >= 32:
            return X_all[exp_tokens[e]], exp_weights[e], True
        if exp_tokens[e] is not None and exp_tokens[e].numel() > 0:
            fb_n = min(128, int(fallback_idx.numel()))
            xe = torch.cat([X_all[exp_tokens[e]], X_all[fallback_idx[:fb_n]]], dim=0)
            we = torch.cat(
                [exp_weights[e], torch.full((fb_n,), float(exp_weights[e].mean().item()) * 0.25, device=device)],
                dim=0,
            )
            return xe, we, True
        xe = X_all[fallback_idx]
        we = torch.ones((xe.shape[0],), device=device, dtype=torch.float32)
        return xe, we, False

    # ------------------------------------------------------------------
    # Phase 0: Streaming Free SiTU RR3-Snake Permutation + Output-Fisher
    #          W13 ring weights + Rank-Aligned Layer-Pooled H_mid_pool (FP64!)
    # ------------------------------------------------------------------
    tp0 = time.perf_counter()
    perm_mid_cpu = torch.empty((TP_SIZE, NUM_EXPERTS, I_LOC), dtype=torch.int16)
    rw13_cpu = torch.ones((TP_SIZE, NUM_EXPERTS, 2 * I_LOC), dtype=torch.float16) if use_hperrow_w1 else None
    H_mid_pool_sum = [torch.zeros((I_LOC, I_LOC), dtype=torch.float64, device=device) for _ in range(TP_SIZE)]
    H_mid_pool_w = [0.0] * TP_SIZE

    for e0 in range(0, NUM_EXPERTS, expert_chunk):
        e1 = min(NUM_EXPERTS, e0 + expert_chunk)
        chunk_eids = list(range(e0, e1))
        w1_blk, w3_blk, w2_blk = load_experts_dequant_f32(model_dir, wmap, layer_idx, chunk_eids, device)
        for ci, e in enumerate(chunk_eids):
            xe, we, has_real = _get_expert_cal(e)
            zg = F.linear(xe, w1_blk[ci])
            zu = F.linear(xe, w3_blk[ci])
            mid_full_raw, d_g, d_u = situ_and_grads_f32(zg, zu)
            col_f = w2_blk[ci].pow(2).sum(dim=0)
            r2 = we.pow(2).clamp(min=1e-12)
            r2_sum = float(r2.sum().item())
            wn = r2 / max(r2_sum, 1e-30)
            imp_g_full = col_f * (d_g.pow(2) * wn[:, None]).sum(dim=0).clamp_min(1e-30)
            imp_u_full = col_f * (d_u.pow(2) * wn[:, None]).sum(dim=0).clamp_min(1e-30)
            imp_mid_full = imp_g_full + imp_u_full
            mid_w = mid_full_raw * we[:, None]

            for tp_r in range(TP_SIZE):
                sl = slice(tp_r * I_LOC, (tp_r + 1) * I_LOC)
                ig_r, iu_r, im_r = imp_g_full[sl], imp_u_full[sl], imp_mid_full[sl]
                if use_perm:
                    pm = build_rr3_snake_perm(im_r, snake=snake_perm)
                    perm_mid_cpu[tp_r, e] = pm.to(torch.int16).cpu()
                    ig_p, iu_p = ig_r[pm], iu_r[pm]
                    mid_r = mid_w[:, sl][:, pm]
                else:
                    perm_mid_cpu[tp_r, e] = torch.arange(I_LOC, dtype=torch.int16)
                    ig_p, iu_p = ig_r, iu_r
                    mid_r = mid_w[:, sl]

                if rw13_cpu is not None:
                    rw = torch.cat([ig_p, iu_p], dim=0).pow(0.5)
                    rw = (rw / rw.median().clamp_min(1e-30)).clamp(0.30, 3.50)
                    rw13_cpu[tp_r, e] = rw.to(torch.float16).cpu()

                if eb_w2_n0 > 0.0 and has_real:
                    md = mid_r.double()
                    H_mid_pool_sum[tp_r].addmm_(md.t(), md)
                    H_mid_pool_w[tp_r] += r2_sum
        del w1_blk, w3_blk, w2_blk

    H_mid_pool_f64: List[torch.Tensor] = []
    for r in range(TP_SIZE):
        hm = H_mid_pool_sum[r] / max(H_mid_pool_w[r], 1e-30)
        H_mid_pool_f64.append(0.5 * (hm + hm.t()))
    del H_mid_pool_sum
    t_perm = time.perf_counter() - tp0

    # ------------------------------------------------------------------
    # Phase A & B: Streaming 64-expert W13 (EB-MoE W1) + W2 (EB-MoE W2 + LW + beta_fold)
    # ------------------------------------------------------------------
    r_w1_codes: List[List[Optional[torch.Tensor]]] = [[None] * NUM_EXPERTS for _ in range(TP_SIZE)]
    r_w2_codes: List[List[Optional[torch.Tensor]]] = [[None] * NUM_EXPERTS for _ in range(TP_SIZE)]
    r_w1_scales = [torch.empty((NUM_EXPERTS, 2 * I_LOC), dtype=torch.float16) for _ in range(TP_SIZE)]
    r_w2_scales = [torch.empty((NUM_EXPERTS, H_MOE), dtype=torch.float16) for _ in range(TP_SIZE)]

    w1_wnse_num = w1_wnse_den = w2_wnse_num = w2_wnse_den = 0.0
    t_load = t_w1 = t_w2 = t_beta = 0.0
    rt_checked_w1_rates: set[int] = set()
    rt_checked_w2_rates: set[int] = set()
    beta_vals: List[float] = []
    eye_h_f64 = torch.eye(H_MOE, dtype=torch.float64, device=device) if lw_eta_w1 > 0.0 else None
    eye_i_f64 = torch.eye(I_LOC, dtype=torch.float64, device=device)

    for e0 in range(0, NUM_EXPERTS, expert_chunk):
        e1 = min(NUM_EXPERTS, e0 + expert_chunk)
        chunk_eids = list(range(e0, e1))

        tl0 = time.perf_counter()
        w1_blk, w3_blk, w2_blk = load_experts_dequant_f32(model_dir, wmap, layer_idx, chunk_eids, device)
        t_load += time.perf_counter() - tl0

        cal_cache: List[Tuple[torch.Tensor, torch.Tensor, bool]] = [_get_expert_cal(e) for e in chunk_eids]

        # ---- Phase A: W13 encoding (EB-MoE W1 N0=512 or shared H_fc1) ----
        tw1_0 = time.perf_counter()
        w1_hat_chunk: Dict[Tuple[int, int], torch.Tensor] = {}
        by_rate_w1: Dict[int, List[Tuple[int, int]]] = {}
        for ci, e in enumerate(chunk_eids):
            by_rate_w1.setdefault(int(w1_rates_layer[e]), []).append((ci, e))

        for rid1, exps in by_rate_w1.items():
            sb1 = int(s_bits_map[rid1])
            for start in range(0, len(exps), w1_expert_batch):
                sub_e = exps[start : start + w1_expert_batch]
                W_b: List[torch.Tensor] = []
                rw_b: List[torch.Tensor] = []
                if eb_w1_n0 <= 0.0:
                    # Shared layer H_fc1 -> 1 Hessian group of size len(sub_e) * TP_SIZE
                    for ci, e in sub_e:
                        for tp_r in range(TP_SIZE):
                            sl = slice(tp_r * I_LOC, (tp_r + 1) * I_LOC)
                            pm = perm_mid_cpu[tp_r, e].to(device=device, dtype=torch.long)
                            w1_r = w1_blk[ci][sl][pm] if use_perm else w1_blk[ci][sl]
                            w3_r = w3_blk[ci][sl][pm] if use_perm else w3_blk[ci][sl]
                            W_b.append(torch.cat([w1_r, w3_r], dim=0).contiguous())
                            if rw13_cpu is not None:
                                rw_b.append(rw13_cpu[tp_r, e].to(device=device, dtype=torch.float32))
                    need_rt = rid1 not in rt_checked_w1_rates
                    encs = encode_hyb_e4m3_multiH_batch(
                        W_b, rw_b if rw_b else None, rid1, sb1,
                        H_norm_G=H1_pool_norm.unsqueeze(0), L_chol_G=L1_pool_chol.unsqueeze(0),
                        h_rings_G=h1_pool_rings.unsqueeze(0), L_blk_inv_G=L1_pool_inv.unsqueeze(0),
                        group_size=len(sub_e) * TP_SIZE, scale_iters=scale_iters,
                        mode_halo=mode_halo, top_k_fallback=top_k_fallback,
                        apply_h128=True, verify_roundtrip_first=need_rt,
                    )
                else:
                    # Per-expert EB-MoE W1 shrinkage (each expert's 8 TP ranks share one H1_eb -> group_size=8!)
                    H_eb_list: List[torch.Tensor] = []
                    lam_eb_list: List[float] = []
                    for ci, e in sub_e:
                        xe, we, has_real = cal_cache[ci]
                        if has_real and xe.shape[0] >= 32:
                            r2 = we.pow(2).clamp(min=1e-12)
                            r2_sum = float(r2.sum().item())
                            r4_sum = float((r2 * r2).sum().item())
                            n_eff_emp = (r2_sum * r2_sum) / max(r4_sum, 1e-30)
                            xw = (xe * we[:, None]).double()
                            H1_emp = (xw.t() @ xw) / max(r2_sum, 1e-30)
                            w_eb1 = n_eff_emp / (n_eff_emp + float(eb_w1_n0))
                            H1_eb = w_eb1 * H1_emp + (1.0 - w_eb1) * H_fc1_f64
                            H1_eb = 0.5 * (H1_eb + H1_eb.t())
                            tr_eb1 = float(H1_eb.diagonal().mean().item())
                            if lw_eta_w1 > 0.0 and eye_h_f64 is not None:
                                H1_eb = (1.0 - float(lw_eta_w1)) * H1_eb + float(lw_eta_w1) * tr_eb1 * eye_h_f64
                            H1_unit = (H1_eb / max(tr_eb1, 1e-30)).float()
                            lam1, _ = compute_eff_rank_adaptive_damp(
                                H1_unit, damp_w1, n_eff=n_eff_emp + float(eb_w1_n0), dim=H_MOE
                            )
                            H_eb_list.append(H1_eb)
                            lam_eb_list.append(float(lam1))
                        else:
                            H_eb_list.append(H_fc1_f64)
                            lam_eb_list.append(float(damp_w1))

                        for tp_r in range(TP_SIZE):
                            sl = slice(tp_r * I_LOC, (tp_r + 1) * I_LOC)
                            pm = perm_mid_cpu[tp_r, e].to(device=device, dtype=torch.long)
                            w1_r = w1_blk[ci][sl][pm] if use_perm else w1_blk[ci][sl]
                            w3_r = w3_blk[ci][sl][pm] if use_perm else w3_blk[ci][sl]
                            W_b.append(torch.cat([w1_r, w3_r], dim=0).contiguous())
                            if rw13_cpu is not None:
                                rw_b.append(rw13_cpu[tp_r, e].to(device=device, dtype=torch.float32))

                    H1_n_G, L1_c_G, hr1_G, Lbi1_G = prepare_cholesky_k32_fp64_batch(
                        H_eb_list, lam_eb_list, apply_h128=True
                    )
                    need_rt = rid1 not in rt_checked_w1_rates
                    encs = encode_hyb_e4m3_multiH_batch(
                        W_b, rw_b if rw_b else None, rid1, sb1,
                        H_norm_G=H1_n_G, L_chol_G=L1_c_G, h_rings_G=hr1_G, L_blk_inv_G=Lbi1_G,
                        group_size=TP_SIZE, scale_iters=scale_iters,
                        mode_halo=mode_halo, top_k_fallback=top_k_fallback,
                        apply_h128=True, verify_roundtrip_first=need_rt,
                    )
                    del H_eb_list, H1_n_G, L1_c_G, hr1_G, Lbi1_G

                if need_rt:
                    rt_checked_w1_rates.add(rid1)
                for gi, (ci, e) in enumerate(sub_e):
                    for tp_r in range(TP_SIZE):
                        bi = gi * TP_SIZE + tp_r
                        w_orig = W_b[bi]
                        enc = encs[bi]
                        r_w1_codes[tp_r][e] = enc["codes"]
                        r_w1_scales[tp_r][e] = enc["row_scale_flare_fp16"]
                        w_hat = enc["W_hat"]
                        w1_wnse_num += float((w_hat - w_orig).pow(2).sum(dtype=torch.float64).item())
                        w1_wnse_den += float(w_orig.pow(2).sum(dtype=torch.float64).item())
                        w1_hat_chunk[(ci, tp_r)] = w_hat.to(torch.bfloat16)
                del W_b, rw_b, encs
        t_w1 += time.perf_counter() - tw1_0

        # ---- Phase B: W2 encoding (EB-MoE W2 N0=256 + LW eta=0.28 + strictly relative FP64 Cholesky) ----
        tw2_0 = time.perf_counter()
        w2_hat_chunk: Dict[Tuple[int, int], torch.Tensor] = {}
        by_rate_w2: Dict[int, List[Tuple[int, int, int]]] = {}
        for ci, e in enumerate(chunk_eids):
            rid2 = int(w2_rates_layer[e])
            for tp_r in range(TP_SIZE):
                by_rate_w2.setdefault(rid2, []).append((ci, e, tp_r))

        for rid2, items in by_rate_w2.items():
            sb2 = int(s_bits_map[rid2])
            for start in range(0, len(items), w2_batch_size):
                sub = items[start : start + w2_batch_size]
                W2_b: List[torch.Tensor] = []
                H2_list: List[torch.Tensor] = []
                lam2_list: List[float] = []
                for ci, e, tp_r in sub:
                    sl = slice(tp_r * I_LOC, (tp_r + 1) * I_LOC)
                    pm = perm_mid_cpu[tp_r, e].to(device=device, dtype=torch.long)
                    w2_r = w2_blk[ci][:, sl][:, pm].contiguous() if use_perm else w2_blk[ci][:, sl].contiguous()
                    xe, we, has_real = cal_cache[ci]
                    r2 = we.pow(2).clamp(min=1e-12)
                    r2_sum = float(r2.sum().item())
                    r4_sum = float((r2 * r2).sum().item())
                    n_eff_emp = (r2_sum * r2_sum) / max(r4_sum, 1e-30)
                    inv_r2 = 1.0 / max(r2_sum, 1e-30)

                    w1_hat = w1_hat_chunk[(ci, tp_r)].float()
                    zq = F.linear(xe, w1_hat)
                    A_q_r = (situ_f32(zq[:, :I_LOC], zq[:, I_LOC:]) * we[:, None]).double()
                    H_aq = torch.matmul(A_q_r.t(), A_q_r) * inv_r2
                    H_aq = 0.5 * (H_aq + H_aq.t())

                    if eb_w2_n0 > 0.0 and H_mid_pool_w[tp_r] > 0.0:
                        tr_emp = float(H_aq.diagonal().mean().item())
                        tr_pl = float(H_mid_pool_f64[tp_r].diagonal().mean().item())
                        scale_pl = (tr_emp / tr_pl) if (tr_emp > 1e-30 and tr_pl > 1e-30) else 1.0
                        w_eb2 = n_eff_emp / (n_eff_emp + float(eb_w2_n0))
                        H_w2 = w_eb2 * H_aq + (1.0 - w_eb2) * (H_mid_pool_f64[tp_r] * scale_pl)
                        n_eff_w2 = n_eff_emp + float(eb_w2_n0)
                    else:
                        H_w2 = H_aq
                        n_eff_w2 = n_eff_emp

                    H_w2 = 0.5 * (H_w2 + H_w2.t())
                    tr_w2 = float(H_w2.diagonal().mean().item())
                    if lw_eta > 0.0:
                        H_w2 = (1.0 - float(lw_eta)) * H_w2 + float(lw_eta) * tr_w2 * eye_i_f64

                    # Normalize before eff-rank check -> immune to 1e-7 H_mid scale on L12/L24/L36/L48!
                    H_w2_unit = (H_w2 / max(tr_w2, 1e-30)).float()
                    lam2, _ = compute_eff_rank_adaptive_damp(H_w2_unit, damp_w2, n_eff=n_eff_w2, dim=I_LOC)
                    W2_b.append(w2_r)
                    H2_list.append(H_w2)
                    lam2_list.append(float(lam2))

                H2_n_G, L2_c_G, hr2_G, Lbi2_G = prepare_cholesky_k32_fp64_batch(
                    H2_list, lam2_list, apply_h128=True
                )
                need_rt = rid2 not in rt_checked_w2_rates
                encs2 = encode_hyb_e4m3_multiH_batch(
                    W2_b, None, rid2, sb2,
                    H_norm_G=H2_n_G, L_chol_G=L2_c_G, h_rings_G=hr2_G, L_blk_inv_G=Lbi2_G,
                    group_size=1, scale_iters=scale_iters,
                    mode_halo=mode_halo, top_k_fallback=top_k_fallback,
                    apply_h128=True, verify_roundtrip_first=need_rt,
                )
                if need_rt:
                    rt_checked_w2_rates.add(rid2)
                for (ci, e, tp_r), w2_orig, enc2 in zip(sub, W2_b, encs2):
                    r_w2_codes[tp_r][e] = enc2["codes"]
                    r_w2_scales[tp_r][e] = enc2["row_scale_flare_fp16"]
                    w2_hat = enc2["W_hat"]
                    w2_wnse_num += float((w2_hat - w2_orig).pow(2).sum(dtype=torch.float64).item())
                    w2_wnse_den += float(w2_orig.pow(2).sum(dtype=torch.float64).item())
                    if use_beta_fold:
                        w2_hat_chunk[(ci, tp_r)] = w2_hat.to(torch.bfloat16)
                del W2_b, H2_list, H2_n_G, L2_c_G, hr2_G, Lbi2_G, encs2
        t_w2 += time.perf_counter() - tw2_0

        # ---- Phase C: Serving-exact SiTU + MXFP8(bs=32) beta_fold ----
        if use_beta_fold:
            tb0 = time.perf_counter()
            for ci, e in enumerate(chunk_eids):
                xe, we, has_real = cal_cache[ci]
                if not has_real:
                    continue
                r2 = we.pow(2).clamp(min=1e-12)
                y_ref = F.linear(situ_f32(F.linear(xe, w1_blk[ci]), F.linear(xe, w3_blk[ci])), w2_blk[ci])
                w13_h = [w1_hat_chunk[(ci, r)].float() for r in range(TP_SIZE)]
                w2_h = [w2_hat_chunk[(ci, r)].float() for r in range(TP_SIZE)]
                y_hat = serving_kimi31_expert_fwd_mxfp8(xe, w13_h, w2_h)
                num_b = float(((y_ref.double() * y_hat.double()).sum(dim=1) * r2.double()).sum().item())
                den_b = float(((y_hat.double() * y_hat.double()).sum(dim=1) * r2.double()).sum().item())
                beta_e = min(max(num_b / max(den_b, 1e-30), 0.95), 1.05)
                beta_vals.append(beta_e)
                for tp_r in range(TP_SIZE):
                    r_w2_scales[tp_r][e] = (r_w2_scales[tp_r][e].float() * beta_e).clamp(min=FLARE_RS_MIN).to(torch.float16)
            t_beta += time.perf_counter() - tb0

        del w1_blk, w3_blk, w2_blk, w1_hat_chunk, w2_hat_chunk, cal_cache
        torch.cuda.empty_cache()

    # Save exact TP=8 permutation table
    perm_dir.mkdir(parents=True, exist_ok=True)
    tmp_p = perm_dir / f"perm_layer_{layer_idx:03d}.pt.tmp.{socket.gethostname()}.{os.getpid()}"
    torch.save({"layer": layer_idx, "tp_size": TP_SIZE, "perm_mid": perm_mid_cpu}, tmp_p)
    tmp_p.replace(perm_dir / f"perm_layer_{layer_idx:03d}.pt")

    # Save TP=8 FLARE-exact raw-E4M3 sidecars (`layer-{l:03d}-rank-{0..7}.safetensors`)
    tot_sidecar_bytes = 0
    lut_u16_t = torch.from_numpy(P1_8K_D2_U16.copy())
    rate_ids_str = ",".join(str(r) for r in BVT4_RATE_IDS)
    rate_kstep_str = ",".join(str(BVT4_RATE_SPECS[r].k_step) for r in BVT4_RATE_IDS)
    rate_sbits_str = ",".join(str(s_bits_map[r]) for r in BVT4_RATE_IDS)
    lut_json = json.dumps({
        "name": "P1_8K_D2",
        "perm_name": "MUL_0xCB622CEC",
        "tensor_name": "pair8k_lut_u16",
        "dtype": "e4m3x2",
        "alphabet": "e4m3",
        "lut_entries": 4096,
        "num_luts": 1,
        "sign_xor_mode": "hash_msb_d2",
        "rms": round(float(P1_8K_D2_RMS), 6),
        "sha256": P1_8K_D2_SHA256,
    }, sort_keys=True)

    for tp_r in range(TP_SIZE):
        w1_offs, w2_offs = [], []
        c1 = c2 = 0
        for e in range(NUM_EXPERTS):
            b1, b2 = r_w1_codes[tp_r][e], r_w2_codes[tp_r][e]
            assert b1 is not None and b2 is not None
            assert b1.numel() % 128 == 0 and b2.numel() % 128 == 0
            w1_offs.append(c1); c1 += b1.numel()
            w2_offs.append(c2); c2 += b2.numel()
        assert torch.isfinite(r_w1_scales[tp_r].float()).all() and (r_w1_scales[tp_r].float() > 0).all()
        assert torch.isfinite(r_w2_scales[tp_r].float()).all() and (r_w2_scales[tp_r].float() > 0).all()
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
            "lut_plane1_rms": f"{P1_8K_D2_RMS:.8f}",
            "lut": lut_json,
            "rate_ids": rate_ids_str,
            "rate_k_step": rate_kstep_str,
            "rate_s_bits": rate_sbits_str,
            "apply_h128_in": "1",
            "apply_h128_mid": "1",
            "fuse_w2_h512": "0",
            "w2_output_h512_fused": "0",
            "situ_perm": ("within_tp8_rr3_snake" if snake_perm else "within_tp8_rr3") if use_perm else "none",
            "eb_moe_w1_n0": str(eb_w1_n0),
            "eb_moe_w2_n0": str(eb_w2_n0),
            "ledoit_wolf_eta_w1": str(lw_eta_w1),
            "ledoit_wolf_eta": str(lw_eta),
            "h_per_row_w1": "1" if use_hperrow_w1 else "0",
            "beta_fold": "1" if use_beta_fold else "0",
            "num_experts": str(NUM_EXPERTS),
            "hidden_in": str(H_MOE),
            "hidden_size": str(H_MOE),
            "intermediate": str(I_LOC),
            "local_intermediate_size": str(I_LOC),
            "tp_size": str(TP_SIZE),
            "rank": str(tp_r),
            "layer": str(layer_idx),
        }
        sp = out_sidecar_dir / f"layer-{layer_idx:03d}-rank-{tp_r}.safetensors"
        tot_sidecar_bytes += _atomic_save_safetensors(tensors, sp, meta)

    dt = time.perf_counter() - t0
    rec = {
        "layer": int(layer_idx),
        "host": socket.gethostname(),
        "gpu": int(device.index),
        "codec_contract": "bvt_pair_e4m3_v1",
        "w1_wnse": round(w1_wnse_num / max(w1_wnse_den, 1e-12), 6),
        "w2_wnse": round(w2_wnse_num / max(w2_wnse_den, 1e-12), 6),
        "beta_mean": round(float(np.mean(beta_vals)), 5) if beta_vals else 1.0,
        "min_rs_flare_w1": float(min(s.min().item() for s in r_w1_scales)),
        "min_rs_flare_w2": float(min(s.min().item() for s in r_w2_scales)),
        "sidecar_mb": round(tot_sidecar_bytes / (1024**2), 2),
        "h1_trace_mean": h1_tr,
        "load_s": round(t_load, 1),
        "perm_s": round(t_perm, 1),
        "w1_s": round(t_w1, 1),
        "w2_s": round(t_w2, 1),
        "beta_s": round(t_beta, 1),
        "total_s": round(dt, 1),
        "roundtrip_max_err": 0.0,
        "rt_rates_w1": sorted(rt_checked_w1_rates),
        "rt_rates_w2": sorted(rt_checked_w2_rates),
    }
    mpath = out_sidecar_dir / f"metrics-layer-{layer_idx:03d}.json"
    tmp_m = mpath.with_suffix(f".json.tmp.{socket.gethostname()}.{os.getpid()}")
    tmp_m.write_text(json.dumps(rec, indent=2) + "\n")
    tmp_m.replace(mpath)
    print(
        f"[Kimi31-BVT4.1-TP8 L{layer_idx:02d} {socket.gethostname()}:GPU{device.index}] {dt:.1f}s "
        f"(load {t_load:.1f}s, perm {t_perm:.1f}s, w1 {t_w1:.1f}s, w2 {t_w2:.1f}s, beta {t_beta:.1f}s) | "
        f"w1_wnse={rec['w1_wnse']:.5f} w2_wnse={rec['w2_wnse']:.5f} beta={rec['beta_mean']:.4f} | "
        f"min_rs_fl=({rec['min_rs_flare_w1']:.2e},{rec['min_rs_flare_w2']:.2e}) | rt=0.0 | {rec['sidecar_mb']:.1f} MB",
        flush=True,
    )
    del r_w1_codes, r_w2_codes, r_w1_scales, r_w2_scales, perm_mid_cpu, rw13_cpu, X_all, rids, rw_all
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def _layer_done(out_sidecar_dir: Path, perm_dir: Path, l: int) -> bool:
    return (
        (out_sidecar_dir / f"metrics-layer-{l:03d}.json").is_file()
        and (perm_dir / f"perm_layer_{l:03d}.pt").is_file()
        and all((out_sidecar_dir / f"layer-{l:03d}-rank-{r}.safetensors").is_file() for r in range(TP_SIZE))
    )


def _worker_dynamic(local_gpu: int, ordered_layers: List[int], alloc: Dict[str, Any], args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    torch.cuda.set_device(local_gpu)
    device = torch.device(f"cuda:{local_gpu}")
    wmap = load_weight_map(args.model_dir)
    w1_all = np.array(alloc["w1_rates"], dtype=np.uint8)
    w2_all = np.array(alloc["w2_rates"], dtype=np.uint8)
    s_bits_map = get_s_bits_map(args.schedule)
    perm_dir = args.out_sidecar_dir.parent / "perms_tp8_bvt41"
    claim_dir = args.out_sidecar_dir / ".claims"
    claim_dir.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname()

    for l in ordered_layers:
        if args.resume and _layer_done(args.out_sidecar_dir, perm_dir, l):
            continue
        lock_p = claim_dir / f"L{l:03d}.lock"
        try:
            os.mkdir(lock_p)
        except FileExistsError:
            continue
        try:
            (lock_p / "owner.txt").write_text(f"{host}:gpu{local_gpu}:pid{os.getpid()}:{time.time():.0f}\n")
        except Exception:
            pass
        try:
            if args.resume and _layer_done(args.out_sidecar_dir, perm_dir, l):
                continue
            encode_kimi31_bvt41_layer_tp8(
                layer_idx=l,
                w1_rates_layer=w1_all[l - 1],
                w2_rates_layer=w2_all[l - 1],
                s_bits_map=s_bits_map,
                model_dir=args.model_dir,
                wmap=wmap,
                cal_dir=args.cal_dir,
                val_acts_dir=args.val_acts_dir,
                out_sidecar_dir=args.out_sidecar_dir,
                perm_dir=perm_dir,
                device=device,
                damp_w1=args.damp_w1,
                damp_w2=args.damp_w2,
                scale_iters=args.scale_iters,
                mode_halo=args.mode_halo,
                top_k_fallback=args.top_k_fallback,
                eb_w1_n0=args.eb_w1_n0,
                eb_w2_n0=args.eb_w2_n0,
                lw_eta_w1=args.lw_eta_w1,
                lw_eta=args.lw_eta,
                use_perm=(not args.no_perm),
                snake_perm=(not args.no_snake_perm),
                use_hperrow_w1=(not args.no_hperrow_w1),
                use_beta_fold=(not args.no_beta_fold),
                expert_chunk=args.expert_chunk,
                w1_expert_batch=args.w1_expert_batch,
                w2_batch_size=args.w2_batch_size,
            )
        except Exception:
            try:
                for ch in lock_p.iterdir():
                    ch.unlink(missing_ok=True)
                lock_p.rmdir()
            except Exception:
                pass
            raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--cal-dir", type=Path, default=Path("/data/kimi31_bvt_hyb_int8/phase0_cal"))
    ap.add_argument("--val-acts-dir", type=Path, default=Path("/data/kimi31_bvt_hyb_int8/phase0_val_acts_all92"))
    ap.add_argument("--alloc-json", type=Path, default=Path("/data/kimi31_bvt_hyb_int8/alloc_kimi31_tp8_190bpw_ushape.json"))
    ap.add_argument("--out-sidecar-dir", type=Path, default=Path("/data/kimi31_bvt41_hyb_e4m3/sidecars_tp8_190bpw"))
    ap.add_argument("--schedule", choices=("flagship", "fast"), default="flagship")
    ap.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15")
    ap.add_argument("--layers", type=str, default="")
    ap.add_argument("--damp-w1", type=float, default=0.03)
    ap.add_argument("--damp-w2", type=float, default=0.05)
    ap.add_argument("--scale-iters", type=int, default=2)
    ap.add_argument("--mode-halo", type=int, default=0)
    ap.add_argument("--top-k-fallback", type=int, default=8)
    ap.add_argument("--eb-w1-n0", type=float, default=512.0)
    ap.add_argument("--eb-w2-n0", type=float, default=256.0)
    ap.add_argument("--lw-eta-w1", type=float, default=0.0)
    ap.add_argument("--lw-eta", type=float, default=0.28)
    ap.add_argument("--no-perm", action="store_true")
    ap.add_argument("--no-snake-perm", action="store_true")
    ap.add_argument("--no-hperrow-w1", action="store_true")
    ap.add_argument("--no-beta-fold", action="store_true")
    ap.add_argument("--expert-chunk", type=int, default=64)
    ap.add_argument("--w1-expert-batch", type=int, default=4)
    ap.add_argument("--w2-batch-size", type=int, default=16)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--clear-claims", action="store_true")
    args = ap.parse_args()

    alloc = json.loads(args.alloc_json.read_text())
    args.out_sidecar_dir.mkdir(parents=True, exist_ok=True)
    claim_dir = args.out_sidecar_dir / ".claims"
    if args.clear_claims and claim_dir.is_dir():
        shutil.rmtree(claim_dir, ignore_errors=True)
    claim_dir.mkdir(parents=True, exist_ok=True)

    if args.layers:
        ordered_layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    else:
        layer_bpw = alloc["layer_bpw"]
        ordered_layers = sorted(range(1, 93), key=lambda l: float(layer_bpw[f"L{l:02d}"]), reverse=True)

    gpu_list = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if len(gpu_list) == 1:
        _worker_dynamic(gpu_list[0], ordered_layers, alloc, args)
        return

    mp.set_start_method("spawn", force=True)
    procs = []
    for lg in gpu_list:
        p = mp.Process(target=_worker_dynamic, args=(lg, ordered_layers, alloc, args))
        p.start()
        procs.append((lg, p))
        time.sleep(0.15)

    failed = []
    for lg, p in procs:
        p.join()
        if p.exitcode != 0:
            failed.append((lg, p.exitcode))
    if failed:
        raise RuntimeError(f"Host {socket.gethostname()} encoder workers failed: {failed}")
    print(f"=== {socket.gethostname()} COMPLETE ({len(procs)} GPUs finished cleanly!) ===", flush=True)


if __name__ == "__main__":
    main()
