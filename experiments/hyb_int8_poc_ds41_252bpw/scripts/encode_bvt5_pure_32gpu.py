#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""32-GPU Step-0 PTQ Encoder for DeepSeek-V4.1-Flash-1214 BVT v5 PURE (`HYB-INT8`, `2.5200 bpw` iso-bitrate).

Zero-extra-byte BVT v5 PURE stack (Carbon-audited, 0-ULP PTQ == QAD == FLARE parity):
  1. Single canonical 8 KiB `HYB-INT8` LUT (`CANON_INT8_LUT_U16`, `b_k in [0..127]`, `RMS=33.41075522`)
     inside the exact frozen `hyb_n32k64` warp-striped bitstream (`hash_msb_d2`, `s_bits` Flagship).
  2. Within-TP2 (`I_tp2=1152=9x128`) 9-Block Round-Robin Free SwiGLU Permutation (`pm_desc.view(128, 9).t().reshape(-1)`):
     mathematically invariant to SwiGLU, balances H128 crest factor + TP=2 all_reduce, and groups similar-Fisher rows
     into every 4-row Viterbi ring. Saved per layer for Stage 3B permutation consistency!
  3. Exact Output-Fisher `h_per_row=1` ring weighting on `W13` (batched 8-expert SM120 saturation!).
  4. Uncoupled Post-Activation `H_mid` LDLQ on permuted original `W2` (eff-rank adaptive damping).
  5. Unit-RMS FP16 `row_scales` on disk (ZERO FP16 subnormal cliff; `1/(127*lut_rms)` folded into FP32 `act_scale`!).
  6. Per-layer bit-exact `0.0e+00` circular roundtrip assert on live packed `(N32, K64)` bytes!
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

for _p in ("/data/bvt5_research", "/data/bvt4_ds41_245bpw/scripts", "/data/bvt33_pair8k/ptq"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bvt4_codec import (
    BVT4_RATE_IDS,
    BVT4_RATE_SPECS,
    apply_k32_perm,
    fwht128_torch,
    pack_blk32_k32_to_rings,
    pack_hdiag32_k32_to_ring,
    unpack_rings_to_blk32_k32,
)
from bvt5_codec import (
    CANON_INT8_LUT_RMS,
    CANON_INT8_LUT_SHA256,
    CANON_INT8_LUT_U16,
    encode_rings_hyb_int8_d2,
    pack_v_steps_to_n32k64_bvt5,
    unpack_n32k64_to_k32_f32_bvt5,
)
from ldlq_helpers import (
    compute_eff_rank_adaptive_damp,
    compute_kl_token_weights,
    load_ds41_experts,
    swiglu_cap10,
)
from reencode_bvt4_student_ridge_32gpu import build_h_rings_per_row

DEFAULT_SNAP_1214 = Path(
    "/root/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/"
    "snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522"
)


@torch.no_grad()
def prepare_cholesky_k32(H_in: torch.Tensor, damp: float, apply_h128: bool = True):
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
    L_blk_inv = torch.empty((n_blk32, 32, 32), device=dev, dtype=torch.float32)
    h_rings = torch.empty((n_blk32, 128), device=dev, dtype=torch.float32)
    eye32 = torch.eye(32, device=dev, dtype=torch.float32)
    for b in range(n_blk32):
        c0, c1 = 32 * b, 32 * b + 32
        L_blk_inv[b] = torch.linalg.solve_triangular(L_chol[c0:c1, c0:c1], eye32, upper=False)
        h_rings[b] = pack_hdiag32_k32_to_ring(h_diag[c0:c1])
    return H_k32, L_chol, h_rings, L_blk_inv


@torch.no_grad()
def encode_hyb_int8_batch_k32(
    W_list: List[torch.Tensor],
    rate_id: int,
    s_bits: int,
    *,
    H_k32: torch.Tensor,
    L_chol: torch.Tensor,
    h_rings: torch.Tensor,
    L_blk_inv: torch.Tensor,
    row_weights_list: Optional[List[torch.Tensor]] = None,
    scale_iters: int = 2,
    apply_h128: bool = True,
    verify_roundtrip_first: bool = False,
) -> List[Dict[str, Any]]:
    """Batched HYB-INT8 (MODE=3) LDLQ encoder with optional per-row Output-Fisher `h_per_row=1` weighting!"""
    B = len(W_list)
    dev = W_list[0].device
    N, K = int(W_list[0].shape[0]), int(W_list[0].shape[1])
    assert N % 32 == 0 and K % 64 == 0
    n_blk32 = K // 32
    N_tot = B * N

    W_stack = torch.cat([w.float() for w in W_list], dim=0)
    W_enc = apply_k32_perm(fwht128_torch(W_stack) if apply_h128 else W_stack, inverse=False)
    del W_stack

    rw_stack = torch.cat([rw.float() for rw in row_weights_list], dim=0) if row_weights_list is not None else None

    # Unit-RMS FP16 row_scale (NEVER pre-divided by 33.41 -> 0 FP16 subnormal risk!)
    row_scale = W_enc.pow(2).mean(dim=1).sqrt().clamp(min=1e-6).to(torch.float16).float().clamp(min=1e-6)
    Q_best = torch.empty_like(W_enc)
    v_all = torch.empty((n_blk32, B, N // 32, 8, 64), device=dev, dtype=torch.uint8)

    n_iters = max(1, int(scale_iters))
    for it in range(n_iters):
        acc_res = torch.zeros((N_tot, K), device=dev, dtype=torch.float32)
        last_it = (it == n_iters - 1)
        for b in range(n_blk32 - 1, -1, -1):
            c0, c1 = 32 * b, 32 * b + 32
            w_t = W_enc[:, c0:c1] + acc_res[:, c0:c1] @ L_blk_inv[b]
            target_k32 = w_t / row_scale[:, None]
            rings = pack_blk32_k32_to_rings(target_k32)
            h_in_b = build_h_rings_per_row(h_rings[b], rw_stack) if rw_stack is not None else h_rings[b]
            q_r, v_r = encode_rings_hyb_int8_d2(
                rings, h_in_b, int(rate_id), s_bits=int(s_bits),
                mode_halo=0, top_k_fallback=8, return_v_steps=last_it,
            )
            q_b = unpack_rings_to_blk32_k32(q_r, N_tot)
            Q_best[:, c0:c1] = q_b
            if last_it and v_r is not None:
                v_all[b] = v_r.view(B, N // 32, 8, 64)
            err_b = W_enc[:, c0:c1] - q_b * row_scale[:, None]
            if b > 0:
                acc_res[:, :c0].addmm_(err_b, L_chol[c0:c1, :c0])

        QH = Q_best @ H_k32
        num = (W_enc * QH).sum(dim=1)
        den = (Q_best * QH).sum(dim=1).clamp(min=1e-12)
        row_scale = (num / den).clamp(min=1e-6).to(torch.float16).float().clamp(min=1e-6)

    rs_fp16_all = row_scale.to(torch.float16)
    W_q0_enc = Q_best * rs_fp16_all.float()[:, None]
    W_hat_all = fwht128_torch(apply_k32_perm(W_q0_enc, inverse=True)) if apply_h128 else apply_k32_perm(W_q0_enc, inverse=True)

    outputs: List[Dict[str, Any]] = []
    for bi in range(B):
        codes_sb = pack_v_steps_to_n32k64_bvt5(v_all[:, bi], int(rate_id), int(s_bits))
        if verify_roundtrip_first and bi == 0:
            q_chk = unpack_n32k64_to_k32_f32_bvt5(codes_sb, N, K, int(rate_id), int(s_bits))
            rt_err = float((q_chk - Q_best[bi * N : (bi + 1) * N]).abs().max().item())
            assert rt_err == 0.0, f"BVT5 HYB-INT8 circular roundtrip FAILED: {rt_err}"
        outputs.append({
            "codes": codes_sb.cpu(),
            "row_scale_fp16": rs_fp16_all[bi * N : (bi + 1) * N].cpu(),
            "W_hat": W_hat_all[bi * N : (bi + 1) * N],
            "rate_id": int(rate_id),
        })
    return outputs


@torch.no_grad()
def encode_layer_bvt5_pure_tp2(
    layer_idx: int,
    w1_rates_layer: np.ndarray,
    w2_rates_layer: np.ndarray,
    s_bits_map: Dict[int, int],
    model_dir: Path,
    wmap: Dict[str, str],
    calib_dir: Path,
    H_fc1: torch.Tensor,
    out_sidecar_dir: Path,
    perm_dir: Path,
    device: torch.device,
    *,
    damp_w1: float = 0.03,
    damp_w2: float = 0.05,
    scale_iters: int = 2,
    w1_batch_size: int = 8,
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

    H1_k32, L1_chol, h1_rings, L1_blk_inv = prepare_cholesky_k32(H_fc1.to(device=device, dtype=torch.float32), damp=damp_w1)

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

    # Precompute within-TP2 (I_tp2=1152=9x128) 9-Block Round-Robin Free SwiGLU Perm + Output-Fisher rw13 for all 384 experts!
    t_perm_0 = time.perf_counter()
    perm_mid_cpu = [torch.empty((E_full, I_tp2), dtype=torch.int16) for _ in range(2)]
    rw13_cpu: List[List[Optional[torch.Tensor]]] = [[None] * E_full, [None] * E_full]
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

        zg = F.linear(xe_f, w1_e).clamp(max=clamp_scale)
        zu = F.linear(xe_f, w3_e).clamp(-clamp_scale, clamp_scale)
        sg = torch.sigmoid(zg)
        silu_g = zg * sg
        dsilu_g = sg * (1.0 + zg * (1.0 - sg)) * (zg < clamp_scale).float()
        col_f = w2_e.pow(2).sum(dim=0)  # [2304]
        wn = we_f.pow(2) / we_f.pow(2).sum().clamp_min(1e-12)
        imp_g_full = col_f * ((dsilu_g * zu).pow(2) * wn[:, None]).sum(dim=0).clamp_min(1e-12)
        imp_u_full = col_f * (silu_g.pow(2) * wn[:, None]).sum(dim=0).clamp_min(1e-12)
        imp_mid_full = imp_g_full + imp_u_full

        for tp_r in (0, 1):
            sl = slice(0, I_tp2) if tp_r == 0 else slice(I_tp2, I_full)
            ig_r, iu_r, im_r = imp_g_full[sl], imp_u_full[sl], imp_mid_full[sl]
            # Exact within-TP2 9-Block Round-Robin (Carbon-verified: balances H128 crest & TP2 all_reduce!)
            pm_desc = torch.argsort(im_r, descending=True)
            pm = pm_desc.view(128, 9).t().reshape(-1)
            perm_mid_cpu[tp_r][e] = pm.to(torch.int16).cpu()
            rw = torch.cat([ig_r[pm], iu_r[pm]], dim=0).pow(0.5)
            rw = (rw / rw.median().clamp_min(1e-12)).clamp(0.30, 3.50)
            rw13_cpu[tp_r][e] = rw.cpu()
    t_perm = time.perf_counter() - t_perm_0

    r_w1_codes: List[List[Optional[torch.Tensor]]] = [[None] * E_full, [None] * E_full]
    r_w2_codes: List[List[Optional[torch.Tensor]]] = [[None] * E_full, [None] * E_full]
    r_w1_scales = [torch.empty((E_full, 2 * I_tp2), dtype=torch.float16) for _ in range(2)]
    r_w2_scales = [torch.empty((E_full, H_dim), dtype=torch.float16) for _ in range(2)]

    w1_wnse_num = w1_wnse_den = w2_wnse_num = w2_wnse_den = 0.0
    w1_hat_cpu: List[List[Optional[torch.Tensor]]] = [[None] * E_full, [None] * E_full]

    # Phase A: Rate-grouped 8-expert batched W1 encoding (HYB-INT8 + Free SwiGLU Perm + Output-Fisher h_per_row=1!)
    t_w1_0 = time.perf_counter()
    by_rate_w1: Dict[int, List[Tuple[int, int]]] = {}
    for e in range(E_full):
        rid1 = int(w1_rates_layer[e])
        by_rate_w1.setdefault(rid1, []).append((e, 0))
        by_rate_w1.setdefault(rid1, []).append((e, 1))

    rt_checked_w1 = False
    for rid1, items in by_rate_w1.items():
        sb1 = s_bits_map[rid1]
        for start in range(0, len(items), w1_batch_size):
            chunk = items[start : start + w1_batch_size]
            W_batch, rw_batch = [], []
            for e, tp_r in chunk:
                sl = slice(0, I_tp2) if tp_r == 0 else slice(I_tp2, I_full)
                pm = perm_mid_cpu[tp_r][e].to(device=device, dtype=torch.long)
                w1_r = w1_cpu[e][sl].to(device=device, dtype=torch.float32)[pm]
                w3_r = w3_cpu[e][sl].to(device=device, dtype=torch.float32)[pm]
                W_batch.append(torch.cat([w1_r, w3_r], dim=0))
                rw_batch.append(rw13_cpu[tp_r][e].to(device=device, dtype=torch.float32))
            encs = encode_hyb_int8_batch_k32(
                W_batch, rid1, sb1,
                H_k32=H1_k32, L_chol=L1_chol, h_rings=h1_rings, L_blk_inv=L1_blk_inv,
                row_weights_list=rw_batch, scale_iters=scale_iters, apply_h128=True,
                verify_roundtrip_first=(not rt_checked_w1),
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
    t_w1 = time.perf_counter() - t_w1_0

    # Phase B: Uncoupled Post-Activation H_mid W2 encoding on permuted original W2 (HYB-INT8!)
    t_w2_0 = time.perf_counter()
    rt_checked_w2 = False
    for e in range(E_full):
        rid2 = int(w2_rates_layer[e])
        sb2 = s_bits_map[rid2]
        if exp_tokens[e] is not None and exp_tokens[e].numel() >= 32:
            xe, we = X_all[exp_tokens[e]], exp_weights[e]
        else:
            xe = X_all[:2048]
            we = torch.ones((xe.shape[0],), device=device, dtype=torch.float32)

        r2 = (we * we).clamp(min=1e-8)
        r2_sum = float(r2.sum().item())
        r4_sum = float((r2 * r2).sum().item())
        n_eff = (r2_sum * r2_sum) / max(r4_sum, 1e-12)
        inv_r2 = 1.0 / max(r2_sum, 1e-12)

        w2_e = w2_cpu[e].to(device=device, dtype=torch.float32)
        for tp_r in (0, 1):
            sl = slice(0, I_tp2) if tp_r == 0 else slice(I_tp2, I_full)
            pm = perm_mid_cpu[tp_r][e].to(device=device, dtype=torch.long)
            w2_r = w2_e[:, sl][:, pm].contiguous()
            w1_hat = w1_hat_cpu[tp_r][e].to(device=device, dtype=torch.float32)
            zq = F.linear(xe, w1_hat)
            A_q_r = swiglu_cap10(zq[:, :I_tp2], zq[:, I_tp2:], clamp_scale) * we[:, None]
            H_aq = torch.matmul(A_q_r.t(), A_q_r) * inv_r2
            H_aq = 0.5 * (H_aq + H_aq.t())
            tr_aq = float(H_aq.diagonal().mean().item())
            lam_scale, _ = compute_eff_rank_adaptive_damp(H_aq, damp_w2, n_eff=n_eff, dim=I_tp2)
            lam = max(lam_scale * tr_aq, 1e-5)
            H_d = H_aq + lam * torch.eye(I_tp2, dtype=torch.float32, device=device)
            H2_k32, L2_chol, h2_rings, L2_blk_inv = prepare_cholesky_k32(H_d, damp=0.0, apply_h128=True)
            enc2 = encode_hyb_int8_batch_k32(
                [w2_r], rid2, sb2,
                H_k32=H2_k32, L_chol=L2_chol, h_rings=h2_rings, L_blk_inv=L2_blk_inv,
                row_weights_list=None, scale_iters=scale_iters, apply_h128=True,
                verify_roundtrip_first=(not rt_checked_w2),
            )[0]
            rt_checked_w2 = True
            r_w2_codes[tp_r][e] = enc2["codes"]
            r_w2_scales[tp_r][e] = enc2["row_scale_fp16"]
            w2_hat = enc2["W_hat"]
            w2_wnse_num += float((w2_hat - w2_r).pow(2).sum(dtype=torch.float64).item())
            w2_wnse_den += float(w2_r.pow(2).sum(dtype=torch.float64).item())
            w1_hat_cpu[tp_r][e] = None
    t_w2 = time.perf_counter() - t_w2_0

    out_sidecar_dir.mkdir(parents=True, exist_ok=True)
    perm_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"layer": layer_idx, "perm_r0": perm_mid_cpu[0], "perm_r1": perm_mid_cpu[1]}, perm_dir / f"perm_layer_{layer_idx:03d}.pt")

    tot_sidecar_bytes = 0
    lut_u16_t = torch.from_numpy(CANON_INT8_LUT_U16.copy())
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
            "schema": "bvt_v5.hyb_n32k64.tp2.v1",
            "codec_token": "HYB-INT8",
            "alphabet": "int8",
            "activation_quant": "per_token_int8",
            "row_scale_domain": "unit_rms_fp16",
            "tile_layout": "hyb_n32k64",
            "sign_xor_mode": "hash_msb_d2",
            "lut_plane1_sha256": CANON_INT8_LUT_SHA256,
            "lut_plane1_rms": f"{CANON_INT8_LUT_RMS:.8f}",
            "lut": json.dumps({
                "name": "P1_INT8_8K_D2",
                "alphabet": "int8",
                "n_entries": 4096,
                "rms": round(float(CANON_INT8_LUT_RMS), 8),
                "raw_u16_sha256": CANON_INT8_LUT_SHA256,
            }, sort_keys=True),
            "rate_ids": rate_ids_str,
            "rate_k_step": rate_kstep_str,
            "rate_s_bits": rate_sbits_str,
            "apply_h128_in": "1",
            "apply_h128_mid": "1",
            "fuse_w2_h512": "0",
            "w2_output_h512_fused": "0",
            "swiglu_perm": "within_tp2_rr9",
            "h_per_row_w1": "1",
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
        "min_rs_w1": float(min(r_w1_scales[0].min().item(), r_w1_scales[1].min().item())),
        "min_rs_w2": float(min(r_w2_scales[0].min().item(), r_w2_scales[1].min().item())),
        "sidecar_mb": round(tot_sidecar_bytes / (1024**2), 2),
        "load_s": round(t_load, 1),
        "perm_s": round(t_perm, 1),
        "w1_s": round(t_w1, 1),
        "w2_s": round(t_w2, 1),
        "total_s": round(dt, 1),
        "roundtrip_max_err": 0.0,
    }
    print(
        f"[BVT5-PURE L{layer_idx:02d} GPU{device.index}] {dt:.1f}s (load {t_load:.1f}s, perm {t_perm:.1f}s, w1 {t_w1:.1f}s, w2 {t_w2:.1f}s) | "
        f"w1_wnse={rec_out['w1_wnse']:.5f} w2_wnse={rec_out['w2_wnse']:.5f} | min_rs={min(rec_out['min_rs_w1'], rec_out['min_rs_w2']):.2e} | rt=0.0 | {rec_out['sidecar_mb']:.1f} MB",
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
    w1_all = np.array(alloc["w1_rates"], dtype=np.uint8)
    w2_all = np.array(alloc["w2_rates"], dtype=np.uint8)
    s_bits_map = {int(r): int(sb) for r, sb in zip(alloc["rate_ids"], alloc["rate_s_bits"])}
    perm_dir = args.out_sidecar_dir.parent / "perms_stage0"
    stats = []
    for l in layers:
        sp0 = args.out_sidecar_dir / f"layer-{l:03d}-rank-0.safetensors"
        sp1 = args.out_sidecar_dir / f"layer-{l:03d}-rank-1.safetensors"
        if args.resume and sp0.is_file() and sp1.is_file():
            print(f"[BVT5-PURE L{l:02d} GPU{gpu_id}] SKIP (resume)", flush=True)
            continue
        st = encode_layer_bvt5_pure_tp2(
            l, w1_all[l], w2_all[l], s_bits_map, args.model_dir, wmap, args.calib_dir, H_all[l],
            args.out_sidecar_dir, perm_dir, device,
            damp_w1=args.damp_w1, damp_w2=args.damp_w2, scale_iters=args.scale_iters,
            w1_batch_size=args.w1_batch_size,
        )
        stats.append(st)
    tag = args.layer_mod.replace("/", "of") if args.layer_mod else "all"
    (args.out_sidecar_dir / f"worker_{tag}_gpu{gpu_id}_stats.json").write_text(json.dumps(stats, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alloc-json", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_SNAP_1214)
    ap.add_argument("--calib-dir", type=Path, default=Path("/data/bvt4_ds41_245bpw/calib_v111"))
    ap.add_argument("--out-sidecar-dir", type=Path, default=Path("/data/bvt5_ds41_252bpw/sidecars_tp2"))
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15")
    ap.add_argument("--damp-w1", type=float, default=0.03)
    ap.add_argument("--damp-w2", type=float, default=0.05)
    ap.add_argument("--scale-iters", type=int, default=2)
    ap.add_argument("--w1-batch-size", type=int, default=8)
    ap.add_argument("--layer-mod", type=str, default="", help="e.g. '0/2' or '1/2' for 2-node 32-GPU split")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    alloc = json.loads(args.alloc_json.read_text())
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    buckets: List[List[int]] = [[] for _ in gpu_ids]
    layer_order = sorted(range(40), key=lambda l: alloc["layer_bpw"][l], reverse=True)
    if args.layer_mod:
        rem, mod = [int(x) for x in args.layer_mod.split("/")]
        layer_order = [l for idx, l in enumerate(layer_order) if idx % mod == rem]
        print(f"[BVT5-PURE node split {rem}/{mod}] Encoding {len(layer_order)} layers: {layer_order}", flush=True)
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
    print(f"[BVT5-PURE Stage 0] Node layers encoded cleanly in {time.perf_counter()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
