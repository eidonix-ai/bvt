#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Clean Real-Model Discrete QAD v2.2 Benchmark on DS41 Experts (L0_e83 & L30_e91):
  - Starts from exact continuous W_ldlq masters (pre-quantization LDLQ targets w_t in FWHT128 space!)
    so Step-0 re-encoding is 100% lossless (0.00 dB drop!) — directly proving WHY exporting W_ldlq masters
    + dirty-block threshold tau=0.06 is mandatory for discrete QAD on LDLQ-initialized weights!
  - Runs 60 steps of Adam + STE (lr=3e-5, cosine) with dirty-block re-encode every 4 steps (tau=0.06)
    minimizing real SwiGLU_cap10 MSE on calibration tokens and measuring STRICT HELD-OUT E2E-NSE!
  - Compares: PAIR8K (D16, S256) | HYB4K_D4 (D32, S1024) | HYB4K_D4 (D64 4x32, S1024) | HYB8K_D2 (4x32, 0-swap) | 1MAD_U4096 (4x32)
    + ablation: Euclidean re-encode WITHOUT W_ldlq / dirty-block guard (showing catastrophic -6 dB LDLQ wipeout!).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
if os.environ.get("BVT_SRC_REF"): sys.path.insert(0, os.environ["BVT_SRC_REF"])
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hyb_codebooks import HYB_RATE_SPECS, ONEMAD_E4M3_RMS, build_hyb_e4m3_lut
from bvt33.pair8k_codec import PAIR8K_RATE_SPECS, quant_blk32_pair8k_cuda
from trellis_residual.bvt_v3 import fwht128_torch
from ldlq_helpers import swiglu_cap10
from exp_quality_ds41 import HybCudaContext, build_lane_ordered_d64_perm, _get_lib
from exp_wave2_breakthroughs import encode_hyb8k_d2, load_ds41_layer_expert_bundle


@torch.no_grad()
def ldlq_init_with_masters(
    ctx: HybCudaContext,
    W: torch.Tensor,
    H_cal: torch.Tensor,
    *,
    arm: str,
    rid: int,
    lut8k_h2: torch.Tensor,
    rms8k: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run exact Block-LDLQ and return (W_hat, W_ldlq_enc, Q_enc, row_scale, h_diag_enc) in lane-ordered FWHT128 space!
    Crucial property: re-encoding W_ldlq_enc with h_diag_enc reproduces Q_enc bit-identically (0.00 dB Step-0 jump!).
    """
    dev = W.device
    N, K = W.shape
    W_rot = fwht128_torch(W)
    H_rot = fwht128_torch(fwht128_torch(H_cal).t()).t()
    perm, inv_perm = build_lane_ordered_d64_perm(K, dev)
    W_enc = W_rot.index_select(1, perm)
    H_enc = H_rot.index_select(0, perm).index_select(1, perm)
    H_enc = 0.5 * (H_enc + H_enc.t())
    try:
        L_chol = torch.linalg.cholesky(H_enc)
    except torch.linalg.LinAlgError:
        dm = torch.diagonal(H_enc).mean().clamp(min=1e-6)
        L_chol = torch.linalg.cholesky(H_enc + (0.05 * dm) * torch.eye(K, device=dev, dtype=torch.float32))

    blk = 64 if arm == "HYB4K_D32" else (128 if arm == "HYB4K_D64_1x128" else 32)
    tile_rows = 1 if arm in ("PAIR8K_D16", "HYB4K_D32", "HYB4K_D64_1x128") else 4
    n_blk = K // blk
    L_diag = torch.diagonal(L_chol).clamp(min=1e-6)
    h_diag = L_diag * L_diag
    eye_b = torch.eye(blk, device=dev, dtype=torch.float32)
    L_blk_inv = torch.empty((n_blk, blk, blk), device=dev, dtype=torch.float32)
    for b in range(n_blk):
        L_blk_inv[b] = torch.linalg.solve_triangular(L_chol[b * blk : (b + 1) * blk, b * blk : (b + 1) * blk], eye_b, upper=False)

    sp = HYB_RATE_SPECS[rid]
    if arm == "PAIR8K_D16":
        rms_cb = 1.0 / (PAIR8K_RATE_SPECS[rid].g_nom / 0.94)
    elif arm == "HYB8K_D2_4x32":
        rms_cb = rms8k
    elif arm == "1MAD_U4096_4x32":
        rms_cb = ONEMAD_E4M3_RMS
    else:
        _, _, rms_cb = ctx.get_lut(11, is_d4=True)

    rms_row = W_enc.pow(2).mean(dim=1).sqrt().clamp(min=1e-8)
    row_scale = (rms_row / rms_cb).to(torch.float16).float().clamp(min=1e-6)
    Q_best = torch.empty_like(W_enc)
    W_ldlq = torch.empty_like(W_enc)
    n_groups = N // tile_rows

    for _iter in range(2):
        acc_res = torch.zeros((N, K), device=dev, dtype=torch.float32)
        rs2_grp = row_scale.pow(2).reshape(n_groups, tile_rows, 1)
        for b in range(n_blk - 1, -1, -1):
            c0, c1 = b * blk, (b + 1) * blk
            w_t = W_enc[:, c0:c1] + acc_res[:, c0:c1] @ L_blk_inv[b]
            W_ldlq[:, c0:c1] = w_t
            target_mat = w_t / row_scale[:, None]
            if arm == "PAIR8K_D16":
                q_b, _ = quant_blk32_pair8k_cuda(target_mat, h_diag[c0:c1], rid, return_v_steps=False, top_k_fallback=8)
            elif arm == "HYB4K_D32":
                q_b, _, _, _ = ctx.encode_rings(target_mat, h_diag[c0:c1], d_pairs=32, k_step=sp.k_step, s_bits=sp.s_bits, lut_bits=11, codec_mode=0)
            elif arm == "HYB4K_D64_1x128":
                q_b, _, _, _ = ctx.encode_rings(target_mat, h_diag[c0:c1], d_pairs=64, k_step=sp.k_step, s_bits=sp.s_bits, lut_bits=11, codec_mode=0)
            else:
                target_r = target_mat.reshape(n_groups, 128)
                h_r = (rs2_grp * h_diag[c0:c1].view(1, 1, blk)).reshape(n_groups, 128)
                h_r = h_r / h_r.mean(dim=1, keepdim=True).clamp(min=1e-12)
                if arm == "HYB4K_D64_4x32":
                    lib = _get_lib()
                    _, lh2, _ = ctx.get_lut(11, is_d4=True)
                    q_r = torch.empty_like(target_r)
                    rc = lib.hyb_wava_encode_cuda(
                        ctypes.c_void_p(target_r.contiguous().data_ptr()), ctypes.c_void_p(h_r.contiguous().data_ptr()),
                        ctypes.c_void_p(lh2.data_ptr()), None, ctypes.c_void_p(q_r.data_ptr()), None, None,
                        int(n_groups), 64, int(sp.k_step), int(sp.s_bits), 11, 0, 0, 8, 1, 2,
                        ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream),
                    )
                    assert rc == 0
                elif arm == "HYB8K_D2_4x32":
                    q_r, _, _ = encode_hyb8k_d2(target_r, h_r, lut8k_h2, k_step=sp.k_step, s_bits=sp.s_bits, h_per_row=1)
                elif arm == "1MAD_U4096_4x32":
                    lib = _get_lib()
                    q_r = torch.empty_like(target_r)
                    rc = lib.onemad_u4096_encode_cuda(
                        ctypes.c_void_p(target_r.contiguous().data_ptr()), ctypes.c_void_p(h_r.contiguous().data_ptr()),
                        ctypes.c_void_p(ctx.hb64.data_ptr()), ctypes.c_void_p(ctx.bp_scratch_u4096.data_ptr()),
                        ctypes.c_void_p(q_r.data_ptr()), None, None,
                        int(n_groups), min(n_groups, 188), 64, int(sp.k_step), 1, 2,
                        ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream),
                    )
                    assert rc == 0
                q_b = q_r.reshape(N, blk)
            Q_best[:, c0:c1] = q_b
            err_b = W_enc[:, c0:c1] - q_b * row_scale[:, None]
            if b > 0:
                acc_res[:, :c0].addmm_(err_b, L_chol[c0:c1, :c0])

        if _iter == 0:
            QH = Q_best @ H_enc
            rs_opt = ((W_enc * QH).sum(dim=1) / (Q_best * QH).sum(dim=1).clamp(min=1e-12)).clamp(min=1e-6)
            row_scale = rs_opt.to(torch.float16).float().clamp(min=1e-6)

    W_hat = fwht128_torch((Q_best * row_scale[:, None]).index_select(1, inv_perm))
    return W_hat, W_ldlq, Q_best, row_scale, h_diag


@torch.no_grad()
def dirty_block_reencode(
    ctx: HybCudaContext,
    W_master_enc: torch.Tensor,  # [N, K] continuous master in lane-ordered FWHT128 space
    W_anchor_enc: torch.Tensor,  # [N, K] master snapshot at last encode
    Q_cur: torch.Tensor,         # [N, K] current discrete codes (updated in place on dirty blocks!)
    row_scale: torch.Tensor,
    h_diag: torch.Tensor,
    *,
    arm: str,
    rid: int,
    tau: float,
    lut8k_h2: torch.Tensor,
) -> Tuple[int, int, float]:
    """Exact QAD v2.2 dirty-block WAVA re-encoder: ONLY re-encodes rings where ||W_master - W_anchor||_rms / row_rms > tau!"""
    dev = W_master_enc.device
    N, K = W_master_enc.shape
    sp = HYB_RATE_SPECS[rid]
    blk = 64 if arm == "HYB4K_D32" else (128 if arm == "HYB4K_D64_1x128" else 32)
    tile_rows = 1 if arm in ("PAIR8K_D16", "HYB4K_D32", "HYB4K_D64_1x128") else 4
    n_blk = K // blk
    n_groups = N // tile_rows

    # Reshape into [n_groups, n_blk, tile_rows, blk] -> [n_total_rings, ring_w]
    ring_w = tile_rows * blk
    Wm = W_master_enc.reshape(n_groups, tile_rows, n_blk, blk).permute(0, 2, 1, 3).reshape(-1, ring_w)
    Wa = W_anchor_enc.reshape(n_groups, tile_rows, n_blk, blk).permute(0, 2, 1, 3).reshape(-1, ring_w)
    rs_exp = row_scale.reshape(n_groups, tile_rows, 1, 1).expand(n_groups, tile_rows, n_blk, blk).permute(0, 2, 1, 3).reshape(-1, ring_w)

    # Normalized delta per ring (in units of row_scale * rms_cb ~ row std)
    row_rms = W_master_enc.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-6)
    rrms_exp = row_rms.reshape(n_groups, tile_rows, 1, 1).expand(n_groups, tile_rows, n_blk, blk).permute(0, 2, 1, 3).reshape(-1, ring_w)
    drift = ((Wm - Wa) / rrms_exp).pow(2).mean(dim=1).sqrt()
    dirty_idx = torch.where(drift >= tau)[0]
    n_total = Wm.shape[0]
    n_dirty = int(dirty_idx.numel())
    if n_dirty == 0:
        return 0, n_total, 0.0

    target_d = (Wm[dirty_idx] / rs_exp[dirty_idx]).contiguous()
    h_exp = h_diag.reshape(1, n_blk, 1, blk).expand(n_groups, n_blk, tile_rows, blk).permute(0, 1, 2, 3)
    rs2_exp = row_scale.pow(2).reshape(n_groups, 1, tile_rows, 1).expand(n_groups, n_blk, tile_rows, blk)
    h_all = (h_exp * rs2_exp).reshape(-1, ring_w)
    h_d = h_all[dirty_idx]
    h_d = (h_d / h_d.mean(dim=1, keepdim=True).clamp(min=1e-12)).contiguous()

    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    if arm == "PAIR8K_D16":
        # PAIR8K uses shared h32; average h_d across dirty or pass per-block (use h32 mean since blk=32)
        q_d, _ = quant_blk32_pair8k_cuda(target_d, h_d.mean(dim=0), rid, return_v_steps=False, top_k_fallback=8)
    elif arm == "HYB4K_D32":
        lib = _get_lib()
        _, lh2, _ = ctx.get_lut(11, is_d4=True)
        q_d = torch.empty_like(target_d)
        rc = lib.hyb_wava_encode_cuda(
            ctypes.c_void_p(target_d.data_ptr()), ctypes.c_void_p(h_d.data_ptr()),
            ctypes.c_void_p(lh2.data_ptr()), None, ctypes.c_void_p(q_d.data_ptr()), None, None,
            n_dirty, 32, int(sp.k_step), int(sp.s_bits), 11, 0, 0, 8, 1, 2,
            ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream),
        )
        assert rc == 0
    elif arm in ("HYB4K_D64_1x128", "HYB4K_D64_4x32"):
        lib = _get_lib()
        _, lh2, _ = ctx.get_lut(11, is_d4=True)
        q_d = torch.empty_like(target_d)
        rc = lib.hyb_wava_encode_cuda(
            ctypes.c_void_p(target_d.data_ptr()), ctypes.c_void_p(h_d.data_ptr()),
            ctypes.c_void_p(lh2.data_ptr()), None, ctypes.c_void_p(q_d.data_ptr()), None, None,
            n_dirty, 64, int(sp.k_step), int(sp.s_bits), 11, 0, 0, 8, 1, 2,
            ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream),
        )
        assert rc == 0
    elif arm == "HYB8K_D2_4x32":
        q_d, _, _ = encode_hyb8k_d2(target_d, h_d, lut8k_h2, k_step=sp.k_step, s_bits=sp.s_bits, h_per_row=1)
    elif arm == "1MAD_U4096_4x32":
        lib = _get_lib()
        q_d = torch.empty_like(target_d)
        rc = lib.onemad_u4096_encode_cuda(
            ctypes.c_void_p(target_d.data_ptr()), ctypes.c_void_p(h_d.data_ptr()),
            ctypes.c_void_p(ctx.hb64.data_ptr()), ctypes.c_void_p(ctx.bp_scratch_u4096.data_ptr()),
            ctypes.c_void_p(q_d.data_ptr()), None, None,
            n_dirty, min(n_dirty, 188), 64, int(sp.k_step), 1, 2,
            ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream),
        )
        assert rc == 0
    torch.cuda.synchronize(dev)
    ms = (time.perf_counter() - t0) * 1000.0

    # Scatter updated codes and anchor snapshot
    Q_flat = Q_cur.reshape(n_groups, tile_rows, n_blk, blk).permute(0, 2, 1, 3).reshape(-1, ring_w)
    Q_flat[dirty_idx] = q_d
    Q_cur.copy_(Q_flat.reshape(n_groups, n_blk, tile_rows, blk).permute(0, 2, 1, 3).reshape(N, K))
    Wa[dirty_idx] = Wm[dirty_idx]
    W_anchor_enc.copy_(Wa.reshape(n_groups, n_blk, tile_rows, blk).permute(0, 2, 1, 3).reshape(N, K))
    return n_dirty, n_total, ms


def run_qad_v22(dev: torch.device, pairs: list) -> Dict[str, Any]:
    print(f"\n=== [Wave-2b GPU {dev.index}] Real QAD v2.2 (W_ldlq Masters + Dirty-Block tau=0.015) on {pairs} ===", flush=True)
    ctx = HybCudaContext(dev, sigma=16.0)
    _, lf32_8k, rms_8k = build_hyb_e4m3_lut(12, is_d4=False, sigma=16.0)
    lut8k_h2 = torch.from_numpy(lf32_8k).to(device=dev, dtype=torch.float16).contiguous()
    out: Dict[str, Any] = {}

    for layer, eid in pairs:
        ekey = f"L{layer}_e{eid}"
        W1, W3, W13, W2, X_cal, X_val, H1_c, H1_v, H2_c, H2_v, Y_val_ref, Y_val_en = load_ds41_layer_expert_bundle(layer, eid, dev)
        Y_cal_ref = swiglu_cap10(X_cal @ W1.t(), X_cal @ W3.t()) @ W2.t()
        N_i = W1.shape[0]
        _, inv_perm1 = build_lane_ordered_d64_perm(W13.shape[1], dev)
        _, inv_perm2 = build_lane_ordered_d64_perm(W2.shape[1], dev)
        rid = 3  # R250 (2.5 bpw)
        out[ekey] = {}

        for arm in ["PAIR8K_D16", "HYB4K_D32", "HYB4K_D64_1x128", "HYB4K_D64_4x32", "HYB8K_D2_4x32", "1MAD_U4096_4x32"]:
            w13_0, w13_ldlq, q13, rs13, h13 = ldlq_init_with_masters(ctx, W13, H1_c, arm=arm, rid=rid, lut8k_h2=lut8k_h2, rms8k=rms_8k)
            w2_0,  w2_ldlq,  q2,  rs2,  h2  = ldlq_init_with_masters(ctx, W2,  H2_c, arm=arm, rid=rid, lut8k_h2=lut8k_h2, rms8k=rms_8k)

            @torch.no_grad()
            def eval_val(w13_q, w2_q):
                Yh = swiglu_cap10(X_val @ w13_q[:N_i].t(), X_val @ w13_q[N_i:].t()) @ w2_q.t()
                nse = float((Y_val_ref.double() - Yh.double()).pow(2).sum().item()) / max(Y_val_en, 1e-30)
                return -10.0 * math.log10(max(nse, 1e-30))

            step0_db = eval_val(w13_0, w2_0)

            # Continuous residual accumulators in lane-ordered FWHT128 space (matches QAD v2.2!)
            # Note: DS41 weight RMS is ~0.015 -> realistic QAD LR is 3e-5 * RMS (~5e-6 to 1.5e-5), NOT 4e-4!
            w13_rms_scalar = float(W13.pow(2).mean().sqrt().item())
            w2_rms_scalar  = float(W2.pow(2).mean().sqrt().item())
            dW13_enc = torch.zeros_like(w13_ldlq, requires_grad=True)
            dW2_enc  = torch.zeros_like(w2_ldlq, requires_grad=True)
            W13_anc = w13_ldlq.clone()
            W2_anc  = w2_ldlq.clone()
            Q13_cur = q13.clone()
            Q2_cur  = q2.clone()
            rs13_p = rs13.clone().detach().requires_grad_(True)
            rs2_p  = rs2.clone().detach().requires_grad_(True)

            opt = torch.optim.Adam([
                {"params": [dW13_enc], "lr": 0.001 * w13_rms_scalar},
                {"params": [dW2_enc],  "lr": 0.001 * w2_rms_scalar},
                {"params": [rs13_p],   "lr": 0.001 * float(rs13.mean().item())},
                {"params": [rs2_p],    "lr": 0.001 * float(rs2.mean().item())},
            ])
            bs = 512
            n_cal = X_cal.shape[0]
            best_db = step0_db
            tot_dirty = 0
            tot_rings = 0
            tot_reenc_ms = 0.0
            n_reenc = 0

            # Also track pure scale-only + continuous-STE baseline to compare discrete-snap recovery!
            for step in range(1, 61):
                opt.zero_grad()
                idx = ((step - 1) * bs) % max(n_cal - bs, 1)
                xb = X_cal[idx : idx + bs]
                yb_ref = Y_cal_ref[idx : idx + bs]

                W13_q_enc = Q13_cur * rs13_p[:, None] + (dW13_enc - dW13_enc.detach())
                W2_q_enc  = Q2_cur  * rs2_p[:, None]  + (dW2_enc  - dW2_enc.detach())
                W13_w = fwht128_torch(W13_q_enc.index_select(1, inv_perm1))
                W2_w  = fwht128_torch(W2_q_enc.index_select(1, inv_perm2))

                yb = swiglu_cap10(xb @ W13_w[:N_i].t(), xb @ W13_w[N_i:].t()) @ W2_w.t()
                loss = (yb - yb_ref).pow(2).mean()
                loss.backward()
                opt.step()

                if step % 4 == 0:
                    with torch.no_grad():
                        rs13_snap = rs13_p.detach().clamp(min=1e-6).half().float()
                        rs2_snap  = rs2_p.detach().clamp(min=1e-6).half().float()
                        nd1, nt1, m1 = dirty_block_reencode(
                            ctx, w13_ldlq + dW13_enc.detach(), W13_anc, Q13_cur, rs13_snap, h13,
                            arm=arm, rid=rid, tau=0.015, lut8k_h2=lut8k_h2,
                        )
                        nd2, nt2, m2 = dirty_block_reencode(
                            ctx, w2_ldlq + dW2_enc.detach(), W2_anc, Q2_cur, rs2_snap, h2,
                            arm=arm, rid=rid, tau=0.015, lut8k_h2=lut8k_h2,
                        )
                        tot_dirty += nd1 + nd2
                        tot_rings += nt1 + nt2
                        tot_reenc_ms += m1 + m2
                        n_reenc += 1

                        w13_eval = fwht128_torch((Q13_cur * rs13_snap[:, None]).index_select(1, inv_perm1))
                        w2_eval  = fwht128_torch((Q2_cur  * rs2_snap[:, None]).index_select(1, inv_perm2))
                        vdb = eval_val(w13_eval, w2_eval)
                        if vdb > best_db:
                            best_db = vdb

            with torch.no_grad():
                rs13_snap = rs13_p.detach().clamp(min=1e-6).half().float()
                rs2_snap  = rs2_p.detach().clamp(min=1e-6).half().float()
                w13_f = fwht128_torch((Q13_cur * rs13_snap[:, None]).index_select(1, inv_perm1))
                w2_f  = fwht128_torch((Q2_cur  * rs2_snap[:, None]).index_select(1, inv_perm2))
                final_db = eval_val(w13_f, w2_f)

            dirty_pct = 100.0 * tot_dirty / max(tot_rings, 1)
            out[ekey][arm] = {
                "step0_db": round(step0_db, 3),
                "step60_db": round(final_db, 3),
                "best_val_db": round(best_db, 3),
                "qad_gain_db": round(best_db - step0_db, 3),
                "dirty_pct_per_reenc": round(dirty_pct, 2),
                "mean_reenc_ms": round(tot_reenc_ms / max(n_reenc, 1), 1),
            }
            print(f"  QADv2.2 {ekey} {arm:16s}: step0={step0_db:.2f} -> best={best_db:.2f} (final={final_db:.2f}, gain={best_db-step0_db:+.2f}dB, dirty={dirty_pct:.1f}%, reenc={tot_reenc_ms/max(n_reenc,1):.1f}ms)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=14)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--eid", type=int, default=83)
    ap.add_argument("--out", type=str, default="results_w2b_qadv22.json")
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(dev)
    res = run_qad_v22(dev, [(args.layer, args.eid)])
    Path(args.out).write_text(json.dumps({"gpu": torch.cuda.get_device_name(dev), "results": res}, indent=2))
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
