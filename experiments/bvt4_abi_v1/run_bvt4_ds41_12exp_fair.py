#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""BVT v4 Module C — Fair Real DeepSeek-V4.1-Flash-1214 12-Expert (L0, L10, L30) Correlated Hessian LDLQ + Held-Out SwiGLU E2E-NSE.

Runs cleanly on 1 layer per GPU (e.g. L0 on GPU 2, L10 on GPU 3, L30 on GPU 4 in parallel = 12 real DS41 experts!)
with:
  - EXACT [t4, ni, 8] (r, r+8, r+16, r+24) (4 rows x K=32) packing (zero mismatch!)
  - Real calib_mixE correlated Hessians & strict 80/20 held-out SwiGLU_cap10 E2E-NSE
  - Canonical fixed universal LUT (zero golden-ratio resonance!)
  - Fair apples-to-apples comparison across:
      1. PAIR8K (D=16, blk_K=32)
      2. 1MAD-E4M3 LOCKED 3.33-sigma PAL_HB16 + rate-optimal gain (Sbase AND U=4096!)
      3. HYB-8K-D2 (4x32 [t4,ni,8], canonical LUT, S=2048 on R150/R200 & S=1024 on R250/R300, WAVA2 & HALO1!)
      4. HYB-4K-D4 (4x32 [t4,ni,8], canonical LUT, S=2048 on R150/R200 & S=1024 on R250/R300)
      5. Coupled per-block (4x32 blk_K=32) Vernier 5.0 (3+2) & 6.0 (3+3) — HYB-4K-D4 vs FAIR alpha-tuned 2x 1MAD 3.33s!
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

STUDY = Path("/data/bvt33_pair8k/hyb_e4m3_study")
OUT_DIR = STUDY / "bvt4_abi_v1"
sys.path.insert(0, str(STUDY))
sys.path.insert(0, "/data/bvt33_pair8k/src")
sys.path.insert(0, "/data/bvt33_pair8k/src_ref")
sys.path.insert(0, "/data/bvt33_pair8k/ptq")

from bvt33.pair8k_codec import quant_blk32_pair8k_cuda
from hyb_codebooks import E4M3_POS_F64, _snap_nonneg_to_e4m3_u8
from ldlq_helpers import compute_eff_rank_adaptive_damp, load_ds41_experts, swiglu_cap10
from trellis_residual.bvt_v3 import fwht128_torch

SNAP = Path("/root/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522")
CALIB_DIR = Path("/data/bvt33_pair8k/calib_mixE")

LOCKED_PAL_HB16 = np.array(
    [0x00, 0x04, 0x04, 0x08, 0x0C, 0x0C, 0x10, 0x10, 0x14, 0x14, 0x18, 0x18, 0x18, 0x1C, 0x1C, 0x20],
    dtype=np.uint8,
)
_HB64_CODES = (LOCKED_PAL_HB16[:, None] + np.arange(4, dtype=np.uint8)[None, :]).reshape(-1)
LOCKED_1MAD_RMS = float(np.sqrt(np.mean(E4M3_POS_F64[_HB64_CODES] ** 2)))
# Rate-optimal pre-scale gains for locked 3.33-sigma PAL_HB16 (verified on N(0,1))
ONEMAD_OPT_GAIN = {3: 0.90, 4: 0.90, 5: 0.90, 6: 0.90, 8: 0.95}


def load_canonical_lut(mname: str) -> Tuple[np.ndarray, float]:
    p = OUT_DIR / f"canonical_{mname.lower()}_u16.npy"
    lu = np.load(p)
    b0 = (lu & 0xFF).astype(np.uint8)
    b1 = (lu >> 8).astype(np.uint8)
    vals = np.stack((E4M3_POS_F64[b0], E4M3_POS_F64[b1]), axis=-1)
    rms = float(np.sqrt(np.mean(vals ** 2)))
    return lu, rms


def build_p2_lut_4k(sigma2: float, perm_path: Path) -> Tuple[np.ndarray, float]:
    n_lut = 2048
    g = 1.32471795724474602596
    a1, a2 = 1.0 / g, 1.0 / (g * g)
    k = np.arange(1, n_lut + 1, dtype=np.float64)
    u_r = np.clip((0.5 + k * a1) % 1.0, 0.5 / n_lut, 1.0 - 0.5 / n_lut)
    u_t = (0.5 + k * a2) % 1.0
    r = float(sigma2) * np.sqrt(-2.0 * np.log(1.0 - u_r))
    theta = (math.pi / 4.0) * u_t
    w0, w1 = np.minimum(r * np.sin(theta), r * np.cos(theta)), np.maximum(r * np.sin(theta), r * np.cos(theta))
    c0, c1 = _snap_nonneg_to_e4m3_u8(w0), _snap_nonneg_to_e4m3_u8(w1)
    c0, c1 = np.minimum(c0, c1), np.maximum(c0, c1)
    perm = np.load(perm_path)
    c0, c1 = c0[perm], c1[perm]
    lu = (c0.astype(np.uint16) | (c1.astype(np.uint16) << np.uint16(8))).astype(np.uint16)
    vals = np.stack((E4M3_POS_F64[c0], E4M3_POS_F64[c1]), axis=-1)
    rms = float(np.sqrt(np.mean(vals ** 2)))
    return lu, rms


def h_sqnr_db(W: torch.Tensor, W_hat: torch.Tensor, H_val: torch.Tensor) -> float:
    dW = (W - W_hat).double()
    H64 = H_val.double()
    W64 = W.double()
    sig = float((W64 @ H64 * W64).sum().item())
    err = float((dW @ H64 * dW).sum().item())
    return 10.0 * math.log10(sig / max(err, 1e-30))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--experts", type=int, default=4)
    args = ap.parse_args()

    dev = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(dev)
    st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

    lib = ctypes.CDLL(str(OUT_DIR / "libbvt4_fast_encoder.so"))
    lib.bvt4_fast_encode_cuda.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_void_p,
    ]
    lib.bvt4_fast_encode_cuda.restype = ctypes.c_int

    # Old lib ONLY for 1MAD U=4096 at R250/R300/R400
    lib_old = ctypes.CDLL(str(STUDY / "libhyb_wava_sm120.so"))
    lib_old.onemad_u4096_encode_cuda.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib_old.onemad_u4096_encode_cuda.restype = ctypes.c_int
    hb64_locked = torch.tensor((E4M3_POS_F64[_HB64_CODES] / LOCKED_1MAD_RMS).astype(np.float32), device=dev)
    bp_u4096 = torch.empty((188, 64, 4096), dtype=torch.uint8, device=dev)

    GRID_CTAS = 376
    bp_scratch = torch.empty((GRID_CTAS * 8 * 64 * 512,), dtype=torch.uint8, device=dev)
    cnt = torch.zeros((1,), dtype=torch.int32, device=dev)

    lu8k_np, rms8k = load_canonical_lut("HYB_8K_D2")
    lu4k_np, rms4k = load_canonical_lut("HYB_4K_D4")
    lu4k_p2_np, rms4k_p2 = build_p2_lut_4k(16.0 * 1.07, OUT_DIR / "canonical_hyb_4k_d4_perm.npy")
    lu8k_g = torch.from_numpy(lu8k_np).to(dev)
    lu4k_g = torch.from_numpy(lu4k_np).to(dev)
    lu4k_p2_g = torch.from_numpy(lu4k_p2_np).to(dev)
    dummy_lut = torch.zeros((1,), dtype=torch.uint16, device=dev)

    # Exact [t4, ni, 8] (r, r+8, r+16, r+24) block-32 ring permutation
    k32_perm = []
    for t4 in range(4):
        k32_perm.extend(list(range(t4 * 4, t4 * 4 + 4)))
        k32_perm.extend(list(range(16 + t4 * 4, 16 + t4 * 4 + 4)))
    k32_perm_t = torch.tensor(k32_perm, dtype=torch.long, device=dev)
    k32_inv_t = torch.argsort(k32_perm_t)

    def pack_blk32(B: torch.Tensor) -> torch.Tensor:
        N_cur = B.shape[0]
        return B[:, k32_perm_t].view(N_cur // 32, 4, 8, 4, 8).permute(0, 2, 3, 1, 4).contiguous().view(-1, 128)

    def unpack_blk32(Qr: torch.Tensor, N_cur: int) -> torch.Tensor:
        Qp = Qr.view(N_cur // 32, 8, 4, 4, 8).permute(0, 3, 1, 2, 4).contiguous().view(N_cur, 32)
        return Qp[:, k32_inv_t]

    def call_fast(X_r, h_r, mode, ks, sb, lu_g, lrms, halo=0, gain=1.0):
        N_r = X_r.shape[0]
        X_in = (X_r * gain).contiguous() if gain != 1.0 else X_r.contiguous()
        Q_r = torch.empty_like(X_in)
        rc = lib.bvt4_fast_encode_cuda(
            mode, ks, sb, ctypes.c_void_p(X_in.data_ptr()), ctypes.c_void_p(h_r.data_ptr()),
            ctypes.c_void_p(lu_g.data_ptr()), ctypes.c_void_p(bp_scratch.data_ptr()),
            ctypes.c_void_p(Q_r.data_ptr()), None, ctypes.c_void_p(cnt.data_ptr()),
            N_r, GRID_CTAS, 0, halo, 1, float(lrms), st,
        )
        assert rc == 0
        return Q_r / gain if gain != 1.0 else Q_r

    def call_1mad_u4096(X_r, h_r, ks, gain=0.90):
        N_r = X_r.shape[0]
        X_in = (X_r * gain).contiguous()
        Q_r = torch.empty_like(X_in)
        rc = lib_old.onemad_u4096_encode_cuda(
            ctypes.c_void_p(X_in.data_ptr()), ctypes.c_void_p(h_r.data_ptr()), ctypes.c_void_p(hb64_locked.data_ptr()),
            ctypes.c_void_p(bp_u4096.data_ptr()), ctypes.c_void_p(Q_r.data_ptr()), None, ctypes.c_void_p(cnt.data_ptr()),
            N_r, min(N_r, 188), 64, ks, 0, 2, st,
        )
        assert rc == 0
        return Q_r / gain

    def prep_ldlq(H: torch.Tensor):
        Hr = fwht128_torch(fwht128_torch(H.float()).t()).t().double()
        Hr = 0.5 * (Hr + Hr.t())
        L = torch.linalg.cholesky(Hr)
        U = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True).float()
        K = H.shape[0]
        n_blk = K // 32
        h_rings = []
        for b in range(n_blk):
            d = torch.diagonal(U[b * 32 : (b + 1) * 32, b * 32 : (b + 1) * 32]).clamp_min(1e-6)
            w_k = 1.0 / (d * d)
            h_rings.append(w_k[k32_perm_t].view(4, 1, 8).expand(4, 4, 8).contiguous().view(128))
        return U, Hr.float(), h_rings

    def encode_ldlq_4x32(W_h, U, Hr, h_rings, arm: str, ks: int, sb: int, scale_iters: int = 2):
        N_cur, K_cur = W_h.shape
        n_blk = K_cur // 32
        s = W_h.pow(2).mean(dim=1).sqrt().clamp_min(1e-8)
        Q_full = torch.empty_like(W_h)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        if arm == "PAIR8K":
            # Exact PAIR8K D=16 blk_K=32 LDLQ reference!
            # NOTE: quant_blk32_pair8k_cuda operates in raw PAIR8K E4M3 domain (rms_cb = 1 / (g_nom / 0.94) ~ 16.0),
            # NOT unit-RMS! Must divide initial row scale by rms_cb (fixed after D-Rock caught the -3.40 dB bug!).
            from bvt33.pair8k_codec import PAIR8K_RATE_SPECS
            rid_map = {3: 0, 4: 1, 5: 3, 6: 5, 8: 7}
            rid = rid_map[ks]
            rms_cb = 1.0 / (PAIR8K_RATE_SPECS[rid].g_nom / 0.94)
            s_p8 = (s / rms_cb).clamp_min(1e-6)
            for _ in range(scale_iters):
                W_work = W_h.clone()
                for b in range(n_blk):
                    c0, c1 = b * 32, (b + 1) * 32
                    d = torch.diagonal(U[c0:c1, c0:c1]).clamp_min(1e-6)
                    h_k = (1.0 / (d * d)).contiguous()
                    q_b, _ = quant_blk32_pair8k_cuda((W_work[:, c0:c1] / s_p8[:, None]).contiguous(), h_k, rid, return_v_steps=False, top_k_fallback=8)
                    Q_blk = q_b * s_p8[:, None]
                    Q_full[:, c0:c1] = Q_blk
                    if b + 1 < n_blk:
                        err = W_work[:, c0:c1] - Q_blk
                        err_u = torch.linalg.solve_triangular(U[c0:c1, c0:c1].t(), err.t(), upper=False).t()
                        W_work[:, c1:] -= err_u @ U[c0:c1, c1:]
                QH = Q_full @ Hr
                s_p8 = s_p8 * ((W_h * QH).sum(dim=1) / (Q_full * QH).sum(dim=1).clamp_min(1e-12)).clamp(0.5, 2.0)
        else:
            for _ in range(scale_iters):
                W_work = W_h.clone()
                for b in range(n_blk):
                    c0, c1 = b * 32, (b + 1) * 32
                    R_in = pack_blk32(W_work[:, c0:c1] / s[:, None])
                    if arm == "HYB8K_D2_WAVA2":
                        Qr = call_fast(R_in, h_rings[b], 1, ks, sb, lu8k_g, rms8k, halo=0)
                    elif arm == "HYB8K_D2_HALO1":
                        Qr = call_fast(R_in, h_rings[b], 1, ks, sb, lu8k_g, rms8k, halo=1)
                    elif arm == "HYB4K_D4_WAVA2":
                        Qr = call_fast(R_in, h_rings[b], 0, ks, sb, lu4k_g, rms4k, halo=0)
                    elif arm == "1MAD_333s_U4096":
                        g = ONEMAD_OPT_GAIN[ks]
                        if ks in (3, 4):
                            Qr = call_fast(R_in, h_rings[b], 2, ks, 12, dummy_lut, LOCKED_1MAD_RMS, halo=0, gain=g)
                        else:
                            Qr = call_1mad_u4096(R_in, h_rings[b], ks, gain=g)
                    else:
                        raise ValueError(arm)
                    Q_blk = unpack_blk32(Qr, N_cur) * s[:, None]
                    Q_full[:, c0:c1] = Q_blk
                    if b + 1 < n_blk:
                        err = W_work[:, c0:c1] - Q_blk
                        err_u = torch.linalg.solve_triangular(U[c0:c1, c0:c1].t(), err.t(), upper=False).t()
                        W_work[:, c1:] -= err_u @ U[c0:c1, c1:]
                QH = Q_full @ Hr
                s = s * ((W_h * QH).sum(dim=1) / (Q_full * QH).sum(dim=1).clamp_min(1e-12)).clamp(0.5, 2.0)

        torch.cuda.synchronize(dev)
        return fwht128_torch(Q_full), (time.perf_counter() - t0) * 1000.0

    def encode_vernier_4x32(W_h, U, Hr, h_rings, arm: str, ks1: int, ks2: int, delta: int = 3, scale_iters: int = 2):
        """Coupled per-block (blk_K=32, [t4,ni,8]) 2-plane Vernier comparing HYB-4K-D4 vs FAIR alpha-tuned 2x 1MAD 3.33s!"""
        N_cur, K_cur = W_h.shape
        n_blk = K_cur // 32
        s = W_h.pow(2).mean(dim=1).sqrt().clamp_min(1e-8)
        Q_full = torch.empty_like(W_h)
        mul_2d = float(1 << delta)
        inv_2d = float(2.0 ** (-delta))
        # Plane-2 RMS ratio when Plane-2 uses rescaled sigma2 (1.07x) vs same codebook with alpha tuning
        p2_ratio_hyb = rms4k_p2 / rms4k
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        for _ in range(scale_iters):
            W_work = W_h.clone()
            for b in range(n_blk):
                c0, c1 = b * 32, (b + 1) * 32
                R1 = pack_blk32(W_work[:, c0:c1] / s[:, None])
                if arm == "HYB4K_D4_VERN":
                    Q1 = call_fast(R1, h_rings[b], 0, ks1, 10, lu4k_g, rms4k, halo=0)
                    R2 = ((R1 - Q1) * mul_2d) / p2_ratio_hyb
                    Q2 = call_fast(R2, h_rings[b], 0, ks2, 10, lu4k_p2_g, rms4k_p2, halo=0) * p2_ratio_hyb
                    Qt = Q1 + Q2 * inv_2d
                elif arm == "1MAD_333s_VERN_ALPHA115":
                    # Fair s0_mult headroom scaling (dividing by s0_mult > 1 prevents 3.33-sigma clipping!)
                    s0_mult = 1.15 if ks2 == 4 else 1.30
                    Q1 = call_fast(R1 / s0_mult, h_rings[b], 2, ks1, 10, dummy_lut, LOCKED_1MAD_RMS, halo=0) * s0_mult
                    R2 = (R1 - Q1) * mul_2d / s0_mult
                    Q2 = call_fast(R2, h_rings[b], 2, ks2, 10, dummy_lut, LOCKED_1MAD_RMS, halo=0) * s0_mult
                    Qt = Q1 + Q2 * inv_2d
                else:
                    raise ValueError(arm)
                Q_blk = unpack_blk32(Qt, N_cur) * s[:, None]
                Q_full[:, c0:c1] = Q_blk
                if b + 1 < n_blk:
                    err = W_work[:, c0:c1] - Q_blk
                    err_u = torch.linalg.solve_triangular(U[c0:c1, c0:c1].t(), err.t(), upper=False).t()
                    W_work[:, c1:] -= err_u @ U[c0:c1, c1:]
            QH = Q_full @ Hr
            s = s * ((W_h * QH).sum(dim=1) / (Q_full * QH).sum(dim=1).clamp_min(1e-12)).clamp(0.5, 2.0)

        torch.cuda.synchronize(dev)
        return fwht128_torch(Q_full), (time.perf_counter() - t0) * 1000.0

    # Load Layer experts & calib_mixE tokens
    idx_map = json.loads((SNAP / "model.safetensors.index.json").read_text())["weight_map"]
    cal = torch.load(CALIB_DIR / f"layer_{args.layer:02d}.pt", map_location="cpu", weights_only=True)
    X_all, rids = cal["X"], cal["route_ids"]
    counts = torch.bincount(rids.reshape(-1).long(), minlength=384)
    top_eids = torch.topk(counts, args.experts).indices.tolist()
    print(f"[L{args.layer} GPU{args.gpu}] Selected top-{args.experts} experts: {[(e, int(counts[e])) for e in top_eids]}", flush=True)
    w1_cpu, w3_cpu, w2_cpu = load_ds41_experts(args.layer, SNAP, idx_map, dev, expert_ids=top_eids)

    # Single-plane rates using our BVT v4 S schedule (S=2048 on R150/R200, S=1024 on R250/R300, S=256 on R400!)
    rate_cfgs = [("R200", 4, 11), ("R250", 5, 10), ("R300", 6, 10), ("R400", 8, 8)]
    arms = ["PAIR8K", "1MAD_333s_U4096", "HYB8K_D2_WAVA2", "HYB8K_D2_HALO1", "HYB4K_D4_WAVA2"]

    out = {"layer": args.layer, "experts": {}, "summary": {}}
    agg: Dict[Tuple[str, str], List[Dict[str, float]]] = {}
    agg_v: Dict[Tuple[str, str], List[Dict[str, float]]] = {}

    for pos_i, eid in enumerate(top_eids):
        idx_e = torch.where((rids == eid).any(dim=1))[0]
        m_tot = int(idx_e.numel())
        m_cal = int(0.80 * m_tot)
        X_cal = X_all[idx_e[:m_cal]].to(dev, dtype=torch.float32)
        X_val = X_all[idx_e[m_cal:]].to(dev, dtype=torch.float32)

        H13_cal = (X_cal.t() @ X_cal) / max(m_cal, 1)
        H13_cal = 0.5 * (H13_cal + H13_cal.t())
        H13_d = H13_cal + (0.03 * float(H13_cal.diagonal().mean().clamp(min=1e-6))) * torch.eye(5120, device=dev)
        H13_val = (X_val.t() @ X_val) / max(m_tot - m_cal, 1)

        W1 = w1_cpu[pos_i].to(dev, dtype=torch.float32)
        W3 = w3_cpu[pos_i].to(dev, dtype=torch.float32)
        W2 = w2_cpu[pos_i].to(dev, dtype=torch.float32)
        W13 = torch.cat((W1, W3), dim=0)
        W13_h = fwht128_torch(W13)
        W2_h = fwht128_torch(W2)
        U13, Hr13, hr13_rings = prep_ldlq(H13_d)

        A_val_ref = swiglu_cap10(X_val @ W1.t(), X_val @ W3.t())
        Y_val_ref = A_val_ref @ W2.t()
        Y_val_energy = float(Y_val_ref.double().pow(2).sum().item())

        ekey = f"L{args.layer}_e{eid}"
        out["experts"][ekey] = {"m_cal": m_cal, "m_val": m_tot - m_cal, "single": {}, "vernier": {}}

        for rname, ks, sb in rate_cfgs:
            out["experts"][ekey]["single"][rname] = {}
            for arm in arms:
                W13_hat, ms1 = encode_ldlq_4x32(W13_h, U13, Hr13, hr13_rings, arm, ks, sb, scale_iters=2)
                W1_h_q, W3_h_q = W13_hat[:2304], W13_hat[2304:]
                A_cal_q = swiglu_cap10(X_cal @ W1_h_q.t(), X_cal @ W3_h_q.t())
                H2_cal = (A_cal_q.t() @ A_cal_q) / max(m_cal, 1)
                H2_cal = 0.5 * (H2_cal + H2_cal.t())
                lam_s, _ = compute_eff_rank_adaptive_damp(H2_cal, 0.05, n_eff=float(m_cal), dim=2304)
                H2_d = H2_cal + max(lam_s * float(H2_cal.diagonal().mean().item()), 1e-5) * torch.eye(2304, device=dev)
                U2, Hr2, hr2_rings = prep_ldlq(H2_d)
                W2_hat, ms2 = encode_ldlq_4x32(W2_h, U2, Hr2, hr2_rings, arm, ks, sb, scale_iters=2)

                A_val_q = swiglu_cap10(X_val @ W1_h_q.t(), X_val @ W3_h_q.t())
                H2_val = (A_val_q.t() @ A_val_q) / max(m_tot - m_cal, 1)
                Y_val_hat = A_val_q @ W2_hat.t()
                nse = float((Y_val_ref.double() - Y_val_hat.double()).pow(2).sum().item()) / max(Y_val_energy, 1e-30)
                rec = {
                    "w1_db": round(h_sqnr_db(W13, W13_hat, H13_val), 3),
                    "w2_db": round(h_sqnr_db(W2, W2_hat, H2_val), 3),
                    "e2e_db": round(-10.0 * math.log10(max(nse, 1e-30)), 3),
                    "enc_ms": round(ms1 + ms2, 1),
                }
                out["experts"][ekey]["single"][rname][arm] = rec
                agg.setdefault((rname, arm), []).append(rec)
            s_str = " | ".join(f"{a}={out['experts'][ekey]['single'][rname][a]['e2e_db']:.2f}dB({out['experts'][ekey]['single'][rname][a]['enc_ms']:.0f}ms)" for a in arms)
            print(f"  [{ekey} {rname}] {s_str}", flush=True)

        # Fair coupled per-block Vernier 5.0 (3+2) & 6.0 (3+3) on first 2 experts per layer!
        if pos_i < 2:
            for vname, ks1, ks2 in [("V50_3p2", 6, 4), ("V60_3p3", 6, 6)]:
                out["experts"][ekey]["vernier"][vname] = {}
                for varm in ("HYB4K_D4_VERN", "1MAD_333s_VERN_ALPHA115"):
                    W13_hat, ms1 = encode_vernier_4x32(W13_h, U13, Hr13, hr13_rings, varm, ks1, ks2, delta=3, scale_iters=2)
                    W1_h_q, W3_h_q = W13_hat[:2304], W13_hat[2304:]
                    A_cal_q = swiglu_cap10(X_cal @ W1_h_q.t(), X_cal @ W3_h_q.t())
                    H2_cal = (A_cal_q.t() @ A_cal_q) / max(m_cal, 1)
                    H2_cal = 0.5 * (H2_cal + H2_cal.t())
                    lam_s, _ = compute_eff_rank_adaptive_damp(H2_cal, 0.05, n_eff=float(m_cal), dim=2304)
                    H2_d = H2_cal + max(lam_s * float(H2_cal.diagonal().mean().item()), 1e-5) * torch.eye(2304, device=dev)
                    U2, Hr2, hr2_rings = prep_ldlq(H2_d)
                    W2_hat, ms2 = encode_vernier_4x32(W2_h, U2, Hr2, hr2_rings, varm, ks1, ks2, delta=3, scale_iters=2)
                    A_val_q = swiglu_cap10(X_val @ W1_h_q.t(), X_val @ W3_h_q.t())
                    Y_val_hat = A_val_q @ W2_hat.t()
                    nse = float((Y_val_ref.double() - Y_val_hat.double()).pow(2).sum().item()) / max(Y_val_energy, 1e-30)
                    rec = {
                        "w1_db": round(h_sqnr_db(W13, W13_hat, H13_val), 3),
                        "e2e_db": round(-10.0 * math.log10(max(nse, 1e-30)), 3),
                        "enc_ms": round(ms1 + ms2, 1),
                    }
                    out["experts"][ekey]["vernier"][vname][varm] = rec
                    agg_v.setdefault((vname, varm), []).append(rec)
                print(f"  [{ekey} {vname}] HYB4K={out['experts'][ekey]['vernier'][vname]['HYB4K_D4_VERN']['e2e_db']:.2f}dB | "
                      f"1MAD_a115={out['experts'][ekey]['vernier'][vname]['1MAD_333s_VERN_ALPHA115']['e2e_db']:.2f}dB", flush=True)

    for (rname, arm), recs in agg.items():
        out["summary"][f"{rname}:{arm}"] = {
            "mean_w1_db": round(float(np.mean([r["w1_db"] for r in recs])), 3),
            "mean_w2_db": round(float(np.mean([r["w2_db"] for r in recs])), 3),
            "mean_e2e_db": round(float(np.mean([r["e2e_db"] for r in recs])), 3),
            "mean_enc_ms": round(float(np.mean([r["enc_ms"] for r in recs])), 1),
        }
    for (vname, varm), recs in agg_v.items():
        out["summary"][f"VERN:{vname}:{varm}"] = {
            "mean_w1_db": round(float(np.mean([r["w1_db"] for r in recs])), 3),
            "mean_e2e_db": round(float(np.mean([r["e2e_db"] for r in recs])), 3),
            "mean_enc_ms": round(float(np.mean([r["enc_ms"] for r in recs])), 1),
        }

    out_path = OUT_DIR / f"results_bvt4_moduleC_L{args.layer:02d}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"=== [L{args.layer}] DONE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
