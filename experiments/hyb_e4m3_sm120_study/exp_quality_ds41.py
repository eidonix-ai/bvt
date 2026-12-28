#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive HYB-E4M3 vs PAIR8K vs 1MAD-E4M3 Quality, Real-DS41 LDLQ, Coupled Vernier GPTQ,
and QAD Beam-Pruned WAVA Verification Suite.

Runs:
  Exp 1: Locked N(0,1) benchmark (2,097,152 weights, seed=20261227) + bit-exact circular roundtrip
         + QAD Beam-Pruned WAVA ablation + 2-Plane UE8M0 Vernier (4.0..6.0 bpw).
  Exp 2: Real DeepSeek-V4.1-Flash-1214 Layers 0, 10, 30 correlated Hessian LDLQ (80/20 strict held-out split)
         measuring held-out H-SQNR (W1, W2) and full-expert SwiGLU_cap10 E2E-NSE,
         comparing PAIR8K vs HYB-2K-D4 vs HYB-4K-D4 (D=64 & D=32) vs HYB-4K-D2 (no-swap) vs 1MAD (U=4096),
         plus Naive Sequential vs Coupled Per-Block Vernier GPTQ (4.0..6.0 bpw) and Beam-Pruned WAVA!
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
if os.environ.get("BVT_SRC_REF"): sys.path.insert(0, os.environ["BVT_SRC_REF"])
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hyb_codebooks import (
    E4M3_POS_F64,
    HYB_RATE_SPECS,
    ONEMAD_E4M3_RMS,
    PAL_HB16_PREFIX,
    build_hyb_e4m3_lut,
    decode_1mad_e4m3_window_f32_np,
    decode_hyb_window_f32_np,
    extract_circular_windows_np,
    pack_circular_ring_u32,
)
from bvt33.pair8k_codec import PAIR8K_RATE_SPECS, quant_blk32_pair8k_cuda
from trellis_residual.bvt_v3 import QMMA_LANE128_TO_H128, fwht128_torch
from ldlq_helpers import compute_eff_rank_adaptive_damp, load_ds41_experts, swiglu_cap10

DEFAULT_SNAP_1214 = Path(os.environ.get("DS41_SNAPSHOT_DIR", str(Path.home() / ".cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214")))
CALIB_DIR = Path(os.environ.get("DS41_CALIB_DIR", "./calib_mixE"))
LIB_PATH = (Path(__file__).resolve().parent / "libhyb_wava_sm120.so")

_LIB = None


def _get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(LIB_PATH))
        lib.hyb_wava_encode_cuda.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.hyb_wava_encode_cuda.restype = ctypes.c_int
        lib.onemad_u4096_encode_cuda.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.onemad_u4096_encode_cuda.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def build_hb64_tensor(device: torch.device) -> torch.Tensor:
    vals = np.empty(64, dtype=np.float32)
    for idx in range(64):
        hb4 = (idx >> 2) & 0xF
        man2 = idx & 0x3
        code = int(PAL_HB16_PREFIX[hb4]) | man2
        vals[idx] = float(E4M3_POS_F64[code])
    return torch.from_numpy(vals).to(device=device, dtype=torch.float32).contiguous()


class HybCudaContext:
    def __init__(self, device: torch.device, sigma: float = 16.0):
        self.device = device
        self.sigma = float(sigma)
        self.luts: Dict[Tuple[int, bool, float], Tuple[np.ndarray, torch.Tensor, float]] = {}
        self.hb64 = build_hb64_tensor(device)
        self.bp_scratch_u4096 = torch.empty((188, 64, 4096), dtype=torch.uint8, device=device)

    def get_lut(self, lut_bits: int, is_d4: bool, sigma: Optional[float] = None) -> Tuple[np.ndarray, torch.Tensor, float]:
        sig = self.sigma if sigma is None else float(sigma)
        key = (int(lut_bits), bool(is_d4), round(sig, 4))
        if key not in self.luts:
            lu16, lf32, rms = build_hyb_e4m3_lut(lut_bits, is_d4=is_d4, sigma=sig)
            lh2 = torch.from_numpy(lf32).to(device=self.device, dtype=torch.float16).contiguous()
            self.luts[key] = (lu16, lh2, rms)
        return self.luts[key]

    @torch.no_grad()
    def encode_rings(
        self,
        target: torch.Tensor,         # [N, 2*D] fp32 on GPU
        h_diag: torch.Tensor,         # [2*D] fp32 on GPU
        *,
        d_pairs: int,
        k_step: int,
        s_bits: int,
        lut_bits: int = 11,
        codec_mode: int = 0,          # 0=HYB_D4, 1=HYB_D2, 2=1MAD_S<=1024, 3=1MAD_U4096
        sigma: Optional[float] = None,
        u_active: int = 0,
        top_k_fallback: int = 8,
        wava_revs: int = 2,
        return_v: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], float, float]:
        lib = _get_lib()
        N, W = target.shape
        assert W == 2 * d_pairs
        t_c = target.contiguous().float()
        h_c = h_diag.contiguous().float()
        q_out = torch.empty_like(t_c)
        v_out = torch.empty((N, d_pairs), dtype=torch.uint8, device=self.device) if return_v else None
        closed_cnt = torch.zeros((1,), dtype=torch.int32, device=self.device)
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        if codec_mode == 3:
            assert d_pairs == 64 and s_bits == 12
            grid = min(N, 188)
            rc = lib.onemad_u4096_encode_cuda(
                ctypes.c_void_p(t_c.data_ptr()),
                ctypes.c_void_p(h_c.data_ptr()),
                ctypes.c_void_p(self.hb64.data_ptr()),
                ctypes.c_void_p(self.bp_scratch_u4096.data_ptr()),
                ctypes.c_void_p(q_out.data_ptr()),
                ctypes.c_void_p(v_out.data_ptr()) if v_out is not None else None,
                ctypes.c_void_p(closed_cnt.data_ptr()),
                int(N), int(grid), int(d_pairs), int(k_step),
                0, int(wava_revs), stream_ptr,
            )
            assert rc == 0, f"onemad_u4096_encode_cuda failed: {rc}"
        else:
            if codec_mode < 2:
                _, lh2, _ = self.get_lut(lut_bits, is_d4=(codec_mode == 0), sigma=sigma)
                lut_ptr = ctypes.c_void_p(lh2.data_ptr())
                hb_ptr = None
            else:
                lut_ptr = None
                hb_ptr = ctypes.c_void_p(self.hb64.data_ptr())
            rc = lib.hyb_wava_encode_cuda(
                ctypes.c_void_p(t_c.data_ptr()),
                ctypes.c_void_p(h_c.data_ptr()),
                lut_ptr,
                hb_ptr,
                ctypes.c_void_p(q_out.data_ptr()),
                ctypes.c_void_p(v_out.data_ptr()) if v_out is not None else None,
                ctypes.c_void_p(closed_cnt.data_ptr()),
                int(N), int(d_pairs), int(k_step), int(s_bits),
                int(lut_bits), int(codec_mode), int(u_active),
                int(top_k_fallback), 0, int(wava_revs), stream_ptr,
            )
            assert rc == 0, f"hyb_wava_encode_cuda failed: {rc}"
        torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        closure_pct = 100.0 * float(closed_cnt.item()) / max(N, 1)
        return q_out, v_out, elapsed_ms, closure_pct


def sqnr_db_from_err(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    sig = float(x.double().pow(2).sum().item())
    err = float((x.double() - x_hat.double()).pow(2).sum().item())
    return 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30))


def h_sqnr_db(W: torch.Tensor, W_hat: torch.Tensor, H: torch.Tensor) -> float:
    """Held-out Hessian-weighted SQNR: 10 log10(tr(W H W^T) / tr((W-W_hat) H (W-W_hat)^T))."""
    Wf = W.double()
    Ef = (W - W_hat).double()
    Hf = H.double()
    sig = float(((Wf @ Hf) * Wf).sum().item())
    err = float(((Ef @ Hf) * Ef).sum().item())
    return 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30))


@torch.no_grad()
def run_exp1_gaussian(ctx: HybCudaContext, n_rows: int = 16384, seed: int = 20261227) -> Dict[str, Any]:
    """Exp 1: Locked 2,097,152 N(0,1) benchmark (16,384 x 128) matching D-Rock's protocol."""
    dev = ctx.device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    X = torch.randn((n_rows, 128), generator=gen, dtype=torch.float32).to(dev)
    h128 = torch.ones((128,), device=dev, dtype=torch.float32)
    h64 = torch.ones((64,), device=dev, dtype=torch.float32)
    h32 = torch.ones((32,), device=dev, dtype=torch.float32)

    out: Dict[str, Any] = {"n_weights": n_rows * 128, "seed": seed, "single_plane": {}, "beam_qad": {}, "vernier": {}}

    # 1a. Bit-exact circular roundtrip check across all 6 rates for HYB-4K-D4 (D=64 & D=32) + D2 + 1MAD
    print("\n=== [Exp 1a] Bit-Exact Circular Roundtrip Verification ===", flush=True)
    for d_pairs in (64, 32):
        sub = X[:64].reshape(-1, 2 * d_pairs)
        h_sub = h128 if d_pairs == 64 else h64
        for rid, sp in HYB_RATE_SPECS.items():
            lu16, _, rms = ctx.get_lut(11, is_d4=True)
            q_gpu, v_gpu, _, _ = ctx.encode_rings(
                sub * rms, h_sub, d_pairs=d_pairs, k_step=sp.k_step, s_bits=sp.s_bits,
                lut_bits=11, codec_mode=0, return_v=True,
            )
            words = pack_circular_ring_u32(v_gpu.cpu().numpy(), sp.k_step, sp.s_bits)
            wins = extract_circular_windows_np(words, d_pairs, sp.k_step, sp.s_bits)
            q_ref = decode_hyb_window_f32_np(wins, lu16, 11, is_d4=True).reshape(-1, 2 * d_pairs)
            max_diff = float(np.max(np.abs(q_gpu.cpu().numpy() - q_ref)))
            assert max_diff == 0.0, f"Roundtrip mismatch D={d_pairs} {sp.name}: {max_diff}"
    # Also check D2 & 1MAD-U4096 roundtrip at R250
    lu16_d2, _, rms_d2 = ctx.get_lut(11, is_d4=False)
    q_d2, v_d2, _, _ = ctx.encode_rings(X[:64] * rms_d2, h128, d_pairs=64, k_step=5, s_bits=10, lut_bits=11, codec_mode=1, return_v=True)
    wins_d2 = extract_circular_windows_np(pack_circular_ring_u32(v_d2.cpu().numpy(), 5, 10), 64, 5, 10)
    assert float(np.max(np.abs(q_d2.cpu().numpy() - decode_hyb_window_f32_np(wins_d2, lu16_d2, 11, is_d4=False).reshape(-1, 128)))) == 0.0
    q_1m, v_1m, _, _ = ctx.encode_rings(X[:64] * ONEMAD_E4M3_RMS, h128, d_pairs=64, k_step=5, s_bits=12, codec_mode=3, return_v=True)
    wins_1m = extract_circular_windows_np(pack_circular_ring_u32(v_1m.cpu().numpy(), 5, 12), 64, 5, 12)
    assert float(np.max(np.abs(q_1m.cpu().numpy() - decode_1mad_e4m3_window_f32_np(wins_1m).reshape(-1, 128)))) == 0.0
    print("PASS: 0.000000 max abs roundtrip error across all HYB-D4 (D=64/D=32), HYB-D2, and 1MAD-U4096!", flush=True)

    # Optimal continuous FP16 per-row scale (exact protocol: 1 FP16 scale per 128-weight row)
    def eval_with_fp16_row_scale(X_mat: torch.Tensor, Q_mat: torch.Tensor) -> float:
        num = (X_mat * Q_mat).sum(dim=1)
        den = Q_mat.pow(2).sum(dim=1).clamp(min=1e-12)
        s0 = (num / den).to(torch.float16).float()
        return sqnr_db_from_err(X_mat, Q_mat * s0[:, None])

    # 1b. Single-plane sweep 1.5 .. 4.0 bpw
    print("\n=== [Exp 1b] Single-Plane N(0,1) Sweep (2,097,152 weights) ===", flush=True)
    arms = [
        ("PAIR8K_8K_D16",     "pair8k", 16, 12, -1),
        ("HYB_2K_D4_D64",     "hyb",    64, 10, 0),
        ("HYB_4K_D4_D64",     "hyb",    64, 11, 0),
        ("HYB_4K_D4_D32",     "hyb",    32, 11, 0),
        ("HYB_4K_D2_D64",     "hyb",    64, 11, 1),
        ("1MAD_S1024_D64",    "1mad_s", 64, 10, 2),
        ("1MAD_U4096_D64",    "1mad_u", 64, 12, 3),
    ]
    for rid, sp in HYB_RATE_SPECS.items():
        row_res: Dict[str, Any] = {}
        for arm_name, kind, dp, lb, cm in arms:
            if kind == "pair8k":
                if rid not in PAIR8K_RATE_SPECS:
                    continue
                psp = PAIR8K_RATE_SPECS[rid]
                scale_in = 1.0 / (psp.g_nom / 0.94)
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                q32, _ = quant_blk32_pair8k_cuda((X * scale_in).reshape(-1, 32), h32, rid, return_v_steps=False, top_k_fallback=8)
                torch.cuda.synchronize(dev)
                ms = (time.perf_counter() - t0) * 1000.0
                sq = eval_with_fp16_row_scale(X, q32.reshape(n_rows, 128))
                row_res[arm_name] = {"sqnr_db": round(sq, 3), "ms": round(ms, 1)}
            elif kind == "1mad_u":
                if sp.k_step < 4:
                    continue
                # Warmup small
                ctx.encode_rings(X[:32] * ONEMAD_E4M3_RMS, h128, d_pairs=64, k_step=sp.k_step, s_bits=12, codec_mode=3)
                q, _, ms, cl = ctx.encode_rings(X * ONEMAD_E4M3_RMS, h128, d_pairs=64, k_step=sp.k_step, s_bits=12, codec_mode=3)
                sq = eval_with_fp16_row_scale(X, q)
                row_res[arm_name] = {"sqnr_db": round(sq, 3), "ms": round(ms, 1), "closure_pct": round(cl, 2)}
            elif kind == "1mad_s":
                ctx.encode_rings(X[:32] * ONEMAD_E4M3_RMS, h128, d_pairs=64, k_step=sp.k_step, s_bits=sp.s_bits, codec_mode=2)
                q, _, ms, cl = ctx.encode_rings(X * ONEMAD_E4M3_RMS, h128, d_pairs=64, k_step=sp.k_step, s_bits=sp.s_bits, codec_mode=2)
                sq = eval_with_fp16_row_scale(X, q)
                row_res[arm_name] = {"sqnr_db": round(sq, 3), "ms": round(ms, 1), "closure_pct": round(cl, 2)}
            else:
                _, _, rms = ctx.get_lut(lb, is_d4=(cm == 0))
                # Slight variance matching: optimal random codebook prior has std sqrt(1 - D) -> scale input by rms / sqrt(1 - 2^(-2R))
                # Keep simple exact rms scaling (matches continuous per-row s0 optimization!)
                X_in = (X * rms).reshape(-1, 2 * dp)
                h_in = h128 if dp == 64 else h64
                ctx.encode_rings(X_in[:64], h_in, d_pairs=dp, k_step=sp.k_step, s_bits=sp.s_bits, lut_bits=lb, codec_mode=cm)
                q, _, ms, cl = ctx.encode_rings(X_in, h_in, d_pairs=dp, k_step=sp.k_step, s_bits=sp.s_bits, lut_bits=lb, codec_mode=cm)
                sq = eval_with_fp16_row_scale(X, q.reshape(n_rows, 128))
                row_res[arm_name] = {"sqnr_db": round(sq, 3), "ms": round(ms, 1), "closure_pct": round(cl, 2)}
        out["single_plane"][sp.name] = row_res
        summary = " | ".join(f"{k}: {v['sqnr_db']:.3f}dB ({v['ms']:.0f}ms)" for k, v in row_res.items())
        print(f"  {sp.name} ({sp.bpw:.1f} bpw): {summary}", flush=True)

    # 1c. Encoder-only Beam-Pruned WAVA on HYB-4K-D4 (S=1024, D=64) -> QAD re-snapping speedup!
    print("\n=== [Exp 1c] Beam-Pruned WAVA on HYB-4K-D4 (S=1024, ZERO Decoder Change!) ===", flush=True)
    _, _, rms4k = ctx.get_lut(11, is_d4=True)
    X_rms = X * rms4k
    for rid in (1, 3, 5):  # R200, R250, R300 (all S=1024)
        sp = HYB_RATE_SPECS[rid]
        b_res = {}
        base_ms = None
        base_sq = None
        for u_act in (1024, 512, 256, 128):
            ctx.encode_rings(X_rms[:64], h128, d_pairs=64, k_step=sp.k_step, s_bits=10, lut_bits=11, codec_mode=0, u_active=u_act)
            q, _, ms, cl = ctx.encode_rings(X_rms, h128, d_pairs=64, k_step=sp.k_step, s_bits=10, lut_bits=11, codec_mode=0, u_active=u_act)
            sq = eval_with_fp16_row_scale(X, q)
            if base_ms is None:
                base_ms, base_sq = ms, sq
            b_res[f"U{u_act}"] = {
                "sqnr_db": round(sq, 3),
                "delta_db": round(sq - base_sq, 3),
                "ms": round(ms, 1),
                "speedup": round(base_ms / max(ms, 0.1), 2),
                "closure_pct": round(cl, 2),
            }
        out["beam_qad"][sp.name] = b_res
        s_str = " | ".join(f"{k}: {v['sqnr_db']:.3f}dB ({v['delta_db']:+.3f}dB, {v['speedup']:.2f}x, {v['ms']:.0f}ms)" for k, v in b_res.items())
        print(f"  {sp.name}: {s_str}", flush=True)

    # 1d. 2-Plane Hardware UE8M0 Vernier RVQ (4.0, 4.5, 5.0, 6.0 bpw, 0 extra scale bytes!)
    print("\n=== [Exp 1d] 2-Plane Hardware UE8M0 Vernier RVQ on N(0,1) ===", flush=True)
    vernier_configs = [
        ("4.0_20+20_d2", 1, 1, 2),
        ("4.5_25+20_d2", 3, 1, 2),
        ("5.0_25+25_d2", 3, 3, 2),
        ("5.0_30+20_d3", 5, 1, 3),
        ("6.0_30+30_d3", 5, 5, 3),
    ]
    for vname, r1, r2, delta in vernier_configs:
        sp1, sp2 = HYB_RATE_SPECS[r1], HYB_RATE_SPECS[r2]
        vres = {}
        for arm_name, lb, cm in [("HYB_2K_D4", 10, 0), ("HYB_4K_D4", 11, 0), ("1MAD_U4096", 12, 3)]:
            if cm == 3:
                rms1 = ONEMAD_E4M3_RMS
                q1, _, ms1, _ = ctx.encode_rings(X * rms1, h128, d_pairs=64, k_step=sp1.k_step, s_bits=12, codec_mode=3)
                # Optimal plane-1 scale s0
                s0 = ((X * q1).sum(dim=1) / q1.pow(2).sum(dim=1).clamp(min=1e-12)).to(torch.float16).float()
                res_scaled = ((X - q1 * s0[:, None]) / s0[:, None]) * float(1 << delta)
                q2, _, ms2, _ = ctx.encode_rings(res_scaled, h128, d_pairs=64, k_step=sp2.k_step, s_bits=12, codec_mode=3)
            else:
                _, _, rms1 = ctx.get_lut(lb, is_d4=True, sigma=ctx.sigma)
                q1, _, ms1, _ = ctx.encode_rings(X * rms1, h128, d_pairs=64, k_step=sp1.k_step, s_bits=sp1.s_bits, lut_bits=lb, codec_mode=0)
                s0 = ((X * q1).sum(dim=1) / q1.pow(2).sum(dim=1).clamp(min=1e-12)).to(torch.float16).float()
                res_scaled = ((X - q1 * s0[:, None]) / s0[:, None]) * float(1 << delta)
                # Canonical Plane-2 residual sigma: lo_half (R1=2.5, d=2 -> ~0.75*sigma) vs lo_int (R1 in {2,3}, d={2,3} -> ~1.07*sigma)
                sig2 = float(res_scaled.std().item())
                q2, _, ms2, _ = ctx.encode_rings(res_scaled, h128, d_pairs=64, k_step=sp2.k_step, s_bits=sp2.s_bits, lut_bits=lb, codec_mode=0, sigma=sig2)
            # Re-solve exact single FP16 row scale s0 for Q_tot = q1 + 2^-delta * q2
            q_tot = q1 + q2 * float(2.0 ** (-delta))
            sq = eval_with_fp16_row_scale(X, q_tot)
            vres[arm_name] = {"sqnr_db": round(sq, 3), "ms": round(ms1 + ms2, 1)}
        out["vernier"][vname] = vres
        s_str = " | ".join(f"{k}: {v['sqnr_db']:.3f}dB ({v['ms']:.0f}ms)" for k, v in vres.items())
        print(f"  {vname}: {s_str}", flush=True)

    return out


# =============================================================================
# Exp 2: Real DeepSeek-V4.1-Flash-1214 Layers 0, 10, 30 LDLQ + Coupled Vernier GPTQ
# =============================================================================

@torch.no_grad()
def build_lane_ordered_d64_perm(K: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Permute every FWHT128 block into lane-ordered [lane0(32w) | lane1(32w) | lane2(32w) | lane3(32w)]
    matching m16n8k32 register layout (exact same QMMA_LANE128_TO_H128 permutation!).
    A single D=64 ring spans all 128 weights of one FWHT128 block with ZERO warp shuffles."""
    perm = (
        torch.arange(K // 128, device=device)[:, None] * 128
        + torch.from_numpy(QMMA_LANE128_TO_H128).to(device)[None, :]
    ).reshape(-1)
    inv_perm = torch.argsort(perm)
    return perm, inv_perm


@torch.no_grad()
def ldlq_encode_matrix_single(
    ctx: HybCudaContext,
    W: torch.Tensor,            # [N, K] fp32 on GPU
    H_cal: torch.Tensor,        # [K, K] fp32 on GPU (already damped!)
    *,
    kind: str,                  # "pair8k", "hyb", "1mad_u"
    rate_id: int,
    d_pairs: int = 64,
    lut_bits: int = 11,
    codec_mode: int = 0,
    u_active: int = 0,
    scale_iters: int = 2,
) -> Tuple[torch.Tensor, float]:
    """Exact Block LDLQ in FWHT128 + m16n8k32 lane-ordered space. Returns (W_hat, encode_ms)."""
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
        H_enc = H_enc + (0.05 * dm) * torch.eye(K, device=dev, dtype=torch.float32)
        L_chol = torch.linalg.cholesky(H_enc)

    blk = 32 if kind == "pair8k" else (2 * d_pairs)  # 32 for PAIR8K, 64 for D=32, 128 for D=64
    n_blk = K // blk
    L_diag = torch.diagonal(L_chol).clamp(min=1e-6)
    h_diag = L_diag * L_diag
    eye_b = torch.eye(blk, device=dev, dtype=torch.float32)
    L_blk_inv = torch.empty((n_blk, blk, blk), device=dev, dtype=torch.float32)
    for b in range(n_blk):
        L_blk_inv[b] = torch.linalg.solve_triangular(L_chol[b * blk : (b + 1) * blk, b * blk : (b + 1) * blk], eye_b, upper=False)

    if kind == "pair8k":
        sp = PAIR8K_RATE_SPECS[rate_id]
        rms_cb = 1.0 / (sp.g_nom / 0.94)
    elif kind == "1mad_u":
        sp = HYB_RATE_SPECS[rate_id]
        rms_cb = ONEMAD_E4M3_RMS
    else:
        sp = HYB_RATE_SPECS[rate_id]
        _, _, rms_cb = ctx.get_lut(lut_bits, is_d4=(codec_mode == 0))

    rms_row = W_enc.pow(2).mean(dim=1).sqrt().clamp(min=1e-8)
    row_scale = (rms_row / rms_cb).to(torch.float16).float().clamp(min=1e-6)
    Q_best = torch.empty_like(W_enc)

    total_enc_ms = 0.0
    for _ in range(scale_iters):
        acc_res = torch.zeros((N, K), device=dev, dtype=torch.float32)
        for b in range(n_blk - 1, -1, -1):
            c0, c1 = b * blk, (b + 1) * blk
            w_t = W_enc[:, c0:c1] + acc_res[:, c0:c1] @ L_blk_inv[b]
            target = w_t / row_scale[:, None]
            if kind == "pair8k":
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                q_b, _ = quant_blk32_pair8k_cuda(target, h_diag[c0:c1], rate_id, return_v_steps=False, top_k_fallback=8)
                torch.cuda.synchronize(dev)
                total_enc_ms += (time.perf_counter() - t0) * 1000.0
            elif kind == "1mad_u":
                q_b, _, ms, _ = ctx.encode_rings(target, h_diag[c0:c1], d_pairs=64, k_step=sp.k_step, s_bits=12, codec_mode=3)
                total_enc_ms += ms
            else:
                q_b, _, ms, _ = ctx.encode_rings(
                    target, h_diag[c0:c1], d_pairs=d_pairs, k_step=sp.k_step, s_bits=sp.s_bits,
                    lut_bits=lut_bits, codec_mode=codec_mode, u_active=u_active,
                )
                total_enc_ms += ms
            Q_best[:, c0:c1] = q_b
            err_b = W_enc[:, c0:c1] - q_b * row_scale[:, None]
            if b > 0:
                acc_res[:, :c0].addmm_(err_b, L_chol[c0:c1, :c0])

        # Exact closed-form H-weighted FP16 row scale update
        QH = Q_best @ H_enc
        rs_opt = ((W_enc * QH).sum(dim=1) / (Q_best * QH).sum(dim=1).clamp(min=1e-12)).clamp(min=1e-6)
        row_scale = rs_opt.to(torch.float16).float().clamp(min=1e-6)

    W_q_enc = Q_best * row_scale[:, None]
    W_hat = fwht128_torch(W_q_enc.index_select(1, inv_perm))
    return W_hat, total_enc_ms


@torch.no_grad()
def ldlq_encode_matrix_vernier(
    ctx: HybCudaContext,
    W: torch.Tensor,
    H_cal: torch.Tensor,
    *,
    r1: int,
    r2: int,
    delta: int,
    coupled: bool,
    lut_bits: int = 11,
    codec_mode: int = 0,
    scale_iters: int = 2,
) -> Tuple[torch.Tensor, float]:
    """Compare Naive Sequential 2-Pass Vernier LDLQ vs Coupled Per-Block (K=128) Vernier LDLQ!"""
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
        H_enc = H_enc + (0.05 * dm) * torch.eye(K, device=dev, dtype=torch.float32)
        L_chol = torch.linalg.cholesky(H_enc)

    blk = 128
    n_blk = K // blk
    L_diag = torch.diagonal(L_chol).clamp(min=1e-6)
    h_diag = L_diag * L_diag
    eye_b = torch.eye(blk, device=dev, dtype=torch.float32)
    L_blk_inv = torch.empty((n_blk, blk, blk), device=dev, dtype=torch.float32)
    for b in range(n_blk):
        L_blk_inv[b] = torch.linalg.solve_triangular(L_chol[b * blk : (b + 1) * blk, b * blk : (b + 1) * blk], eye_b, upper=False)

    sp1, sp2 = HYB_RATE_SPECS[r1], HYB_RATE_SPECS[r2]
    _, _, rms1 = ctx.get_lut(lut_bits, is_d4=(codec_mode == 0), sigma=ctx.sigma)
    # Plane-2 residual sigma aligned to 2^delta * sigma_res
    # R1=2.0 (~11.55 dB -> 0.2645 * 4 = 1.058), R1=2.5 (~14.52 dB -> 0.188 * 4 = 0.752), R1=3.0 (~17.49 dB -> 0.1335 * 8 = 1.068)
    sig2_mult = {1: 1.06, 3: 0.75, 5: 1.07}[r1]
    sig2 = ctx.sigma * sig2_mult

    rms_row = W_enc.pow(2).mean(dim=1).sqrt().clamp(min=1e-8)
    row_scale = (rms_row / rms1).to(torch.float16).float().clamp(min=1e-6)
    inv_2d = float(2.0 ** (-delta))
    mul_2d = float(1 << delta)
    total_ms = 0.0

    if not coupled:
        # NAIVE SEQUENTIAL 2-PASS: full LDLQ pass for Plane 1 -> residual -> full LDLQ pass for Plane 2
        Q1 = torch.empty_like(W_enc)
        for _ in range(scale_iters):
            acc = torch.zeros((N, K), device=dev, dtype=torch.float32)
            for b in range(n_blk - 1, -1, -1):
                c0, c1 = b * blk, (b + 1) * blk
                w_t = W_enc[:, c0:c1] + acc[:, c0:c1] @ L_blk_inv[b]
                q_b, _, ms, _ = ctx.encode_rings(w_t / row_scale[:, None], h_diag[c0:c1], d_pairs=64, k_step=sp1.k_step, s_bits=sp1.s_bits, lut_bits=lut_bits, codec_mode=codec_mode)
                total_ms += ms
                Q1[:, c0:c1] = q_b
                if b > 0:
                    acc[:, :c0].addmm_(W_enc[:, c0:c1] - q_b * row_scale[:, None], L_chol[c0:c1, :c0])
            QH = Q1 @ H_enc
            row_scale = ((W_enc * QH).sum(dim=1) / (Q1 * QH).sum(dim=1).clamp(min=1e-12)).clamp(min=1e-6).to(torch.float16).float().clamp(min=1e-6)

        R_rem = W_enc - Q1 * row_scale[:, None]
        Q2 = torch.empty_like(W_enc)
        acc2 = torch.zeros((N, K), device=dev, dtype=torch.float32)
        for b in range(n_blk - 1, -1, -1):
            c0, c1 = b * blk, (b + 1) * blk
            r_t = R_rem[:, c0:c1] + acc2[:, c0:c1] @ L_blk_inv[b]
            q2_b, _, ms, _ = ctx.encode_rings((r_t / row_scale[:, None]) * mul_2d, h_diag[c0:c1], d_pairs=64, k_step=sp2.k_step, s_bits=sp2.s_bits, lut_bits=lut_bits, codec_mode=codec_mode, sigma=sig2)
            total_ms += ms
            Q2[:, c0:c1] = q2_b
            if b > 0:
                acc2[:, :c0].addmm_(R_rem[:, c0:c1] - q2_b * (row_scale[:, None] * inv_2d), L_chol[c0:c1, :c0])
        Q_tot = Q1 + Q2 * inv_2d
        QH = Q_tot @ H_enc
        row_scale = ((W_enc * QH).sum(dim=1) / (Q_tot * QH).sum(dim=1).clamp(min=1e-12)).clamp(min=1e-6).to(torch.float16).float().clamp(min=1e-6)
    else:
        # COUPLED PER-BLOCK VERNIER LDLQ (Brandon's fix!):
        # Encode Plane 1 + Plane 2 inside EACH K=128 block and propagate ONLY the tiny combined residual!
        Q_tot = torch.empty_like(W_enc)
        for _ in range(scale_iters):
            acc = torch.zeros((N, K), device=dev, dtype=torch.float32)
            for b in range(n_blk - 1, -1, -1):
                c0, c1 = b * blk, (b + 1) * blk
                w_t = W_enc[:, c0:c1] + acc[:, c0:c1] @ L_blk_inv[b]
                target1 = w_t / row_scale[:, None]
                q1_b, _, ms1, _ = ctx.encode_rings(target1, h_diag[c0:c1], d_pairs=64, k_step=sp1.k_step, s_bits=sp1.s_bits, lut_bits=lut_bits, codec_mode=codec_mode)
                target2 = (target1 - q1_b) * mul_2d
                q2_b, _, ms2, _ = ctx.encode_rings(target2, h_diag[c0:c1], d_pairs=64, k_step=sp2.k_step, s_bits=sp2.s_bits, lut_bits=lut_bits, codec_mode=codec_mode, sigma=sig2)
                total_ms += (ms1 + ms2)
                qt_b = q1_b + q2_b * inv_2d
                Q_tot[:, c0:c1] = qt_b
                if b > 0:
                    acc[:, :c0].addmm_(W_enc[:, c0:c1] - qt_b * row_scale[:, None], L_chol[c0:c1, :c0])
            QH = Q_tot @ H_enc
            row_scale = ((W_enc * QH).sum(dim=1) / (Q_tot * QH).sum(dim=1).clamp(min=1e-12)).clamp(min=1e-6).to(torch.float16).float().clamp(min=1e-6)

    W_hat = fwht128_torch((Q_tot * row_scale[:, None]).index_select(1, inv_perm))
    return W_hat, total_ms


@torch.no_grad()
def run_exp2_ds41_real(ctx: HybCudaContext, layers: List[int], experts_per_layer: int = 3) -> Dict[str, Any]:
    """Exp 2: Real DS41 correlated Hessian LDLQ + Held-Out SwiGLU_cap10 E2E-NSE across Layers 0, 10, 30."""
    dev = ctx.device
    idx_json = json.loads((DEFAULT_SNAP_1214 / "model.safetensors.index.json").read_text())
    wmap = idx_json["weight_map"]
    results: Dict[str, Any] = {"layers": {}, "agg_single": {}, "agg_vernier": {}, "agg_beam": {}}

    single_arms = [
        ("PAIR8K_8K_D16",  "pair8k", 16, 12, -1, 0),
        ("HYB_2K_D4_D64",  "hyb",    64, 10,  0, 0),
        ("HYB_4K_D4_D64",  "hyb",    64, 11,  0, 0),
        ("HYB_4K_D4_D32",  "hyb",    32, 11,  0, 0),
        ("HYB_4K_D2_D64",  "hyb",    64, 11,  1, 0),
        ("1MAD_U4096_D64", "1mad_u", 64, 12,  3, 0),
    ]
    single_rates = [1, 3, 5, 7]  # R200 (2.0), R250 (2.5), R300 (3.0), R400 (4.0)

    vernier_arms = [
        ("4.0_20+20_seq", 1, 1, 2, False),
        ("4.0_20+20_cpl", 1, 1, 2, True),
        ("4.5_25+20_seq", 3, 1, 2, False),
        ("4.5_25+20_cpl", 3, 1, 2, True),
        ("5.0_25+25_cpl", 3, 3, 2, True),
        ("5.0_30+20_cpl", 5, 1, 3, True),
        ("6.0_30+30_seq", 5, 5, 3, False),
        ("6.0_30+30_cpl", 5, 5, 3, True),
    ]

    all_single_records: Dict[Tuple[str, str], List[Dict[str, float]]] = {}
    all_vernier_records: Dict[str, List[Dict[str, float]]] = {}
    all_beam_records: Dict[Tuple[str, int], List[Dict[str, float]]] = {}

    for layer in layers:
        print(f"\n================ [Exp 2] Real DS41 Layer {layer} ================", flush=True)
        cal = torch.load(CALIB_DIR / f"layer_{layer:02d}.pt", map_location="cpu", weights_only=True)
        X_all = cal["X"]              # [101340, 5120] bf16
        rids = cal["route_ids"]       # [101340, 6] int16
        # Pick top-K hottest experts in this layer so both 80% cal and 20% held-out have rich tokens!
        flat_r = rids.reshape(-1).long()
        counts = torch.bincount(flat_r, minlength=384)
        top_eids = torch.topk(counts, experts_per_layer).indices.tolist()
        print(f"  Selected top-{experts_per_layer} experts: {[(e, int(counts[e])) for e in top_eids]}", flush=True)

        w1_cpu, w3_cpu, w2_cpu = load_ds41_experts(layer, DEFAULT_SNAP_1214, wmap, dev, expert_ids=top_eids)
        layer_res = {}

        for pos_i, eid in enumerate(top_eids):
            mask_e = (rids == eid).any(dim=1)
            idx_e = torch.where(mask_e)[0]
            m_tot = int(idx_e.numel())
            # Strict 80/20 calibration vs held-out split
            m_cal = int(0.80 * m_tot)
            X_cal = X_all[idx_e[:m_cal]].to(device=dev, dtype=torch.float32)
            X_val = X_all[idx_e[m_cal:]].to(device=dev, dtype=torch.float32)

            # Cal & Held-out H_fc1
            H_fc1_cal = (X_cal.t() @ X_cal) / max(m_cal, 1)
            H_fc1_cal = 0.5 * (H_fc1_cal + H_fc1_cal.t())
            lam1 = 0.03 * float(H_fc1_cal.diagonal().mean().clamp(min=1e-6).item())
            H_fc1_cal_d = H_fc1_cal + lam1 * torch.eye(5120, device=dev, dtype=torch.float32)
            H_fc1_val = (X_val.t() @ X_val) / max(m_tot - m_cal, 1)

            W1 = w1_cpu[pos_i].to(device=dev, dtype=torch.float32)  # [2304, 5120]
            W3 = w3_cpu[pos_i].to(device=dev, dtype=torch.float32)  # [2304, 5120]
            W2 = w2_cpu[pos_i].to(device=dev, dtype=torch.float32)  # [5120, 2304]
            W13 = torch.cat((W1, W3), dim=0)                        # [4608, 5120]

            # Exact FP32 reference expert output on strict held-out tokens
            A_val_ref = swiglu_cap10(X_val @ W1.t(), X_val @ W3.t())
            Y_val_ref = A_val_ref @ W2.t()
            Y_val_energy = float(Y_val_ref.double().pow(2).sum().item())

            exp_key = f"L{layer}_e{eid}"
            layer_res[exp_key] = {"m_cal": m_cal, "m_val": m_tot - m_cal, "single": {}, "vernier": {}, "beam": {}}

            # 2a. Single-plane arms at 2.0, 2.5, 3.0, 4.0 bpw
            for rid in single_rates:
                rname = HYB_RATE_SPECS[rid].name
                layer_res[exp_key]["single"][rname] = {}
                for arm_name, kind, dp, lb, cm, ua in single_arms:
                    W13_hat, ms1 = ldlq_encode_matrix_single(
                        ctx, W13, H_fc1_cal_d, kind=kind, rate_id=rid,
                        d_pairs=dp, lut_bits=lb, codec_mode=cm, u_active=ua, scale_iters=2,
                    )
                    W1_hat, W3_hat = W13_hat[:2304], W13_hat[2304:]
                    # Uncoupled H_mid from quantized post-activation A_q on cal tokens
                    A_cal_q = swiglu_cap10(X_cal @ W1_hat.t(), X_cal @ W3_hat.t())
                    H_mid_cal = (A_cal_q.t() @ A_cal_q) / max(m_cal, 1)
                    H_mid_cal = 0.5 * (H_mid_cal + H_mid_cal.t())
                    lam_s, _ = compute_eff_rank_adaptive_damp(H_mid_cal, 0.05, n_eff=float(m_cal), dim=2304)
                    lam2 = max(lam_s * float(H_mid_cal.diagonal().mean().item()), 1e-5)
                    H_mid_cal_d = H_mid_cal + lam2 * torch.eye(2304, device=dev, dtype=torch.float32)

                    W2_hat, ms2 = ldlq_encode_matrix_single(
                        ctx, W2, H_mid_cal_d, kind=kind, rate_id=rid,
                        d_pairs=dp, lut_bits=lb, codec_mode=cm, u_active=ua, scale_iters=2,
                    )

                    # Strict held-out metrics!
                    A_val_q = swiglu_cap10(X_val @ W1_hat.t(), X_val @ W3_hat.t())
                    H_mid_val = (A_val_q.t() @ A_val_q) / max(m_tot - m_cal, 1)
                    Y_val_hat = A_val_q @ W2_hat.t()
                    nse_e2e = float((Y_val_ref.double() - Y_val_hat.double()).pow(2).sum().item()) / max(Y_val_energy, 1e-30)
                    e2e_db = -10.0 * math.log10(max(nse_e2e, 1e-30))
                    w1_hsqnr = h_sqnr_db(W13, W13_hat, H_fc1_val)
                    w2_hsqnr = h_sqnr_db(W2, W2_hat, H_mid_val)

                    rec = {
                        "w1_hsqnr_db": round(w1_hsqnr, 3),
                        "w2_hsqnr_db": round(w2_hsqnr, 3),
                        "e2e_sqnr_db": round(e2e_db, 3),
                        "e2e_nse": round(nse_e2e, 6),
                        "enc_ms": round(ms1 + ms2, 1),
                    }
                    layer_res[exp_key]["single"][rname][arm_name] = rec
                    all_single_records.setdefault((rname, arm_name), []).append(rec)

                s_line = " | ".join(
                    f"{a}: E2E={layer_res[exp_key]['single'][rname][a]['e2e_sqnr_db']:.2f}dB "
                    f"(W1={layer_res[exp_key]['single'][rname][a]['w1_hsqnr_db']:.2f}, "
                    f"{layer_res[exp_key]['single'][rname][a]['enc_ms']:.0f}ms)"
                    for a, *_ in single_arms
                )
                print(f"  {exp_key} {rname}: {s_line}", flush=True)

            # 2b. Vernier GPTQ Trap Check (Sequential vs Coupled Per-Block on HYB-4K-D4)
            # Run on first 2 experts per layer (6 real experts = 18 real matrices)
            if pos_i < 2:
                for vname, r1, r2, delta, is_cpl in vernier_arms:
                    W13_hat, ms1 = ldlq_encode_matrix_vernier(
                        ctx, W13, H_fc1_cal_d, r1=r1, r2=r2, delta=delta, coupled=is_cpl, lut_bits=11, codec_mode=0, scale_iters=2,
                    )
                    W1_hat, W3_hat = W13_hat[:2304], W13_hat[2304:]
                    A_cal_q = swiglu_cap10(X_cal @ W1_hat.t(), X_cal @ W3_hat.t())
                    H_mid_cal = (A_cal_q.t() @ A_cal_q) / max(m_cal, 1)
                    H_mid_cal = 0.5 * (H_mid_cal + H_mid_cal.t())
                    lam_s, _ = compute_eff_rank_adaptive_damp(H_mid_cal, 0.05, n_eff=float(m_cal), dim=2304)
                    H_mid_cal_d = H_mid_cal + max(lam_s * float(H_mid_cal.diagonal().mean().item()), 1e-5) * torch.eye(2304, device=dev, dtype=torch.float32)

                    W2_hat, ms2 = ldlq_encode_matrix_vernier(
                        ctx, W2, H_mid_cal_d, r1=r1, r2=r2, delta=delta, coupled=is_cpl, lut_bits=11, codec_mode=0, scale_iters=2,
                    )
                    A_val_q = swiglu_cap10(X_val @ W1_hat.t(), X_val @ W3_hat.t())
                    H_mid_val = (A_val_q.t() @ A_val_q) / max(m_tot - m_cal, 1)
                    Y_val_hat = A_val_q @ W2_hat.t()
                    nse_e2e = float((Y_val_ref.double() - Y_val_hat.double()).pow(2).sum().item()) / max(Y_val_energy, 1e-30)
                    rec = {
                        "w1_hsqnr_db": round(h_sqnr_db(W13, W13_hat, H_fc1_val), 3),
                        "w2_hsqnr_db": round(h_sqnr_db(W2, W2_hat, H_mid_val), 3),
                        "e2e_sqnr_db": round(-10.0 * math.log10(max(nse_e2e, 1e-30)), 3),
                        "enc_ms": round(ms1 + ms2, 1),
                    }
                    layer_res[exp_key]["vernier"][vname] = rec
                    all_vernier_records.setdefault(vname, []).append(rec)
                v_line = " | ".join(f"{k}: E2E={v['e2e_sqnr_db']:.2f}dB (W1={v['w1_hsqnr_db']:.2f})" for k, v in layer_res[exp_key]["vernier"].items())
                print(f"  {exp_key} VERNIER: {v_line}", flush=True)

            # 2c. Beam-Pruned WAVA on Real DS41 LDLQ (HYB-4K-D4, S=1024, U_active in {1024, 512, 256})
            if pos_i == 0:
                for rid in (1, 3, 5):
                    rname = HYB_RATE_SPECS[rid].name
                    for ua in (1024, 512, 256):
                        W13_hat, ms1 = ldlq_encode_matrix_single(
                            ctx, W13, H_fc1_cal_d, kind="hyb", rate_id=rid,
                            d_pairs=64, lut_bits=11, codec_mode=0, u_active=ua, scale_iters=2,
                        )
                        W1_hat, W3_hat = W13_hat[:2304], W13_hat[2304:]
                        A_cal_q = swiglu_cap10(X_cal @ W1_hat.t(), X_cal @ W3_hat.t())
                        H_mid_cal = (A_cal_q.t() @ A_cal_q) / max(m_cal, 1)
                        H_mid_cal = 0.5 * (H_mid_cal + H_mid_cal.t())
                        lam_s, _ = compute_eff_rank_adaptive_damp(H_mid_cal, 0.05, n_eff=float(m_cal), dim=2304)
                        H_mid_cal_d = H_mid_cal + max(lam_s * float(H_mid_cal.diagonal().mean().item()), 1e-5) * torch.eye(2304, device=dev, dtype=torch.float32)
                        W2_hat, ms2 = ldlq_encode_matrix_single(
                            ctx, W2, H_mid_cal_d, kind="hyb", rate_id=rid,
                            d_pairs=64, lut_bits=11, codec_mode=0, u_active=ua, scale_iters=2,
                        )
                        A_val_q = swiglu_cap10(X_val @ W1_hat.t(), X_val @ W3_hat.t())
                        Y_val_hat = A_val_q @ W2_hat.t()
                        nse_e2e = float((Y_val_ref.double() - Y_val_hat.double()).pow(2).sum().item()) / max(Y_val_energy, 1e-30)
                        rec = {
                            "w1_hsqnr_db": round(h_sqnr_db(W13, W13_hat, H_fc1_val), 3),
                            "e2e_sqnr_db": round(-10.0 * math.log10(max(nse_e2e, 1e-30)), 3),
                            "enc_ms": round(ms1 + ms2, 1),
                        }
                        layer_res[exp_key]["beam"][f"{rname}_U{ua}"] = rec
                        all_beam_records.setdefault((rname, ua), []).append(rec)

        results["layers"][f"L{layer}"] = layer_res

    # Aggregate mean metrics across all layers & experts
    for (rname, arm_name), recs in all_single_records.items():
        results["agg_single"].setdefault(rname, {})[arm_name] = {
            "w1_hsqnr_db": round(float(np.mean([r["w1_hsqnr_db"] for r in recs])), 3),
            "w2_hsqnr_db": round(float(np.mean([r["w2_hsqnr_db"] for r in recs])), 3),
            "e2e_sqnr_db": round(float(np.mean([r["e2e_sqnr_db"] for r in recs])), 3),
            "enc_ms": round(float(np.mean([r["enc_ms"] for r in recs])), 1),
            "n_experts": len(recs),
        }
    for vname, recs in all_vernier_records.items():
        results["agg_vernier"][vname] = {
            "w1_hsqnr_db": round(float(np.mean([r["w1_hsqnr_db"] for r in recs])), 3),
            "w2_hsqnr_db": round(float(np.mean([r["w2_hsqnr_db"] for r in recs])), 3),
            "e2e_sqnr_db": round(float(np.mean([r["e2e_sqnr_db"] for r in recs])), 3),
            "enc_ms": round(float(np.mean([r["enc_ms"] for r in recs])), 1),
            "n_experts": len(recs),
        }
    for (rname, ua), recs in all_beam_records.items():
        results["agg_beam"].setdefault(rname, {})[f"U{ua}"] = {
            "w1_hsqnr_db": round(float(np.mean([r["w1_hsqnr_db"] for r in recs])), 3),
            "e2e_sqnr_db": round(float(np.mean([r["e2e_sqnr_db"] for r in recs])), 3),
            "enc_ms": round(float(np.mean([r["enc_ms"] for r in recs])), 1),
        }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--layers", type=str, default="0,10,30")
    ap.add_argument("--experts-per-layer", type=int, default=3)
    ap.add_argument("--skip-exp1", action="store_true")
    ap.add_argument("--skip-exp2", action="store_true")
    ap.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "results_quality_ds41.json"))
    args = ap.parse_args()

    dev = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(dev)
    ctx = HybCudaContext(dev, sigma=16.0)
    report: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(dev)}

    if not args.skip_exp1:
        report["exp1_n01"] = run_exp1_gaussian(ctx)
    if not args.skip_exp2:
        layers = [int(x) for x in args.layers.split(",") if x.strip()]
        report["exp2_ds41_real"] = run_exp2_ds41_real(ctx, layers=layers, experts_per_layer=args.experts_per_layer)

    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nSaved complete report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
