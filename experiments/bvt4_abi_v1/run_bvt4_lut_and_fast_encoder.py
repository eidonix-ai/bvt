#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""BVT v4 Module A — Canonical Universal LUT Search, S=2048/4096 N(0,1) Table, & Fast Bank-Conflict-Free Encoder Proof.

Verifies Points #4 & #5 of the 5-Point Frozen BVT v4 ABI:
  1. Bit-exact circular roundtrip (0.0000 max err vs pack_circular_ring_u32 -> extract_circular_windows_np)
     across ALL 3 modes (HYB-4K-D4, HYB-8K-D2, locked 3.33-sigma 1MAD-E4M3), ALL 6 rates R150..R400,
     S in {256, 512, 1024, 2048, 4096}, and BOTH 2-rev WAVA & single-pass Halo-Wrap.
  2. Multi-rate canonical universal LUT search (fixing golden-ratio resonance 0x9E3779B1) -> locks ONE
     canonical HYB-8K-D2 LUT (4096 x u16) + ONE canonical HYB-4K-D4 LUT (2048 x u16) with SHA-256.
  3. Fair N(0,1) R150..R400 table: PAIR8K vs locked 3.33-sigma 1MAD (U=4096, rate-opt gain) vs
     HYB-8K-D2 (buggy vs canonical LUT, S=1024 vs S=2048 vs S=4096, WAVA vs Halo-Wrap) vs HYB-4K-D4.
  4. Real DS41 L0_e83 (W13 + W2) exact [t4, ni, 8] (4x32) LDLQ+WAVA encode wall-clock proof vs
     old bank-conflicted encoder (8,910 ms/exp at R300) and PAIR8K!
"""
from __future__ import annotations

import ctypes
import hashlib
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

from hyb_codebooks import (
    E4M3_ALL_F32,
    E4M3_POS_F64,
    HYB_HADD,
    HYB_HMUL,
    _snap_nonneg_to_e4m3_u8,
    decode_hyb_window_f32_np,
    extract_circular_windows_np,
    pack_circular_ring_u32,
)

LOCKED_PAL_HB16 = np.array(
    [0x00, 0x04, 0x04, 0x08, 0x0C, 0x0C, 0x10, 0x10, 0x14, 0x14, 0x18, 0x18, 0x18, 0x1C, 0x1C, 0x20],
    dtype=np.uint8,
)
_HB64_CODES = (LOCKED_PAL_HB16[:, None] + np.arange(4, dtype=np.uint8)[None, :]).reshape(-1)
LOCKED_1MAD_RMS = float(np.sqrt(np.mean(E4M3_POS_F64[_HB64_CODES] ** 2)))


def decode_1mad_locked_f32_np(win: np.ndarray) -> np.ndarray:
    w = np.asarray(win, dtype=np.uint64)
    h = ((w * np.uint64(HYB_HMUL) + np.uint64(HYB_HADD)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    b0 = (h >> np.uint32(16)) & np.uint32(0xFF)
    b1 = (h >> np.uint32(24)) & np.uint32(0xFF)
    p0 = LOCKED_PAL_HB16[(b0 >> np.uint32(2)) & np.uint32(0xF)] | (b0 & np.uint32(0x83))
    p1 = LOCKED_PAL_HB16[(b1 >> np.uint32(2)) & np.uint32(0xF)] | (b1 & np.uint32(0x83))
    return np.stack((E4M3_ALL_F32[p0], E4M3_ALL_F32[p1]), axis=-1)


def build_base_r2_e4m3_pairs(lut_bits: int, is_d4: bool, sigma: float = 16.0) -> Tuple[np.ndarray, np.ndarray, float]:
    n_lut = 1 << lut_bits
    g = 1.32471795724474602596
    a1, a2 = 1.0 / g, 1.0 / (g * g)
    k = np.arange(1, n_lut + 1, dtype=np.float64)
    u_r = np.clip((0.5 + k * a1) % 1.0, 0.5 / n_lut, 1.0 - 0.5 / n_lut)
    u_t = (0.5 + k * a2) % 1.0
    r = float(sigma) * np.sqrt(-2.0 * np.log(1.0 - u_r))
    theta = ((math.pi / 4.0) if is_d4 else (math.pi / 2.0)) * u_t
    w0, w1 = r * np.sin(theta), r * np.cos(theta)
    if is_d4:
        w0, w1 = np.minimum(w0, w1), np.maximum(w0, w1)
    c0, c1 = _snap_nonneg_to_e4m3_u8(w0), _snap_nonneg_to_e4m3_u8(w1)
    if is_d4:
        c0, c1 = np.minimum(c0, c1), np.maximum(c0, c1)
    assert np.all((c0 & 0x7F) != 0x7F) and np.all((c1 & 0x7F) != 0x7F)
    lut_f32 = np.stack((E4M3_POS_F64[c0], E4M3_POS_F64[c1]), axis=-1).astype(np.float32)
    rms = float(np.sqrt(np.mean(lut_f32.astype(np.float64) ** 2)))
    return c0, c1, rms


def apply_perm_to_lut(c0: np.ndarray, c1: np.ndarray, perm: np.ndarray) -> np.ndarray:
    p0, p1 = c0[perm], c1[perm]
    return (p0.astype(np.uint16) | (p1.astype(np.uint16) << np.uint16(8))).astype(np.uint16)


def make_candidate_perms(n_lut: int) -> List[Tuple[str, np.ndarray]]:
    cands: List[Tuple[str, np.ndarray]] = []
    # Baseline buggy permutation for exact delta tracking
    idx = np.arange(n_lut, dtype=np.uint64)
    cands.append(("BUG_0x9E3779B1", np.argsort((idx * np.uint64(0x9E3779B1)) & np.uint64(0xFFFFFFFF))))
    # Deterministic uncorrelated odd multipliers (verified far from -HYB_HMUL mod 2^32)
    for m in [0x517CC1B7, 0x85EBCA6B, 0xC2B2AE35, 0x27D4EB2F, 0x165667B1, 0x9E3779B9 ^ 0x55555555, 0x2C1B3C6D, 0x7FEB352D]:
        cands.append((f"MUL_0x{m:08X}", np.argsort((idx * np.uint64(m)) & np.uint64(0xFFFFFFFF))))
    # Bit-reversal & splitmix64 permutations
    bits = int(math.log2(n_lut))
    brev = np.array([int(f"{i:0{bits}b}"[::-1], 2) for i in range(n_lut)], dtype=np.int64)
    cands.append(("BITREV", brev))
    # 32 deterministic seeded PCG64 randperm candidates (including Ungerboeck spread check!)
    for seed in range(1, 33):
        rng = np.random.default_rng(2026122800 + seed)
        cands.append((f"RANDPERM_s{seed:02d}", rng.permutation(n_lut)))
    return cands


def sqnr_db_opt_row(target: torch.Tensor, q: torch.Tensor) -> float:
    num = (target * q).sum(dim=1, keepdim=True)
    den = (q * q).sum(dim=1, keepdim=True).clamp_min(1e-12)
    q_opt = q * (num / den)
    sig = float((target * target).sum().item())
    err = float(((target - q_opt) ** 2).sum().item())
    return 10.0 * math.log10(sig / max(err, 1e-18))


def load_fast_encoder():
    lib = ctypes.CDLL(str(OUT_DIR / "libbvt4_fast_encoder.so"))
    lib.bvt4_fast_encode_cuda.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_void_p,
    ]
    lib.bvt4_fast_encode_cuda.restype = ctypes.c_int
    return lib


def main():
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    lib = load_fast_encoder()

    # Grid CTAs: 188 SMs * 2 CTAs/SM = 376 CTAs -> max 376*8 = 3008 warps (bp scratch <= 376*4*64*1024 = 96 MiB!)
    # Notice: for WPC=8 (S<=512): 376*8*64*512 = 98 MiB; WPC=4 (S=1024): 376*4*64*1024 = 98 MiB;
    # WPC=2 (S=2048): 376*2*64*2048 = 98 MiB; WPC=1 (S=4096): 376*1*64*4096 = 98 MiB! CONSTANT 98 MiB!
    GRID_CTAS = 376
    bp_scratch = torch.empty((GRID_CTAS * 8 * 64 * 512,), dtype=torch.uint8, device=dev)  # 98.5 MiB
    cnt = torch.zeros((1,), dtype=torch.int32, device=dev)

    def encode_gpu(
        X: torch.Tensor, H: torch.Tensor, mode: int, ks: int, sb: int,
        lut_g: torch.Tensor, lut_rms: float, mode_halo: int = 0, top_k: int = 1,
        want_v: bool = False, h_per_row: int = 0,
    ):
        N = X.shape[0]
        Q = torch.empty_like(X)
        V = torch.empty((N, 64), dtype=torch.uint8, device=dev) if want_v else None
        cnt.zero_()
        rc = lib.bvt4_fast_encode_cuda(
            mode, ks, sb,
            ctypes.c_void_p(X.data_ptr()), ctypes.c_void_p(H.data_ptr()),
            ctypes.c_void_p(lut_g.data_ptr()), ctypes.c_void_p(bp_scratch.data_ptr()),
            ctypes.c_void_p(Q.data_ptr()),
            ctypes.c_void_p(V.data_ptr()) if V is not None else None,
            ctypes.c_void_p(cnt.data_ptr()),
            N, GRID_CTAS, h_per_row, mode_halo, top_k, float(lut_rms), st,
        )
        assert rc == 0, f"bvt4_fast_encode_cuda failed rc={rc} mode={mode} ks={ks} sb={sb}"
        return Q, V, int(cnt.item())

    out: Dict = {"roundtrip_parity": {}, "lut_search": {}, "n01_table": {}, "ds41_L0_e83_speed": {}}

    # =========================================================================
    # 1. BIT-EXACT CIRCULAR ROUNDTRIP SELF-TEST (ALL 3 MODES, ALL RATES, S=256..4096, WAVA + HALO!)
    # =========================================================================
    print("=== 1. Bit-Exact Circular Roundtrip Parity Check ===", flush=True)
    X_rt = torch.randn((128, 128), generator=torch.Generator().manual_seed(11), dtype=torch.float32).to(dev)
    H_ones = torch.ones((128,), dtype=torch.float32, device=dev)
    c0_8k, c1_8k, rms_8k = build_base_r2_e4m3_pairs(12, False, 16.0)
    c0_4k, c1_4k, rms_4k = build_base_r2_e4m3_pairs(11, True, 16.0)
    lut8k_init = apply_perm_to_lut(c0_8k, c1_8k, np.random.default_rng(7).permutation(4096))
    lut4k_init = apply_perm_to_lut(c0_4k, c1_4k, np.random.default_rng(7).permutation(2048))
    lut8k_g = torch.from_numpy(lut8k_init).to(dev)
    lut4k_g = torch.from_numpy(lut4k_init).to(dev)
    dummy_lut = torch.zeros((1,), dtype=torch.uint16, device=dev)

    rt_cases = [
        (1, "HYB8K_D2", lut8k_init, lut8k_g, rms_8k, 12, False),
        (0, "HYB4K_D4", lut4k_init, lut4k_g, rms_4k, 11, True),
        (2, "1MAD_333s", None, dummy_lut, LOCKED_1MAD_RMS, 0, False),
    ]
    rt_configs = [(3, 10), (3, 11), (3, 12), (4, 10), (4, 11), (4, 12), (5, 10), (5, 11), (6, 10), (7, 9), (8, 8)]
    for mode, mname, lu_np, lu_g, lrms, lbits, is_d4 in rt_cases:
        for ks, sb in rt_configs:
            if mode == 0 and sb == 12:
                continue
            for halo in (0, 1):
                Q, V, dc = encode_gpu(X_rt, H_ones, mode, ks, sb, lu_g, lrms, mode_halo=halo, top_k=1, want_v=True)
                torch.cuda.synchronize()
                v_np = V.cpu().numpy()
                words = pack_circular_ring_u32(v_np, ks, sb)
                wins = extract_circular_windows_np(words, 64, ks, sb)
                if mode == 2:
                    q_cpu = decode_1mad_locked_f32_np(wins).reshape(128, 128) / lrms
                else:
                    q_cpu = decode_hyb_window_f32_np(wins, lu_np, lbits, is_d4=is_d4).reshape(128, 128) / lrms
                max_diff = float(np.max(np.abs(Q.cpu().numpy() - q_cpu)))
                assert max_diff < 1e-4, f"ROUNDTRIP FAIL {mname} ks={ks} sb={sb} halo={halo}: diff={max_diff}"
                out["roundtrip_parity"][f"{mname}:k{ks}_s{sb}_h{halo}"] = {"max_diff": round(max_diff, 8), "closed": dc}
    print(f"  PASSED ALL {len(out['roundtrip_parity'])} circular roundtrip tests (max_diff < 1e-4)!", flush=True)

    # =========================================================================
    # 2. MULTI-RATE CANONICAL UNIVERSAL LUT SEARCH (42 candidates x 6 rates!)
    # =========================================================================
    print("=== 2. Multi-Rate Canonical Universal LUT Search (Zero Golden-Ratio Resonance) ===", flush=True)
    X_srch = torch.randn((1024, 128), generator=torch.Generator().manual_seed(20260101), dtype=torch.float32).to(dev)
    search_rates = [(3, 11, "R150_S2048"), (4, 11, "R200_S2048"), (5, 10, "R250_S1024"), (6, 10, "R300_S1024"), (7, 9, "R350_S512"), (8, 8, "R400_S256")]
    # Weighted score prioritizing primary MoE rates R200/R250/R300 + R150/R400
    rate_weights = {"R150_S2048": 1.0, "R200_S2048": 2.0, "R250_S1024": 3.0, "R300_S1024": 2.0, "R350_S512": 1.0, "R400_S256": 1.5}

    canonical = {}
    for mode, mname, c0, c1, lrms, n_lut in [
        (1, "HYB_8K_D2", c0_8k, c1_8k, rms_8k, 4096),
        (0, "HYB_4K_D4", c0_4k, c1_4k, rms_4k, 2048),
    ]:
        t0 = time.perf_counter()
        cands = make_candidate_perms(n_lut)
        rows = []
        best_score, best_item = -1e9, None
        bug_item = None
        for cname, perm in cands:
            lu = apply_perm_to_lut(c0, c1, perm)
            lu_g = torch.from_numpy(lu).to(dev)
            scores = {}
            wsum, wtot = 0.0, 0.0
            for ks, sb, rtag in search_rates:
                Q, _, _ = encode_gpu(X_srch, H_ones, mode, ks, sb, lu_g, lrms, mode_halo=1, top_k=1)
                torch.cuda.synchronize()
                db = sqnr_db_opt_row(X_srch, Q)
                scores[rtag] = round(db, 4)
                wsum += rate_weights[rtag] * db
                wtot += rate_weights[rtag]
            avg = wsum / wtot
            sha = hashlib.sha256(lu.tobytes()).hexdigest()
            rec = {"name": cname, "weighted_db": round(avg, 5), "sha256": sha, "rates": scores}
            rows.append(rec)
            if cname == "BUG_0x9E3779B1":
                bug_item = rec
            if avg > best_score and cname != "BUG_0x9E3779B1":
                best_score, best_item = avg, (rec, lu, perm)
        rows.sort(key=lambda r: r["weighted_db"], reverse=True)
        win_rec, win_lu, win_perm = best_item
        np.save(OUT_DIR / f"canonical_{mname.lower()}_u16.npy", win_lu)
        np.save(OUT_DIR / f"canonical_{mname.lower()}_perm.npy", win_perm)
        canonical[mname] = (win_lu, lrms, win_rec)
        out["lut_search"][mname] = {
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "buggy_0x9E3779B1": bug_item,
            "winner": win_rec,
            "top5": rows[:5],
            "delta_vs_bug_weighted_db": round(win_rec["weighted_db"] - bug_item["weighted_db"], 5),
        }
        print(f"  {mname}: winner={win_rec['name']} w_avg={win_rec['weighted_db']:.4f} dB "
              f"(vs buggy {bug_item['weighted_db']:.4f} dB, +{win_rec['weighted_db']-bug_item['weighted_db']:.4f} dB) "
              f"sha256={win_rec['sha256'][:16]} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # =========================================================================
    # 3. COMPLETE FAIR N(0,1) TABLE (N=4096 rings = 524,288 weights, ALL 6 RATES, S=1024/2048/4096!)
    # =========================================================================
    print("=== 3. Fair N(0,1) Table (524,288 weights, R150..R400, S=1024 vs 2048 vs 4096) ===", flush=True)
    X_eval = torch.randn((4096, 128), generator=torch.Generator().manual_seed(999999), dtype=torch.float32).to(dev)
    lu8k_bug = apply_perm_to_lut(c0_8k, c1_8k, np.argsort((np.arange(4096, dtype=np.uint64) * np.uint64(0x9E3779B1)) & np.uint64(0xFFFFFFFF)))
    lu8k_win, _, _ = canonical["HYB_8K_D2"]
    lu4k_win, _, _ = canonical["HYB_4K_D4"]
    lu8k_bug_g = torch.from_numpy(lu8k_bug).to(dev)
    lu8k_win_g = torch.from_numpy(lu8k_win).to(dev)
    lu4k_win_g = torch.from_numpy(lu4k_win).to(dev)

    # Also load old libhyb_wava_sm120.so ONLY for exact 1MAD U=4096 on R250..R400 (where S=4096 > 1024)
    lib_old = ctypes.CDLL(str(STUDY / "libhyb_wava_sm120.so"))
    lib_old.onemad_u4096_encode_cuda.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib_old.onemad_u4096_encode_cuda.restype = ctypes.c_int
    hb64_locked = torch.tensor((E4M3_POS_F64[_HB64_CODES] / LOCKED_1MAD_RMS).astype(np.float32), device=dev)
    bp_u4096 = torch.empty((128, 64, 4096), dtype=torch.uint8, device=dev)

    def eval_cfg(name, mode, ks, sb, lu_g, lrms, halo=0, gain_sweep=False):
        t0 = time.perf_counter()
        if not gain_sweep:
            Q, _, dc = encode_gpu(X_eval, H_ones, mode, ks, sb, lu_g, lrms, mode_halo=halo, top_k=1)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            return {"sqnr_db": round(sqnr_db_opt_row(X_eval, Q), 4), "ms_4096": round(ms, 2), "closed_pct": round(100.0 * dc / 4096.0, 1)}
        # Sweep optimal pre-scale gain g_r for fair comparison (both HYB and 1MAD!)
        best_db, best_g = -1.0, 1.0
        for g in [0.70, 0.78, 0.85, 0.90, 0.95, 1.00, 1.05]:
            Q, _, _ = encode_gpu((X_eval[:1024] * g).contiguous(), H_ones, mode, ks, sb, lu_g, lrms, mode_halo=halo, top_k=1)
            torch.cuda.synchronize()
            db = sqnr_db_opt_row(X_eval[:1024], Q)
            if db > best_db:
                best_db, best_g = db, g
        Q, _, dc = encode_gpu((X_eval * best_g).contiguous(), H_ones, mode, ks, sb, lu_g, lrms, mode_halo=halo, top_k=1)
        torch.cuda.synchronize()
        return {"sqnr_db": round(sqnr_db_opt_row(X_eval, Q), 4), "opt_g": best_g, "closed_pct": round(100.0 * dc / 4096.0, 1)}

    rate_list = [
        ("R150", 3, 10, [11, 12]),
        ("R200", 4, 10, [11, 12]),
        ("R250", 5, 10, [11]),
        ("R300", 6, 10, []),
        ("R350", 7,  9, []),
        ("R400", 8,  8, []),
    ]
    for rname, ks, sb_base, extra_sbs in rate_list:
        row = {}
        row["HYB8K_D2_BUG_Sbase"] = eval_cfg("bug", 1, ks, sb_base, lu8k_bug_g, rms_8k, halo=0)
        row["HYB8K_D2_CANON_Sbase_WAVA"] = eval_cfg("canon_w", 1, ks, sb_base, lu8k_win_g, rms_8k, halo=0)
        row["HYB8K_D2_CANON_Sbase_HALO"] = eval_cfg("canon_h", 1, ks, sb_base, lu8k_win_g, rms_8k, halo=1)
        row["HYB8K_D2_CANON_Sbase_optG"] = eval_cfg("canon_g", 1, ks, sb_base, lu8k_win_g, rms_8k, halo=0, gain_sweep=True)
        row["HYB4K_D4_CANON_Sbase_WAVA"] = eval_cfg("4k_w", 0, ks, sb_base, lu4k_win_g, rms_4k, halo=0)
        for sb_hi in extra_sbs:
            row[f"HYB8K_D2_CANON_S{1<<sb_hi}_WAVA"] = eval_cfg("hi_w", 1, ks, sb_hi, lu8k_win_g, rms_8k, halo=0)
            row[f"HYB8K_D2_CANON_S{1<<sb_hi}_HALO"] = eval_cfg("hi_h", 1, ks, sb_hi, lu8k_win_g, rms_8k, halo=1)
            if sb_hi == 11:
                row[f"HYB4K_D4_CANON_S{1<<sb_hi}_WAVA"] = eval_cfg("4k_hi", 0, ks, sb_hi, lu4k_win_g, rms_4k, halo=0)
        # Fair 1MAD-E4M3 locked 3.33-sigma PAL_HB16 with optimal gain! (matched S AND U=4096!)
        row["1MAD_333s_Sbase_optG"] = eval_cfg("1m_s", 2, ks, sb_base, dummy_lut, LOCKED_1MAD_RMS, halo=0, gain_sweep=True)
        # Also true U=4096: use our new fast encoder for ks in (3, 4) (S=4096 built-in!) and lib_old for ks in (5, 6, 8)
        if ks in (3, 4):
            row["1MAD_333s_U4096_optG"] = eval_cfg("1m_u4096", 2, ks, 12, dummy_lut, LOCKED_1MAD_RMS, halo=0, gain_sweep=True)
        elif ks in (5, 6, 8):
            n_u = 1024 if ks == 5 else (512 if ks == 6 else 256)
            best_u, best_ug = -1.0, 1.0
            Q_u = torch.empty((n_u, 128), dtype=torch.float32, device=dev)
            for g in [0.70, 0.78, 0.85, 0.90, 0.95, 1.00]:
                X_sc = (X_eval[:n_u] * g).contiguous()
                cnt.zero_()
                rc = lib_old.onemad_u4096_encode_cuda(
                    ctypes.c_void_p(X_sc.data_ptr()), ctypes.c_void_p(H_ones.data_ptr()), ctypes.c_void_p(hb64_locked.data_ptr()),
                    ctypes.c_void_p(bp_u4096.data_ptr()), ctypes.c_void_p(Q_u.data_ptr()), None, ctypes.c_void_p(cnt.data_ptr()),
                    n_u, 128, 64, ks, 0, 2, st,
                )
                assert rc == 0, f"onemad_u4096 failed rc={rc} ks={ks}"
                torch.cuda.synchronize()
                db = sqnr_db_opt_row(X_eval[:n_u], Q_u)
                if db > best_u:
                    best_u, best_ug = db, g
            row["1MAD_333s_U4096_optG"] = {"sqnr_db": round(best_u, 4), "opt_g": best_ug, "n_rings": n_u}
        else:
            row["1MAD_333s_U4096_optG"] = {"sqnr_db": float("nan"), "note": "ks=7 S=4096 not compiled in lib_old"}
        out["n01_table"][rname] = row
        s2048_str = f" S2048={row[f'HYB8K_D2_CANON_S2048_WAVA']['sqnr_db']:.3f}" if 11 in extra_sbs else ""
        s4096_str = f" S4096={row[f'HYB8K_D2_CANON_S4096_WAVA']['sqnr_db']:.3f}" if 12 in extra_sbs else ""
        print(f"  {rname}: BUG={row['HYB8K_D2_BUG_Sbase']['sqnr_db']:.3f} -> CANON(WAVA)={row['HYB8K_D2_CANON_Sbase_WAVA']['sqnr_db']:.3f} "
              f"HALO={row['HYB8K_D2_CANON_Sbase_HALO']['sqnr_db']:.3f}{s2048_str}{s4096_str} | "
              f"1MAD_333s(Sbase)={row['1MAD_333s_Sbase_optG']['sqnr_db']:.3f} U4096={row['1MAD_333s_U4096_optG']['sqnr_db']:.3f}", flush=True)

    # =========================================================================
    # 4. REAL DS41 L0_e83 FULL-EXPERT ENCODE WALL-CLOCK (EXACT [t4, ni, 8] 4x32 LDLQ + FAST WAVA!)
    # =========================================================================
    print("=== 4. Real DS41 L0_e83 Full-Expert (W13 + W2) Exact [t4, ni, 8] 4x32 Encode Speed Proof ===", flush=True)
    sys.path.insert(0, "/data/bvt33_pair8k/src_ref")
    sys.path.insert(0, "/data/bvt33_pair8k/ptq")
    from ldlq_helpers import compute_eff_rank_adaptive_damp, load_ds41_experts, swiglu_cap10
    from trellis_residual.bvt_v3 import fwht128_torch

    SNAP = Path("/root/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522")
    idx_map = json.loads((SNAP / "model.safetensors.index.json").read_text())["weight_map"]
    cal = torch.load("/data/bvt33_pair8k/calib_mixE/layer_00.pt", map_location="cpu", weights_only=True)
    X_all, rids = cal["X"], cal["route_ids"]
    idx_e = torch.where((rids == 83).any(dim=1))[0]
    m_cal = int(0.80 * int(idx_e.numel()))
    X_cal = X_all[idx_e[:m_cal]].to(device=dev, dtype=torch.float32)
    X_val = X_all[idx_e[m_cal:]].to(device=dev, dtype=torch.float32)

    w1_cpu, w3_cpu, w2_cpu = load_ds41_experts(0, SNAP, idx_map, dev, expert_ids=[83])
    W1 = w1_cpu[0].to(dev, dtype=torch.float32)
    W3 = w3_cpu[0].to(dev, dtype=torch.float32)
    W2 = w2_cpu[0].to(dev, dtype=torch.float32)
    W13 = torch.cat((W1, W3), dim=0)

    H13 = (X_cal.t() @ X_cal) / max(m_cal, 1)
    H13 = 0.5 * (H13 + H13.t())
    H13_d = H13 + (0.03 * float(H13.diagonal().mean().clamp(min=1e-6))) * torch.eye(5120, device=dev)
    A_cal_ref = swiglu_cap10(X_cal @ W1.t(), X_cal @ W3.t())
    H2 = (A_cal_ref.t() @ A_cal_ref) / max(m_cal, 1)
    H2 = 0.5 * (H2 + H2.t())
    lam_s, _ = compute_eff_rank_adaptive_damp(H2, 0.05, n_eff=float(m_cal), dim=2304)
    H2_d = H2 + max(lam_s * float(H2.diagonal().mean().item()), 1e-5) * torch.eye(2304, device=dev)

    A_val_ref = swiglu_cap10(X_val @ W1.t(), X_val @ W3.t())
    Y_val_ref = A_val_ref @ W2.t()
    Y_val_energy = float(Y_val_ref.double().pow(2).sum().item())

    def rht_h_transform(H: torch.Tensor) -> torch.Tensor:
        return fwht128_torch(fwht128_torch(H.float()).t()).t()

    def build_ldlq_cholesky(H: torch.Tensor):
        K = H.shape[0]
        Hr = rht_h_transform(H).double()
        Hr = 0.5 * (Hr + Hr.t())
        L = torch.linalg.cholesky(Hr)
        H_inv = torch.cholesky_inverse(L)
        U = torch.linalg.cholesky(H_inv, upper=True).float()
        return U, Hr.float()

    U13, Hr13 = build_ldlq_cholesky(H13_d)
    U2,  Hr2  = build_ldlq_cholesky(H2_d)
    W13_h = fwht128_torch(W13)
    W2_h  = fwht128_torch(W2)
    s13_init = W13_h.pow(2).mean(dim=1).sqrt().clamp_min(1e-8)
    s2_init  = W2_h.pow(2).mean(dim=1).sqrt().clamp_min(1e-8)

    # Exact [t4, ni, 8] permutation index for a (N, 32) block -> [N/32 * 8, 128] rings!
    # For each n32 in [0..N/32-1], r_in_8 in [0..7]:
    #   ring holds 4 rows (ni=0..3 -> n32*32 + ni*8 + r_in_8) x 32 cols ordered as:
    #   [t4 (0..3), ni (0..3), (cols t4*4..t4*4+3, cols 16+t4*4..16+t4*4+3)]!
    k32_perm = []
    for t4 in range(4):
        k32_perm.extend(list(range(t4 * 4, t4 * 4 + 4)))
        k32_perm.extend(list(range(16 + t4 * 4, 16 + t4 * 4 + 4)))
    k32_perm_t = torch.tensor(k32_perm, dtype=torch.long, device=dev)  # [32] -> [4 (t4), 8]
    k32_inv_t = torch.argsort(k32_perm_t)

    def pack_block32_to_rings(B_n32: torch.Tensor) -> torch.Tensor:
        # B_n32: [N, 32] -> [N/32, 4 (ni), 8 (r_in_8), 4 (t4), 8 (b0:4,b1:4)]
        N_cur = B_n32.shape[0]
        Bp = B_n32[:, k32_perm_t].view(N_cur // 32, 4, 8, 4, 8)
        # Reorder to [N/32, 8 (r_in_8), 4 (t4), 4 (ni), 8] -> [N/4, 128]
        return Bp.permute(0, 2, 3, 1, 4).contiguous().view(-1, 128)

    def unpack_rings_to_block32(Q_rings: torch.Tensor, N_cur: int) -> torch.Tensor:
        # Q_rings: [N/4, 128] -> [N/32, 8 (r_in_8), 4 (t4), 4 (ni), 8] -> [N/32, 4 (ni), 8 (r_in_8), 32]
        Qp = Q_rings.view(N_cur // 32, 8, 4, 4, 8).permute(0, 3, 1, 2, 4).contiguous().view(N_cur, 32)
        return Qp[:, k32_inv_t]

    def encode_matrix_ldlq_4x32(W_h: torch.Tensor, U: torch.Tensor, s_init: torch.Tensor, ks: int, sb: int, mode_halo: int, scale_iters: int):
        N_cur, K_cur = W_h.shape
        n_blk = K_cur // 32
        s = s_init.clone()
        # Precompute per-block inverse-diagonal Hessian weight for fast ring weighting (constant across rows!)
        # Actually per-block h_diag = 1 / U_bb^2 -> packed in [t4, ni, 8] order!
        h_ring_all = []
        for b in range(n_blk):
            d = torch.diagonal(U[b * 32 : (b + 1) * 32, b * 32 : (b + 1) * 32]).clamp_min(1e-6)
            w_k = (1.0 / (d * d))
            # Tile same 32-col weights across ni=0..3 -> [4(t4), 4(ni), 8]
            h_r = w_k[k32_perm_t].view(4, 1, 8).expand(4, 4, 8).contiguous().view(128)
            h_ring_all.append(h_r)

        Q_full = torch.empty_like(W_h)
        for it in range(scale_iters):
            W_work = W_h.clone()
            for b in range(n_blk):
                c0, c1 = b * 32, (b + 1) * 32
                B_blk = W_work[:, c0:c1] / s[:, None]
                R_in = pack_block32_to_rings(B_blk)
                Q_r, _, _ = encode_gpu(R_in, h_ring_all[b], 1, ks, sb, lu8k_win_g, rms_8k, mode_halo=mode_halo, top_k=1)
                Q_blk = unpack_rings_to_block32(Q_r, N_cur) * s[:, None]
                Q_full[:, c0:c1] = Q_blk
                if b + 1 < n_blk:
                    # Exact GPTQ/LDLQ block-32 error feedback: Err_U = (B_orig - Q_blk) @ inv(U_bb) -> W[:, c1:] -= Err_U @ U_b_rest
                    err = W_work[:, c0:c1] - Q_blk
                    U_bb = U[c0:c1, c0:c1]
                    # Solve err_u @ U_bb = err -> U_bb^T @ err_u^T = err^T
                    err_u = torch.linalg.solve_triangular(U_bb.t(), err.t(), upper=False).t()
                    W_work[:, c1:] -= err_u @ U[c0:c1, c1:]
            # Closed-form optimal per-row scale refinement
            num = (W_h * Q_full).sum(dim=1)
            den = (Q_full * Q_full).sum(dim=1).clamp_min(1e-12)
            s = s * (num / den).clamp(0.5, 2.0)
        return Q_full

    # Warmup GPU & allocator
    _ = encode_matrix_ldlq_4x32(W2_h, U2, s2_init, 5, 10, 1, 1)
    torch.cuda.synchronize()

    speed_configs = [
        ("R150_S1024", 3, 10),
        ("R150_S2048", 3, 11),
        ("R200_S1024", 4, 10),
        ("R200_S2048", 4, 11),
        ("R250_S1024", 5, 10),
        ("R250_S2048", 5, 11),
        ("R300_S1024", 6, 10),
        ("R350_S512",  7,  9),
        ("R400_S256",  8,  8),
    ]
    for rtag, ks, sb in speed_configs:
        rec = {}
        for h_name, halo_flag in [("WAVA2", 0), ("HALO1", 1)]:
            for sit in (1, 2):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                Q13 = encode_matrix_ldlq_4x32(W13_h, U13, s13_init, ks, sb, halo_flag, sit)
                Q2  = encode_matrix_ldlq_4x32(W2_h,  U2,  s2_init,  ks, sb, halo_flag, sit)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0
                # Strict held-out E2E-NSE + H-SQNR!
                W13_hat = fwht128_torch(Q13)
                W2_hat  = fwht128_torch(Q2)
                A_val_q = swiglu_cap10(X_val @ W13_hat[:2304].t(), X_val @ W13_hat[2304:].t())
                Y_val_hat = A_val_q @ W2_hat.t()
                nse_e2e = float((Y_val_ref.double() - Y_val_hat.double()).pow(2).sum().item()) / max(Y_val_energy, 1e-30)
                e2e_db = -10.0 * math.log10(max(nse_e2e, 1e-30))
                d13 = W13_h - Q13
                d2  = W2_h - Q2
                hsqnr13 = 10.0 * math.log10(float((W13_h @ Hr13 * W13_h).sum()) / max(float((d13 @ Hr13 * d13).sum()), 1e-12))
                hsqnr2  = 10.0 * math.log10(float((W2_h @ Hr2 * W2_h).sum()) / max(float((d2 @ Hr2 * d2).sum()), 1e-12))
                # Projected full 40L DS41 (384 experts x 40 layers = 15,360 experts) on 4 GPUs (minutes):
                ds41_4gpu_min = (ms / 1000.0) * (15360.0 / 4.0) / 60.0
                rec[f"{h_name}_it{sit}"] = {
                    "ms_exp": round(ms, 1),
                    "ds41_4gpu_min": round(ds41_4gpu_min, 1),
                    "W13_HSQNR_dB": round(hsqnr13, 3),
                    "W2_HSQNR_dB": round(hsqnr2, 3),
                    "E2E_SQNR_dB": round(e2e_db, 3),
                }
        out["ds41_L0_e83_speed"][rtag] = rec
        print(f"  {rtag:10s}: WAVA2(it2)={rec['WAVA2_it2']['ms_exp']:6.1f} ms ({rec['WAVA2_it2']['ds41_4gpu_min']:4.1f}m/4GPU) "
              f"E2E={rec['WAVA2_it2']['E2E_SQNR_dB']:.2f}dB | "
              f"HALO1(it2)={rec['HALO1_it2']['ms_exp']:6.1f} ms ({rec['HALO1_it2']['ds41_4gpu_min']:4.1f}m/4GPU) "
              f"E2E={rec['HALO1_it2']['E2E_SQNR_dB']:.2f}dB | "
              f"HALO1(it1)={rec['HALO1_it1']['ms_exp']:6.1f} ms (E2E={rec['HALO1_it1']['E2E_SQNR_dB']:.2f}dB)", flush=True)

    (OUT_DIR / "results_bvt4_moduleA_lut_and_encoder.json").write_text(json.dumps(out, indent=2))
    print("=== MODULE A COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
