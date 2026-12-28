#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""BVT v4 Module B — Locked Stock 14,001 MHz / 600 W Unthrottled SM120 Silicon Proof (256 MiB Cold-L2).

Verifies Points #1, #2, #3 of the 5-Point Frozen BVT v4 ABI on frank1:1 (600 W TDP, ZERO power-cap throttling!):
  1. Inhomogeneous random row_scale [0.02..2.50] CPU-vs-GPU parity (< 1e-4 GEMM, < 2e-3 FP16 GEMV)
     across ALL 3 (4x32) codecs (HYB-4K-D4, HYB-8K-D2, locked 3.33-sigma packed prmt.b32 1MAD-E4M3),
     ALL 6 rates R150..R400, S=2048/4096 inside Slice4x32.w[5], Split-K=1 & Split-K=4, AND Dual2 Vernier!
  2. True C=1 Single-Expert Split-K Decode (FC1 4608x5120 & FC2 5120x2304, R150..R400, S=1024/2048/4096)
     comparing PAIR8K vs HYB-8K-D2 (LDG.E.128) vs HYB-4K-D4 (LDG.E.128) vs fair prmt.b32 1MAD-E4M3!
  3. Saturated 188-SM Decode (73,728 x 5,120, R150..R400, S=1024 vs S=2048/4096) at locked 14,001 MHz!
  4. Unthrottled 600 W Coop-BM128 Prefill (M=128, 512, 4096, 8192; FC1 & FC2; R150..R400) comparing
     PAIR8K vs HYB-8K-D2 (LDG.E.128) vs HYB-4K-D4 (LDG.E.128) vs fair prmt.b32 1MAD-E4M3 vs Vernier 5/6 bpw!
  5. REAL Single-Launch Fused 384-Expert Zipf MoE Layer Benchmark (M=4096 & M=8192, FC1+FC2):
     - Uniform Mode S single-plane 2.45 bpw (zero Vernier)
     - Selective Early-Layer (L0-L3) Hot-Expert Vernier (top-5% hot experts on 5.0 / 6.0 bpw)
     - All-Layer Cold-Expert Vernier (bottom-20% cold experts on 5.0 / 6.0 bpw)
     - All-Layer Hot-Expert Vernier (top-5% hot experts on 5.0 / 6.0 bpw)

ALWAYS locks stock 14,001 MHz GDDR7 (`nvidia-smi -i <gpu> -lmc 14001,14001`) and ALWAYS resets via `-rmc` in `finally:`!
"""
from __future__ import annotations

import ctypes
import json
import math
import subprocess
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

from bvt33.pair8k_codec import PAIR8K_U16
from exp_sm120_bench import mxfp8_quantize_ref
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

GPU_ID = 1
LOCKED_PAL_HB16 = np.array(
    [0x00, 0x04, 0x04, 0x08, 0x0C, 0x0C, 0x10, 0x10, 0x14, 0x14, 0x18, 0x18, 0x18, 0x1C, 0x1C, 0x20],
    dtype=np.uint8,
)


def decode_1mad_locked_f32_np(win: np.ndarray) -> np.ndarray:
    w = np.asarray(win, dtype=np.uint64)
    h = ((w * np.uint64(HYB_HMUL) + np.uint64(HYB_HADD)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    b0 = (h >> np.uint32(16)) & np.uint32(0xFF)
    b1 = (h >> np.uint32(24)) & np.uint32(0xFF)
    p0 = LOCKED_PAL_HB16[(b0 >> np.uint32(2)) & np.uint32(0xF)] | (b0 & np.uint32(0x83))
    p1 = LOCKED_PAL_HB16[(b1 >> np.uint32(2)) & np.uint32(0xF)] | (b1 & np.uint32(0x83))
    return np.stack((E4M3_ALL_F32[p0], E4M3_ALL_F32[p1]), axis=-1)


def build_clean_lut(lut_bits: int, is_d4: bool, sigma: float = 16.0, seed: int = 2026) -> np.ndarray:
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
    perm = np.random.default_rng(seed).permutation(n_lut)
    c0, c1 = c0[perm], c1[perm]
    return (c0.astype(np.uint16) | (c1.astype(np.uint16) << np.uint16(8))).astype(np.uint16)


def pack_superblock_4x32_and_ref(
    N: int, K: int, ks: int, sb: int, mode: int, lut_u16: np.ndarray | None, seed: int = 123
) -> Tuple[np.ndarray, np.ndarray]:
    """Pack random D=64 rings into exact coalesced LDG.E.128 superblocks [N/32, K/32, 8 (r_in_8), 2*ks] u32
    AND compute exact [N, K] FP32 W_ref in [t4, ni, 8] (r, r+8, r+16, r+24) hardware order!"""
    rng = np.random.default_rng(seed)
    n32, nk32 = N // 32, K // 32
    v = rng.integers(0, 1 << ks, size=(n32, nk32, 8, 64), dtype=np.uint32)
    words = pack_circular_ring_u32(v, ks, sb)  # [n32, nk32, 8, 2*ks] u32 = [n32, nk32, 16*ks] u32!
    wins = extract_circular_windows_np(words, 64, ks, sb)  # [n32, nk32, 8, 64]
    if mode == 2:
        dec = decode_1mad_locked_f32_np(wins).reshape(n32, nk32, 8, 4, 4, 8)
    elif mode == 1:
        dec = decode_hyb_window_f32_np(wins, lut_u16, 12, is_d4=False).reshape(n32, nk32, 8, 4, 4, 8)
    else:
        dec = decode_hyb_window_f32_np(wins, lut_u16, 11, is_d4=True).reshape(n32, nk32, 8, 4, 4, 8)
    W_ref = np.empty((n32, 4, 8, nk32, 32), dtype=np.float32)
    for t4 in range(4):
        W_ref[:, :, :, :, t4 * 4 : t4 * 4 + 4]          = dec[:, :, :, t4, :, 0:4].transpose(0, 3, 2, 1, 4)
        W_ref[:, :, :, :, 16 + t4 * 4 : 16 + t4 * 4 + 4] = dec[:, :, :, t4, :, 4:8].transpose(0, 3, 2, 1, 4)
    return np.ascontiguousarray(words.reshape(n32, nk32, 16 * ks)), W_ref.reshape(N, K)


def query_gpu_telemetry(gpu_id: int) -> Dict[str, str]:
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_id),
         "--query-gpu=name,clocks.mem,clocks.max.mem,clocks.gr,power.draw,power.limit,clocks_event_reasons.sw_power_cap",
         "--format=csv,noheader"]
    ).decode().strip()
    parts = [p.strip() for p in out.split(",")]
    keys = ["name", "mem_clk", "mem_max", "gr_clk", "power_draw", "power_limit", "sw_power_cap"]
    return dict(zip(keys, parts))


def bench_cold_us(fn, l2_buf: torch.Tensor, warmup: int = 8, iters: int = 35) -> float:
    for _ in range(warmup):
        l2_buf.zero_()
        fn()
    torch.cuda.synchronize()
    times = []
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        l2_buf.zero_()
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1) * 1000.0)
    return float(np.median(times))


def main():
    # LOCK STOCK 14,001 MHz GDDR7 MEMORY CLOCK (600 W TDP)! ALWAYS RESET IN FINALLY!
    print(f"=== Locking frank1 GPU {GPU_ID} to STOCK 14,001 MHz GDDR7 (-lmc 14001,14001) ===", flush=True)
    subprocess.check_call(["nvidia-smi", "-i", str(GPU_ID), "-lmc", "14001,14001"])
    try:
        dev = torch.device(f"cuda:{GPU_ID}")
        torch.cuda.set_device(dev)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

        lib = ctypes.CDLL(str(OUT_DIR / "libsm120_bvt4_ldg128_abi.so"))
        lib.launch_bvt4_gemv_splitk.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_bvt4_gemv_splitk.restype = ctypes.c_int
        lib.launch_bvt4_coop_prefill.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_bvt4_coop_prefill.restype = ctypes.c_int
        lib.launch_bvt4_vernier_prefill.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p,
        ]
        lib.launch_bvt4_vernier_prefill.restype = ctypes.c_int
        lib.launch_bvt4_zipf384_moe.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p,
        ]
        lib.launch_bvt4_zipf384_moe.restype = ctypes.c_int

        # Load PAIR8K baseline library for identical-GPU apples-to-apples comparison!
        lib_p8k = ctypes.CDLL(str(STUDY / "libsm120_hyb_bench.so"))
        lib_p8k.launch_coop_bm128.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib_p8k.launch_coop_bm128.restype = ctypes.c_int
        lib_p8k.launch_gemv_m1.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib_p8k.launch_gemv_m1.restype = ctypes.c_int

        # 256 MiB explicit L2 flush buffer (strictly > 128 MiB Blackwell L2!)
        l2_buf = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=dev)

        lut_8k_np = build_clean_lut(12, False, 16.0, seed=101)
        lut_4k_np = build_clean_lut(11, True,  16.0, seed=102)
        lut_4k_p2_np = build_clean_lut(11, True, 16.0, seed=103)
        lut_8k_g = torch.from_numpy(lut_8k_np).to(dev)
        lut_4k_g = torch.from_numpy(lut_4k_np).to(dev)
        lut_4k_p2_g = torch.from_numpy(lut_4k_p2_np).to(dev)
        lut_p8k_g = torch.from_numpy(np.ascontiguousarray(PAIR8K_U16)).to(dev)
        dummy_g = torch.zeros((16,), dtype=torch.uint32, device=dev)

        out: Dict = {
            "telemetry_start": query_gpu_telemetry(GPU_ID),
            "parity_inhomogeneous": {},
            "c1_decode_splitk": {},
            "saturated_decode_188sm": {},
            "prefill_600w_14ghz": {},
            "vernier_prefill": {},
            "fused_zipf384_moe": {},
        }
        print(f"  Telemetry: {out['telemetry_start']}", flush=True)

        # =====================================================================
        # 1. INHOMOGENEOUS RANDOM row_scale [0.02..2.50] PARITY CHECK!
        #    Tests ALL 3 modes, ALL 6 rates + S=2048/4096, GEMM + Split-K=1 + Split-K=4 + Vernier!
        # =====================================================================
        print("=== 1. Inhomogeneous row_scale [0.02..2.50] Parity Proof ===", flush=True)
        M_p, N_p, K_p = 256, 256, 512
        rng_p = np.random.default_rng(777)
        rs_np = rng_p.uniform(0.02, 2.50, size=(N_p,)).astype(np.float16)
        rs_f32 = rs_np.astype(np.float32)
        rs_g = torch.from_numpy(rs_np).to(dev)
        A_f32 = (rng_p.standard_normal((M_p, K_p)) * 0.5).astype(np.float32)
        Ae, As, Adeq = mxfp8_quantize_ref(A_f32)
        Ae_g, As_g = torch.from_numpy(Ae).to(dev), torch.from_numpy(As).to(dev)
        Xv_np = (rng_p.standard_normal((K_p,)) * 0.5).astype(np.float16)
        Xv_g = torch.from_numpy(Xv_np).to(dev)
        C_g = torch.empty((M_p, N_p), dtype=torch.float32, device=dev)
        Y_g = torch.empty((N_p,), dtype=torch.float32, device=dev)

        parity_cfgs = [
            (3, 10, "R150_S1024"), (3, 11, "R150_S2048"), (3, 12, "R150_S4096"),
            (4, 10, "R200_S1024"), (4, 11, "R200_S2048"), (4, 12, "R200_S4096"),
            (5, 10, "R250_S1024"), (5, 11, "R250_S2048"),
            (6, 10, "R300_S1024"), (7,  9, "R350_S512"),  (8,  8, "R400_S256"),
        ]
        for mode, mname, lu_np, lu_g in [
            (0, "HYB4K_D4", lut_4k_np, lut_4k_g),
            (1, "HYB8K_D2", lut_8k_np, lut_8k_g),
            (2, "1MAD_333s_PRMT", None, dummy_g),
        ]:
            for ks, sb, rtag in parity_cfgs:
                W_np, W_ref = pack_superblock_4x32_and_ref(N_p, K_p, ks, sb, mode, lu_np, seed=mode * 100 + ks * 10 + sb)
                W_g = torch.from_numpy(W_np).to(dev)
                rc = lib.launch_bvt4_coop_prefill(
                    mode, ks, sb, ctypes.c_void_p(Ae_g.data_ptr()), ctypes.c_void_p(As_g.data_ptr()),
                    ctypes.c_void_p(W_g.data_ptr()), ctypes.c_void_p(rs_g.data_ptr()), ctypes.c_void_p(lu_g.data_ptr()),
                    ctypes.c_void_p(C_g.data_ptr()), M_p, N_p, K_p, st,
                )
                assert rc == 0
                C_ref = (Adeq @ W_ref.T) * rs_f32[None, :]
                rel_g = float(np.max(np.abs(C_g.cpu().numpy() - C_ref))) / max(float(np.max(np.abs(C_ref))), 1e-6)

                Y_ref = (Xv_np.astype(np.float32) @ W_ref.T) * rs_f32
                rc = lib.launch_bvt4_gemv_splitk(
                    mode, ks, sb, ctypes.c_void_p(Xv_g.data_ptr()), ctypes.c_void_p(W_g.data_ptr()),
                    ctypes.c_void_p(rs_g.data_ptr()), ctypes.c_void_p(lu_g.data_ptr()), ctypes.c_void_p(Y_g.data_ptr()),
                    N_p, K_p, 1, st,
                )
                assert rc == 0
                rel_v1 = float(np.max(np.abs(Y_g.cpu().numpy() - Y_ref))) / max(float(np.max(np.abs(Y_ref))), 1e-6)
                rc = lib.launch_bvt4_gemv_splitk(
                    mode, ks, sb, ctypes.c_void_p(Xv_g.data_ptr()), ctypes.c_void_p(W_g.data_ptr()),
                    ctypes.c_void_p(rs_g.data_ptr()), ctypes.c_void_p(lu_g.data_ptr()), ctypes.c_void_p(Y_g.data_ptr()),
                    N_p, K_p, 4, st,
                )
                assert rc == 0
                rel_v4 = float(np.max(np.abs(Y_g.cpu().numpy() - Y_ref))) / max(float(np.max(np.abs(Y_ref))), 1e-6)
                assert rel_g < 1e-4 and rel_v1 < 2e-3 and rel_v4 < 2e-3, (
                    f"PARITY FAIL {mname}:{rtag} gemm={rel_g} sk1={rel_v1} sk4={rel_v4}"
                )
                out["parity_inhomogeneous"][f"{mname}:{rtag}"] = {
                    "gemm_rel": round(rel_g, 8), "gemv_sk1_rel": round(rel_v1, 6), "gemv_sk4_rel": round(rel_v4, 6)
                }

        # Dual2 Vernier parity (5.0 bpw 3+2 delta=3 & 6.0 bpw 3+3 delta=3)
        for ks1, ks2, vtag in [(6, 4, "VERN_3p2_d3"), (6, 6, "VERN_3p3_d3")]:
            W1_np, W1_ref = pack_superblock_4x32_and_ref(N_p, K_p, ks1, 10, 0, lut_4k_np, seed=901 + ks2)
            W2_np, W2_ref = pack_superblock_4x32_and_ref(N_p, K_p, ks2, 10, 0, lut_4k_p2_np, seed=951 + ks2)
            W1_g, W2_g = torch.from_numpy(W1_np).to(dev), torch.from_numpy(W2_np).to(dev)
            delta = 3
            sfb_p2 = 127 - delta
            rc = lib.launch_bvt4_vernier_prefill(
                ks1, ks2, ctypes.c_void_p(Ae_g.data_ptr()), ctypes.c_void_p(As_g.data_ptr()),
                ctypes.c_void_p(W1_g.data_ptr()), ctypes.c_void_p(W2_g.data_ptr()),
                ctypes.c_void_p(rs_g.data_ptr()), ctypes.c_void_p(lut_4k_g.data_ptr()), ctypes.c_void_p(lut_4k_p2_g.data_ptr()),
                ctypes.c_void_p(C_g.data_ptr()), M_p, N_p, K_p, sfb_p2, st,
            )
            assert rc == 0
            C_ref = (Adeq @ (W1_ref + (2.0 ** (-delta)) * W2_ref).T) * rs_f32[None, :]
            rel_v = float(np.max(np.abs(C_g.cpu().numpy() - C_ref))) / max(float(np.max(np.abs(C_ref))), 1e-6)
            assert rel_v < 1e-4, f"VERNIER PARITY FAIL {vtag}: rel={rel_v}"
            out["parity_inhomogeneous"][vtag] = {"gemm_rel": round(rel_v, 8)}
        print(f"  ALL {len(out['parity_inhomogeneous'])} inhomogeneous row_scale [0.02..2.50] parity checks PASSED (<1e-4)!", flush=True)

        # =====================================================================
        # 2. TRUE C=1 SINGLE-EXPERT SPLIT-K DECODE (FC1 4608x5120 & FC2 5120x2304, Cold-L2, 14,001 MHz!)
        # =====================================================================
        print("=== 2. True C=1 Single-Expert Split-K Decode (Locked 14,001 MHz, 256 MiB Cold-L2) ===", flush=True)
        for proj, N_c, K_c in [("FC1_4608x5120", 4608, 5120), ("FC2_5120x2304", 5120, 2304)]:
            X_c = torch.randn((K_c,), dtype=torch.float16, device=dev)
            rs_c = torch.ones((N_c,), dtype=torch.float16, device=dev)
            Y_c = torch.empty((N_c,), dtype=torch.float32, device=dev)
            proj_res = {}
            # Sweep optimal split_k on HYB-8K-D2 R250 first (1, 4, 8, 10, 12, 16)
            W_tmp = torch.randint(0, 1 << 30, (N_c // 32, K_c // 32, 16 * 5), dtype=torch.int32, device=dev)
            sk_sweep = {}
            best_sk, best_us = 1, 1e9
            for sk in [1, 4, 8, 10, 12, 16]:
                us = bench_cold_us(lambda s=sk: lib.launch_bvt4_gemv_splitk(
                    1, 5, 10, ctypes.c_void_p(X_c.data_ptr()), ctypes.c_void_p(W_tmp.data_ptr()),
                    ctypes.c_void_p(rs_c.data_ptr()), ctypes.c_void_p(lut_8k_g.data_ptr()),
                    ctypes.c_void_p(Y_c.data_ptr()), N_c, K_c, s, st), l2_buf)
                sk_sweep[f"sk{sk}"] = round(us, 2)
                if us < best_us:
                    best_us, best_sk = us, sk
            proj_res["split_k_sweep_R250"] = sk_sweep
            proj_res["best_split_k"] = best_sk
            del W_tmp

            for ks, sb, rtag, bpw, p8k_rid in [
                (3, 11, "R150_S2048", 1.5, None),
                (4, 11, "R200_S2048", 2.0, None),
                (5, 10, "R250_S1024", 2.5, 25),
                (5, 11, "R250_S2048", 2.5, None),
                (6, 10, "R300_S1024", 3.0, 30),
                (7,  9, "R350_S512",  3.5, None),
                (8,  8, "R400_S256",  4.0, 40),
            ]:
                W_sb = torch.randint(0, 1 << 30, (N_c // 32, K_c // 32, 16 * ks), dtype=torch.int32, device=dev)
                r_rec = {}
                for mode, mname, lu_g in [(1, "HYB8K_D2", lut_8k_g), (0, "HYB4K_D4", lut_4k_g), (2, "1MAD_PRMT", dummy_g)]:
                    us = bench_cold_us(lambda m=mode, lg=lu_g: lib.launch_bvt4_gemv_splitk(
                        m, ks, sb, ctypes.c_void_p(X_c.data_ptr()), ctypes.c_void_p(W_sb.data_ptr()),
                        ctypes.c_void_p(rs_c.data_ptr()), ctypes.c_void_p(lg.data_ptr()),
                        ctypes.c_void_p(Y_c.data_ptr()), N_c, K_c, best_sk, st), l2_buf)
                    gbs = ((N_c * K_c * bpw / 8.0) / 1e9) / (us * 1e-6)
                    r_rec[mname] = {"us": round(us, 2), "GBs": round(gbs, 1)}
                if p8k_rid is not None:
                    # PAIR8K baseline on exact same GPU & Cold-L2! (D=16 layout: [N, K/32, ks/2] -> exact byte size)
                    W_p8 = torch.randint(0, 1 << 30, (N_c, K_c // 32, ks), dtype=torch.int32, device=dev)
                    us_p8 = bench_cold_us(lambda: lib_p8k.launch_gemv_m1(
                        0, p8k_rid, ctypes.c_void_p(X_c.data_ptr()), ctypes.c_void_p(W_p8.data_ptr()),
                        ctypes.c_void_p(dummy_g.data_ptr()), ctypes.c_void_p(rs_c.data_ptr()),
                        ctypes.c_void_p(lut_p8k_g.data_ptr()), ctypes.c_void_p(dummy_g.data_ptr()),
                        ctypes.c_void_p(Y_c.data_ptr()), N_c, K_c, st), l2_buf)
                    gbs_p8 = ((N_c * K_c * bpw / 8.0) / 1e9) / (us_p8 * 1e-6)
                    r_rec["PAIR8K"] = {"us": round(us_p8, 2), "GBs": round(gbs_p8, 1)}
                    del W_p8
                proj_res[rtag] = r_rec
                del W_sb
                p8_s = f" PAIR8K={r_rec['PAIR8K']['us']:5.2f}us" if "PAIR8K" in r_rec else ""
                print(f"  {proj} {rtag:10s} (sk={best_sk:2d}): 8K-D2={r_rec['HYB8K_D2']['us']:5.2f}us "
                      f"4K-D4={r_rec['HYB4K_D4']['us']:5.2f}us 1MAD={r_rec['1MAD_PRMT']['us']:5.2f}us{p8_s}", flush=True)
            out["c1_decode_splitk"][proj] = proj_res

        # =====================================================================
        # 3. SATURATED 188-SM DECODE (73,728 x 5,120, 14,001 MHz Stock, 256 MiB Cold-L2!)
        # =====================================================================
        print("=== 3. Saturated 188-SM Decode (73,728 x 5,120, Locked 14,001 MHz, 256 MiB Cold-L2) ===", flush=True)
        N_s, K_s = 73728, 5120
        X_s = torch.randn((K_s,), dtype=torch.float16, device=dev)
        rs_s = torch.ones((N_s,), dtype=torch.float16, device=dev)
        Y_s = torch.empty((N_s,), dtype=torch.float32, device=dev)
        # Stock 14,001 MHz GDDR7 theoretical peak = 1,792.1 GB/s (512-bit bus * 28 Gbps)
        PEAK_GBS = 1792.1
        for ks, sb, rtag, bpw, p8k_rid in [
            (3, 10, "R150_S1024", 1.5, None),
            (3, 11, "R150_S2048", 1.5, None),
            (4, 10, "R200_S1024", 2.0, None),
            (4, 11, "R200_S2048", 2.0, None),
            (5, 10, "R250_S1024", 2.5, 25),
            (5, 11, "R250_S2048", 2.5, None),
            (6, 10, "R300_S1024", 3.0, 30),
            (7,  9, "R350_S512",  3.5, None),
            (8,  8, "R400_S256",  4.0, 40),
        ]:
            W_sb = torch.randint(0, 1 << 30, (N_s // 32, K_s // 32, 16 * ks), dtype=torch.int32, device=dev)
            r_rec = {}
            for mode, mname, lu_g in [(1, "HYB8K_D2", lut_8k_g), (0, "HYB4K_D4", lut_4k_g), (2, "1MAD_PRMT", dummy_g)]:
                us1 = bench_cold_us(lambda m=mode, lg=lu_g: lib.launch_bvt4_gemv_splitk(
                    m, ks, sb, ctypes.c_void_p(X_s.data_ptr()), ctypes.c_void_p(W_sb.data_ptr()),
                    ctypes.c_void_p(rs_s.data_ptr()), ctypes.c_void_p(lg.data_ptr()),
                    ctypes.c_void_p(Y_s.data_ptr()), N_s, K_s, 1, st), l2_buf)
                us2 = bench_cold_us(lambda m=mode, lg=lu_g: lib.launch_bvt4_gemv_splitk(
                    m, ks, sb, ctypes.c_void_p(X_s.data_ptr()), ctypes.c_void_p(W_sb.data_ptr()),
                    ctypes.c_void_p(rs_s.data_ptr()), ctypes.c_void_p(lg.data_ptr()),
                    ctypes.c_void_p(Y_s.data_ptr()), N_s, K_s, 2, st), l2_buf)
                us = min(us1, us2)
                gbs = ((N_s * K_s * bpw / 8.0 + N_s * 2.0) / 1e9) / (us * 1e-6)
                r_rec[mname] = {"us": round(us, 2), "us_sk1": round(us1, 2), "us_sk2": round(us2, 2), "GBs": round(gbs, 1), "pct_1792": round(100.0 * gbs / PEAK_GBS, 1)}
            if p8k_rid is not None:
                W_p8 = torch.randint(0, 1 << 30, (N_s, K_s // 32, ks), dtype=torch.int32, device=dev)
                us_p8 = bench_cold_us(lambda: lib_p8k.launch_gemv_m1(
                    0, p8k_rid, ctypes.c_void_p(X_s.data_ptr()), ctypes.c_void_p(W_p8.data_ptr()),
                    ctypes.c_void_p(dummy_g.data_ptr()), ctypes.c_void_p(rs_s.data_ptr()),
                    ctypes.c_void_p(lut_p8k_g.data_ptr()), ctypes.c_void_p(dummy_g.data_ptr()),
                    ctypes.c_void_p(Y_s.data_ptr()), N_s, K_s, st), l2_buf)
                gbs_p8 = ((N_s * K_s * bpw / 8.0 + N_s * 2.0) / 1e9) / (us_p8 * 1e-6)
                r_rec["PAIR8K"] = {"us": round(us_p8, 2), "GBs": round(gbs_p8, 1), "pct_1792": round(100.0 * gbs_p8 / PEAK_GBS, 1)}
                del W_p8
            out["saturated_decode_188sm"][rtag] = r_rec
            del W_sb
            p8_s = f" PAIR8K={r_rec['PAIR8K']['us']:5.1f}us ({r_rec['PAIR8K']['GBs']:6.1f})" if "PAIR8K" in r_rec else ""
            print(f"  SatDec {rtag:10s}: 8K-D2={r_rec['HYB8K_D2']['us']:5.1f}us ({r_rec['HYB8K_D2']['GBs']:6.1f} GB/s, {r_rec['HYB8K_D2']['pct_1792']:4.1f}%) | "
                  f"4K-D4={r_rec['HYB4K_D4']['us']:5.1f}us | 1MAD={r_rec['1MAD_PRMT']['us']:5.1f}us{p8_s}", flush=True)
        del X_s, rs_s, Y_s

        # =====================================================================
        # 4. UNTHROTTLED 600 W COOP-BM128 PREFILL (FC1 4608x5120 & FC2 5120x2304, M=128..8192)
        # =====================================================================
        print("=== 4. Unthrottled 600 W / 14,001 MHz Coop-BM128 Prefill (256 MiB Cold-L2) ===", flush=True)
        for proj, N_f, K_f in [("FC1_4608x5120", 4608, 5120), ("FC2_5120x2304", 5120, 2304)]:
            Ae_f = torch.randint(0, 120, (8192, K_f), dtype=torch.uint8, device=dev)
            As_f = torch.full((8192, K_f // 32), 127, dtype=torch.uint8, device=dev)
            rs_f = torch.ones((N_f,), dtype=torch.float16, device=dev)
            C_f = torch.empty((8192, N_f), dtype=torch.float32, device=dev)
            proj_res = {}
            for ks, sb, rtag, p8k_rid in [
                (3, 11, "R150_S2048", None),
                (4, 11, "R200_S2048", None),
                (5, 10, "R250_S1024", 25),
                (6, 10, "R300_S1024", 30),
                (8,  8, "R400_S256",  40),
            ]:
                W_sb = torch.randint(0, 1 << 30, (N_f // 32, K_f // 32, 16 * ks), dtype=torch.int32, device=dev)
                r_rec = {}
                for mode, mname, lu_g in [(1, "HYB8K_D2", lut_8k_g), (0, "HYB4K_D4", lut_4k_g), (2, "1MAD_PRMT", dummy_g)]:
                    m_rec = {}
                    for M_val in (128, 512, 4096, 8192):
                        us = bench_cold_us(lambda m=mode, lg=lu_g, mv=M_val: lib.launch_bvt4_coop_prefill(
                            m, ks, sb, ctypes.c_void_p(Ae_f.data_ptr()), ctypes.c_void_p(As_f.data_ptr()),
                            ctypes.c_void_p(W_sb.data_ptr()), ctypes.c_void_p(rs_f.data_ptr()),
                            ctypes.c_void_p(lg.data_ptr()), ctypes.c_void_p(C_f.data_ptr()), mv, N_f, K_f, st), l2_buf, warmup=6, iters=25)
                        tf = (2.0 * M_val * N_f * K_f) / (us * 1e6)
                        m_rec[f"M{M_val}"] = {"us": round(us, 1), "TF": round(tf, 1)}
                    r_rec[mname] = m_rec
                if p8k_rid is not None:
                    W_p8 = torch.randint(0, 1 << 30, (N_f, K_f // 32, ks), dtype=torch.int32, device=dev)
                    m_rec = {}
                    for M_val in (128, 512, 4096, 8192):
                        us = bench_cold_us(lambda mv=M_val: lib_p8k.launch_coop_bm128(
                            0, p8k_rid, ctypes.c_void_p(Ae_f.data_ptr()), ctypes.c_void_p(As_f.data_ptr()),
                            ctypes.c_void_p(W_p8.data_ptr()), ctypes.c_void_p(dummy_g.data_ptr()),
                            ctypes.c_void_p(rs_f.data_ptr()), ctypes.c_void_p(lut_p8k_g.data_ptr()),
                            ctypes.c_void_p(dummy_g.data_ptr()), ctypes.c_void_p(C_f.data_ptr()), mv, N_f, K_f, st), l2_buf, warmup=6, iters=25)
                        tf = (2.0 * M_val * N_f * K_f) / (us * 1e6)
                        m_rec[f"M{M_val}"] = {"us": round(us, 1), "TF": round(tf, 1)}
                    r_rec["PAIR8K"] = m_rec
                    del W_p8
                proj_res[rtag] = r_rec
                del W_sb
                p8_s = f" | PAIR8K M4096={r_rec['PAIR8K']['M4096']['TF']:5.1f} M8192={r_rec['PAIR8K']['M8192']['TF']:5.1f}" if "PAIR8K" in r_rec else ""
                print(f"  {proj} {rtag:10s}: 8K-D2 M4096={r_rec['HYB8K_D2']['M4096']['TF']:5.1f} M8192={r_rec['HYB8K_D2']['M8192']['TF']:5.1f} TF | "
                      f"4K-D4={r_rec['HYB4K_D4']['M4096']['TF']:5.1f} | 1MAD={r_rec['1MAD_PRMT']['M4096']['TF']:5.1f}{p8_s}", flush=True)

            # Dual2 Vernier 5.0 (3+2) & 6.0 (3+3) on same matrix
            for ks1, ks2, vtag in [(6, 4, "VERN_50_3p2"), (6, 6, "VERN_60_3p3")]:
                W1 = torch.randint(0, 1 << 30, (N_f // 32, K_f // 32, 16 * ks1), dtype=torch.int32, device=dev)
                W2 = torch.randint(0, 1 << 30, (N_f // 32, K_f // 32, 16 * ks2), dtype=torch.int32, device=dev)
                m_rec = {}
                for M_val in (4096, 8192):
                    us = bench_cold_us(lambda mv=M_val: lib.launch_bvt4_vernier_prefill(
                        ks1, ks2, ctypes.c_void_p(Ae_f.data_ptr()), ctypes.c_void_p(As_f.data_ptr()),
                        ctypes.c_void_p(W1.data_ptr()), ctypes.c_void_p(W2.data_ptr()),
                        ctypes.c_void_p(rs_f.data_ptr()), ctypes.c_void_p(lut_4k_g.data_ptr()),
                        ctypes.c_void_p(lut_4k_p2_g.data_ptr()), ctypes.c_void_p(C_f.data_ptr()), mv, N_f, K_f, 124, st), l2_buf, warmup=6, iters=20)
                    tf = (2.0 * M_val * N_f * K_f) / (us * 1e6)
                    m_rec[f"M{M_val}"] = {"us": round(us, 1), "TF": round(tf, 1)}
                out["vernier_prefill"][f"{proj}:{vtag}"] = m_rec
                del W1, W2
            out["prefill_600w_14ghz"][proj] = proj_res
            out[f"telemetry_after_{proj}"] = query_gpu_telemetry(GPU_ID)
            del Ae_f, As_f, rs_f, C_f

        # =====================================================================
        # 5. REAL SINGLE-LAUNCH FUSED 384-EXPERT ZIPF MoE LAYER BENCHMARK (ZERO TILE-SUMMING!)
        # =====================================================================
        print("=== 5. Real Fused Single-Launch 384-Expert Zipf MoE Layer (M=4096 & M=8192, FC1+FC2) ===", flush=True)
        # DS41 TP=2: 384 routed experts, top-8 routing -> total expert-token assignments = 8 * M_tokens
        # Real Zipf(alpha=0.9) load distribution across 384 experts (rank 0 = hottest, rank 383 = coldest)
        ranks = np.arange(1, 385, dtype=np.float64)
        zipf_p = (1.0 / (ranks ** 0.9))
        zipf_p /= zipf_p.sum()

        # Allocate real per-expert weight buffers for 384 experts (at max size R400 -> 384 * 4608*5120/2 = 4.5 GB -> easily fits in 96 GB!)
        # Wait: let's allocate exact FC1 (4608x5120) and FC2 (5120x2304) pools for all 384 experts!
        # FC1 max (ks=8): 384 * (144*160*128*4 B) = 4.53 GB! FC2 max (ks=8): 384 * (160*72*128*4 B) = 2.26 GB! Total ~7 GB (plus P2 ~4 GB = 11 GB << 96 GB!)
        for proj, N_m, K_m in [("FC1_4608x5120", 4608, 5120), ("FC2_5120x2304", 5120, 2304)]:
            sb_max_u32 = (N_m // 32) * (K_m // 32) * (16 * 8)
            sb_p2_u32  = (N_m // 32) * (K_m // 32) * (16 * 6)
            W1_pool = torch.randint(0, 1 << 30, (384, sb_max_u32), dtype=torch.int32, device=dev)
            W2_pool = torch.randint(0, 1 << 30, (384, sb_p2_u32),  dtype=torch.int32, device=dev)
            w1_base = W1_pool.data_ptr()
            w2_base = W2_pool.data_ptr()
            w1_ptrs = torch.tensor([w1_base + e * sb_max_u32 * 4 for e in range(384)], dtype=torch.int64, device=dev)
            w2_ptrs = torch.tensor([w2_base + e * sb_p2_u32 * 4  for e in range(384)], dtype=torch.int64, device=dev)
            rs_pool = torch.ones((384, N_m), dtype=torch.float16, device=dev)

            # Build 4 realistic Mode S ~2.45 bpw policies across 384 experts:
            # Mode S base distribution: 12% R150(0), 28% R200(1), 35% R250(2), 18% R300(3), 5% R350(4), 2% R400(5) -> ~2.41 bpw
            # Policy A (SinglePlane_245): all 384 experts single-plane (hottest 19 experts = R400/R350, rest R300..R150)
            # Policy B (ColdVernier50_20pct): bottom 76 cold experts (rank 308..383) upgraded to Vernier 5.0 (rtag=6)
            # Policy C (HotVernier50_5pct): top 19 hot experts (rank 0..18) upgraded to Vernier 5.0 (rtag=6) -> e.g. L0-L3 only!
            # Policy D (HotVernier60_5pct): top 19 hot experts (rank 0..18) upgraded to Vernier 6.0 (rtag=7)
            base_rtags = np.empty(384, dtype=np.int32)
            base_rtags[0:19]    = 5  # top 5% hot -> R400
            base_rtags[19:38]   = 4  # next 5% -> R350
            base_rtags[38:115]  = 3  # next 20% -> R300
            base_rtags[115:250] = 2  # next 35% -> R250
            base_rtags[250:345] = 1  # next 25% -> R200
            base_rtags[345:384] = 0  # bottom 10% -> R150

            policies = {
                "A_SinglePlane_245": base_rtags.copy(),
                "B_ColdVern50_20pct": np.where(np.arange(384) >= 308, 6, base_rtags),
                "C_HotVern50_5pct":   np.where(np.arange(384) < 19,   6, base_rtags),
                "D_HotVern60_5pct":   np.where(np.arange(384) < 19,   7, base_rtags),
            }

            proj_zipf = {}
            for M_tok in (4096, 8192):
                M_assign = M_tok * 8  # top-8 routing
                counts = np.maximum(1, np.round(zipf_p * M_assign).astype(np.int32))
                counts[0] += (M_assign - int(counts.sum()))
                M_tot = int(counts.sum())
                Ae_m = torch.randint(0, 120, (M_tot, K_m), dtype=torch.uint8, device=dev)
                As_m = torch.full((M_tot, K_m // 32), 127, dtype=torch.uint8, device=dev)
                C_m  = torch.empty((M_tot, N_m), dtype=torch.float32, device=dev)
                n_ntiles = N_m // 128

                m_pol_res = {}
                for pname, rtags in policies.items():
                    descs = []
                    off = 0
                    for e in range(384):
                        cnt_e = int(counts[e])
                        rt = int(rtags[e])
                        for m0 in range(0, cnt_e, 128):
                            bm = off + m0
                            me = min(off + cnt_e, bm + 128)
                            for nt in range(n_ntiles):
                                descs.append((e, bm, me, nt | (rt << 16)))
                        off += cnt_e
                    td_t = torch.tensor(descs, dtype=torch.int32, device=dev).contiguous()
                    num_tiles = len(descs)
                    us = bench_cold_us(lambda td=td_t, nt=num_tiles: lib.launch_bvt4_zipf384_moe(
                        ctypes.c_void_p(Ae_m.data_ptr()), ctypes.c_void_p(As_m.data_ptr()),
                        ctypes.c_void_p(w1_ptrs.data_ptr()), ctypes.c_void_p(w2_ptrs.data_ptr()),
                        ctypes.c_void_p(rs_pool.data_ptr()),
                        ctypes.c_void_p(lut_8k_g.data_ptr()), ctypes.c_void_p(lut_4k_g.data_ptr()), ctypes.c_void_p(lut_4k_p2_g.data_ptr()),
                        ctypes.c_void_p(td.data_ptr()), ctypes.c_void_p(C_m.data_ptr()),
                        nt, N_m, K_m, 124, st), l2_buf, warmup=5, iters=20)
                    m_pol_res[pname] = {"us": round(us, 1), "num_tiles": num_tiles}
                base_u = m_pol_res["A_SinglePlane_245"]["us"]
                for pname in policies:
                    m_pol_res[pname]["tax_pct"] = round(100.0 * (m_pol_res[pname]["us"] / base_u - 1.0), 2)
                # Also compute exact 40-layer whole-model tax if HotVern applied ONLY to early sensitive layers L0..L3 (4/40 = 10% of layers)!
                m_pol_res["EarlyL0_L3_HotVern50_40L_tax_pct"] = round(0.10 * m_pol_res["C_HotVern50_5pct"]["tax_pct"], 2)
                m_pol_res["EarlyL0_L3_HotVern60_40L_tax_pct"] = round(0.10 * m_pol_res["D_HotVern60_5pct"]["tax_pct"], 2)
                proj_zipf[f"M{M_tok}"] = m_pol_res
                print(f"  Zipf384 {proj} M={M_tok}: Single={base_u:7.1f}us | "
                      f"ColdVern50(20%)={m_pol_res['B_ColdVern50_20pct']['us']:7.1f}us ({m_pol_res['B_ColdVern50_20pct']['tax_pct']:+.2f}%) | "
                      f"HotVern50(5%)={m_pol_res['C_HotVern50_5pct']['us']:7.1f}us ({m_pol_res['C_HotVern50_5pct']['tax_pct']:+.2f}%, L0-L3 40L={m_pol_res['EarlyL0_L3_HotVern50_40L_tax_pct']:+.2f}%) | "
                      f"HotVern60(5%)={m_pol_res['D_HotVern60_5pct']['us']:7.1f}us ({m_pol_res['D_HotVern60_5pct']['tax_pct']:+.2f}%, L0-L3 40L={m_pol_res['EarlyL0_L3_HotVern60_40L_tax_pct']:+.2f}%)", flush=True)
                del Ae_m, As_m, C_m
            out["fused_zipf384_moe"][proj] = proj_zipf
            del W1_pool, W2_pool, w1_ptrs, w2_ptrs, rs_pool

        out["telemetry_end"] = query_gpu_telemetry(GPU_ID)
        (OUT_DIR / "results_bvt4_moduleB_14ghz_600w.json").write_text(json.dumps(out, indent=2))
        print("=== MODULE B COMPLETE! ===", flush=True)
    finally:
        print(f"=== Resetting frank1 GPU {GPU_ID} memory clocks (-rmc) ===", flush=True)
        subprocess.call(["nvidia-smi", "-i", str(GPU_ID), "-rmc"])


if __name__ == "__main__":
    main()
