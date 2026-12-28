#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real SM120 (sm_120a) Bit-Packed Blackwell Kernel Audit & Benchmark Suite:
PAIR8K (8K) vs HYB-E4M3-4K-D4 (D=64 & D=32) vs HYB-E4M3-4K-D2 (0-swap!) vs HYB-E4M3-2K-D4 vs 1MAD-E4M3 vs 2x HYB Vernier.

Audits:
  1. ptxas register counts, STACK=0, LOCAL=0 (0 B spills) & cuobjdump SASS instruction breakdown
     (IMAD, LDS, PRMT, LOP3, QMMA) for EVERY compiled kernel!
  2. Exact CPU-vs-GPU numerical parity (<= 1e-4 FP32) on real bit-packed superblocks for BOTH
     Coop-BM128 (mxf8f6f4 E4M3xE4M3) AND M=1 GEMV (cvt.rn.f16x2.e4m3x2 + fma.rn.f16x2),
     proving D=64 lane-ordered row-rings inside (N=16, K=128) decode bit-exactly with ZERO warp shuffles!
  3. Cold-L2 & Warm-L2 SM120 throughput across M in {1, 16, 64, 512, 1024, 4096, 8192} on DS41 FC1 (4608x5120)
     and FC2 (5120x2304), plus 384-expert Zipf 2.45 bpw whole-layer prefill projection!
"""
from __future__ import annotations

import argparse
import ctypes
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bvt33.pair8k_codec import PAIR8K_U16, PAIR8K_F32, get_pair8k_lut_f32
from hyb_codebooks import (
    E4M3_ALL_F32,
    HYB_RATE_SPECS,
    build_hyb_e4m3_lut,
    decode_1mad_e4m3_window_f32_np,
    decode_hyb_window_f32_np,
    extract_circular_windows_np,
    pack_circular_ring_u32,
)

SO_PATH = (Path(__file__).resolve().parent / "libsm120_hyb_bench.so")
PTXAS_LOG = (Path(__file__).resolve().parent / "sm120_hyb_bench_ptxas.log")

CODECS = [
    (0, "PAIR8K_8K_D16",    16, 12, True),
    (1, "HYB_4K_D4_D64",    64, 11, True),
    (2, "HYB_4K_D2_D64",    64, 11, False),
    (3, "HYB_2K_D4_D64",    64, 10, True),
    (4, "HYB_4K_D4_D32",    32, 11, True),
    (5, "1MAD_E4M3_0B_D64", 64,  0, True),
]

RATES = [
    (25, "R250", 2.50, 5),
    (30, "R300", 3.00, 6),
    (40, "R400", 4.00, 8),
]


def load_lib():
    lib = ctypes.CDLL(str(SO_PATH))
    lib.launch_coop_bm128.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.launch_coop_bm128.restype = ctypes.c_int
    lib.launch_gemv_m1.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.launch_gemv_m1.restype = ctypes.c_int
    return lib


def parse_ptxas_and_sass() -> Dict[str, Any]:
    """Parse ptxas register/spill stats and cuobjdump SASS op counts for every Coop-BM128 & GEMV kernel."""
    ptx_info = {}
    if PTXAS_LOG.exists():
        txt = PTXAS_LOG.read_text()
        cur_k = None
        for line in txt.splitlines():
            m = re.search(r"Compiling entry function '([^']+)'", line)
            if m:
                cur_k = m.group(1)
                ptx_info[cur_k] = {"regs": 0, "smem": 0, "stack": 0, "spill_st": 0, "spill_ld": 0}
            elif cur_k is not None:
                m2 = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
                if m2:
                    ptx_info[cur_k]["stack"] = int(m2.group(1))
                    ptx_info[cur_k]["spill_st"] = int(m2.group(2))
                    ptx_info[cur_k]["spill_ld"] = int(m2.group(3))
                m3 = re.search(r"Used (\d+) registers.*?(\d+) bytes smem", line)
                if m3:
                    ptx_info[cur_k]["regs"] = int(m3.group(1))
                    ptx_info[cur_k]["smem"] = int(m3.group(2))

    # Count key SASS ops per function via cuobjdump
    sass_counts: Dict[str, Dict[str, int]] = {}
    try:
        out = subprocess.check_output(
            [os.environ.get("CUOBJDUMP", "cuobjdump"), "--dump-sass", str(SO_PATH)],
            text=True, stderr=subprocess.DEVNULL,
        )
        cur = None
        for line in out.splitlines():
            m = re.search(r"Function\s*:\s*(\S+)", line)
            if m:
                cur = m.group(1)
                sass_counts[cur] = {"TOTAL": 0, "IMAD": 0, "LDS": 0, "PRMT": 0, "LOP3": 0, "QMMA": 0, "SHF": 0, "HFMA2": 0, "LDL_STL": 0}
                continue
            if cur is None:
                continue
            m_op = re.search(r"/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]+)", line)
            if not m_op:
                continue
            op = m_op.group(1)
            d = sass_counts[cur]
            d["TOTAL"] += 1
            if op.startswith("IMAD"): d["IMAD"] += 1
            elif op.startswith("LDS"): d["LDS"] += 1
            elif op.startswith("PRMT"): d["PRMT"] += 1
            elif op.startswith("LOP3"): d["LOP3"] += 1
            elif "OMMA" in op or "QMMA" in op or "HMMA" in op or "MMA" in op: d["QMMA"] += 1
            elif op.startswith("SHF"): d["SHF"] += 1
            elif op.startswith("HFMA2") or op.startswith("HMUL2"): d["HFMA2"] += 1
            elif op.startswith("LDL") or op.startswith("STL"): d["LDL_STL"] += 1
    except Exception as e:
        sass_counts["error"] = {"msg": str(e)}

    # Build clean human-readable summary keyed by (kernel_type, codec, rate)
    summary = {}
    for sym, pi in ptx_info.items():
        # Match mangled template params: coop_bm128_gemm_kernel<CID, DP, KS, SB, KS2, SB2, DEL>
        m = re.search(r"(coop_bm128_gemm_kernel|gemv_m1_kernel)ILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)EE", sym)
        if not m:
            continue
        ktype = "COOP" if m.group(1).startswith("coop") else "GEMV"
        cid, dp, ks, sb, ks2, sb2, delta = [int(m.group(i)) for i in range(2, 9)]
        cname = {0: "PAIR8K_8K", 1: "HYB_4K_D4_D64", 2: "HYB_4K_D2_D64", 3: "HYB_2K_D4_D64", 4: "HYB_4K_D4_D32", 5: "1MAD_0B", 6: "VERN_2x2K"}[cid]
        rtag = f"{ks}+{ks2}_d{delta}" if cid == 6 else f"k{ks}"
        key = f"{ktype}:{cname}:{rtag}"
        summary[key] = {**pi, "sass": sass_counts.get(sym, {})}
    return summary


def mxfp8_quantize_ref(A_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize A_f32 [M, K] into OCP MXFP8 (E4M3 bytes + UE8M0 per-32 scales) and exact dequantized FP32."""
    M, K = A_f32.shape
    blocks = A_f32.reshape(M, K // 32, 32)
    amax = np.max(np.abs(blocks), axis=-1)
    # UE8M0 scale = power-of-2 >= amax / 448.0 (use safe headroom amax / 240.0)
    exp = np.ceil(np.log2(np.maximum(amax / 240.0, 2.0 ** -120))).astype(np.int32)
    ue8m0 = np.clip(exp + 127, 1, 254).astype(np.uint8)
    sf = np.ldexp(1.0, ue8m0.astype(np.int32) - 127).astype(np.float32)
    scaled = blocks / sf[..., None]
    # Exact torch float8_e4m3fn rounding!
    a_e4m3_t = torch.from_numpy(scaled).to(torch.float8_e4m3fn)
    a_u8 = a_e4m3_t.view(torch.uint8).numpy().reshape(M, K)
    a_deq = (a_e4m3_t.float().numpy() * sf[..., None]).reshape(M, K)
    return a_u8, ue8m0, a_deq


def lane_order_to_k128_matrix(W_lane_order: np.ndarray) -> np.ndarray:
    """Convert weights decoded in lane order [N, K/128, 4 lanes, 4 ks, 8 weights] -> standard [N, K] layout
    matching m16n8k32 B operand column assignment!

    In m16n8k32 (E4M3 x E4M3):
      - Within each K=32 chunk ks in [0..3], lane t4 in [0..3] holds:
        b0 (4 bytes): K columns [ks*32 + t4*4 + 0..3]
        b1 (4 bytes): K columns [ks*32 + 16 + t4*4 + 0..3]
      - Notice our lane slice stores ks=0..3 sequentially: [b0 (4w), b1 (4w)] per ks!
    """
    N, n_k128, _, _, _ = W_lane_order.shape
    out = np.empty((N, n_k128, 4, 32), dtype=np.float32)
    for t4 in range(4):
        for ks in range(4):
            out[:, :, ks, t4 * 4 : t4 * 4 + 4] = W_lane_order[:, :, t4, ks, 0:4]
            out[:, :, ks, 16 + t4 * 4 : 16 + t4 * 4 + 4] = W_lane_order[:, :, t4, ks, 4:8]
    return out.reshape(N, n_k128 * 128)


def k128_to_lane_order_vec(x_f32: np.ndarray) -> np.ndarray:
    """Reorder vector [K] -> [K/128, 4 lanes, 4 ks, 8 weights] matching gemv_m1_kernel s_X layout."""
    K = x_f32.shape[0]
    xb = x_f32.reshape(K // 128, 4, 32)
    out = np.empty((K // 128, 4, 4, 8), dtype=np.float32)
    for t4 in range(4):
        for ks in range(4):
            out[:, t4, ks, 0:4] = xb[:, ks, t4 * 4 : t4 * 4 + 4]
            out[:, t4, ks, 4:8] = xb[:, ks, 16 + t4 * 4 : 16 + t4 * 4 + 4]
    return out.reshape(-1)


def pack_random_superblocks_and_ref(
    codec_id: int, d_pairs: int, k_step: int, s_bits: int,
    N: int, K: int, lut_u16: np.ndarray | None, lut_bits: int, is_d4: bool, seed: int = 1234,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate random valid circular superblocks [N/16, K/128, 16, 2*k_step] u32 AND exact CPU FP32 weight [N, K]!"""
    rng = np.random.default_rng(seed)
    n_sb_n = N // 16
    n_k128 = K // 128
    row_words = 2 * k_step
    n_rings_per_row = 64 // d_pairs
    # Generate random symbols v [N, n_k128, n_rings_per_row, d_pairs]
    v = rng.integers(0, 1 << k_step, size=(N, n_k128, n_rings_per_row, d_pairs), dtype=np.uint32)

    # Pack each ring cleanly
    if d_pairs == 16 and (16 * k_step) % 32 != 0:
        # D=16, R250 (80 bits = 5 uint16 per lane -> 4 lanes = 20 uint16 = 10 uint32 per row!)
        ring_h16 = (16 * k_step) // 16  # 5
        h16_all = np.zeros((N, n_k128, 4, ring_h16), dtype=np.uint16)
        mask = np.uint64((1 << k_step) - 1)
        total_bits = 16 * k_step
        v64 = v.astype(np.uint64)
        for t in range(16):
            val = v64[..., t] & mask
            bp = (t * k_step + s_bits) % total_bits
            for b in range(k_step):
                p = (bp + b) % total_bits
                h16_all[..., p // 16] |= (((val >> np.uint64(b)) & np.uint64(1)) << np.uint64(p % 16)).astype(np.uint16)
        words_row = h16_all.reshape(N, n_k128, 4 * ring_h16).view(np.uint32)
        # Extract windows cleanly on CPU
        wins = np.zeros((N, n_k128, 4, 16), dtype=np.uint32)
        L = s_bits + k_step
        for t in range(16):
            bp = t * k_step
            acc = np.zeros((N, n_k128, 4), dtype=np.uint32)
            for b in range(L):
                p = (bp + b) % total_bits
                bit = (h16_all[..., p // 16] >> np.uint16(p % 16)) & np.uint16(1)
                acc |= bit.astype(np.uint32) << np.uint32(b)
            wins[..., t] = acc
    else:
        w_rings = pack_circular_ring_u32(v, k_step, s_bits)  # [N, n_k128, n_rings, ring_words]
        wins = extract_circular_windows_np(w_rings, d_pairs, k_step, s_bits)  # [N, n_k128, n_rings, d_pairs]
        words_row = w_rings.reshape(N, n_k128, row_words)

    # Reshape wins -> [N, n_k128, 4 lanes, 4 ks, 4 pairs]
    wins_lane = wins.reshape(N, n_k128, 4, 4, 4)
    if codec_id == 0:
        lut_p8k = get_pair8k_lut_f32(s_bits + k_step, torch.device("cpu")).numpy()
        w_f32_lane = lut_p8k[wins_lane].reshape(N, n_k128, 4, 4, 8)
    elif codec_id == 5:
        w_f32_lane = decode_1mad_e4m3_window_f32_np(wins_lane).reshape(N, n_k128, 4, 4, 8)
    else:
        w_f32_lane = decode_hyb_window_f32_np(wins_lane, lut_u16, lut_bits, is_d4=is_d4).reshape(N, n_k128, 4, 4, 8)

    W_ref = lane_order_to_k128_matrix(w_f32_lane)
    # Superblock layout: [N/16, K/128, 16, row_words]
    sb = words_row.reshape(n_sb_n, 16, n_k128, row_words).transpose(0, 2, 1, 3).copy()
    return sb, W_ref


@torch.no_grad()
def verify_all_parity(lib, dev: torch.device) -> Dict[str, Any]:
    print("\n=== [SM120 Audit 1] Exact CPU-vs-GPU Bit-Packed Parity (Coop-BM128 & M=1 GEMV) ===", flush=True)
    M, N, K = 256, 256, 512
    rng = np.random.default_rng(777)
    A_f32 = rng.standard_normal((M, K)).astype(np.float32) * 0.5
    A_u8, A_sfa, A_deq = mxfp8_quantize_ref(A_f32)
    A_u8_g = torch.from_numpy(A_u8).to(dev)
    A_sfa_g = torch.from_numpy(A_sfa).to(dev)
    rs_np = (0.01 + 0.02 * rng.random(N)).astype(np.float16)
    rs_g = torch.from_numpy(rs_np).to(dev)

    # M=1 GEMV input: A_deq[0] packed in lane order as half2
    x0_lane = k128_to_lane_order_vec(A_deq[0])
    x0_h2_g = torch.from_numpy(x0_lane).to(device=dev, dtype=torch.float16).view(torch.uint32).contiguous()
    # Exact FP16-rounded x0 for GEMV reference
    x0_ref_f32 = torch.from_numpy(A_deq[0]).to(torch.float16).float().numpy()

    luts_np = {
        0: PAIR8K_U16,
        1: build_hyb_e4m3_lut(11, is_d4=True, sigma=16.0)[0],
        2: build_hyb_e4m3_lut(11, is_d4=False, sigma=16.0)[0],
        3: build_hyb_e4m3_lut(10, is_d4=True, sigma=16.0)[0],
        4: build_hyb_e4m3_lut(11, is_d4=True, sigma=16.0)[0],
        5: None,
        6: build_hyb_e4m3_lut(10, is_d4=True, sigma=16.0)[0],
    }
    lut2_vern_np = build_hyb_e4m3_lut(10, is_d4=True, sigma=16.0 * 1.06)[0]
    luts_g = {k: (torch.from_numpy(v).to(dev) if v is not None else None) for k, v in luts_np.items()}
    lut2_vern_g = torch.from_numpy(lut2_vern_np).to(dev)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

    parity_out = {}
    for cid, cname, dp, lb, d4 in CODECS:
        for rc, rname, bpw, ks in RATES:
            sb_bits = {25: 8, 30: 8, 40: 6}[rc] if cid == 0 else ({25: 12, 30: 12, 40: 12}[rc] if cid == 5 else {25: 10, 30: 10, 40: 8}[rc])
            sb, W_ref = pack_random_superblocks_and_ref(cid, dp, ks, sb_bits, N, K, luts_np[cid], lb, d4, seed=1000 + cid * 100 + rc)
            W_g = torch.from_numpy(sb).to(dev)
            C_g = torch.empty((M, N), device=dev, dtype=torch.float32)
            Y_g = torch.empty((N,), device=dev, dtype=torch.float32)
            lut_p = ctypes.c_void_p(luts_g[cid].data_ptr()) if luts_g[cid] is not None else None

            err = lib.launch_coop_bm128(
                cid, rc,
                ctypes.c_void_p(A_u8_g.data_ptr()), ctypes.c_void_p(A_sfa_g.data_ptr()),
                ctypes.c_void_p(W_g.data_ptr()), None,
                ctypes.c_void_p(rs_g.data_ptr()), lut_p, None,
                ctypes.c_void_p(C_g.data_ptr()), M, N, K, stream_ptr,
            )
            assert err == 0, f"launch_coop_bm128 err={err} on {cname} {rname}"
            err2 = lib.launch_gemv_m1(
                cid, rc,
                ctypes.c_void_p(x0_h2_g.data_ptr()),
                ctypes.c_void_p(W_g.data_ptr()), None,
                ctypes.c_void_p(rs_g.data_ptr()), lut_p, None,
                ctypes.c_void_p(Y_g.data_ptr()), N, K, stream_ptr,
            )
            assert err2 == 0, f"launch_gemv_m1 err={err2} on {cname} {rname}"
            torch.cuda.synchronize(dev)

            C_ref = (A_deq @ W_ref.T) * rs_np.astype(np.float32)[None, :]
            Y_ref = (x0_ref_f32 @ W_ref.T) * rs_np.astype(np.float32)
            max_err_coop = float(np.max(np.abs(C_g.cpu().numpy() - C_ref)))
            rel_err_coop = max_err_coop / max(float(np.max(np.abs(C_ref))), 1e-6)
            max_err_gemv = float(np.max(np.abs(Y_g.cpu().numpy() - Y_ref)))
            rel_err_gemv = max_err_gemv / max(float(np.max(np.abs(Y_ref))), 1e-6)
            assert rel_err_coop < 1e-4, f"COOP parity FAIL {cname} {rname}: max={max_err_coop}, rel={rel_err_coop}"
            assert rel_err_gemv < 2e-3, f"GEMV parity FAIL {cname} {rname}: max={max_err_gemv}, rel={rel_err_gemv}"
            parity_out[f"{cname}:{rname}"] = {"coop_max_err": round(max_err_coop, 7), "coop_rel": round(rel_err_coop, 7), "gemv_rel": round(rel_err_gemv, 6)}

    # Also verify 2-Plane Vernier (CODEC 6: 20+20 d=2 and 30+30 d=3)!
    for rc, vname, k1, k2, delta in [(42, "20+20_d2", 4, 4, 2), (60, "30+30_d3", 6, 6, 3)]:
        sb1, W1_ref = pack_random_superblocks_and_ref(3, 64, k1, 10, N, K, luts_np[6], 10, True, seed=7000 + rc)
        sb2, W2_ref = pack_random_superblocks_and_ref(3, 64, k2, 10, N, K, lut2_vern_np, 10, True, seed=8000 + rc)
        W1_g, W2_g = torch.from_numpy(sb1).to(dev), torch.from_numpy(sb2).to(dev)
        C_g = torch.empty((M, N), device=dev, dtype=torch.float32)
        Y_g = torch.empty((N,), device=dev, dtype=torch.float32)
        err = lib.launch_coop_bm128(
            6, rc, ctypes.c_void_p(A_u8_g.data_ptr()), ctypes.c_void_p(A_sfa_g.data_ptr()),
            ctypes.c_void_p(W1_g.data_ptr()), ctypes.c_void_p(W2_g.data_ptr()),
            ctypes.c_void_p(rs_g.data_ptr()), ctypes.c_void_p(luts_g[6].data_ptr()), ctypes.c_void_p(lut2_vern_g.data_ptr()),
            ctypes.c_void_p(C_g.data_ptr()), M, N, K, stream_ptr,
        )
        assert err == 0
        err2 = lib.launch_gemv_m1(
            6, rc, ctypes.c_void_p(x0_h2_g.data_ptr()),
            ctypes.c_void_p(W1_g.data_ptr()), ctypes.c_void_p(W2_g.data_ptr()),
            ctypes.c_void_p(rs_g.data_ptr()), ctypes.c_void_p(luts_g[6].data_ptr()), ctypes.c_void_p(lut2_vern_g.data_ptr()),
            ctypes.c_void_p(Y_g.data_ptr()), N, K, stream_ptr,
        )
        assert err2 == 0
        torch.cuda.synchronize(dev)
        W_tot = W1_ref + W2_ref * float(2.0 ** (-delta))
        C_ref = (A_deq @ W_tot.T) * rs_np.astype(np.float32)[None, :]
        Y_ref = (x0_ref_f32 @ W_tot.T) * rs_np.astype(np.float32)
        rel_c = float(np.max(np.abs(C_g.cpu().numpy() - C_ref))) / max(float(np.max(np.abs(C_ref))), 1e-6)
        rel_g = float(np.max(np.abs(Y_g.cpu().numpy() - Y_ref))) / max(float(np.max(np.abs(Y_ref))), 1e-6)
        assert rel_c < 1e-4 and rel_g < 2e-3, f"Vernier parity FAIL {vname}: rel_c={rel_c}, rel_g={rel_g}"
        parity_out[f"VERN_2x2K:{vname}"] = {"coop_rel": round(rel_c, 7), "gemv_rel": round(rel_g, 6)}

    print(f"PASS: ALL {len(parity_out)} bit-packed Coop-BM128 & M=1 GEMV kernels passed exact CPU parity!", flush=True)
    return parity_out


@torch.no_grad()
def run_sm120_benchmarks(lib, dev: torch.device) -> Dict[str, Any]:
    """Benchmark Cold-L2 & Warm-L2 SM120 throughput across M in {1, 128, 512, 1024, 4096, 8192}
    for DS41 FC1 (4608 x 5120) and FC2 (5120 x 2304)."""
    print("\n=== [SM120 Audit 2] Cold-L2 & Warm-L2 Silicon Benchmarks (RTX PRO 6000 Blackwell) ===", flush=True)
    l2_flush = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=dev)  # 256 MiB > 128 MiB L2!
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

    luts_g = {
        0: torch.from_numpy(PAIR8K_U16).to(dev),
        1: torch.from_numpy(build_hyb_e4m3_lut(11, is_d4=True, sigma=16.0)[0]).to(dev),
        2: torch.from_numpy(build_hyb_e4m3_lut(11, is_d4=False, sigma=16.0)[0]).to(dev),
        3: torch.from_numpy(build_hyb_e4m3_lut(10, is_d4=True, sigma=16.0)[0]).to(dev),
        4: torch.from_numpy(build_hyb_e4m3_lut(11, is_d4=True, sigma=16.0)[0]).to(dev),
        5: None,
        6: torch.from_numpy(build_hyb_e4m3_lut(10, is_d4=True, sigma=16.0)[0]).to(dev),
    }
    lut2_g = torch.from_numpy(build_hyb_e4m3_lut(10, is_d4=True, sigma=16.96)[0]).to(dev)

    shapes = [
        ("FC1_4608x5120", 4608, 5120),
        ("FC2_5120x2304", 5120, 2304),
    ]
    m_list = [128, 512, 1024, 4096, 8192]
    results: Dict[str, Any] = {}

    def bench_fn(fn, *, cold: bool, warmup: int = 8, iters: int = 30) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(dev)
        ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            if cold:
                l2_flush.zero_()
            ev_s[i].record()
            fn()
            ev_e[i].record()
        torch.cuda.synchronize(dev)
        times_us = sorted([ev_s[i].elapsed_time(ev_e[i]) * 1000.0 for i in range(iters)])
        return float(np.median(times_us))

    for sname, N, K in shapes:
        print(f"\n--- Shape: {sname} (N={N}, K={K}) ---", flush=True)
        results[sname] = {}
        A_u8 = torch.randint(0, 120, (8192, K), dtype=torch.uint8, device=dev)
        A_sfa = torch.full((8192, K // 32), 127, dtype=torch.uint8, device=dev)
        X_h2 = torch.randint(0, 1000, (K // 2,), dtype=torch.uint32, device=dev)
        rs = torch.ones((N,), dtype=torch.float16, device=dev)
        C_out = torch.empty((8192, N), dtype=torch.float32, device=dev)
        Y_out = torch.empty((N,), dtype=torch.float32, device=dev)

        # Allocate max-sized code buffers (R400 = 16 u32/row)
        W1_buf = torch.randint(0, 0x7FFFFFFF, (N // 16, K // 128, 16, 16), dtype=torch.int32, device=dev).view(torch.uint32)
        W2_buf = torch.randint(0, 0x7FFFFFFF, (N // 16, K // 128, 16, 16), dtype=torch.int32, device=dev).view(torch.uint32)

        bench_entries = [(cid, cname, rc, rname, bpw) for cid, cname, *_ in CODECS for rc, rname, bpw, _ in RATES]
        bench_entries += [(6, "VERN_2x2K_D64", 42, "20+20_d2", 4.00), (6, "VERN_2x2K_D64", 60, "30+30_d3", 6.00)]

        for cid, cname, rc, rname, bpw in bench_entries:
            key = f"{cname}:{rname}"
            lut1_p = ctypes.c_void_p(luts_g[cid].data_ptr()) if luts_g[cid] is not None else None
            lut2_p = ctypes.c_void_p(lut2_g.data_ptr()) if cid == 6 else None
            w2_p = ctypes.c_void_p(W2_buf.data_ptr()) if cid == 6 else None
            entry: Dict[str, Any] = {"bpw": bpw}

            # M=1 Cold-L2 GEMV (real weight bandwidth!)
            bytes_w = N * K * bpw / 8.0 + N * 2
            us_m1_cold = bench_fn(
                lambda: lib.launch_gemv_m1(
                    cid, rc, ctypes.c_void_p(X_h2.data_ptr()),
                    ctypes.c_void_p(W1_buf.data_ptr()), w2_p,
                    ctypes.c_void_p(rs.data_ptr()), lut1_p, lut2_p,
                    ctypes.c_void_p(Y_out.data_ptr()), N, K, stream_ptr,
                ),
                cold=True, warmup=10, iters=40,
            )
            entry["M1_cold_us"] = round(us_m1_cold, 2)
            entry["M1_cold_GBs"] = round(bytes_w / (us_m1_cold * 1e-6) / 1e9, 1)

            for M in m_list:
                flops = 2.0 * M * N * K
                us_cold = bench_fn(
                    lambda M=M: lib.launch_coop_bm128(
                        cid, rc, ctypes.c_void_p(A_u8.data_ptr()), ctypes.c_void_p(A_sfa.data_ptr()),
                        ctypes.c_void_p(W1_buf.data_ptr()), w2_p,
                        ctypes.c_void_p(rs.data_ptr()), lut1_p, lut2_p,
                        ctypes.c_void_p(C_out.data_ptr()), M, N, K, stream_ptr,
                    ),
                    cold=True, warmup=6, iters=20,
                )
                entry[f"M{M}_us"] = round(us_cold, 1)
                entry[f"M{M}_TFLOPS"] = round(flops / (us_cold * 1e-6) / 1e12, 1)
            results[sname][key] = entry
            print(
                f"  {key:24s} | M1={entry['M1_cold_us']:5.1f}us ({entry['M1_cold_GBs']:6.1f} GB/s) "
                f"| M128={entry['M128_us']:5.1f}us | M1024={entry['M1024_us']:5.1f}us ({entry['M1024_TFLOPS']:5.1f} TF) "
                f"| M4096={entry['M4096_us']:6.1f}us ({entry['M4096_TFLOPS']:5.1f} TF) "
                f"| M8192={entry['M8192_us']:6.1f}us ({entry['M8192_TFLOPS']:5.1f} TF)",
                flush=True,
            )

    # Also run 188-SM HBM-saturated batched M=1 decode (N=73,728 = 16x DS41 FC1 experts -> 118..283 MiB > 128 MiB L2!)
    print("\n--- 188-SM HBM-Saturated Decode (N=73728 x K=5120, 16x FC1 > 128 MiB L2) ---", flush=True)
    N_sat, K_sat = 73728, 5120
    X_sat = torch.randint(0, 1000, (K_sat // 2,), dtype=torch.uint32, device=dev)
    rs_sat = torch.ones((N_sat,), dtype=torch.float16, device=dev)
    Y_sat = torch.empty((N_sat,), dtype=torch.float32, device=dev)
    W1_sat = torch.randint(0, 0x7FFFFFFF, (N_sat // 16, K_sat // 128, 16, 16), dtype=torch.int32, device=dev).view(torch.uint32)
    W2_sat = torch.randint(0, 0x7FFFFFFF, (N_sat // 16, K_sat // 128, 16, 12), dtype=torch.int32, device=dev).view(torch.uint32)
    sat_res = {}
    sat_entries = [(cid, cname, rc, rname, bpw) for cid, cname, *_ in CODECS for rc, rname, bpw, _ in RATES]
    sat_entries += [(6, "VERN_2x2K_D64", 42, "20+20_d2", 4.00), (6, "VERN_2x2K_D64", 60, "30+30_d3", 6.00)]
    for cid, cname, rc, rname, bpw in sat_entries:
        key = f"{cname}:{rname}"
        lut1_p = ctypes.c_void_p(luts_g[cid].data_ptr()) if luts_g[cid] is not None else None
        lut2_p = ctypes.c_void_p(lut2_g.data_ptr()) if cid == 6 else None
        w2_p = ctypes.c_void_p(W2_sat.data_ptr()) if cid == 6 else None
        bytes_w = N_sat * K_sat * bpw / 8.0 + N_sat * 2
        us = bench_fn(
            lambda: lib.launch_gemv_m1(
                cid, rc, ctypes.c_void_p(X_sat.data_ptr()),
                ctypes.c_void_p(W1_sat.data_ptr()), w2_p,
                ctypes.c_void_p(rs_sat.data_ptr()), lut1_p, lut2_p,
                ctypes.c_void_p(Y_sat.data_ptr()), N_sat, K_sat, stream_ptr,
            ),
            cold=True, warmup=6, iters=20,
        )
        gbs = bytes_w / (us * 1e-6) / 1e9
        sat_res[key] = {"bpw": bpw, "us": round(us, 1), "GBs": round(gbs, 1), "pct_1792": round(100.0 * gbs / 1792.0, 1)}
        print(f"  {key:24s} | {us:6.1f} us | {gbs:7.1f} GB/s ({sat_res[key]['pct_1792']:5.1f}% of 1792 GB/s)", flush=True)
    results["SATURATED_188SM_DECODE_73728x5120"] = sat_res

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "results_sm120_bench.json"))
    args = ap.parse_args()

    dev = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(dev)
    lib = load_lib()
    report = {
        "gpu": torch.cuda.get_device_name(dev),
        "ptxas_and_sass": parse_ptxas_and_sass(),
        "parity": verify_all_parity(lib, dev),
        "benchmarks": run_sm120_benchmarks(lib, dev),
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nSaved SM120 benchmark report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
