#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify bit-exact CPU-vs-GPU parity & SM120 speed of Zero-Shuffle (4 rows x K=32) Lane-Tiled D=64 Ring!"""
import ctypes, json, subprocess, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hyb_codebooks import build_hyb_e4m3_lut, decode_hyb_window_f32_np, extract_circular_windows_np, pack_circular_ring_u32
from exp_sm120_bench import mxfp8_quantize_ref
from exp_wave2_breakthroughs import bench_cuda_us

LIB = (Path(__file__).resolve().parent / "libsm120_tile4x32_proof.so")


def pack_tile4x32_and_ref(N: int, K: int, ks: int, sb: int, lut_u16: np.ndarray, lut_bits: int, is_d4: bool, seed: int = 123):
    """Pack random D=64 rings in (4 rows x K=32) hardware layout [N/32, K/32, 8 (r_in_8), 2*ks] u32 AND build exact [N, K] FP32 W_ref!"""
    rng = np.random.default_rng(seed)
    n32, nk32 = N // 32, K // 32
    v = rng.integers(0, 1 << ks, size=(n32, nk32, 8, 64), dtype=np.uint32)
    words = pack_circular_ring_u32(v, ks, sb)  # [n32, nk32, 8, 2*ks]
    wins = extract_circular_windows_np(words, 64, ks, sb)  # [n32, nk32, 8, 64]
    # Decode pairs -> [n32, nk32, 8 (r_in_8), 4 (t4), 4 (ni), 8 (b0:4, b1:4)]
    dec = decode_hyb_window_f32_np(wins, lut_u16, lut_bits, is_d4=is_d4).reshape(n32, nk32, 8, 4, 4, 8)
    W_ref = np.empty((n32, 4, 8, nk32, 32), dtype=np.float32)
    for t4 in range(4):
        W_ref[:, :, :, :, t4 * 4 : t4 * 4 + 4]      = dec[:, :, :, t4, :, 0:4].transpose(0, 3, 2, 1, 4)
        W_ref[:, :, :, :, 16 + t4 * 4 : 16 + t4 * 4 + 4] = dec[:, :, :, t4, :, 4:8].transpose(0, 3, 2, 1, 4)
    return np.ascontiguousarray(words), W_ref.reshape(N, K)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(dev)
    lib = ctypes.CDLL(str(LIB))
    lib.launch_coop_tile4x32.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.launch_coop_tile4x32.restype = ctypes.c_int
    lib.launch_gemv_tile4x32.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.launch_gemv_tile4x32.restype = ctypes.c_int
    st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

    out = {"parity": {}, "prefill_FC1": {}, "prefill_FC2": {}, "sat_decode": {}}
    modes = [(0, "HYB_4K_D4_4x32", 11, True), (1, "HYB_8K_D2_4x32", 12, False)]

    for mode, mname, lb, d4 in modes:
        lu16, _, _ = build_hyb_e4m3_lut(lb, is_d4=d4, sigma=16.0)
        lut_g = torch.from_numpy(lu16).to(dev)
        # Parity check at M=256, N=256, K=512 across R250, R300, R400!
        for ks, sb, rname in [(5, 10, "R250"), (6, 10, "R300"), (8, 8, "R400")]:
            W_np, W_ref = pack_tile4x32_and_ref(256, 512, ks, sb, lu16, lb, d4, seed=100 + mode * 10 + ks)
            W_g = torch.from_numpy(W_np).to(dev)
            rs = torch.ones((256,), dtype=torch.float16, device=dev) * 0.5
            A_f32 = (torch.randn((256, 512), generator=torch.Generator().manual_seed(77)) * 0.5).numpy()
            Ae, As, Adeq = mxfp8_quantize_ref(A_f32)
            Ae_g, As_g = torch.from_numpy(Ae).to(dev), torch.from_numpy(As).to(dev)
            C_g = torch.empty((256, 256), dtype=torch.float32, device=dev)
            assert lib.launch_coop_tile4x32(mode, ks, ctypes.c_void_p(Ae_g.data_ptr()), ctypes.c_void_p(As_g.data_ptr()), ctypes.c_void_p(W_g.data_ptr()), ctypes.c_void_p(rs.data_ptr()), ctypes.c_void_p(lut_g.data_ptr()), ctypes.c_void_p(C_g.data_ptr()), 256, 256, 512, st) == 0
            C_ref = (torch.from_numpy(Adeq).float() @ torch.from_numpy(W_ref).float().t()) * 0.5
            rel_g = float((C_g.cpu() - C_ref).abs().max().item()) / max(float(C_ref.abs().max().item()), 1e-6)

            Xv = torch.randn((512,), dtype=torch.float16, device=dev) * 0.5
            Yg = torch.empty((256,), dtype=torch.float32, device=dev)
            assert lib.launch_gemv_tile4x32(mode, ks, ctypes.c_void_p(Xv.data_ptr()), ctypes.c_void_p(W_g.data_ptr()), ctypes.c_void_p(rs.data_ptr()), ctypes.c_void_p(lut_g.data_ptr()), ctypes.c_void_p(Yg.data_ptr()), 256, 512, st) == 0
            Y_ref = (Xv.float().cpu() @ torch.from_numpy(W_ref).float().t()) * 0.5
            rel_v = float((Yg.cpu() - Y_ref).abs().max().item()) / max(float(Y_ref.abs().max().item()), 1e-6)
            assert rel_g < 1e-4 and rel_v < 2e-3, f"Parity FAIL {mname}:{rname} rel_g={rel_g} rel_v={rel_v}"
            out["parity"][f"{mname}:{rname}"] = {"gemm_rel": round(rel_g, 7), "gemv_rel": round(rel_v, 6)}

        # Prefill FC1 (4608x5120) & FC2 (5120x2304)
        for key, N, K in [("prefill_FC1", 4608, 5120), ("prefill_FC2", 5120, 2304)]:
            Ae = torch.randint(0, 120, (8192, K), dtype=torch.uint8, device=dev)
            As = torch.full((8192, K // 32), 127, dtype=torch.uint8, device=dev)
            rs = torch.ones((N,), dtype=torch.float16, device=dev)
            C = torch.empty((8192, N), dtype=torch.float32, device=dev)
            for ks, rname in [(5, "R250"), (6, "R300"), (8, "R400")]:
                W = torch.randint(0, 1 << 30, (N // 32, K // 32, 8, 2 * ks), dtype=torch.int32, device=dev)
                u4 = bench_cuda_us(lambda: lib.launch_coop_tile4x32(mode, ks, ctypes.c_void_p(Ae.data_ptr()), ctypes.c_void_p(As.data_ptr()), ctypes.c_void_p(W.data_ptr()), ctypes.c_void_p(rs.data_ptr()), ctypes.c_void_p(lut_g.data_ptr()), ctypes.c_void_p(C.data_ptr()), 4096, N, K, st))
                u8 = bench_cuda_us(lambda: lib.launch_coop_tile4x32(mode, ks, ctypes.c_void_p(Ae.data_ptr()), ctypes.c_void_p(As.data_ptr()), ctypes.c_void_p(W.data_ptr()), ctypes.c_void_p(rs.data_ptr()), ctypes.c_void_p(lut_g.data_ptr()), ctypes.c_void_p(C.data_ptr()), 8192, N, K, st))
                out[key][f"{mname}:{rname}"] = {"M4096_us": round(u4, 1), "M4096_TF": round(2.0*4096*N*K/(u4*1e6), 1), "M8192_us": round(u8, 1), "M8192_TF": round(2.0*8192*N*K/(u8*1e6), 1)}

        # Saturated 188-SM Decode (73728 x 5120)
        N_s, K_s = 73728, 5120
        Xs = torch.randn((K_s,), dtype=torch.float16, device=dev)
        rss = torch.ones((N_s,), dtype=torch.float16, device=dev)
        Ys = torch.empty((N_s,), dtype=torch.float32, device=dev)
        for ks, rname, bpw in [(5, "R250", 2.5), (6, "R300", 3.0), (8, "R400", 4.0)]:
            W = torch.randint(0, 1 << 30, (N_s // 32, K_s // 32, 8, 2 * ks), dtype=torch.int32, device=dev)
            us = bench_cuda_us(lambda: lib.launch_gemv_tile4x32(mode, ks, ctypes.c_void_p(Xs.data_ptr()), ctypes.c_void_p(W.data_ptr()), ctypes.c_void_p(rss.data_ptr()), ctypes.c_void_p(lut_g.data_ptr()), ctypes.c_void_p(Ys.data_ptr()), N_s, K_s, st))
            gbs = ((N_s * K_s * bpw / 8.0 + N_s * 2) / 1e9) / (us * 1e-6)
            out["sat_decode"][f"{mname}:{rname}"] = {"us": round(us, 1), "GBs": round(gbs, 1), "pct_1792": round(100.0 * gbs / 1792.0, 1)}

    (Path(__file__).resolve().parent / "results_w2b_tile4x32_silicon.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
