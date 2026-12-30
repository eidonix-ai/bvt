#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real DS-4.1 Layer-22 SM120 Silicon Verification & Interleaved Cold-L2 Benchmark:
   BVT v5 PURE (`HYB-INT8` + Per-Token `INT8` + `dp4a`/`s8 MMA`) vs BVT v4 (`HYB-E4M3` + `MXFP8` + `mxf8f6f4`).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, "/data/bvt5_research/flare_stack_bvt5/flashinfer/flashinfer/experimental")
sys.path.insert(0, "/data/bvt5_research/flare_stack_bvt5/flashinfer")
sys.path.insert(0, "/data/bvt5_research")
sys.path.insert(0, "/data/bvt4_ds41_245bpw/scripts")

from b12x.moe._shared.p8.bvt33.runtime import (
    Bvt33Pair8kNativeTPMoE,
    bvt33_capacity_scratch_nbytes,
    compile_bvt33_programs,
)
from bvt5_codec import CANON_INT8_LUT_INV_RMS, unpack_n32k64_to_k32_i8_bvt5
from bvt5_rooftop_kernels import (
    fused_h128_k32_int8_pack,
    fused_swiglu_h128_k32_int8_qdq_fwd,
    int8_unpack_dispatch,
)


def load_real_sidecar(path: Path, device: torch.device, *, predivide_e4m3: bool = False):
    tensors = {}
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        meta = dict(fh.metadata() or {})
        for k in fh.keys():
            tensors[k] = fh.get_tensor(k)
    if predivide_e4m3:
        # BVT v4 serving expects row_scales pre-divided by P1_8K_D2_RMS (15.99838038)
        rms = float(meta["lut_plane1_rms"])
        tensors["w1_row_scales"] = (tensors["w1_row_scales"].float() / rms).to(torch.float16)
        tensors["w2_row_scales"] = (tensors["w2_row_scales"].float() / rms).to(torch.float16)
    rt = Bvt33Pair8kNativeTPMoE(
        tensors,
        meta,
        layer=int(meta["layer"]),
        tp_rank=int(meta["rank"]),
        world_size=int(meta["tp_size"]),
        device=device,
        topk=6,
        hidden=5120,
        intermediate=1152,
        gated=True,
        activation="silu",
        swiglu_limit=10.0,
        use_pdl=True,
    )
    return rt, tensors, meta


@torch.no_grad()
def ref_forward_bvt5_real_layer(tensors, meta, x_bf16, ids, wts, device):
    """Exact QAD v2 / bvt5_codec reference forward on real DS-4.1 Layer-22 rank-0 sidecar!"""
    r_ids = [int(z) for z in meta["rate_ids"].split(",")]
    r_sbs = [int(z) for z in meta["rate_s_bits"].split(",")]
    s_map = dict(zip(r_ids, r_sbs))
    from bvt4_codec import BVT4_RATE_SPECS

    M, H = x_bf16.shape
    I_loc = 1152
    n_sb1 = (2 * I_loc // 32) * (H // 64)
    n_sb2 = (H // 32) * (I_loc // 64)
    x_p = fused_h128_k32_int8_pack(x_bf16)
    x_q = int8_unpack_dispatch(x_p, H).float()  # exact per-token INT8 in H128+K32_PERM domain

    w1c = tensors["w1_codes"].to(device)
    w2c = tensors["w2_codes"].to(device)
    w1o = tensors["w1_expert_offsets"].tolist()
    w2o = tensors["w2_expert_offsets"].tolist()
    w1r = tensors["w1_expert_rates"].tolist()
    w2r = tensors["w2_expert_rates"].tolist()
    w1rs = tensors["w1_row_scales"].to(device).float()
    w2rs = tensors["w2_row_scales"].to(device).float()

    out = torch.zeros((M, H), dtype=torch.float32, device=device)
    active = sorted({int(e) for e in ids.cpu().reshape(-1).tolist() if e >= 0})
    w1_cache, w2_cache = {}, {}
    for e in active:
        r1, r2 = w1r[e], w2r[e]
        nb1 = n_sb1 * BVT4_RATE_SPECS[r1].sb_bytes
        nb2 = n_sb2 * BVT4_RATE_SPECS[r2].sb_bytes
        q1 = unpack_n32k64_to_k32_i8_bvt5(w1c[w1o[e] : w1o[e] + nb1].contiguous(), 2 * I_loc, H, r1, s_map[r1])
        q2 = unpack_n32k64_to_k32_i8_bvt5(w2c[w2o[e] : w2o[e] + nb2].contiguous(), H, I_loc, r2, s_map[r2])
        w1_cache[e] = q1.float() * (w1rs[e] * float(CANON_INT8_LUT_INV_RMS))[:, None]
        w2_cache[e] = q2.float() * (w2rs[e] * float(CANON_INT8_LUT_INV_RMS))[:, None]

    for m in range(M):
        for k in range(ids.shape[1]):
            e = int(ids[m, k].item())
            pgu = F.linear(x_q[m : m + 1], w1_cache[e]).to(torch.bfloat16)
            mid_q = fused_swiglu_h128_k32_int8_qdq_fwd(pgu, tp_size=1).float()
            y = F.linear(mid_q, w2_cache[e])
            out[m] += wts[m, k].float() * y[0]
    return out.to(torch.bfloat16)


def main():
    dev = torch.device("cuda:0")
    p_v5 = Path("/data/bvt5_ds41_252bpw/sidecars_tp2/layer-022-rank-0.safetensors")
    p_v4 = Path("/data/bvt4_ds41_245bpw/runB_252_e2e/sidecars_tp2/layer-022-rank-0.safetensors")
    assert p_v5.is_file() and p_v4.is_file()

    print("Loading REAL DS-4.1 Layer-22 rank-0 sidecars (BVT v5 PURE HYB-INT8 vs BVT v4 HYB-E4M3)...", flush=True)
    rt5, t5, m5 = load_real_sidecar(p_v5, dev, predivide_e4m3=False)
    rt4, _, _ = load_real_sidecar(p_v4, dev, predivide_e4m3=True)

    max_m = 4096
    t_c = time.perf_counter()
    p5 = compile_bvt33_programs(rt5.program_spec, max_m, 0)
    rt5.install_compiled_programs(p5, max_m, None)
    print(f"Compiled HYB-INT8 bundle (M<={max_m}) in {time.perf_counter()-t_c:.1f}s", flush=True)

    t_c = time.perf_counter()
    p4 = compile_bvt33_programs(rt4.program_spec, max_m, 0)
    rt4.install_compiled_programs(p4, max_m, None)
    print(f"Compiled HYB-E4M3 bundle (M<={max_m}) in {time.perf_counter()-t_c:.1f}s", flush=True)

    sc5 = torch.empty(bvt33_capacity_scratch_nbytes(rt5.program_spec, max_m), dtype=torch.uint8, device=dev)
    sc4 = torch.empty(bvt33_capacity_scratch_nbytes(rt4.program_spec, max_m), dtype=torch.uint8, device=dev)

    # 1. Exact real-weight parity check: FlashInfer HYB-INT8 vs QAD v2 / bvt5_codec reference!
    torch.manual_seed(1234)
    x8 = torch.randn((8, 5120), dtype=torch.bfloat16, device=dev) * 0.4
    ids8 = torch.randint(0, 384, (8, 6), dtype=torch.int32, device=dev)
    w8 = torch.softmax(torch.randn((8, 6), dtype=torch.float32, device=dev), dim=-1)
    ref8 = ref_forward_bvt5_real_layer(t5, m5, x8, ids8, w8, dev)
    print("\n=== REAL DS-4.1 L22 PARITY (FlashInfer HYB-INT8 vs QAD v2 bvt5_codec ref) ===", flush=True)
    for label, kw in [
        ("Regime0_sk1", dict(force_regime=0, force_dec_split_k=1)),
        ("Regime0_sk2", dict(force_regime=0, force_dec_split_k=2)),
        ("Regime0_sk4", dict(force_regime=0, force_dec_split_k=4)),
        ("Regime1_4W ", dict(force_regime=1, force_m16_w1="4w")),
        ("Regime1_8W ", dict(force_regime=1, force_m16_w1="8w")),
        ("Regime2_WS ", dict(force_regime=2)),
    ]:
        out = torch.empty((8, 5120), dtype=torch.bfloat16, device=dev)
        rt5(x8, w8, ids8, out, scratch=sc5, **kw)
        torch.cuda.synchronize()
        cos = F.cosine_similarity(out.float().flatten(), ref8.float().flatten(), dim=0).item()
        rel = (out.float() - ref8.float()).norm().item() / ref8.float().norm().clamp_min(1e-8).item()
        maxe = (out.float() - ref8.float()).abs().max().item()
        print(f"  {label}: cos={cos:.7f} rel_l2={rel:.2e} max_abs={maxe:.2e}", flush=True)
        assert cos > 0.9999 and rel < 1e-2, f"Parity FAIL on {label}!"

    # 2. Interleaved 256 MiB Cold-L2 flush SM120 silicon speed shootout (HYB-INT8 vs HYB-E4M3)!
    flush_buf = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=dev)  # 256 MiB
    print("\n=== INTERLEAVED 256 MiB COLD-L2 SM120 BENCHMARK (Real DS-4.1 L22 2.52bpw, E=384, H=5120, I=1152, topk=6) ===", flush=True)
    print(f"{'M':>5s} | {'HYB-E4M3 (us)':>14s} | {'HYB-INT8 (us)':>14s} | {'Speedup':>9s} | {'INT8 TFLOP/s':>12s}", flush=True)
    print("-" * 68, flush=True)
    bench_out = {}
    for M in (1, 4, 8, 32, 128, 1024, 2048, 4096):
        # Zipfian routing approximating real DS-4.1 MoE
        x = torch.randn((M, 5120), dtype=torch.bfloat16, device=dev) * 0.4
        probs = (torch.arange(1, 385, dtype=torch.float32) ** -0.8)
        probs = probs / probs.sum()
        ids = torch.multinomial(probs, M * 6, replacement=True).view(M, 6).to(device=dev, dtype=torch.int32)
        # Ensure unique experts per token roughly
        w = torch.softmax(torch.randn((M, 6), dtype=torch.float32, device=dev), dim=-1)
        o4 = torch.empty((M, 5120), dtype=torch.bfloat16, device=dev)
        o5 = torch.empty((M, 5120), dtype=torch.bfloat16, device=dev)
        # Warmup
        for _ in range(3):
            rt4(x, w, ids, o4, scratch=sc4)
            rt5(x, w, ids, o5, scratch=sc5)
        torch.cuda.synchronize()

        n_it = 30 if M <= 128 else 10
        t4_list, t5_list = [], []
        for it in range(n_it):
            order = (4, 5) if (it % 2 == 0) else (5, 4)
            for which in order:
                flush_buf.add_(1)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                if which == 4:
                    rt4(x, w, ids, o4, scratch=sc4)
                else:
                    rt5(x, w, ids, o5, scratch=sc5)
                ev1.record()
                torch.cuda.synchronize()
                ms = ev0.elapsed_time(ev1)
                (t4_list if which == 4 else t5_list).append(ms * 1000.0)
        med4 = sorted(t4_list)[len(t4_list) // 2]
        med5 = sorted(t5_list)[len(t5_list) // 2]
        spd = med4 / med5
        # Effective FLOPs: 6 * M * (2 * 2*1152*5120 + 2 * 5120*1152) = 6 * M * 35,389,440 * 2
        flops = 6.0 * M * (3.0 * 1152.0 * 5120.0) * 2.0
        tf5 = (flops / (med5 * 1e-6)) / 1e12
        print(f"{M:5d} | {med4:14.2f} | {med5:14.2f} | {spd:8.3f}x | {tf5:12.2f}", flush=True)
        bench_out[str(M)] = {"e4m3_us": round(med4, 2), "int8_us": round(med5, 2), "speedup": round(spd, 4), "int8_tflops": round(tf5, 2)}

    Path("/data/bvt5_research/bvt5_hyb_int8_silicon_bench.json").write_text(json.dumps(bench_out, indent=2) + "\n")
    print("\nSAVED -> /data/bvt5_research/bvt5_hyb_int8_silicon_bench.json", flush=True)


if __name__ == "__main__":
    main()
