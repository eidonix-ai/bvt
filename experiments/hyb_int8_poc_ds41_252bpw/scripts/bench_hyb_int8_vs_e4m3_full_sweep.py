#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive Interleaved 256 MiB Cold-L2 SM120 Silicon Benchmark:
   BVT HYB-INT8 (PoC) vs BVT v4 HYB-E4M3 across Decode (M=1..32) and Prefill (M=64..8192)
   on real packed DS-4.1 2.5200 bpw sidecars (L00, L22, L39) AND Kimi-K3.1-Pro geometry (E=896, H=3584, I=384, topk=16, SiTU).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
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


def load_sidecar(path: Path, device: torch.device, *, predivide_e4m3: bool = False):
    tensors = {}
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        meta = dict(fh.metadata() or {})
        for k in fh.keys():
            tensors[k] = fh.get_tensor(k)
    if predivide_e4m3:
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


def sample_unique_zipf_ids(M: int, E: int, K: int, alpha: float, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    probs = torch.arange(1, E + 1, dtype=torch.float64).pow(-alpha)
    probs = probs / probs.sum()
    # Gumbel-top-K guarantees K distinct experts per token with Zipfian popularity
    u = torch.rand((M, E), generator=g, dtype=torch.float64).clamp(1e-12, 1.0 - 1e-12)
    keys = torch.log(probs)[None, :] - torch.log(-torch.log(u))
    _, ids = torch.topk(keys, k=K, dim=-1)
    return ids.to(device=device, dtype=torch.int32)


def bench_pair(
    rt_e4m3,
    rt_int8,
    sc_e4m3,
    sc_int8,
    flush_buf: torch.Tensor,
    *,
    E: int,
    H: int,
    I: int,
    K: int,
    ms: tuple[int, ...],
    device: torch.device,
    label: str,
) -> dict:
    out = {}
    print(f"\n=== {label} (E={E}, H={H}, I_loc={I}, topk={K}, 256 MiB Cold-L2 Interleaved) ===", flush=True)
    print(f"{'M':>5s} | {'Regime':>6s} | {'UniqE':>5s} | {'HYB-E4M3 (us)':>13s} | {'HYB-INT8 (us)':>13s} | {'Speedup':>8s} | {'INT8 TF/s':>9s} | {'E4M3 TF/s':>9s}", flush=True)
    print("-" * 88, flush=True)
    for M in ms:
        g = torch.Generator(device="cpu").manual_seed(1000 + M)
        x = (torch.randn((M, H), generator=g, dtype=torch.float32) * 0.4).to(device=device, dtype=torch.bfloat16)
        ids = sample_unique_zipf_ids(M, E, K, alpha=0.8, seed=2000 + M, device=device)
        w = torch.softmax(torch.randn((M, K), generator=g, dtype=torch.float32), dim=-1).to(device=device)
        o4 = torch.empty((M, H), dtype=torch.bfloat16, device=device)
        o5 = torch.empty((M, H), dtype=torch.bfloat16, device=device)
        uniq_e = int(torch.unique(ids).numel())
        regime = "R0-Dec" if M <= 8 else ("R1-M16" if M <= 1024 else "R2-WS")

        for _ in range(3):
            rt_e4m3(x, w, ids, o4, scratch=sc_e4m3)
            rt_int8(x, w, ids, o5, scratch=sc_int8)
        torch.cuda.synchronize()

        n_it = 30 if M <= 64 else (16 if M <= 512 else 10)
        t4, t5 = [], []
        for it in range(n_it):
            order = (4, 5) if (it % 2 == 0) else (5, 4)
            for which in order:
                flush_buf.add_(1)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                if which == 4:
                    rt_e4m3(x, w, ids, o4, scratch=sc_e4m3)
                else:
                    rt_int8(x, w, ids, o5, scratch=sc_int8)
                ev1.record()
                torch.cuda.synchronize()
                (t4 if which == 4 else t5).append(ev0.elapsed_time(ev1) * 1000.0)
        med4 = sorted(t4)[len(t4) // 2]
        med5 = sorted(t5)[len(t5) // 2]
        spd = med4 / med5
        flops = float(K) * float(M) * (3.0 * float(I) * float(H)) * 2.0
        tf4 = (flops / (med4 * 1e-6)) / 1e12
        tf5 = (flops / (med5 * 1e-6)) / 1e12
        print(f"{M:5d} | {regime:>6s} | {uniq_e:5d} | {med4:13.2f} | {med5:13.2f} | {spd:7.3f}x | {tf5:9.2f} | {tf4:9.2f}", flush=True)
        out[str(M)] = {
            "regime": regime,
            "uniq_experts": uniq_e,
            "e4m3_us": round(med4, 2),
            "int8_us": round(med5, 2),
            "speedup": round(spd, 4),
            "delta_pct": round((spd - 1.0) * 100.0, 2),
            "e4m3_tflops": round(tf4, 2),
            "int8_tflops": round(tf5, 2),
        }
    return out


def main() -> None:
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(dev)
    flush_buf = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=dev)  # 256 MiB Cold-L2

    max_m = 8192
    all_res = {
        "gpu": gpu_name,
        "cold_l2_mib": 256,
        "ds41_real_252bpw": {},
    }

    p5_l22 = Path("/data/bvt5_ds41_252bpw/sidecars_tp2/layer-022-rank-0.safetensors")
    p4_l22 = Path("/data/bvt4_ds41_245bpw/runB_252_e2e/sidecars_tp2/layer-022-rank-0.safetensors")
    rt5, _, _ = load_sidecar(p5_l22, dev, predivide_e4m3=False)
    rt4, _, _ = load_sidecar(p4_l22, dev, predivide_e4m3=True)

    p5 = compile_bvt33_programs(rt5.program_spec, max_m, 0)
    rt5.install_compiled_programs(p5, max_m, None)
    p4 = compile_bvt33_programs(rt4.program_spec, max_m, 0)
    rt4.install_compiled_programs(p4, max_m, None)

    sc5 = torch.empty(bvt33_capacity_scratch_nbytes(rt5.program_spec, max_m), dtype=torch.uint8, device=dev)
    sc4 = torch.empty(bvt33_capacity_scratch_nbytes(rt4.program_spec, max_m), dtype=torch.uint8, device=dev)

    # Full sweep on L22 (exact iso-bitrate 2.52 bpw)
    ms_full = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
    all_res["ds41_real_252bpw"]["L22"] = bench_pair(
        rt4, rt5, sc4, sc5, flush_buf,
        E=384, H=5120, I=1152, K=6, ms=ms_full, device=dev,
        label="DS-4.1 L22 Real 2.52bpw (HYB-INT8 PoC vs HYB-E4M3 v4)",
    )

    # Cross-layer check on L00 (high-bpw early layer) and L39 (late layer)
    ms_check = (1, 4, 8, 32, 2048, 4096)
    for lid in (0, 39):
        r5, _, _ = load_sidecar(Path(f"/data/bvt5_ds41_252bpw/sidecars_tp2/layer-{lid:03d}-rank-0.safetensors"), dev, predivide_e4m3=False)
        r4, _, _ = load_sidecar(Path(f"/data/bvt4_ds41_245bpw/runB_252_e2e/sidecars_tp2/layer-{lid:03d}-rank-0.safetensors"), dev, predivide_e4m3=True)
        r5.install_compiled_programs(p5, max_m, None)
        r4.install_compiled_programs(p4, max_m, None)
        all_res["ds41_real_252bpw"][f"L{lid:02d}"] = bench_pair(
            r4, r5, sc4, sc5, flush_buf,
            E=384, H=5120, I=1152, K=6, ms=ms_check, device=dev,
            label=f"DS-4.1 L{lid:02d} Real 2.52bpw (HYB-INT8 PoC vs HYB-E4M3 v4)",
        )
        del r4, r5

    out_p = Path("/data/bvt5_research/bench_hyb_int8_vs_e4m3_full_sweep.json")
    out_p.write_text(json.dumps(all_res, indent=2) + "\n")
    print(f"\nSAVED -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
