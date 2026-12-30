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

    # DS-4.1 Persistent Decode 3-Stage Megakernel (PreFfn -> Bvt33 -> PostFfn) on real L22 2.52 bpw
    sys.path.insert(0, "/data/bvt5_research/flare_stack_bvt5/flashinfer/tests/experimental/b12x/decode")
    from test_w4a8_decode_layer import _quantize_mxfp8_linear_weight
    from b12x.decode import (
        EPILOGUE_POST_ONLY,
        compile_trellismx_decode_post_ffn,
        compile_trellismx_decode_pre_ffn,
        init_trellismx_decode_scratch,
    )

    def _make_dec_pair(mode: str):
        pre = compile_trellismx_decode_pre_ffn(
            0, hidden_size=5120, experts=384, top_k=6, local_groups=4, rank_dim=1024, group_width=4096,
            shared_inter=0, world_size=1, rank=0, max_tokens=16, transport="bypass", wire_mode="bf16",
            p8_input_mode=mode, rp2_stride=0, has_token_scale=False, fuse_inv_rope=False,
            fn_is_bf16=False, norm_is_bf16=True, score_func="sigmoid", renormalize=True,
            has_correction_bias=True, has_image_bias=False, has_valid_tokens=False, bias_is_bf16=False,
            swiglu_limit=10.0, device_slot_selection=False, slot_bias=0, num_banks=3, use_pdl=True,
        )
        post = compile_trellismx_decode_post_ffn(
            0, hidden_size=5120, experts=384, top_k=6, local_groups=4, rank_dim=1024,
            shared_inter=0, world_size=1, rank=0, max_tokens=16, fp16_route_output=True,
            v9_direct_fp16=True, transport="bypass", wire_mode="bf16", epilogue_mode=EPILOGUE_POST_ONLY,
            run_ffn_fn=True, write_stream_mean=False, fn_is_bf16=False, norm_is_bf16=True,
            emit_next_mxfp8=False, device_slot_selection=False, slot_bias=0, num_banks=3, use_pdl=True,
        )
        return pre, post

    pre5, post5 = _make_dec_pair("bvt5_int8_h128")
    pre4, post4 = _make_dec_pair("bvt32_h128")
    gen = torch.Generator(device=dev).manual_seed(42)
    wo_a_l, wo_as_l = [], []
    for _ in range(4):
        q, s, _ = _quantize_mxfp8_linear_weight(torch.randn((1024, 4096), generator=gen, device=dev) * 0.04)
        wo_a_l.append(q); wo_as_l.append(s)
    wo_a_w = torch.stack(wo_a_l, 0).contiguous()
    wo_a_s = torch.stack(wo_as_l, 0).contiguous()
    wo_b_w, wo_b_s, _ = _quantize_mxfp8_linear_weight(torch.randn((5120, 4096), generator=gen, device=dev) * 0.04)
    attn_fn = torch.randn((24, 4 * 5120), generator=gen, device=dev) * 0.04
    attn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
    attn_bias = torch.randn((24,), generator=gen, device=dev) * 0.05
    ffn_norm_w = (1.0 + torch.randn((5120,), generator=gen, device=dev) * 0.1).to(torch.bfloat16)
    ffn_fn = torch.randn((24, 4 * 5120), generator=gen, device=dev) * 0.04
    ffn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
    ffn_bias = torch.randn((24,), generator=gen, device=dev) * 0.05
    router_w = (torch.randn((384, 5120), generator=gen, device=dev) * 0.05).to(torch.bfloat16)
    corr_bias = torch.randn((384,), generator=gen, device=dev) * 0.05
    sc_dec5 = torch.empty((pre5.layout.total_bytes,), dtype=torch.uint8, device=dev)
    init_trellismx_decode_scratch(sc_dec5, pre5.layout)
    sc_dec4 = torch.empty((pre4.layout.total_bytes,), dtype=torch.uint8, device=dev)
    init_trellismx_decode_scratch(sc_dec4, pre4.layout)

    all_res["ds41_persistent_decode_3stage"] = {}
    print("\n=== DS-4.1 L22 3-Stage Persistent Decode Megakernel (PreFfn -> Bvt33 -> PostFfn, 256 MiB Cold-L2) ===", flush=True)
    for m in (1, 2, 4, 8, 16):
        attn_out = (torch.randn((m, 4 * 4096), generator=gen, device=dev) * 0.2).to(torch.bfloat16)
        resid_in = (torch.randn((m, 4, 5120), generator=gen, device=dev) * 0.2).to(torch.bfloat16)
        resid_out5 = torch.empty_like(resid_in)
        resid_out4 = torch.empty_like(resid_in)
        next_pm5 = torch.empty((m, 4), dtype=torch.float32, device=dev)
        next_pm4 = torch.empty((m, 4), dtype=torch.float32, device=dev)
        v5 = rt5.scratch_views(m, sc5)
        v4 = rt4.scratch_views(m, sc4)

        def _r5():
            tw, ti = pre5(
                attn_out=attn_out, resid_in=resid_in, wo_a_w=wo_a_w, wo_a_s=wo_a_s, wo_b_w=wo_b_w, wo_b_s=wo_b_s,
                attn_fn=attn_fn, attn_scale=attn_scale, attn_bias=attn_bias, ffn_norm_w=ffn_norm_w, router_w=router_w,
                gate_up_suh=v5["gate_up_suh"], p8_packed_a=v5["packed_a"], p8_scale_flat=v5["scale_flat"],
                scratch=sc_dec5, correction_bias=corr_bias, routed_scaling_factor=1.0, active_wo_groups=4,
            )
            ro, _ = rt5.run_routed_fc1_fc2(tw, ti, scratch=sc5, prepacked_input=True)
            post5(
                route_output=ro, down_svh=v5["down_svh"], resid_out=resid_out5, scratch=sc_dec5, rows=m,
                ffn_fn=ffn_fn, ffn_scale=ffn_scale, ffn_bias=ffn_bias, next_pre_mix=next_pm5,
            )
            return tw, ti, ro

        def _r4():
            tw, ti = pre4(
                attn_out=attn_out, resid_in=resid_in, wo_a_w=wo_a_w, wo_a_s=wo_a_s, wo_b_w=wo_b_w, wo_b_s=wo_b_s,
                attn_fn=attn_fn, attn_scale=attn_scale, attn_bias=attn_bias, ffn_norm_w=ffn_norm_w, router_w=router_w,
                gate_up_suh=v4["gate_up_suh"], p8_packed_a=v4["packed_a"], p8_scale_flat=v4["scale_flat"],
                scratch=sc_dec4, correction_bias=corr_bias, routed_scaling_factor=1.0, active_wo_groups=4,
            )
            ro, _ = rt4.run_routed_fc1_fc2(tw, ti, scratch=sc4, prepacked_input=True)
            post4(
                route_output=ro, down_svh=v4["down_svh"], resid_out=resid_out4, scratch=sc_dec4, rows=m,
                ffn_fn=ffn_fn, ffn_scale=ffn_scale, ffn_bias=ffn_bias, next_pre_mix=next_pm4,
            )
            return tw, ti, ro

        tw5, ti5, ro5 = _r5()
        _r4()
        torch.cuda.synchronize()
        y_ffn = sc_dec5.narrow(0, pre5.layout.y_ffn_norm_off, m * 5120 * 2).view(torch.bfloat16).reshape(m, 5120).clone()
        ref_o = torch.empty((m, 5120), dtype=torch.bfloat16, device=dev)
        rt5(y_ffn, tw5, ti5, ref_o, scratch=sc5)
        torch.cuda.synchronize()
        fused_sum = (ro5.float() * tw5.float().unsqueeze(-1)).sum(dim=1)
        pcos = torch.nn.functional.cosine_similarity(fused_sum.reshape(-1), ref_o.float().reshape(-1), dim=0).item()

        for _ in range(4):
            _r5(); _r4()
        torch.cuda.synchronize()
        t4, t5 = [], []
        for it in range(30):
            for which in ((4, 5) if it % 2 == 0 else (5, 4)):
                flush_buf.add_(1)
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                (_r4 if which == 4 else _r5)()
                e1.record()
                torch.cuda.synchronize()
                (t4 if which == 4 else t5).append(e0.elapsed_time(e1) * 1000.0)
        med4 = sorted(t4)[len(t4) // 2]
        med5 = sorted(t5)[len(t5) // 2]
        spd = med4 / med5
        print(f"M={m:2d} | parity_cos={pcos:.6f} | E4M3={med4:6.2f} us | INT8={med5:6.2f} us | {spd:.3f}x ({(spd-1)*100:+.1f}%)", flush=True)
        all_res["ds41_persistent_decode_3stage"][str(m)] = {
            "parity_cos": round(pcos, 6),
            "e4m3_us": round(med4, 2),
            "int8_us": round(med5, 2),
            "speedup": round(spd, 4),
            "delta_pct": round((spd - 1.0) * 100.0, 2),
        }

    del rt4, rt5, sc4, sc5, pre4, pre5, post4, post5, sc_dec4, sc_dec5
    torch.cuda.empty_cache()

    # Kimi-K3.1-Pro TP=8 Geometry Benchmark (E=896, H=3584, I_loc=384, topk=16, SiTU, matched ~2.50 bpw mix)
    # rate_ids: 0=R150(384B), 1=R200(512B), 3=R250(640B), 5=R300(768B), 6=R350(896B), 7=R400(1024B) per 32x64 tile
    _RATE_TILE_BYTES = {0: 384, 1: 512, 3: 640, 5: 768, 6: 896, 7: 1024}

    def _make_kimi_rt(alpha: str):
        E, H, I, K = 896, 3584, 384, 16
        # ~2.50 bpw realistic rate distribution: 30% R200 (1), 40% R250 (3), 20% R300 (5), 10% R350 (6)
        rates_w1 = torch.tensor(([1] * 269 + [3] * 358 + [5] * 179 + [6] * 90), dtype=torch.uint8)
        rates_w2 = torch.tensor(([1] * 269 + [3] * 358 + [5] * 179 + [6] * 90), dtype=torch.uint8)
        def _mk(rates, rows, cols):
            tiles = (rows // 32) * (cols // 64)
            offs = [0]
            for r in rates.tolist():
                offs.append(offs[-1] + tiles * _RATE_TILE_BYTES[r])
            return torch.zeros((offs[-1],), dtype=torch.uint8), torch.tensor(offs, dtype=torch.int64)
        w1c, w1o = _mk(rates_w1, 2 * I, H)
        w2c, w2o = _mk(rates_w2, H, I)
        src_sf = (
            "/data/bvt5_ds41_252bpw/sidecars_tp2/layer-022-rank-0.safetensors"
            if alpha == "int8"
            else "/data/bvt4_ds41_245bpw/runB_252_e2e/sidecars_tp2/layer-022-rank-0.safetensors"
        )
        with safe_open(src_sf, framework="pt", device="cpu") as fh:
            lut_k = "pair8k_lut_u16" if "pair8k_lut_u16" in fh.keys() else "pair8k_lut"
            lut = fh.get_tensor(lut_k)
            meta = dict(fh.metadata() or {})
        meta["layer"] = "1"; meta["rank"] = "0"; meta["tp_size"] = "8"
        tensors = {
            "w1_codes": w1c, "w1_expert_offsets": w1o, "w1_expert_rates": rates_w1,
            "w1_row_scales": torch.ones((E, 2 * I), dtype=torch.float16) * 0.05,
            "w2_codes": w2c, "w2_expert_offsets": w2o, "w2_expert_rates": rates_w2,
            "w2_row_scales": torch.ones((E, H), dtype=torch.float16) * 0.05,
            lut_k: lut,
        }
        rt = Bvt33Pair8kNativeTPMoE(
            tensors, meta, layer=1, tp_rank=0, world_size=8, device=dev,
            topk=K, hidden=H, intermediate=I, gated=True, activation="situ", swiglu_limit=0.0, use_pdl=True,
        )
        progs = compile_bvt33_programs(rt.program_spec, max_m, 0)
        rt.install_compiled_programs(progs, max_m, None)
        sc = torch.empty(bvt33_capacity_scratch_nbytes(rt.program_spec, max_m), dtype=torch.uint8, device=dev)
        return rt, sc

    k_rt4, k_sc4 = _make_kimi_rt("e4m3")
    k_rt5, k_sc5 = _make_kimi_rt("int8")
    all_res["kimi31_tp8_situ_250bpw"] = bench_pair(
        k_rt4, k_rt5, k_sc4, k_sc5, flush_buf,
        E=896, H=3584, I=384, K=16, ms=ms_full, device=dev,
        label="Kimi-K3.1-Pro TP=8 Geometry (E=896, H=3584, I=384, topk=16, SiTU, HYB-INT8 vs HYB-E4M3)",
    )

    out_p = Path("/data/bvt5_research/bench_hyb_int8_vs_e4m3_full_sweep.json")
    out_p.write_text(json.dumps(all_res, indent=2) + "\n")
    print(f"\nSAVED -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
