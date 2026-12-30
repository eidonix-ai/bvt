#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify End-to-End FLARE TP=2 Serving Parity on a packed standalone BVT HYB-INT8 (PoC) checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

for _p in (
    "/data/bvt5_research/flare_stack_bvt5/flare-recipes",
    "/data/bvt5_research/flare_stack_bvt5/flashinfer/flashinfer/experimental",
    "/data/bvt5_research/flare_stack_bvt5/flashinfer",
    "/data/kimi31_rooftop/hyperflare-inference-stock",
    "/data/bvt5_research",
    "/data/bvt4_ds41_245bpw/scripts",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from b12x.moe._shared.p8.bvt33.runtime import bvt33_capacity_scratch_nbytes, compile_bvt33_programs
from b12x.moe.fused_moe.trellismx_p8 import trellismx_p8_attachment
from hyperflare_recipes.components.bvt_moe import (
    detect_bvt_checkpoint,
    estimate_bvt_rank_bytes,
    load_bvt_pair8k_layer,
)
from bench_bvt5_hyb_int8_silicon import ref_forward_bvt5_real_layer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-dir", type=Path, required=True)
    ap.add_argument("--layers", type=str, default="0,15,22,39")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    src = detect_bvt_checkpoint(args.release_dir, expected_layers=tuple(range(40)), world_size=2)
    assert src is not None
    r0_bytes = estimate_bvt_rank_bytes(src, rank=0)
    r1_bytes = estimate_bvt_rank_bytes(src, rank=1)
    print(
        f"[FLARE-PARITY] detect_bvt_checkpoint PASS: contract={src.codec_contract}, tp={src.tp_degree}, "
        f"layers={len(src.layers)}, lut_sha={src.lut_sha256[:16]}..., "
        f"rank0={r0_bytes/(1024**3):.3f} GiB, rank1={r1_bytes/(1024**3):.3f} GiB",
        flush=True,
    )

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    torch.manual_seed(2026)
    x = torch.randn((8, 5120), dtype=torch.bfloat16, device=dev) * 0.4
    ids = torch.randint(0, 384, (8, 6), dtype=torch.int32, device=dev)
    w = torch.softmax(torch.randn((8, 6), dtype=torch.float32, device=dev), dim=-1)

    report = {
        "release_dir": str(args.release_dir),
        "codec_contract": src.codec_contract,
        "tp_degree": src.tp_degree,
        "lut_sha256": src.lut_sha256,
        "rank0_gib": round(r0_bytes / (1024**3), 4),
        "rank1_gib": round(r1_bytes / (1024**3), 4),
        "layers": {},
    }

    compiled_bundle = None
    scratch = None
    for lid in layers:
        entry = src.require_shard(lid, 0)
        shard_path = src.root_dir / entry.file
        tensors = {}
        with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
            for rk, hfk in entry.key_mapping.items():
                tensors[rk] = fh.get_tensor(hfk)
        meta = src.resolve_shard_meta(entry)
        meta_ref = {
            "rate_ids": ",".join(str(v) for v in meta["rate_ids"]),
            "rate_s_bits": ",".join(str(v) for v in meta["rate_s_bits"]),
        }
        ref = ref_forward_bvt5_real_layer(tensors, meta_ref, x, ids, w, dev)

        prepared = load_bvt_pair8k_layer(
            src,
            layer=lid,
            tp_rank=0,
            world_size=2,
            device=dev,
            num_experts=384,
            top_k=6,
            hidden_size=5120,
            local_intermediate_size=1152,
            global_intermediate_size=2304,
            default_swiglu_limit=10.0,
        )
        rt = trellismx_p8_attachment(prepared).require_live().runtime
        if compiled_bundle is None:
            compiled_bundle = compile_bvt33_programs(rt.program_spec, 64, 0)
            scratch = torch.empty(bvt33_capacity_scratch_nbytes(rt.program_spec, 64), dtype=torch.uint8, device=dev)
        rt.install_compiled_programs(compiled_bundle, 64, None)

        res_l = {}
        o_sk1 = torch.empty((8, 5120), dtype=torch.bfloat16, device=dev)
        o_sk4 = torch.empty((8, 5120), dtype=torch.bfloat16, device=dev)
        for name, kw in [
            ("R0_sk1", dict(force_regime=0, force_dec_split_k=1)),
            ("R0_sk4", dict(force_regime=0, force_dec_split_k=4)),
            ("R1_4W", dict(force_regime=1, force_m16_w1="4w")),
            ("R2_WS", dict(force_regime=2)),
        ]:
            out = o_sk1 if name == "R0_sk1" else (o_sk4 if name == "R0_sk4" else torch.empty((8, 5120), dtype=torch.bfloat16, device=dev))
            rt(x, w, ids, out, scratch=scratch, **kw)
            torch.cuda.synchronize()
            cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
            rel = (out.float() - ref.float()).norm().item() / ref.float().norm().clamp_min(1e-8).item()
            assert cos > 0.9999 and rel < 1.5e-2, f"L{lid:02d} {name} parity FAIL: cos={cos}, rel={rel}"
            res_l[name] = {"cos": round(cos, 6), "rel_l2": round(rel, 6)}

        sk_diff = (o_sk1.view(torch.int16) - o_sk4.view(torch.int16)).abs().max().item()
        assert sk_diff == 0, f"L{lid:02d} SplitK1 vs SplitK4 mismatch: max_ulp={sk_diff}"
        res_l["splitk_max_ulp_diff"] = int(sk_diff)
        report["layers"][f"L{lid:02d}"] = res_l
        print(
            f"  L{lid:02d}: R0_sk1 cos={res_l['R0_sk1']['cos']:.6f} | R1_4W cos={res_l['R1_4W']['cos']:.6f} | "
            f"R2_WS cos={res_l['R2_WS']['cos']:.6f} | SplitK1==SplitK4: {sk_diff} ULP (EXACT)",
            flush=True,
        )
        del prepared, rt, tensors, ref
        torch.cuda.empty_cache()

    if args.out_json:
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[FLARE-PARITY] Saved -> {args.out_json}", flush=True)
    print("[FLARE-PARITY] ALL GATES PASSED!", flush=True)


if __name__ == "__main__":
    main()
