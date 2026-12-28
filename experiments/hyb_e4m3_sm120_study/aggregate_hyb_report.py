#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Aggregate the 5-GPU parallel HYB-E4M3 study JSON outputs into one crisp summary JSON & markdown tables."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

DIR = Path(__file__).resolve().parent


def main():
    sm120 = json.loads((DIR / "results_sm120_bench.json").read_text())
    n01 = json.loads((DIR / "results_n01.json").read_text())["exp1_n01"]

    layer_files = [DIR / f"results_ds41_L{l}.json" for l in (0, 10, 30)]
    ds_layers = [json.loads(p.read_text())["exp2_ds41_real"] for p in layer_files if p.exists()]

    # Pool per-expert records across L0, L10, L30
    pool_single = {}
    pool_vernier = {}
    pool_beam = {}
    for d in ds_layers:
        for lkey, exps in d["layers"].items():
            for ekey, edata in exps.items():
                for rname, arms in edata["single"].items():
                    for aname, rec in arms.items():
                        pool_single.setdefault((rname, aname), []).append(rec)
                for vname, rec in edata["vernier"].items():
                    pool_vernier.setdefault(vname, []).append(rec)
                for bkey, rec in edata["beam"].items():
                    pool_beam.setdefault(bkey, []).append(rec)

    agg_single = {}
    for (rname, aname), recs in sorted(pool_single.items()):
        agg_single.setdefault(rname, {})[aname] = {
            "w1_hsqnr_db": round(float(np.mean([r["w1_hsqnr_db"] for r in recs])), 3),
            "w2_hsqnr_db": round(float(np.mean([r["w2_hsqnr_db"] for r in recs])), 3),
            "e2e_sqnr_db": round(float(np.mean([r["e2e_sqnr_db"] for r in recs])), 3),
            "enc_ms": round(float(np.mean([r["enc_ms"] for r in recs])), 1),
            "n_experts": len(recs),
        }

    agg_vernier = {}
    for vname, recs in sorted(pool_vernier.items()):
        agg_vernier[vname] = {
            "w1_hsqnr_db": round(float(np.mean([r["w1_hsqnr_db"] for r in recs])), 3),
            "w2_hsqnr_db": round(float(np.mean([r["w2_hsqnr_db"] for r in recs])), 3),
            "e2e_sqnr_db": round(float(np.mean([r["e2e_sqnr_db"] for r in recs])), 3),
            "enc_ms": round(float(np.mean([r["enc_ms"] for r in recs])), 1),
            "n_experts": len(recs),
        }

    agg_beam = {}
    for bkey, recs in sorted(pool_beam.items()):
        agg_beam[bkey] = {
            "w1_hsqnr_db": round(float(np.mean([r["w1_hsqnr_db"] for r in recs])), 3),
            "e2e_sqnr_db": round(float(np.mean([r["e2e_sqnr_db"] for r in recs])), 3),
            "enc_ms": round(float(np.mean([r["enc_ms"] for r in recs])), 1),
            "n_experts": len(recs),
        }

    master = {
        "gpu": sm120["gpu"],
        "exp1_n01": n01,
        "exp2_ds41_agg": {
            "single": agg_single,
            "vernier": agg_vernier,
            "beam": agg_beam,
        },
        "exp3_sm120": {
            "parity_count": len(sm120["parity"]),
            "max_coop_rel_err": max(v["coop_rel"] for v in sm120["parity"].values()),
            "max_gemv_rel_err": max(v["gemv_rel"] for v in sm120["parity"].values()),
            "ptxas_and_sass": sm120["ptxas_and_sass"],
            "benchmarks": sm120["benchmarks"],
        },
    }
    out_p = DIR / "MASTER_HYB_E4M3_VERIFICATION.json"
    out_p.write_text(json.dumps(master, indent=2))

    print("\n================ 1. LOCKED N(0,1) SINGLE-PLANE ================")
    for rname, arms in n01["single_plane"].items():
        print(f"  {rname}: " + " | ".join(f"{a}={v['sqnr_db']:.3f}dB({v['ms']:.0f}ms)" for a, v in arms.items()))

    print("\n================ 2. LOCKED N(0,1) BEAM-PRUNED WAVA (S=1024, 0 DECODER CHANGE) ================")
    for rname, bs in n01["beam_qad"].items():
        print(f"  {rname}: " + " | ".join(f"{k}={v['sqnr_db']:.3f}dB({v['delta_db']:+.3f}dB,{v['speedup']:.2f}x)" for k, v in bs.items()))

    print("\n================ 3. LOCKED N(0,1) 2-PLANE UE8M0 VERNIER ================")
    for vname, arms in n01["vernier"].items():
        print(f"  {vname}: " + " | ".join(f"{a}={v['sqnr_db']:.3f}dB({v['ms']:.0f}ms)" for a, v in arms.items()))

    print("\n================ 4. REAL DS41 (L0+L10+L30, 12 EXPERTS = 36 MATRICES) HELD-OUT LDLQ ================")
    for rname, arms in agg_single.items():
        print(f"  {rname}:")
        for aname, v in arms.items():
            print(f"    {aname:16s} | W1_H={v['w1_hsqnr_db']:6.3f}dB | W2_H={v['w2_hsqnr_db']:6.3f}dB | SwiGLU_E2E={v['e2e_sqnr_db']:6.3f}dB | enc={v['enc_ms']:6.0f}ms")

    print("\n================ 5. REAL DS41 SEQUENTIAL vs COUPLED PER-BLOCK VERNIER GPTQ ================")
    for vname, v in agg_vernier.items():
        print(f"  {vname:16s} | W1_H={v['w1_hsqnr_db']:6.3f}dB | W2_H={v['w2_hsqnr_db']:6.3f}dB | SwiGLU_E2E={v['e2e_sqnr_db']:6.3f}dB | enc={v['enc_ms']:6.0f}ms")

    print("\n================ 6. REAL DS41 BEAM-PRUNED WAVA (HYB-4K-D4, S=1024) ================")
    for bkey, v in agg_beam.items():
        print(f"  {bkey:14s} | W1_H={v['w1_hsqnr_db']:6.3f}dB | SwiGLU_E2E={v['e2e_sqnr_db']:6.3f}dB | enc={v['enc_ms']:6.0f}ms")

    print("\n================ 7. REAL SM120 SILICON BENCHMARK (FC1 4608x5120 & FC2 5120x2304) ================")
    for sname, entries in sm120["benchmarks"].items():
        print(f"  --- {sname} ---")
        for k, e in entries.items():
            if "M1_cold_us" in e:
                print(f"    {k:24s} | M1={e['M1_cold_us']:5.1f}us ({e['M1_cold_GBs']:6.1f}GB/s) | M128={e['M128_us']:5.1f}us | M1024={e['M1024_us']:5.1f}us ({e['M1024_TFLOPS']:5.1f}TF) | M4096={e['M4096_us']:6.1f}us ({e['M4096_TFLOPS']:5.1f}TF) | M8192={e['M8192_us']:6.1f}us ({e['M8192_TFLOPS']:5.1f}TF)")
            else:
                print(f"    {k:24s} | {e}")

    print(f"\nMaster JSON written -> {out_p}")


if __name__ == "__main__":
    main()
