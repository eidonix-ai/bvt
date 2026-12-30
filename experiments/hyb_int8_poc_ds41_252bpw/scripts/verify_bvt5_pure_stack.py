#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fast 3-Minute 16-GPU Verification of the CLEAN Stacked `BVT v5 PURE` Winners (64 experts, 25% held-out val)!"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

for p in ("/data/bvt5_research", "/data/bvt4_ds41_245bpw/scripts", "/data/bvt33_pair8k/ptq"):
    if p not in sys.path:
        sys.path.insert(0, p)

import bench_bvt5_part1_all_ideas as p1

PURE_ARMS = [
    "arm0_bvt4_base",
    "arm1_perm_hperrow1",
    "arm5c_hyb_int8_learned",
    "arm8a_bvt5_pure_canon",
    "arm8b_bvt5_pure_learned",
    "arm8c_bvt5_int8_qera_r16",
    "arm8d_bvt5_int8_pstripe",
]


def _run_shard(gpu_id: int, lid: int, shard_idx: int, out_dir: str):
    p1.ARMS_LIST = list(PURE_ARMS)
    p1.worker_fn(gpu_id, lid, shard_idx, 4, [2.00, 2.50], Path(out_dir))


def main():
    out_dir = Path("/data/bvt5_research/bvt5_pure_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("part1_L*.json"):
        old.unlink()
    mp.set_start_method("spawn", force=True)
    t0 = time.perf_counter()
    layers = [0, 15, 20, 38]
    procs = []
    for li, lid in enumerate(layers):
        for s in range(4):
            p = mp.Process(target=_run_shard, args=(li * 4 + s, lid, s, str(out_dir)))
            p.start()
            procs.append(p)
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"Worker failed rc={p.exitcode}"

    agg = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, []]))
    for f in sorted(out_dir.glob("part1_L*.json")):
        for r in json.loads(f.read_text()):
            st = agg[(f"{float(r['target_bpw']):.2f}", r["arm"])][int(r["layer"])]
            st[0] += float(r["serva_wnum"]); st[1] += float(r["serva_wden"])
            st[2] += float(r["bf16a_wnum"]); st[3] += float(r["bf16a_wden"])
            st[4].append(float(r["eff_bpw"]))

    def db(n, d): return 10.0 * math.log10(d / max(n, 1e-18))
    summary = {}
    for bpw_s in ("2.00", "2.50"):
        print(f"\n=== BVT v5 PURE CLEAN STACK VERIFICATION @ {bpw_s} BPW (64 EXPERTS, 25% HELD-OUT) ===", flush=True)
        base_m = float(np.mean([db(agg[(bpw_s, "arm0_bvt4_base")][l][0], agg[(bpw_s, "arm0_bvt4_base")][l][1]) for l in layers]))
        summary[bpw_s] = {}
        rows = []
        for a in PURE_ARMS:
            ls = {l: db(agg[(bpw_s, a)][l][0], agg[(bpw_s, a)][l][1]) for l in layers}
            lbf = {l: db(agg[(bpw_s, a)][l][2], agg[(bpw_s, a)][l][3]) for l in layers}
            ms, mb = float(np.mean(list(ls.values()))), float(np.mean(list(lbf.values())))
            eff = float(np.mean([x for l in layers for x in agg[(bpw_s, a)][l][4]]))
            rows.append((ms - base_m, a, eff, mb, ms, ls))
            summary[bpw_s][a] = {"eff_bpw": round(eff, 4), "bf16a_db": round(mb, 4), "serva_db": round(ms, 4), "delta_serv_db": round(ms - base_m, 4), "by_layer_serv": {str(k): round(v, 4) for k, v in ls.items()}}
        rows.sort(reverse=True)
        print(f"{'Arm':26s} | {'eff':6s} | {'BF16A':6s} | {'SERVA':6s} | {'dSERV':7s} | {'L00':6s} | {'L15':6s} | {'L20':6s} | {'L38':6s}")
        print("-" * 100)
        for dlt, a, eff, mb, ms, ls in rows:
            print(f"{a:26s} | {eff:6.4f} | {mb:6.3f} | {ms:6.3f} | {dlt:+7.3f} | {ls[0]:6.3f} | {ls[15]:6.3f} | {ls[20]:6.3f} | {ls[38]:6.3f}")
    (out_dir / "bvt5_pure_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nDONE in {time.perf_counter()-t0:.1f}s -> {out_dir / 'bvt5_pure_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
