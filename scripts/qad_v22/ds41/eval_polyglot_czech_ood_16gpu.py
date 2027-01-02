#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""16-GPU Exact FP64 Polyglot Code (Rust/Java/C++/Go/TS/Python/Zig/CUDA) + Czech OOD Evaluator.

Runs BOTH the exact native MXFP4 DS-4.1 teacher AND the BVT student (Step-0 PTQ or post-QAD)
side-by-side across 16 GPUs (EP=16) in ~20 seconds with exact 129,280-vocab FP64 precision:
  - KL_fwd, KL_rev, SymDR_3 (max(KL_fwd, KL_rev)), TV, Top-1 agreement, FlipRegret, ReQAT q<0.80
  - Macro & per-bucket breakdown across every programming language AND Czech!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

for p in (
    str(Path(__file__).resolve().parent),
    os.environ.get("DS41_TRELLIS_DIR", ""),
    "/data/bvt41_ds41_252bpw/scripts",
    "/data/bvt4_ds41_245bpw/scripts",
    "/data/trellismx-1214-250bpw-v8-onpolicy/src",
    "/data/prq3-moe-qad/src",
    "/data/ssd2/prq3-moe-qad/src",
):
    if p and Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

import bvt41_hyb_autograd_rooftop as _rooftop_moe
from bvt4_codec import K32_PERM_LIST
from capture_ds41_v41_calib_16gpu import MXFP4_LUT_16, NativeTeacherMxfp4ExpertStore
from diag_kld_breakdown_16gpu import tokenwise_kld_entropy_fp64
from ds41_trellis.ds41_model import DEFAULT_SNAPSHOT, _ShardLoader
from train_bvt41_dp2_ep16_qadv22 import DS41RooftopFullModel


def _summarize_bucket(arrs: list[tuple[np.ndarray, ...]]) -> dict[str, Any]:
    kl = np.concatenate([a[0] for a in arrs])
    klr = np.concatenate([a[1] for a in arrs])
    tv = np.concatenate([a[2] for a in arrs])
    t1 = np.concatenate([a[3] for a in arrs])
    ent = np.concatenate([a[4] for a in arrs])
    pmax = np.concatenate([a[5] for a in arrs])
    qat = np.concatenate([a[6] for a in arrs])
    fr = np.concatenate([a[7] for a in arrs])
    hi95 = (pmax >= 0.95) & (t1 > 0.5)
    leak80 = hi95 & (qat < 0.80)
    m_kl = float(kl.mean())
    m_klr = float(klr.mean())
    return {
        "n_tokens": int(kl.size),
        "kl_fwd": round(m_kl, 6),
        "kl_rev": round(m_klr, 6),
        "sym_kl": round(0.5 * (m_kl + m_klr), 6),
        "symdr3_t1": round(max(m_kl, m_klr), 6),
        "tv": round(float(tv.mean()), 6),
        "top1_pct": round(100.0 * float(t1.mean()), 3),
        "flip_regret": round(float(fr.mean()), 6),
        "dag_kl": round(m_kl + float(fr.mean()), 6),
        "reqat_p95_n": int(hi95.sum()),
        "reqat_leak80_n": int(leak80.sum()),
        "reqat_leak80_pct": round(100.0 * int(leak80.sum()) / max(int(hi95.sum()), 1), 3),
        "entropy_mean": round(float(ent.mean()), 4),
    }


SNAP_1214 = Path(os.environ.get("DS41_SNAPSHOT_DIR", str(DEFAULT_SNAPSHOT)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ood-pt", type=Path, default=Path("/data/bvt41_ds41_252bpw/calib_v12/eval_polyglot_code_czech_ood.pt"))
    ap.add_argument("--sidecar-dir", type=Path, required=True)
    ap.add_argument("--qad-stage0", type=str, default="")
    ap.add_argument("--qad-stage1", type=str, default="")
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--snapshot-dir", type=Path, default=SNAP_1214)
    args = ap.parse_args()

    _rooftop_moe.PACKED_CODES_MODE = True
    _rooftop_moe.FP8_FWD_Y_A2A = False
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 16
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.new_group(list(range(world)))

    t0 = time.perf_counter()
    pack = torch.load(args.ood_pt, map_location="cpu", weights_only=False)
    all_ids = pack["input_ids"]
    all_lens = pack["real_token_lengths"]
    all_doms = list(pack["domains"])
    all_langs = list(pack["languages"])
    all_plangs = list(pack["programming_languages"])
    N = int(all_ids.shape[0])

    model = DS41RooftopFullModel(
        args.snapshot_dir, args.sidecar_dir, dev, rank, world, 0, 1, ep_group, None,
        max_seq_len=int(all_ids.shape[1]), alloc_act_cache=False, freeze_engram=True,
    )
    head_w_ref_f32 = model.head_w.float().clone()
    cfg_json = json.loads((args.snapshot_dir / "config.json").read_text())
    true_vocab_size = int(cfg_json.get("vocab_size", head_w_ref_f32.shape[0]))

    # Keep student stores & build native MXFP4 teacher stores BEFORE any QAD overlay!
    student_stores = [layer.expert_store for layer in model.layers]
    k32_perm_t = torch.tensor(K32_PERM_LIST, dtype=torch.long, device=dev)
    mxfp4_lut = MXFP4_LUT_16.to(dev)
    loader = _ShardLoader(args.snapshot_dir)
    n_local = model.cfg.n_routed_experts // world
    e0 = rank * n_local
    teacher_stores = [
        NativeTeacherMxfp4ExpertStore(lid, e0, n_local, loader, dev, k32_perm_t, mxfp4_lut)
        for lid in range(40)
    ]

    n_batches = (N + world - 1) // world
    ref_logits_by_batch: list[torch.Tensor | None] = [None] * n_batches

    # Pass 1: Exact unmodified native MXFP4 teacher forward (before any QAD overlay!)
    for lid, layer in enumerate(model.layers):
        layer.expert_store = teacher_stores[lid]
    with torch.inference_mode():
        for b_idx in range(n_batches):
            seq_idx = b_idx * world + rank
            is_real = seq_idx < N
            use_idx = seq_idx if is_real else 0
            rlen = int(all_lens[use_idx].item())
            ids_1 = all_ids[use_idx : use_idx + 1, :rlen].contiguous()
            h_ref = model._forward_full_inference(ids_1)
            if is_real:
                ref_logits_by_batch[b_idx] = F.linear(h_ref[0, :-1].float(), head_w_ref_f32).cpu()
            del h_ref
    del teacher_stores, head_w_ref_f32
    torch.cuda.empty_cache()

    # Restore student stores & overlay QAD checkpoint if provided
    for lid, layer in enumerate(model.layers):
        layer.expert_store = student_stores[lid]
    if args.qad_stage0:
        assert args.qad_stage1, "--qad-stage1 required when --qad-stage0 is set"
        model.init_from_qad_ckpt(Path(args.qad_stage0), Path(args.qad_stage1), load_experts=True)
    head_w_stu_f32 = model.head_w.float()

    # Pass 2: Student forward + exact 129K-vocab FP64 metrics
    per_seq_results: list[tuple[int, str, str, str, tuple[np.ndarray, ...]]] = []
    with torch.inference_mode():
        for b_idx in range(n_batches):
            seq_idx = b_idx * world + rank
            is_real = seq_idx < N
            use_idx = seq_idx if is_real else 0
            rlen = int(all_lens[use_idx].item())
            ids_1 = all_ids[use_idx : use_idx + 1, :rlen].contiguous()
            h_stu = model._forward_full_inference(ids_1)
            if is_real:
                lg_stu = F.linear(h_stu[0, :-1].float(), head_w_stu_f32)
                lg_ref = ref_logits_by_batch[b_idx].to(dev)
                ref_logits_by_batch[b_idx] = None
                arr = tokenwise_kld_entropy_fp64(lg_ref, lg_stu, true_vocab_size=true_vocab_size)
                per_seq_results.append((seq_idx, all_doms[seq_idx], all_langs[seq_idx], all_plangs[seq_idx], arr))
                del lg_stu, lg_ref
            del h_stu

    gathered: list[Any] = [None] * world
    dist.gather_object(per_seq_results, gathered if rank == 0 else None, dst=0, group=ep_group)

    if rank == 0:
        flat = [item for sub in gathered for item in sub]
        by_bucket: dict[str, list[tuple[np.ndarray, ...]]] = defaultdict(list)
        all_code: list[tuple[np.ndarray, ...]] = []
        all_czech: list[tuple[np.ndarray, ...]] = []
        all_items: list[tuple[np.ndarray, ...]] = []
        for _, dom, lang, plang, arr in flat:
            all_items.append(arr)
            if dom == "code" and plang != "none":
                by_bucket[f"code:{plang}"].append(arr)
                all_code.append(arr)
            elif lang == "czech":
                by_bucket["human:czech"].append(arr)
                all_czech.append(arr)
            else:
                by_bucket[f"{dom}:{lang}"].append(arr)

        out = {
            "label": args.label,
            "sidecar_dir": str(args.sidecar_dir),
            "ood_pt": str(args.ood_pt),
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "overall": _summarize_bucket(all_items),
            "polyglot_code_all": _summarize_bucket(all_code) if all_code else {},
            "czech_ood": _summarize_bucket(all_czech) if all_czech else {},
            "by_bucket": {k: _summarize_bucket(v) for k, v in sorted(by_bucket.items())},
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2) + "\n")
        print(
            f"[Polyglot+Czech OOD {args.label} in {out['elapsed_s']}s] "
            f"ALL KL_fwd={out['overall']['kl_fwd']:.5f} KL_rev={out['overall']['kl_rev']:.5f} Top1={out['overall']['top1_pct']:.2f}% | "
            f"CODE KL_fwd={out['polyglot_code_all'].get('kl_fwd', 0):.5f} | "
            f"CZECH KL_fwd={out['czech_ood'].get('kl_fwd', 0):.5f} Top1={out['czech_ood'].get('top1_pct', 0):.2f}%",
            flush=True,
        )
        for k, v in out["by_bucket"].items():
            print(f"  {k:18s}: tok={v['n_tokens']:6d} KL_fwd={v['kl_fwd']:.5f} KL_rev={v['kl_rev']:.5f} TV={v['tv']:.5f} Top1={v['top1_pct']:.2f}%", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
