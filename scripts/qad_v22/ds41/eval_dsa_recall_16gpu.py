#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""16-GPU Exact 8-Layer DSA Top-512 Indexer Recall (pos > 1024) + Router Top-6 Jaccard Evaluator.

Matches Brandon's Tier-2 Section 4.3 diagnostic directly on `ref_1214_clean` 8x8K windows:
  - Runs unmodified native MXFP4 DS-4.1 teacher first -> captures exact reference `topk_idxs`
    at all 8 DSA index-source layers (`L2, L8, L14, L20, L24, L28, L32, L36`) and exact
    40-layer router Top-6 expert sets.
  - Runs student checkpoint (Step-0 PTQ or post-QAD) -> computes exact per-layer Top-512
    set-recall for `pos > 1024` and 40-layer mean Router Top-6 Jaccard!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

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
from ds41_trellis.ds41_model import DEFAULT_SNAPSHOT, _ShardLoader
from train_bvt41_dp2_ep16_qadv22 import DS41RooftopFullModel
from train_prq3_moe_qad import WINS_8K

SNAP_1214 = Path(os.environ.get("DS41_SNAPSHOT_DIR", str(DEFAULT_SNAPSHOT)))
DSA_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)


def _set_overlap_recall(ref_idx: torch.Tensor, stu_idx: torch.Tensor) -> tuple[float, int]:
    """Exact Top-K recall across valid (`>= 0`) positions for `[S_sel, K]` int32 tensors."""
    # Both ref_idx and stu_idx are sorted ascending per row; use vectorized broadcast equality in chunks
    # or fast numpy intersect per row (for ~7,167 positions x 512, vectorized torch searchsorted is <10ms!).
    r = ref_idx.to(torch.int32)
    s = stu_idx.to(torch.int32)
    # searchsorted requires sorted s (already sorted in DS41RooftopLayer)
    pos = torch.searchsorted(s, r).clamp_max(s.shape[-1] - 1)
    matched = (s.gather(-1, pos) == r) & (r >= 0)
    valid = r >= 0
    return float(matched.sum().item()), int(valid.sum().item())


def _router_jaccard(ref_r: torch.Tensor, stu_r: torch.Tensor) -> tuple[float, int]:
    """Exact Top-K Jaccard per token for `[T, K]` int64 tensors."""
    # [T, K, 1] == [T, 1, K] -> [T, K] matches
    inter = (ref_r.unsqueeze(-1) == stu_r.unsqueeze(-2)).any(dim=-1).sum(dim=-1).float()
    K = float(ref_r.shape[-1])
    union = 2.0 * K - inter
    jacc = inter / union.clamp_min(1.0)
    return float(jacc.sum().item()), int(jacc.numel())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidecar-dir", type=Path, required=True)
    ap.add_argument("--qad-stage0", type=str, default="")
    ap.add_argument("--qad-stage1", type=str, default="")
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--b200-dir", type=Path, default=Path("/data/trellismx-1214-250bpw-v8-onpolicy/eval/ref_1214_clean"))
    ap.add_argument("--snapshot-dir", type=Path, default=SNAP_1214)
    ap.add_argument("--min-pos", type=int, default=1024)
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
    model = DS41RooftopFullModel(
        args.snapshot_dir, args.sidecar_dir, dev, rank, world, 0, 1, ep_group, None,
        max_seq_len=8192, alloc_act_cache=False, freeze_engram=True,
    )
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

    win_id, _ = WINS_8K[rank % 8]
    p8k = str(args.b200_dir / "windows-8192" / f"eval-{win_id:03d}.safetensors")
    with safe_open(p8k, framework="pt", device="cpu") as f:
        ids8 = f.get_tensor("input_ids")

    @torch.no_grad()
    def capture_dsa_and_routes() -> tuple[dict[int, torch.Tensor], list[torch.Tensor]]:
        B, S = 1, int(ids8.shape[0])
        T = B * S
        engram_hashes_cpu = model.hasher.hash_ids(ids8.unsqueeze(0))
        h = F.embedding(ids8.unsqueeze(0).long(), model.embed_w_cpu).to(device=dev).unsqueeze(2).repeat(1, 1, model.cfg.hc_mult, 1)
        pre_mix = h.new_zeros(B, S, model.cfg.hc_mult, dtype=torch.float32)
        pre_mix[:, :, 0] = 1.0
        shared_state: dict[str, Any] = {}
        dsa_out: dict[int, torch.Tensor] = {}
        routes_out: list[torch.Tensor] = []

        for lid, layer in enumerate(model.layers):
            emb_gpu = layer.engram_table.lookup_to_device(engram_hashes_cpu[:, :, layer.engram_hash_idx, :], dev) if layer.engram_table is not None else None
            h_mid, _, x_moe_in, _ = layer._run_attn_block(
                h, pre_mix, emb_gpu, model.freqs_swa, model.freqs_comp, shared_state, is_backward_recompute=False,
            )
            if lid in DSA_LAYERS and rank < 8:
                dsa_out[lid] = shared_state["topk_idxs"][0, args.min_pos :].detach().cpu()
            x_flat = x_moe_in.reshape(T, model.cfg.dim)
            indices, route_w = layer.route_tokens(x_flat)
            if rank < 8:
                routes_out.append(indices.detach().cpu())
            y_routed, _, _ = _rooftop_moe._stage_bvt4_moe_forward_only(
                x_flat, indices, route_w, layer.expert_store, ep_group, world,
                None, None, return_x_packed=False,
            )
            h, pre_mix, _ = layer._run_shared_and_combine(h_mid, x_moe_in, y_routed.view(B, S, model.cfg.dim))
        return dsa_out, routes_out

    # Pass 1: Exact native MXFP4 teacher
    for lid in range(40):
        model.layers[lid].expert_store = teacher_stores[lid]
    ref_dsa, ref_routes = capture_dsa_and_routes()
    del teacher_stores
    torch.cuda.empty_cache()

    # Pass 2: Student (Step-0 PTQ or post-QAD)
    for lid in range(40):
        model.layers[lid].expert_store = student_stores[lid]
    if args.qad_stage0:
        assert args.qad_stage1, "--qad-stage1 required when --qad-stage0 is set"
        model.init_from_qad_ckpt(Path(args.qad_stage0), Path(args.qad_stage1), load_experts=True)
    stu_dsa, stu_routes = capture_dsa_and_routes()

    # Reduce exact sums across ranks 0..7
    dsa_hits = torch.zeros((len(DSA_LAYERS),), dtype=torch.float64, device=dev)
    dsa_tots = torch.zeros((len(DSA_LAYERS),), dtype=torch.float64, device=dev)
    jacc_sum = torch.zeros((40,), dtype=torch.float64, device=dev)
    jacc_cnt = torch.zeros((40,), dtype=torch.float64, device=dev)

    if rank < 8:
        for i, lid in enumerate(DSA_LAYERS):
            h_n, t_n = _set_overlap_recall(ref_dsa[lid].to(dev), stu_dsa[lid].to(dev))
            dsa_hits[i] = h_n
            dsa_tots[i] = t_n
        for lid in range(40):
            js, jc = _router_jaccard(ref_routes[lid].to(dev), stu_routes[lid].to(dev))
            jacc_sum[lid] = js
            jacc_cnt[lid] = jc

    dist.all_reduce(dsa_hits, op=dist.ReduceOp.SUM, group=ep_group)
    dist.all_reduce(dsa_tots, op=dist.ReduceOp.SUM, group=ep_group)
    dist.all_reduce(jacc_sum, op=dist.ReduceOp.SUM, group=ep_group)
    dist.all_reduce(jacc_cnt, op=dist.ReduceOp.SUM, group=ep_group)

    if rank == 0:
        per_dsa = {f"L{lid}": round(float(dsa_hits[i].item() / max(dsa_tots[i].item(), 1.0)), 5) for i, lid in enumerate(DSA_LAYERS)}
        mean_dsa = round(float(np.mean(list(per_dsa.values()))), 5)
        per_jacc = [round(float(jacc_sum[l].item() / max(jacc_cnt[l].item(), 1.0)), 5) for l in range(40)]
        mean_jacc = round(float(np.mean(per_jacc)), 5)
        out = {
            "label": args.label,
            "suite": "ref_1214_8x8K",
            "min_pos": args.min_pos,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "dsa_top512_recall_mean": mean_dsa,
            "dsa_top512_recall_by_layer": per_dsa,
            "router_top6_jaccard_mean": mean_jacc,
            "router_top6_jaccard_by_layer": per_jacc,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2) + "\n")
        print(
            f"[DSA+Router {args.label} in {out['elapsed_s']}s] 8L DSA mean={mean_dsa:.4f} | "
            + " ".join(f"{k}:{v:.4f}" for k, v in per_dsa.items())
            + f" | Router Top-6 Jaccard={mean_jacc:.4f}",
            flush=True,
        )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
