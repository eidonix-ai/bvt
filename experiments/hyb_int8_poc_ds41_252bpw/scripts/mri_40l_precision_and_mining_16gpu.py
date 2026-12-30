#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""16-GPU Full 40-Layer DS-4.1 Precision & Hard-Window Mining MRI (Runs on frank2 GPUs 0..15).

Measures on REAL 40-layer DS-4.1 (RunB_252_e2e Step-0 PTQ):
  1. Exact 40-layer FP64 KLD (`16x2K`, `8x8K`, `16xOOD`, `ALL_ASSISTANT`, `ASST_VIS`, `ReQAT leaks`) under:
     - `baseline_serving` : exact Blackwell serving (FP4 compress_kv + FP4 indexer + MXFP8 kv_win + MXFP8 MoE act)
     - `no_fp4_comp_kv`   : BF16 compress_kv (measures exact cost of FP4 KV compression!)
     - `no_fp4_indexer`   : BF16 index_k & q_idx (measures exact cost of FP4 sparse indexer!)
     - `no_mxfp8_kvwin`   : BF16 kv_win (measures exact cost of MXFP8 sliding window KV!)
     - `int8_moe_act`     : Per-token INT8 MoE activations (41.1 dB vs 31.5 dB MXFP8 — ZERO weight change!)
     - `bf16_moe_act`     : Pure BF16 MoE activations (exact upper bound of eliminating MoE activation quant!)
     - `all_bf16_kv_int8` : BF16 compress_kv + BF16 indexer + INT8 MoE act combined!
  2. Active Hard-Failure Mining Concentration across 128 BOS-clean sequences (524K tokens) from
     `teacher_idx_268m_onpolicy`: measures what % of ALL Assistant KL & FlipRegret lives in top 10/20/30% windows!
"""
from __future__ import annotations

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

for extra_p in (
    "/data/bvt5_research",
    "/data/bvt4_ds41_245bpw/scripts",
    "/root/vllm/ds41-trellis-tp2",
    "/data/trellismx-1214-250bpw-v8-onpolicy/src",
    "/data/prq3-moe-qad/src",
    "/data/ssd2/prq3-moe-qad/src",
):
    if Path(extra_p).is_dir() and extra_p not in sys.path:
        sys.path.insert(0, extra_p)

import bvt4_hyb_autograd_rooftop as _rmoe
import train_bvt4_dp2_ep16_rooftop_v2 as _tv2
from bvt4_codec import apply_k32_perm, fwht128_torch
from ds41_trellis.ds41_model import DEFAULT_SNAPSHOT
from train_bvt4_dp2_ep16_rooftop_v2 import DS41RooftopFullModel, TOK_BOS, classify_target_roles_fast, tokenwise_audit_fp64

# Precision control flags toggled cleanly per arm
CFG_FLAGS = {
    "no_fp4_comp_kv": False,
    "no_fp4_indexer": False,
    "no_mxfp8_kvwin": False,
    "moe_act_mode": "mxfp8",  # "mxfp8" | "int8" | "bf16"
}

_ORIG_FP4_QDQ = _tv2.fp4_act_quant_qdq
_ORIG_ACT_QDQ = _tv2.act_quant_qdq
_ORIG_MOE_FWD = _tv2._stage_bvt4_moe_forward_only


def _patched_fp4_qdq(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    if block_size == 16 and CFG_FLAGS["no_fp4_comp_kv"]:
        return x
    if block_size == 32 and CFG_FLAGS["no_fp4_indexer"]:
        return x
    return _ORIG_FP4_QDQ(x, block_size=block_size, inplace=inplace, scale_dtype=scale_dtype)


def _patched_act_qdq(x, block_size=32, inplace=False):
    # kv_win has shape [B, S, 512] (3D), whereas o has shape [B, S, 8, 512] (4D)
    if CFG_FLAGS["no_mxfp8_kvwin"] and x.ndim == 3:
        return x
    return _ORIG_ACT_QDQ(x, block_size=block_size, inplace=inplace)


def _int8_per_token_qdq_bf16(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    sc = amax / 127.0
    return ((xf / sc).round().clamp(-127.0, 127.0) * sc).to(torch.bfloat16)


@torch.no_grad()
def _patched_moe_fwd(x_flat, indices, route_weights, store, stage_group, ep_world, next_store, prefetch_stream, return_x_packed=False):
    mode = CFG_FLAGS["moe_act_mode"]
    if mode == "mxfp8":
        return _ORIG_MOE_FWD(x_flat, indices, route_weights, store, stage_group, ep_world, next_store, prefetch_stream, return_x_packed=return_x_packed)
    T, H = x_flat.shape
    n_local = store.n_local
    n_experts = n_local * ep_world
    send_perm, tok_of_send_perm, send_splits, recv_splits, recv_perm, offs, _ = _rmoe._ep_exchange_routing(
        indices, n_experts, n_local, stage_group, ep_world
    )
    flat_w = route_weights.reshape(-1).float()
    w_recv = _rmoe._a2a_dispatch(flat_w[send_perm], recv_splits, send_splits, stage_group, ep_world)
    w_sorted = w_recv[recv_perm].contiguous()

    # Rotate x_flat -> H128 -> K32_PERM, then quantize as INT8 per-token OR keep exact BF16!
    x_rot = apply_k32_perm(fwht128_torch(x_flat), inverse=False)
    x_q = _int8_per_token_qdq_bf16(x_rot) if mode == "int8" else x_rot.to(torch.bfloat16)
    x_recv = _rmoe._a2a_dispatch(x_q[tok_of_send_perm], recv_splits, send_splits, stage_group, ep_world)
    x_sorted = x_recv[recv_perm].contiguous()

    W13_hat = store.dequant_w13_bf16()
    pgu = _rmoe._safe_grouped_mm_fwd(x_sorted, W13_hat, offs)
    del W13_hat, x_sorted, x_recv

    # SwiGLU cap10 + H128 + K32_PERM -> INT8 per-token (per TP2 half, matching serving!) OR pure BF16!
    # Note: W13_hat / pgu is laid out as [gate_full (I_FULL), up_full (I_FULL)]!
    I_FULL = pgu.shape[1] // 2
    I_LOC = I_FULL // 2
    g_all = pgu[:, :I_FULL].float().clamp(max=10.0)
    u_all = pgu[:, I_FULL:].float().clamp(-10.0, 10.0)
    mid_rot = apply_k32_perm(fwht128_torch(F.silu(g_all) * u_all), inverse=False)
    if mode == "int8":
        m0 = _int8_per_token_qdq_bf16(mid_rot[:, :I_LOC])
        m1 = _int8_per_token_qdq_bf16(mid_rot[:, I_LOC:])
        mid_q = torch.cat([m0, m1], dim=-1).contiguous()
        del m0, m1
    else:
        mid_q = mid_rot.to(torch.bfloat16).contiguous()
    del pgu, g_all, u_all, mid_rot

    Wd_hat = store.dequant_w2_bf16()
    y_sorted = _rmoe._safe_grouped_mm_fwd(mid_q, Wd_hat, offs)
    del Wd_hat, mid_q

    y_weighted = (y_sorted.float() * w_sorted[:, None]).to(torch.bfloat16)
    y_recv = torch.empty_like(y_weighted)
    y_recv[recv_perm] = y_weighted
    y_back = _rmoe._a2a_dispatch(y_recv, send_splits, recv_splits, stage_group, ep_world)
    y_out = torch.zeros((T, H), dtype=torch.float32, device=x_flat.device)
    y_out.index_add_(0, tok_of_send_perm, y_back.float())
    return y_out.to(torch.bfloat16), (), None


_tv2.fp4_act_quant_qdq = _patched_fp4_qdq
_tv2.act_quant_qdq = _patched_act_qdq
_tv2._stage_bvt4_moe_forward_only = _patched_moe_fwd


def main():
    _rmoe.PACKED_CODES_MODE = True
    _rmoe.FP8_FWD_Y_A2A = False
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 16
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.new_group(list(range(world)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    snap = Path("/root/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522")
    sidecar_dir = Path("/data/bvt4_ds41_245bpw/runB_252_e2e/sidecars_tp2")
    b200_dir = Path("/data/trellismx-1214-250bpw-v8-onpolicy/eval/ref_1214_clean")
    ood_dir = Path("/data/trellismx-1214-250bpw-v8-onpolicy/eval/ood_val_16_clean")

    model = DS41RooftopFullModel(snap, sidecar_dir, dev, rank, 16, 0, 1, ep_group, None, alloc_act_cache=False)
    for l in model.layers:
        l.expert_store.quantize_scales_fp16_()
    dist.barrier()

    arms = [
        ("baseline_serving",   dict(no_fp4_comp_kv=False, no_fp4_indexer=False, no_mxfp8_kvwin=False, moe_act_mode="mxfp8")),
        ("no_fp4_comp_kv",     dict(no_fp4_comp_kv=True,  no_fp4_indexer=False, no_mxfp8_kvwin=False, moe_act_mode="mxfp8")),
        ("no_fp4_indexer",     dict(no_fp4_comp_kv=False, no_fp4_indexer=True,  no_mxfp8_kvwin=False, moe_act_mode="mxfp8")),
        ("no_mxfp8_kvwin",     dict(no_fp4_comp_kv=False, no_fp4_indexer=False, no_mxfp8_kvwin=True,  moe_act_mode="mxfp8")),
        ("int8_moe_act",       dict(no_fp4_comp_kv=False, no_fp4_indexer=False, no_mxfp8_kvwin=False, moe_act_mode="int8")),
        ("bf16_moe_act",       dict(no_fp4_comp_kv=False, no_fp4_indexer=False, no_mxfp8_kvwin=False, moe_act_mode="bf16")),
        ("bf16_kv_idx_int8",   dict(no_fp4_comp_kv=True,  no_fp4_indexer=True,  no_mxfp8_kvwin=False, moe_act_mode="int8")),
    ]

    results = {}
    for name, fl in arms:
        CFG_FLAGS.update(fl)
        t0 = time.perf_counter()
        ev = model.eval_16x2k_8x8k_dp2(b200_dir, ood_dir)
        results[name] = ev
        if rank == 0:
            print(
                f"[40L-MRI {name:18s}] 2K={ev['2k_b200']:.5f} | 8K={ev['8k_b200']:.5f} | "
                f"ASST={ev['asst_kl']:.5f} (DAG={ev['asst_dag']:.5f} rev={ev['asst_rev']:.5f} T1={ev['asst_top1']:.2f}% lk={ev['asst_leaks']} VIS={ev['asst_vis_kl']:.5f}) | "
                f"OOD={ev['ood_kl']:.5f} (DAG={ev['ood_dag']:.5f} p64+={ev['ood_p64_kl']:.5f} lk={ev['ood_leaks']}) ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    # Part 2: Active Hard-Failure Mining concentration on 128 BOS-clean sequences (524K tokens!)
    CFG_FLAGS.update(arms[0][1])
    t_dir = Path("/data/trellismx-1214-250bpw-v8-onpolicy/teacher_idx_268m_onpolicy")
    h_dir = Path("/data/trellismx-1214-250bpw-v8-onpolicy/teacher_hfinal_268m_onpolicy")
    bos_sids = []
    if rank == 0:
        for sid in range(32768):
            pt_p = t_dir / f"short_{sid:05d}.pt"
            if not pt_p.is_file():
                continue
            ids = torch.load(pt_p, map_location="cpu", weights_only=True)["input_ids"]
            if int(ids[0].item()) == TOK_BOS:
                roles = classify_target_roles_fast(ids.numpy())
                if int(((roles == 3) | (roles == 4)).sum()) >= 256:  # BOS-clean chat sequences with >= 256 assistant tokens
                    bos_sids.append(sid)
                    if len(bos_sids) >= 128:
                        break
    sid_t = torch.tensor(bos_sids if rank == 0 else [0] * 128, dtype=torch.int64, device=dev)
    dist.broadcast(sid_t, src=0, group=ep_group)
    bos_sids = sid_t.cpu().tolist()

    head_w_f32 = model.head_w.float()
    seq_stats = []
    with torch.inference_mode():
        for b in range(8):  # 8 x 16 = 128 seqs!
            sid = bos_sids[b * 16 + rank]
            ids = torch.load(t_dir / f"short_{sid:05d}.pt", map_location="cpu", weights_only=True)["input_ids"]
            S = int(ids.shape[0])
            raw = np.fromfile(str(h_dir / f"short_{sid:05d}.bf16"), dtype=np.uint16)
            ht = torch.from_numpy(raw).view(torch.bfloat16).reshape(S - 1, model.cfg.dim).to(dev)
            hs = model._forward_full_inference(ids.unsqueeze(0))[0, :-1]
            roles = torch.from_numpy(classify_target_roles_fast(ids.numpy())).to(dev)
            ma = (roles == 3) | (roles == 4)
            n_a = int(ma.sum().item())
            kl_a_sum = fr_a_sum = lk_a_sum = 0.0
            for s0 in range(0, S - 1, 256):
                s1 = min(s0 + 256, S - 1)
                m_c = ma[s0:s1]
                if not bool(m_c.any()):
                    continue
                lt = F.linear(ht[s0:s1][m_c].float(), head_w_f32)
                ls = F.linear(hs[s0:s1][m_c].float(), head_w_f32)
                kl_c, _, _, _, fr_c, lk_c = tokenwise_audit_fp64(lt, ls, chunk=256)
                kl_a_sum += float(kl_c.sum())
                fr_a_sum += float(fr_c.sum())
                lk_a_sum += float(lk_c.sum())
            seq_stats.append((sid, n_a, kl_a_sum, fr_a_sum, lk_a_sum))

    gathered = [None] * 16 if rank == 0 else None
    dist.gather_object(seq_stats, gathered, dst=0, group=ep_group)
    if rank == 0:
        flat = [x for sub in gathered for x in sub]
        # Sort by mean Assistant DAG-KL per sequence descending!
        flat.sort(key=lambda r: (r[2] + r[3]) / max(r[1], 1), reverse=True)
        tot_kl = sum(r[2] for r in flat)
        tot_dag = sum(r[2] + r[3] for r in flat)
        tot_lk = sum(r[4] for r in flat)
        tot_na = sum(r[1] for r in flat)
        mining = {"n_seqs": len(flat), "total_asst_tokens": tot_na, "mean_asst_kl": tot_kl / tot_na, "mean_asst_dag": tot_dag / tot_na, "total_leaks": int(tot_lk)}
        for pct in (10, 20, 30, 50):
            k = max(1, int(round(len(flat) * pct / 100.0)))
            kl_k = sum(r[2] for r in flat[:k])
            dag_k = sum(r[2] + r[3] for r in flat[:k])
            lk_k = sum(r[4] for r in flat[:k])
            na_k = sum(r[1] for r in flat[:k])
            mining[f"top{pct}pct"] = {
                "tok_share_pct": round(100.0 * na_k / tot_na, 1),
                "kl_share_pct": round(100.0 * kl_k / max(tot_kl, 1e-12), 1),
                "dag_share_pct": round(100.0 * dag_k / max(tot_dag, 1e-12), 1),
                "leak_share_pct": round(100.0 * lk_k / max(tot_lk, 1.0), 1),
                "mean_asst_kl": round(kl_k / max(na_k, 1), 5),
            }
        print(f"\n[ACTIVE HARD-MINING MRI (128 BOS-clean chat seqs, {tot_na:,} ASST tok)]:\n" + json.dumps(mining, indent=2), flush=True)
        out_p = Path("/data/bvt5_research/mri_40l_precision_and_mining.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"precision_ablations": results, "hard_mining": mining}, indent=2) + "\n")
        print(f"[SAVED] -> {out_p}", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
