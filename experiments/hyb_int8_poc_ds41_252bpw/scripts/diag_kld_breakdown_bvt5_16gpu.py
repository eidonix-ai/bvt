#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""16-GPU Exact FP64 Per-Token KLD Breakdown Diagnostic for BVT v4 DS-4.1 Checkpoints.

Computes exact per-token KLD, Top-1 agreement, teacher Shannon entropy H(p),
Prompt vs Assistant (System / User / Tool-Output / Assistant-Think / Assistant-Answer)
role breakdown, Low/Med/High entropy buckets, and Top-1/5/7/10/20% tail-error
concentration across:
  - ref_1214_clean 16x2K (32,752 positions)
  - ref_1214_clean 8x8K  (65,528 positions)
  - ood_val_16_clean 16x2K (32,752 positions — raw unanchored code/prose)
"""
from __future__ import annotations

import argparse
import json
import math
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
from safetensors.torch import load_file

for p in (
    "/data/bvt5_research",
    "/data/bvt4_ds41_245bpw/scripts",
    "/root/vllm/ds41-trellis-tp2",
    "/data/trellismx-1214-250bpw-v8-onpolicy/src",
    "/data/prq3-moe-qad/src",
    "/data/ssd2/prq3-moe-qad/src",
):
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

import bvt5_hyb_autograd_rooftop as _rooftop_moe
from train_bvt5_dp2_ep16_rooftop_v2 import DS41RooftopFullModel
from train_prq3_moe_qad import CUTS_2K, WINS_8K

# DS-4.1 special token IDs verified directly from tokenizer:
TOK_BOS = 0
TOK_EOS = 1
TOK_SYS = 128799
TOK_USER = 128803
TOK_ASST = 128804
TOK_TOOL_OUT_BEGIN = 128810
TOK_TOOL_OUT_END = 128811
TOK_THINK_BEGIN = 128821
TOK_THINK_END = 128822

# Role enum:
#   0 = prompt_system
#   1 = prompt_user
#   2 = prompt_tool_output
#   3 = assistant_think
#   4 = assistant_answer
#   5 = raw_unstructured (no chat tags seen)
ROLE_NAMES = {
    0: "prompt_system",
    1: "prompt_user",
    2: "prompt_tool_output",
    3: "assistant_think",
    4: "assistant_answer",
    5: "raw_unstructured",
}


def classify_target_roles(input_ids: list[int]) -> np.ndarray:
    """Classify each next-token prediction position `t` (`0 .. S-2`, predicting `input_ids[t+1]`) by role!

    Note: position `t` predicts token `t+1`. We assign the role of the predicted token `input_ids[t+1]`
    (updating role state on control markers before `t+1`, so predicting tokens INSIDE `<｜Assistant｜>...`
    is classified as assistant, while predicting tokens INSIDE `<｜User｜>...` / `<｜System｜>...` /
    `<｜tool▁outputs▁begin｜>...` is classified as prompt).
    """
    S = len(input_ids)
    has_chat = any(x in (TOK_SYS, TOK_USER, TOK_ASST) for x in input_ids)
    if not has_chat:
        return np.full((S - 1,), 5, dtype=np.int8)

    roles = np.zeros((S - 1,), dtype=np.int8)
    state = 0  # start in system/prompt
    in_tool_out = False
    in_think = False

    # Walk token position `pos = 0 .. S-1`; prediction index `t = pos - 1` predicts `input_ids[pos]`!
    for pos in range(S):
        tid = int(input_ids[pos])
        if tid == TOK_SYS:
            state = 0
            in_tool_out = False
            in_think = False
        elif tid == TOK_USER:
            state = 1
            in_tool_out = False
            in_think = False
        elif tid == TOK_TOOL_OUT_BEGIN:
            in_tool_out = True
        elif tid == TOK_TOOL_OUT_END:
            in_tool_out = False
        elif tid == TOK_ASST:
            state = 4
            in_tool_out = False
            in_think = False
        elif tid == TOK_THINK_BEGIN:
            if state in (3, 4):
                in_think = True
                state = 3
        elif tid == TOK_THINK_END:
            if state in (3, 4):
                in_think = False
                state = 4

        if pos >= 1:
            t = pos - 1
            if in_tool_out:
                roles[t] = 2
            elif state == 0:
                roles[t] = 0
            elif state == 1:
                roles[t] = 1
            elif in_think or state == 3:
                roles[t] = 3
            else:
                roles[t] = 4
    return roles


@torch.no_grad()
def tokenwise_kld_entropy_fp64(ref_lg: torch.Tensor, stu_lg: torch.Tensor, chunk: int = 256, true_vocab_size: int | None = None):
    """Returns per-token exact FP64 audit arrays:
    `(kl_fwd, kl_rev, tv, top1_bool, H_teacher_nats, pmax, q_at, flip_regret_tie_avg)`.
    Slices strictly to `[:true_vocab_size]` when provided to guard against padded `-inf` vocab slots.
    """
    if true_vocab_size is not None:
        ref_lg = ref_lg[:, :true_vocab_size]
        stu_lg = stu_lg[:, :true_vocab_size]
    N = ref_lg.shape[0]
    kl_out = torch.empty((N,), dtype=torch.float64, device=ref_lg.device)
    klr_out = torch.empty((N,), dtype=torch.float64, device=ref_lg.device)
    tv_out = torch.empty((N,), dtype=torch.float64, device=ref_lg.device)
    t1_out = torch.empty((N,), dtype=torch.float64, device=ref_lg.device)
    ent_out = torch.empty((N,), dtype=torch.float64, device=ref_lg.device)
    pmax_out = torch.empty((N,), dtype=torch.float64, device=ref_lg.device)
    qat_out = torch.empty((N,), dtype=torch.float64, device=ref_lg.device)
    freg_out = torch.empty((N,), dtype=torch.float64, device=ref_lg.device)
    for s0 in range(0, N, chunk):
        s1 = min(s0 + chunk, N)
        r = ref_lg[s0:s1].to(torch.float64)
        s = stu_lg[s0:s1].to(torch.float64)
        log_p = F.log_softmax(r, dim=-1)
        log_q = F.log_softmax(s, dim=-1)
        p = torch.exp(log_p)
        q = torch.exp(log_q)
        zero = torch.zeros_like(p)
        kl_out[s0:s1] = torch.where(p > 0.0, p * (log_p - log_q), zero).sum(dim=-1).clamp_min(0.0)
        klr_out[s0:s1] = torch.where(q > 0.0, q * (log_q - log_p), zero).sum(dim=-1).clamp_min(0.0)
        tv_out[s0:s1] = 0.5 * (p - q).abs().sum(dim=-1)
        ent_out[s0:s1] = (-torch.where(p > 0.0, p * log_p, zero).sum(dim=-1)).clamp_min(0.0)

        a_t = log_p.argmax(dim=-1)
        lp_at = log_p.max(dim=-1).values
        pmax_out[s0:s1] = torch.exp(lp_at)
        qat_out[s0:s1] = q.gather(-1, a_t.unsqueeze(-1)).squeeze(-1)

        # Exact tie-averaged flip regret & tie-aware top-1 agreement
        s_max = s.max(dim=-1, keepdim=True).values
        s_ties = (s == s_max)
        s_tie_cnt = s_ties.sum(dim=-1).to(torch.float64)
        lp_as_tie = torch.where(s_ties, log_p, zero).sum(dim=-1) / s_tie_cnt
        freg_out[s0:s1] = (lp_at - lp_as_tie).clamp_min(0.0)
        r_max = r.max(dim=-1, keepdim=True).values
        r_ties = (r == r_max)
        t1_out[s0:s1] = ((r_ties & s_ties).sum(dim=-1).to(torch.float64) / s_tie_cnt)
    assert torch.isfinite(kl_out).all() and torch.isfinite(klr_out).all() and torch.isfinite(tv_out).all() and torch.isfinite(freg_out).all(), (
        "Non-finite value detected in FP64 KLD/kl_rev/TV/flip_regret!"
    )
    return (
        kl_out.cpu().numpy(),
        klr_out.cpu().numpy(),
        tv_out.cpu().numpy(),
        t1_out.cpu().numpy(),
        ent_out.cpu().numpy(),
        pmax_out.cpu().numpy(),
        qat_out.cpu().numpy(),
        freg_out.cpu().numpy(),
    )


@torch.no_grad()
def load_qad_checkpoint_into_model(model: DS41RooftopFullModel, qad_stage0_ckpt: Path, qad_stage1_ckpt: Path, local_rank: int) -> None:
    """Overlay trained continuous QAD carriers, norms, Wave-2 params, and FP16 expert row_scales onto Step-0 model."""
    dev = model.device
    for s_idx, ckpt_dir, l0, l1 in ((0, qad_stage0_ckpt, 0, 20), (1, qad_stage1_ckpt, 20, 40)):
        # 1. Expert continuous row_scales
        for lid in range(l0, l1):
            p_exp = ckpt_dir / "trellismx_experts" / f"layer-{lid:03d}-rank-{local_rank:02d}.pt"
            rec = torch.load(p_exp, map_location="cpu", weights_only=False)
            model.layers[lid].expert_store.restore_local_packed(rec["bvt32_packed"])
            model.layers[lid].expert_store.quantize_scales_fp16_()

        # 2. Dense MXFP8 carriers + norms + mHC + Wave-2
        sf_path = ckpt_dir / f"stage{s_idx}_carriers_and_norms.safetensors"
        sd = load_file(str(sf_path), device="cpu")
        if s_idx == 1 and "norm.weight" in sd:
            model.norm_w.data.copy_(sd["norm.weight"].to(dev, dtype=torch.float32))
        for lid in range(l0, l1):
            layer = model.layers[lid]
            pfx = f"layers.{lid}"
            c_pairs = [
                ("attn.wq_a", layer.wq_a), ("attn.wq_b", layer.wq_b), ("attn.wkv", layer.wkv),
                ("attn.wo_a", layer.wo_a), ("attn.wo_b", layer.wo_b),
                ("ffn.shared_experts.w1", layer.shared_w1), ("ffn.shared_experts.w3", layer.shared_w3),
                ("ffn.shared_experts.w2", layer.shared_w2),
            ]
            if layer.engram_table is not None and f"{pfx}.engram.wkv.weight" in sd:
                c_pairs.append(("engram.wkv", layer.engram_wkv))
            for cname, carrier in c_pairs:
                wq = sd[f"{pfx}.{cname}.weight"].to(dev)
                ws = sd[f"{pfx}.{cname}.scale"].to(dev)
                # Dequantize full MXFP8 [N, K] -> load into w_master_shard & w_q_full!
                from fast_mxfp8_ops import mxfp8_dequant_carrier_triton
                w_bf16 = mxfp8_dequant_carrier_triton(wq, ws)
                n_loc = carrier.N_loc
                carrier.w_master_shard.data.copy_(w_bf16.narrow(0, local_rank * n_loc, n_loc).float())
                if carrier.w_q_full is not None:
                    carrier.w_q_full.copy_(w_bf16)
            for attr, key in [
                ("attn_norm_w", f"{pfx}.attn_norm.weight"),
                ("ffn_norm_w", f"{pfx}.ffn_norm.weight"),
                ("q_norm_w", f"{pfx}.attn.q_norm.weight"),
                ("kv_norm_w", f"{pfx}.attn.kv_norm.weight"),
                ("hc_attn_fn", f"{pfx}.hc_attn_fn"),
                ("hc_attn_base", f"{pfx}.hc_attn_base"),
                ("hc_attn_scale", f"{pfx}.hc_attn_scale"),
                ("hc_ffn_fn", f"{pfx}.hc_ffn_fn"),
                ("hc_ffn_base", f"{pfx}.hc_ffn_base"),
                ("hc_ffn_scale", f"{pfx}.hc_ffn_scale"),
                ("attn_sink", f"{pfx}.attn.attn_sink"),
            ]:
                if key in sd:
                    getattr(layer, attr).data.copy_(sd[key].to(dev, dtype=torch.float32))
            if f"{pfx}.ffn.gate.weight" in sd:
                layer.gate_w.data.copy_(sd[f"{pfx}.ffn.gate.weight"].to(dev, dtype=torch.float32))
            if layer.is_index_source and f"{pfx}.attn.indexer.wq_b.weight" in sd:
                iq = sd[f"{pfx}.attn.indexer.wq_b.weight"].to(dev)
                isc = sd[f"{pfx}.attn.indexer.wq_b.scale"].to(dev)
                N_i, K_i = iq.shape
                sc_f = isc.to(torch.float32) if isc.dtype == torch.float8_e8m0fnu else torch.exp2(isc.to(torch.float32) - 127.0)
                w_i = iq.to(torch.float32).view(N_i // 32, 32, K_i // 32, 32) * sc_f[:, None, :, None]
                layer.idx_wq_b.data.copy_(w_i.reshape(N_i, K_i))
            if layer.is_index_source and f"{pfx}.attn.indexer.weights_proj.weight" in sd:
                layer.idx_weights_proj.data.copy_(sd[f"{pfx}.attn.indexer.weights_proj.weight"].to(dev, dtype=torch.float32))
            if layer.engram_table is not None:
                if f"{pfx}.engram.q_weight" in sd:
                    layer.engram_q_w.data.copy_(sd[f"{pfx}.engram.q_weight"].to(dev, dtype=torch.float32))
                if f"{pfx}.engram.k_weight" in sd:
                    layer.engram_k_w.data.copy_(sd[f"{pfx}.engram.k_weight"].to(dev, dtype=torch.float32))
    model.refresh_all_carriers_and_scales()


def _seq_cluster_bootstrap_ci95(
    seq_tuples: list[tuple[int, float, float, float, float, float, float]],
    n_boot: int = 10000,
    seed: int = 42,
    strata: list[str] | None = None,
) -> dict[str, Any]:
    """Exact sequence-level (or length-stratified) cluster bootstrap 95% CI from
    per-sequence sum tuples `(n, kl_s, klr_s, tv_s, fr_s, h_s, hkl_s)`.
    """
    M = len(seq_tuples)
    if M < 2:
        return {"n_seqs": M, "n_boot": 0, "seed": seed, "bootstrap_type": "insufficient"}
    arr = np.asarray(seq_tuples, dtype=np.float64)  # [M, 7]
    rng = np.random.default_rng(seed)
    if strata is not None and len(set(strata)) > 1:
        uniq = sorted(set(strata))
        sums = np.zeros((n_boot, 7), dtype=np.float64)
        stratum_counts = {}
        for st in uniq:
            st_idx = np.array([i for i, s in enumerate(strata) if s == st], dtype=np.int64)
            stratum_counts[st] = int(st_idx.size)
            draws = st_idx[rng.integers(0, st_idx.size, size=(n_boot, st_idx.size))]
            sums += arr[draws].sum(axis=1)
        btype = "stratified_sequence_cluster"
    else:
        idx = rng.integers(0, M, size=(n_boot, M))
        sums = arr[idx].sum(axis=1)
        stratum_counts = {"single": M}
        btype = "sequence_cluster"
    n_s = np.maximum(sums[:, 0], 1e-12)
    kl_m = sums[:, 1] / n_s
    klr_m = sums[:, 2] / n_s
    tv_m = sums[:, 3] / n_s
    fr_m = sums[:, 4] / n_s
    ew_m = sums[:, 6] / np.maximum(sums[:, 5], 1e-12)
    dag_m = kl_m + fr_m
    jef_m = kl_m + klr_m

    def _ci(v: np.ndarray) -> list[float]:
        lo, hi = np.percentile(v, [2.5, 97.5])
        return [float(lo), float(hi)]

    return {
        "bootstrap_type": btype,
        "strata": stratum_counts,
        "n_seqs": M,
        "n_boot": n_boot,
        "seed": seed,
        "mean_kl": _ci(kl_m),
        "kl_rev": _ci(klr_m),
        "jeffreys": _ci(jef_m),
        "mean_tv": _ci(tv_m),
        "flip_regret": _ci(fr_m),
        "dag_kl": _ci(dag_m),
        "ew_kld": _ci(ew_m),
    }


def _pack_seq_tuples(
    seq_parts: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    role_filter: set[int] | None = None,
) -> tuple[list[str], list[str], list[tuple[int, float, float, float, float, float, float]]]:
    """Build compact per-sequence sum tuples `(n, kl_s, klr_s, tv_s, fr_s, h_s, hkl_s)` + stratum tags."""
    ids: list[str] = []
    strata: list[str] = []
    tups: list[tuple[int, float, float, float, float, float, float]] = []
    for sid, kl, klr, tv, _t1, ent, _pmax, _qat, freg, roles in seq_parts:
        if role_filter is not None:
            m = np.isin(roles, list(role_filter))
            n = int(m.sum())
            if n == 0:
                continue
            kl_v, klr_v, tv_v, fr_v, h_v = kl[m], klr[m], tv[m], freg[m], ent[m]
        else:
            n = int(kl.size)
            if n == 0:
                continue
            kl_v, klr_v, tv_v, fr_v, h_v = kl, klr, tv, freg, ent
        ids.append(sid)
        strata.append(sid.split("-")[0] if "-" in sid else "all")
        tups.append((
            n,
            float(kl_v.sum()),
            float(klr_v.sum()),
            float(tv_v.sum()),
            float(fr_v.sum()),
            float(h_v.sum()),
            float((h_v * kl_v).sum()),
        ))
    return ids, strata, tups


def summarize_suite(
    name: str,
    seq_parts: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    kl = np.concatenate([p[1] for p in seq_parts])
    klr = np.concatenate([p[2] for p in seq_parts])
    tv = np.concatenate([p[3] for p in seq_parts])
    top1 = np.concatenate([p[4] for p in seq_parts])
    ent = np.concatenate([p[5] for p in seq_parts])
    pmax = np.concatenate([p[6] for p in seq_parts])
    qat = np.concatenate([p[7] for p in seq_parts])
    freg = np.concatenate([p[8] for p in seq_parts])
    roles = np.concatenate([p[9] for p in seq_parts])

    N = int(kl.size)
    tot_kl = float(kl.sum())

    def _bucket(mask: np.ndarray) -> dict[str, Any]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {
                "n": 0, "tok_pct": 0.0, "mean_kl": 0.0, "kl_rev": 0.0, "jeffreys": 0.0,
                "mean_tv": 0.0, "kl_share_pct": 0.0, "top1_pct": 0.0, "mean_H_nats": 0.0,
                "p95_kl": 0.0, "p99_kl": 0.0, "max_kl": 0.0,
                "conf_p80_n": 0, "cat_flip_p80_pct": 0.0, "cat_kl05_p80_pct": 0.0,
                "conf_p95_n": 0,
                "reqat_leak_p95_q80_n": 0, "reqat_leak_p95_q80_pct": 0.0,
                "reqat_leak_p95_q90_n": 0, "reqat_leak_p95_q90_pct": 0.0,
                "ew_kld": 0.0, "flip_regret": 0.0, "dag_kl": 0.0,
            }
        km = kl[mask]
        krm = klr[mask]
        tvm = tv[mask]
        tm = top1[mask]
        em = ent[mask]
        pm = pmax[mask]
        qm = qat[mask]
        fm = freg[mask]
        k_s = float(km.sum())
        kr_s = float(krm.sum())
        mean_k = k_s / cnt
        mean_kr = kr_s / cnt
        mean_t = float(tvm.mean())
        h_sum = float(em.sum())
        ew_kld = float((em * km).sum() / max(h_sum, 1e-12))
        flip_reg = float(fm.mean())
        dag_kl = mean_k + flip_reg
        jeffreys = mean_k + mean_kr

        m80 = pm >= 0.80
        n80 = int(m80.sum())
        cat_flip = float((1.0 - tm[m80]).mean() * 100.0) if n80 > 0 else 0.0
        cat_kl05 = float((km[m80] > 0.5).mean() * 100.0) if n80 > 0 else 0.0

        # ReQAT non-flip tail-leak counters: p_max >= 0.95 & agree (top1 == 1) & q(a_t) < 0.80 / < 0.90
        m95 = pm >= 0.95
        n95 = int(m95.sum())
        agree = tm >= 0.999999
        leak80_n = int((m95 & agree & (qm < 0.80)).sum())
        leak90_n = int((m95 & agree & (qm < 0.90)).sum())
        leak80_pct = (100.0 * leak80_n / n95) if n95 > 0 else 0.0
        leak90_pct = (100.0 * leak90_n / n95) if n95 > 0 else 0.0

        return {
            "n": cnt,
            "tok_pct": 100.0 * cnt / N,
            "mean_kl": mean_k,
            "kl_rev": mean_kr,
            "jeffreys": jeffreys,
            "mean_tv": mean_t,
            "kl_share_pct": 100.0 * k_s / max(tot_kl, 1e-12),
            "top1_pct": float(tm.mean() * 100.0),
            "mean_H_nats": float(em.mean()),
            "p95_kl": float(np.percentile(km, 95.0)),
            "p99_kl": float(np.percentile(km, 99.0)),
            "max_kl": float(km.max()),
            "conf_p80_n": n80,
            "cat_flip_p80_pct": cat_flip,
            "cat_kl05_p80_pct": cat_kl05,
            "conf_p95_n": n95,
            "reqat_leak_p95_q80_n": leak80_n,
            "reqat_leak_p95_q80_pct": leak80_pct,
            "reqat_leak_p95_q90_n": leak90_n,
            "reqat_leak_p95_q90_pct": leak90_pct,
            "ew_kld": ew_kld,
            "flip_regret": flip_reg,
            "dag_kl": dag_kl,
        }

    # Role buckets (both fine-grained and canonical PROMPT / ASST_THINK / ASST_VIS / ALL_ASSISTANT)
    role_stats: dict[str, Any] = {}
    for rid, rname in ROLE_NAMES.items():
        m = roles == rid
        if int(m.sum()) > 0:
            role_stats[rname] = _bucket(m)
    m_prompt = (roles == 0) | (roles == 1) | (roles == 2)
    m_asst = (roles == 3) | (roles == 4)
    if int(m_prompt.sum()) > 0:
        b_prompt = _bucket(m_prompt)
        role_stats["ALL_PROMPT"] = b_prompt
        role_stats["PROMPT"] = b_prompt
    if int(m_asst.sum()) > 0:
        b_asst = _bucket(m_asst)
        role_stats["ALL_ASSISTANT"] = b_asst
        if "assistant_think" in role_stats:
            role_stats["ASST_THINK"] = role_stats["assistant_think"]
        if "assistant_answer" in role_stats:
            role_stats["ASST_VIS"] = role_stats["assistant_answer"]

    # Entropy buckets (teacher H(p) in nats; note 1 bit = 0.693 nats)
    ent_buckets = {
        "H < 0.25 (near-determ, p_max~0.95+)": _bucket(ent < 0.25),
        "0.25 <= H < 1.0 (low-entropy)": _bucket((ent >= 0.25) & (ent < 1.0)),
        "1.0 <= H < 2.0 (med-entropy)": _bucket((ent >= 1.0) & (ent < 2.0)),
        "H >= 2.0 (high-entropy)": _bucket(ent >= 2.0),
        "SPLIT_LOW (H < 1.0 nat)": _bucket(ent < 1.0),
        "SPLIT_HIGH (H >= 1.0 nat)": _bucket(ent >= 1.0),
    }

    # Cross-tab: Prompt vs Assistant x Low vs High entropy!
    cross = {}
    if int(m_prompt.sum()) > 0 and int(m_asst.sum()) > 0:
        cross["PROMPT_lowH (H<1.0)"] = _bucket(m_prompt & (ent < 1.0))
        cross["PROMPT_highH (H>=1.0)"] = _bucket(m_prompt & (ent >= 1.0))
        cross["ASST_lowH (H<1.0)"] = _bucket(m_asst & (ent < 1.0))
        cross["ASST_highH (H>=1.0)"] = _bucket(m_asst & (ent >= 1.0))

    # Tail concentration (worst 1%, 5%, 7%, 10%, 20% tokens by KLD!)
    order = np.argsort(kl)[::-1]
    tail = {}
    for pct in (1, 5, 7, 10, 20):
        k_top = max(1, int(round(N * pct / 100.0)))
        idx_top = order[:k_top]
        share = 100.0 * float(kl[idx_top].sum()) / max(tot_kl, 1e-12)
        t_roles = roles[idx_top]
        t_ent = ent[idx_top]
        tail[f"worst_{pct}pct"] = {
            "n": k_top,
            "kl_share_pct": share,
            "mean_kl": float(kl[idx_top].mean()),
            "min_kl_in_tail": float(kl[idx_top[-1]]),
            "mean_H_nats": float(t_ent.mean()),
            "frac_highH_ge1_pct": 100.0 * float((t_ent >= 1.0).mean()),
            "frac_prompt_pct": 100.0 * float(((t_roles == 0) | (t_roles == 1) | (t_roles == 2)).mean()),
            "frac_asst_pct": 100.0 * float(((t_roles == 3) | (t_roles == 4)).mean()),
        }

    # Compact per-sequence sum tuples `(n, kl_s, klr_s, tv_s, fr_s, h_s, hkl_s)` + sequence/stratified cluster bootstrap CIs
    seq_ids_all, seq_strata_all, seq_tups_all = _pack_seq_tuples(seq_parts, None)
    per_seq_sums: dict[str, Any] = {
        "schema": ["n", "kl_s", "klr_s", "tv_s", "fr_s", "h_s", "hkl_s"],
        "ALL": {"seq_ids": seq_ids_all, "strata": seq_strata_all, "tuples": [list(t) for t in seq_tups_all]},
    }
    cluster_ci95: dict[str, Any] = {
        "ALL": _seq_cluster_bootstrap_ci95(seq_tups_all, strata=seq_strata_all),
    }
    for rkey, rset in (("PROMPT", {0, 1, 2}), ("ALL_ASSISTANT", {3, 4}), ("ASST_THINK", {3}), ("ASST_VIS", {4})):
        r_ids, r_strata, r_tups = _pack_seq_tuples(seq_parts, rset)
        if r_tups:
            per_seq_sums[rkey] = {"seq_ids": r_ids, "strata": r_strata, "tuples": [list(t) for t in r_tups]}
            cluster_ci95[rkey] = _seq_cluster_bootstrap_ci95(r_tups, strata=r_strata)

    all_bucket = _bucket(np.ones((N,), dtype=bool))
    return {
        "suite": name,
        "n_tokens": N,
        "n_seqs": len(seq_tups_all),
        "mean_kl": all_bucket["mean_kl"],
        "kl_rev": all_bucket["kl_rev"],
        "jeffreys": all_bucket["jeffreys"],
        "mean_tv": all_bucket["mean_tv"],
        "top1_pct": all_bucket["top1_pct"],
        "mean_H_nats": all_bucket["mean_H_nats"],
        "p95_kl": all_bucket["p95_kl"],
        "p99_kl": all_bucket["p99_kl"],
        "max_kl": all_bucket["max_kl"],
        "ew_kld": all_bucket["ew_kld"],
        "flip_regret": all_bucket["flip_regret"],
        "dag_kl": all_bucket["dag_kl"],
        "reqat_leak_p95_q80_n": all_bucket["reqat_leak_p95_q80_n"],
        "reqat_leak_p95_q80_pct": all_bucket["reqat_leak_p95_q80_pct"],
        "reqat_leak_p95_q90_n": all_bucket["reqat_leak_p95_q90_n"],
        "reqat_leak_p95_q90_pct": all_bucket["reqat_leak_p95_q90_pct"],
        "cluster_bootstrap_ci95": cluster_ci95,
        "per_seq_sums": per_seq_sums,
        "roles": role_stats,
        "entropy_buckets": ent_buckets,
        "cross_role_entropy": cross,
        "tail_concentration": tail,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidecar-dir", type=str, required=True)
    ap.add_argument("--qad-stage0", type=str, default="")
    ap.add_argument("--qad-stage1", type=str, default="")
    ap.add_argument("--also-eval-ptq", action="store_true", help="Evaluate Step-0 PTQ before overlaying QAD checkpoint")
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--b200-dir", type=str, default="/data/trellismx-1214-250bpw-v8-onpolicy/eval/ref_1214_clean")
    ap.add_argument("--ood-dir", type=str, default="/data/trellismx-1214-250bpw-v8-onpolicy/eval/ood_val_16_clean")
    args = ap.parse_args()

    _rooftop_moe.PACKED_CODES_MODE = True
    _rooftop_moe.FP8_FWD_Y_A2A = False
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 16
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.new_group(list(range(16)))
    snap = Path("/root/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522")

    model = DS41RooftopFullModel(
        snap, Path(args.sidecar_dir), dev, rank, 16, 0, 1, ep_group, None, alloc_act_cache=False,
    )

    head_w_f32 = model.head_w.float()
    assert head_w_f32.dtype == torch.float32, f"lm_head must run in FP32, got {head_w_f32.dtype}"
    cfg_json = json.loads((snap / "config.json").read_text())
    true_vocab_size = int(cfg_json.get("vocab_size", head_w_f32.shape[0]))
    b200_dir = Path(args.b200_dir)
    ood_dir = Path(args.ood_dir)

    # Audit gate: verify FP32 lm_head + exact self-KL == 0.0 & self_flip_regret == 0.0 on a real teacher logit slice
    self_check_meta: dict[str, Any] = {}
    if rank == 0:
        _c0, _ = CUTS_2K[0]
        _ref0 = load_file(str(b200_dir / "cuts-2048" / f"eval2k-{_c0:03d}.safetensors"))
        _s_lg = _ref0["logits"][:16].to(dev)
        _skl, _sklr, _stv, _st1, _sh, _spm, _sqat, _sfr = tokenwise_kld_entropy_fp64(_s_lg, _s_lg, true_vocab_size=true_vocab_size)
        assert float(_skl.max()) == 0.0 and float(_sklr.max()) == 0.0 and float(_stv.max()) == 0.0 and float(_sfr.max()) == 0.0, (
            f"Self-KL audit failed: kl={_skl.max()}, klr={_sklr.max()}, tv={_stv.max()}, fr={_sfr.max()}"
        )
        self_check_meta = {
            "fp32_lm_head_verified": True,
            "lm_head_dtype": str(head_w_f32.dtype),
            "true_vocab_size": true_vocab_size,
            "self_kl_max": float(_skl.max()),
            "self_kl_rev_max": float(_sklr.max()),
            "self_tv_max": float(_stv.max()),
            "self_flip_regret_max": float(_sfr.max()),
            "dag_kl_formula": "mean_kl + tie_averaged_flip_regret",
            "jeffreys_formula": "mean_kl + kl_rev",
        }
        del _ref0, _s_lg

    def _gather_seq_parts(sid: str, arrays: tuple[np.ndarray, ...] | None, role_a: np.ndarray | None, active: bool):
        payload = (sid, *arrays, role_a) if (active and arrays is not None and role_a is not None) else None
        gathered = [None] * world
        dist.gather_object(payload, gathered if rank == 0 else None, dst=0, group=ep_group)
        if rank != 0:
            return None
        return [x for x in gathered if x is not None]

    def _run_eval_pass(tag: str) -> dict[str, Any]:
        res: dict[str, Any] = {"label": tag, "audit": self_check_meta, "suites": {}}
        # 1. ref_1214 16x2K
        cut_id, _ = CUTS_2K[rank]
        ref = load_file(str(b200_dir / "cuts-2048" / f"eval2k-{cut_id:03d}.safetensors"))
        ids = ref["input_ids"]
        h = model._forward_full_inference(ids.unsqueeze(0))
        lg = F.linear(h[0, :-1].float(), head_w_f32)
        assert lg.dtype == torch.float32
        rlg = ref["logits"].to(dev)[:-1]
        arr2k = tokenwise_kld_entropy_fp64(rlg, lg, true_vocab_size=true_vocab_size)
        role_a = classify_target_roles(ids.tolist())
        g = _gather_seq_parts(f"eval2k-{cut_id:03d}", arr2k, role_a, True)
        if rank == 0:
            res["suites"]["ref_1214_16x2K"] = summarize_suite("ref_1214_16x2K", g)
        del ref, h, lg, rlg

        # 2. ref_1214 8x8K (ranks 0..7 score)
        win_id, _ = WINS_8K[rank % 8]
        p8k = str(b200_dir / "windows-8192" / f"eval-{win_id:03d}.safetensors")
        with safe_open(p8k, framework="pt", device="cpu") as f:
            ids8 = f.get_tensor("input_ids")
        h8 = model._forward_full_inference(ids8.unsqueeze(0))
        arr8k = None
        role8 = None
        if rank < 8:
            ref_lg = load_file(p8k)["logits"]
            n8 = h8.shape[1] - 1
            parts_8 = [[] for _ in range(8)]
            for s0 in range(0, n8, 256):
                s1 = min(s0 + 256, n8)
                lc = F.linear(h8[0, s0:s1].float(), head_w_f32)
                assert lc.dtype == torch.float32
                rb = ref_lg[s0:s1].to(dev)
                chunk_out = tokenwise_kld_entropy_fp64(rb, lc, true_vocab_size=true_vocab_size)
                for idx_c, arr_c in enumerate(chunk_out):
                    parts_8[idx_c].append(arr_c)
            arr8k = tuple(np.concatenate(lst) for lst in parts_8)
            role8 = classify_target_roles(ids8.tolist())
            del ref_lg
        g8 = _gather_seq_parts(f"eval8k-{win_id:03d}", arr8k, role8, rank < 8)
        if rank == 0:
            res["suites"]["ref_1214_8x8K"] = summarize_suite("ref_1214_8x8K", g8)
        del h8

        # 3. ood_val_16_clean 16x2K
        ref_o = load_file(str(ood_dir / "cuts-2048" / f"ood2k-{rank:03d}.safetensors"))
        ids_o = ref_o["input_ids"]
        ho = model._forward_full_inference(ids_o.unsqueeze(0))
        lgo = F.linear(ho[0, :-1].float(), head_w_f32)
        assert lgo.dtype == torch.float32
        rlgo = ref_o["logits"].to(dev)[:-1]
        arro = tokenwise_kld_entropy_fp64(rlgo, lgo, true_vocab_size=true_vocab_size)
        role_o = classify_target_roles(ids_o.tolist())
        go = _gather_seq_parts(f"ood2k-{rank:03d}", arro, role_o, True)
        if rank == 0:
            res["suites"]["ood_val_16x2K"] = summarize_suite("ood_val_16x2K", go)
            go_p0_63 = [(sid, *(a[:64] for a in arrs)) for (sid, *arrs) in go]
            go_p64 = [(sid, *(a[64:] for a in arrs)) for (sid, *arrs) in go]
            res["suites"]["ood_val_16x2K_p0_63"] = summarize_suite("ood_val_16x2K_p0_63", go_p0_63)
            res["suites"]["ood_val_16x2K_p64_2047"] = summarize_suite("ood_val_16x2K_p64_2047", go_p64)
            res["suites"]["ref_1214_COMBINED_98K"] = summarize_suite("ref_1214_COMBINED_98K", g + g8)
            for sname, sd in res["suites"].items():
                ci_all = sd["cluster_bootstrap_ci95"]["ALL"]
                print(
                    f"\n=== {tag} :: {sname} (N={sd['n_tokens']:,}, seqs={sd['n_seqs']} | "
                    f"KL={sd['mean_kl']:.5f} CI95={ci_all.get('mean_kl')} | "
                    f"DAG={sd['dag_kl']:.5f} [KL+FR={sd['flip_regret']:.5f}] | "
                    f"Jef={sd['jeffreys']:.5f} [rev={sd['kl_rev']:.5f}] | TV={sd['mean_tv']:.5f} | "
                    f"Top1={sd['top1_pct']:.2f}% | leak95<0.80={sd['reqat_leak_p95_q80_n']} ({sd['reqat_leak_p95_q80_pct']:.3f}%) | maxKL={sd['max_kl']:.2f}) ==="
                )
                for k, v in sd["roles"].items():
                    if k in ("PROMPT", "ASST_THINK", "ASST_VIS"):
                        continue
                    print(
                        f"  ROLE {k:20s}: N={v['n']:6d} ({v['tok_pct']:5.1f}%) | KL={v['mean_kl']:.5f} | "
                        f"DAG={v['dag_kl']:.5f} (FR={v['flip_regret']:.5f}) | Jef={v['jeffreys']:.5f} | "
                        f"TV={v['mean_tv']:.5f} | Top1={v['top1_pct']:5.2f}% | "
                        f"leak95<80={v['reqat_leak_p95_q80_n']} ({v['reqat_leak_p95_q80_pct']:.3f}%) | H={v['mean_H_nats']:.3f}"
                    )
                for k, v in sd["entropy_buckets"].items():
                    print(f"  ENT  {k:36s}: N={v['n']:6d} ({v['tok_pct']:5.1f}%) | KL={v['mean_kl']:.5f} (P99={v['p99_kl']:.3f}, {v['kl_share_pct']:5.1f}% err) | Top1={v['top1_pct']:5.2f}% | leak95<80={v['reqat_leak_p95_q80_n']}")
                for k, v in sd["cross_role_entropy"].items():
                    print(f"  XTB  {k:24s}: N={v['n']:6d} ({v['tok_pct']:5.1f}%) | KL={v['mean_kl']:.5f} (P99={v['p99_kl']:.3f}, {v['kl_share_pct']:5.1f}% err) | Top1={v['top1_pct']:5.2f}% | leak95<80={v['reqat_leak_p95_q80_n']}")
                t7 = sd["tail_concentration"]["worst_7pct"]
                t10 = sd["tail_concentration"]["worst_10pct"]
                t1 = sd["tail_concentration"]["worst_1pct"]
                print(f"  TAIL worst_1%={t1['kl_share_pct']:.1f}% err | worst_7%={t7['kl_share_pct']:.1f}% err (H={t7['mean_H_nats']:.2f}, highH={t7['frac_highH_ge1_pct']:.1f}%, prompt={t7['frac_prompt_pct']:.1f}%, asst={t7['frac_asst_pct']:.1f}%) | worst_10%={t10['kl_share_pct']:.1f}% err")
        return res

    all_out: dict[str, Any] = {}
    if args.also_eval_ptq or not (args.qad_stage0 and args.qad_stage1):
        all_out["step0_ptq"] = _run_eval_pass(f"{args.label}_Step0_PTQ")
    if args.qad_stage0 and args.qad_stage1:
        load_qad_checkpoint_into_model(model, Path(args.qad_stage0), Path(args.qad_stage1), rank)
        if rank == 0:
            print(f"\n[DIAG {args.label}] Loaded QAD checkpoint from {args.qad_stage0} + {args.qad_stage1}", flush=True)
        all_out["qad_final"] = _run_eval_pass(f"{args.label}_QAD_Final")

    if rank == 0:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(all_out, indent=2) + "\n")
        print(f"\n[DIAG] Saved complete JSON -> {out_p}", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
