#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ZERO-BUBBLE Blackwell SM120 Hardware-Rooftop Continuous QAD v2 Trainer (`PP=1 x DP=2 x EP=16`).

Upgrades over v1 (`train_bvt4_dp2_ep16_rooftop.py`) from our 3-way adversarial audit:
  1. **Role-Decoupled Loss + No-BOS Prefix Mask:**
     - PROMPT (`sys/user/tool_out`): `w_logit=0.08`, `w_hmse=2.0` (constant; keeps detached `compress_kv` & prefill representations rock-solid while stopping `<|User|>` prompt noise from hijacking ~80% of logit gradients!).
     - ASST (`think/answer`): `w_logit=4.0`, `w_hmse: 2.0 -> 0.0` (cosine anneal to zero by step 450 so logit objective takes full control).
     - RAW (unstructured): `w_logit=1.2`, `w_hmse: 2.0 -> 0.20` (preserves OOD raw-text fidelity).
     - No-BOS slices (`input_ids[0] != 0`): zero-masks `p0..31` on both logit & HMSE loss so missing-BOS sink transients do not distort carriers/norms.
  2. **Zero-Extra-GEMM Composite Logit Loss (exact analytical gradient, autograd-verified):**
     - `0.72 * KL_fwd(p || q)`
     - `+ 0.28 * KL_rev_skew(q || (1-eps)*p + eps*q)` (`eps=1e-3`, exact zero-bias at `q=p`, strictly bounded by `log(1/eps)=6.91` -> prevents `KL_rev` hallucination drift without NaN/Inf!)
     - `+ 0.20 * L_FR(tau=0.25, top-64)` (smooth expected FlipRegret margin directly penalizing argmax flips weighted by `log(p_at / p_j)`!)
     - `+ 1.50 * L_peak(p_max >= 0.90, margin=0.015)` (one-sided ReQAT confident-peak retention guard eliminating the `+18%` v1 tail-leak regression!)
  3. **Optimizer Hygiene, BF16 ULP Fix, WSD Schedule, Early Wave-2 (Frozen Engram) & BF16 Cooldown:**
     - Independent **per-group `grad_clip=1.0`** across carriers / scales / norms / wave2.
     - ULP-safe `norm_lr=5.0e-5`, `source_norm_lr=1.5e-5`, `scale_lr=5.0e-4`, `carrier_lr=5.0e-6`.
     - **WSD (Warmup-Stable-Decay)** schedule + `ema_decay=0.99`.
     - **Early Wave-2 @ Step 300** (routers + indexers ONLY; `engram_wkv` permanently frozen by default -> keeps `CACHE_X_RECV_IN_META=True` and ~14.5 s/step throughout!).
     - **BF16 Precision Cooldown** during the final 20% of steps (`FP8_FWD_Y_A2A=False`, `fp8_grad_a2a=False`).
  4. **Assistant-Aware Audit Eval & Checkpoint Selection + Warm-Start Support for Stage 3B Cooldown:**
     - Computes exact FP64 `ALL_ASSISTANT` KL/DAG/Rev/Top1/ReQAT-leaks, `ASST_VIS`, and `OOD-16` KL/DAG/Rev/p64+/leaks at every eval step (`_score` tracks `0.5 * asst_dag/0.020 + 0.5 * ood_dag/0.065`).
     - Supports `--init-ckpt-stage0` / `--init-ckpt-stage1` (+ `--init-skip-experts`) for seamless Stage 3B Ridge-LDLQ re-encode cooldown.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

_trellis_root = os.environ.get("DS41_TRELLIS_DIR", "")
for extra_p in (
    str(Path(__file__).resolve().parent),
    _trellis_root,
    f"{_trellis_root}/glm53-codecv2" if _trellis_root else "",
    f"{_trellis_root}/glm53-codecv2/third_party/codecv2-viterbi" if _trellis_root else "",
    f"{_trellis_root}/trellismx-sub3bit-engram-kit" if _trellis_root else "",
    "/data/bvt41_ds41_252bpw/scripts",
    "/data/bvt4_ds41_245bpw/scripts",
    "/data/trellismx-1214-250bpw-v8-onpolicy/src",
    "/data/prq3-moe-qad/src",
    "/data/ssd2/prq3-moe-qad/src",
):
    if extra_p and Path(extra_p).is_dir() and extra_p not in sys.path:
        sys.path.insert(0, extra_p)

import bvt41_hyb_autograd_rooftop as _rooftop_moe
from bvt4_carrier_rooftop import (
    StageMXFP8CarrierRooftop,
    batch_flush_rooftop_carrier_grads,
    batch_refresh_rooftop_carriers,
    stage_mxfp8_linear_rooftop as stage_mxfp8_linear,
    stage_mxfp8_wo_a_rooftop as stage_mxfp8_wo_a,
)
from bvt4_dense_rooftop_ops import (
    apply_rope_tail_rooftop as _apply_rope_tail_fast,
    hc_split_sinkhorn_rooftop as hc_split_sinkhorn,
    ste_rmsnorm_rooftop as _ste_rmsnorm,
)
from bvt41_hyb_autograd_rooftop import (
    Bvt4HybLayerExpertStore,
    TrellisMoEStepState,
    _stage_bvt4_moe_backward_and_step,
    _stage_bvt4_moe_forward_only,
)
from bvt4_sparse_attn_rooftop import sparse_attn_rooftop
from bvt41_sparse_attn_rooftop import sparse_attn_rooftop_v41
from ds41_trellis.ds41_kernels import fp4_act_quant_qdq
from ds41_trellis.ds41_model import (
    DEFAULT_SNAPSHOT,
    DS41Config,
    EngramHasher,
    _ShardLoader,
    _apply_rope_tail,
    _get_window_topk_idxs,
    _precompute_freqs_cis,
    _rms_norm,
    _select_candidate_blocks,
)
from fast_engram import FastEngramTable
from fast_mxfp8_ops import mxfp8_dequant_carrier_triton, mxfp8_qdq_triton as act_quant_qdq
from train_bvt4_pp2_32gpu_turbo import (
    _build_pp2_curriculum_v7,
    _quant_mxfp8_32x32_export,
    _ste_mxfp8_32x32,
)
from train_prq3_moe_qad import (
    CUTS_2K,
    INDEX_SOURCE_POS,
    WINS_8K,
    _fadvise_dontneed,
    _fp8_linear,
    tail_exact_sparse_kl_dense,
)

# Exact DS-4.1 special token IDs (identical to diag_kld_breakdown_16gpu.py)
TOK_BOS = 0
TOK_SYS = 128799
TOK_USER = 128803
TOK_ASST = 128804
TOK_TOOL_OUT_BEGIN = 128810
TOK_TOOL_OUT_END = 128811
TOK_THINK_BEGIN = 128821
TOK_THINK_END = 128822

# Role IDs: 0=sys, 1=user, 2=tool_out (PROMPT); 3=think, 4=answer (ASST); 5=raw (RAW)
_SPECIAL_SET = (TOK_SYS, TOK_USER, TOK_ASST, TOK_TOOL_OUT_BEGIN, TOK_TOOL_OUT_END, TOK_THINK_BEGIN, TOK_THINK_END)


def classify_target_roles_fast(ids_1d: np.ndarray) -> np.ndarray:
    """Fast exact DS-4.1 next-token role classifier for positions `0..S-2` (predicting `ids[1..S-1]`)."""
    S = int(ids_1d.shape[0])
    # Fast check: any chat control marker?
    chat_mask = (ids_1d == TOK_SYS) | (ids_1d == TOK_USER) | (ids_1d == TOK_ASST)
    if not bool(chat_mask.any()):
        return np.full((S - 1,), 5, dtype=np.int8)

    special_mask = (
        chat_mask
        | (ids_1d == TOK_TOOL_OUT_BEGIN)
        | (ids_1d == TOK_TOOL_OUT_END)
        | (ids_1d == TOK_THINK_BEGIN)
        | (ids_1d == TOK_THINK_END)
    )
    sp_pos = np.flatnonzero(special_mask)
    roles = np.zeros((S - 1,), dtype=np.int8)

    state = 0
    in_tool_out = False
    in_think = False
    cur_role = 0
    prev_pos = 0

    for pos_np in sp_pos:
        pos = int(pos_np)
        if pos > prev_pos:
            # Fill prediction slots for token positions [max(1, prev_pos) .. pos-1] -> t in [max(0, prev_pos-1) .. pos-2]
            t0 = max(0, prev_pos - 1)
            t1 = pos - 1
            if t1 > t0:
                roles[t0:t1] = cur_role
        tid = int(ids_1d[pos])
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
        if in_tool_out:
            cur_role = 2
        elif state == 0:
            cur_role = 0
        elif state == 1:
            cur_role = 1
        elif in_think or state == 3:
            cur_role = 3
        else:
            cur_role = 4
        if pos >= 1:
            roles[pos - 1] = cur_role
        prev_pos = pos + 1

    if prev_pos < S:
        t0 = max(0, prev_pos - 1)
        roles[t0 : S - 1] = cur_role
    return roles


def _wsd_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_start_step: int,
    lr_peak: float,
    lr_min: float,
) -> float:
    """Warmup-Stable-Decay (WSD) schedule: linear warmup -> flat peak -> cosine decay to lr_min."""
    if lr_peak <= 0.0:
        return 0.0
    if warmup_steps > 0 and step <= warmup_steps:
        return lr_peak * (float(step) / float(warmup_steps))
    d0 = max(warmup_steps, decay_start_step)
    if step <= d0:
        return lr_peak
    if total_steps <= d0:
        return lr_min
    prog = min(1.0, float(step - d0) / float(total_steps - d0))
    return lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * prog))


def compute_composite_logit_loss_and_grad(
    z_t: torch.Tensor,
    z_s: torch.Tensor,
    pos_weights: torch.Tensor,
    *,
    w_kl_fwd: float = 0.72,
    w_kl_rev: float = 0.28,
    rev_eps: float = 1e-3,
    w_fr: float = 0.20,
    fr_tau: float = 0.25,
    fr_topk: int = 64,
    fr_max_regret: float = 8.0,
    w_peak: float = 1.50,
    peak_p_thresh: float = 0.90,
    peak_margin: float = 0.015,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Exact analytical gradient `d_z` (shape `[N, V]`, FP32) of the weighted composite QAD v2 loss:

        L(t) = w_kl_fwd * KL(p || q)
             + w_kl_rev * KL(q || (1 - rev_eps) * p + rev_eps * q)
             + w_fr     * sum_{k in S_t} softmax(z_S / fr_tau)_k * clamp(log p_{a_t} - log p_k, 0, fr_max_regret)
             + w_peak   * 1[p_{a_t} >= peak_p_thresh] * relu((p_{a_t} - peak_margin) - q_{a_t})^2

    Multiplies row `t` of `d_z` by `pos_weights[t]` (already includes role weight * inv_global_mb / n_pos!).
    Returns `(d_z, per_token_metrics_dict)` where each metric tensor has shape `[N]` (unweighted per-token!).
    """
    log_p = F.log_softmax(z_t.float(), dim=-1)
    log_q = F.log_softmax(z_s.float(), dim=-1)
    p = torch.exp(log_p)
    q = torch.exp(log_q)

    # 1. Forward KL: KL(p || q), dL/dz = q - p
    kl_fwd = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
    d_z = (q - p) * float(w_kl_fwd) if w_kl_fwd > 0.0 else torch.zeros_like(q)

    # 2. Zero-Bias Skewed Reverse KL: KL(q || m), m = (1 - eps) * p + eps * q
    #    log_m = logaddexp(log(1-eps) + log_p, log(eps) + log_q)
    #    dL/dq_j = (log_q_j - log_m_j) + 1 - eps * q_j / m_j
    #    where eps * q_j / m_j = sigmoid((log_eps + log_q_j) - (log_1meps + log_p_j))
    log_1meps = math.log(1.0 - float(rev_eps))
    log_eps = math.log(float(rev_eps))
    lp_a = log_p + log_1meps
    lq_b = log_q + log_eps
    log_m = torch.logaddexp(lp_a, lq_b)
    diff_qm = log_q - log_m
    kl_rev = (q * diff_qm).sum(dim=-1).clamp_min(0.0)
    if w_kl_rev > 0.0:
        frac_q = torch.sigmoid(lq_b - lp_a)  # exact eps * q / m in (0, 1)
        g_rev = diff_qm - frac_q  # constant +1 drops under softmax Jacobian
        eq_g = (q * g_rev).sum(dim=-1, keepdim=True)
        d_z.addcmul_(q, g_rev - eq_g, value=float(w_kl_rev))
        del frac_q, g_rev, eq_g
    del lp_a, lq_b, log_m, diff_qm

    # Teacher argmax & p_max
    lp_at, a_t = log_p.max(dim=-1)  # [N]
    p_at = torch.exp(lp_at)
    q_at = q.gather(1, a_t.unsqueeze(1)).squeeze(1)

    # 3. Zero-Bias Excess Smooth Top-K FlipRegret Margin Loss (K = fr_topk, guaranteed to contain a_t!)
    #    F(z) = sum_k softmax(z_S / tau)_k * r_k,  F_t = sum_k softmax(log_p_S / tau)_k * r_k
    #    L = huber_pos(F(z) - F_t, delta=0.05): C1-smooth, ZERO loss & ZERO grad at z_s == z_t (no over-sharpening!),
    #    and exact linear FlipRegret gradient whenever student erodes teacher's argmax margin by >= 0.05 nats!
    if w_fr > 0.0:
        z_f = z_s.float()
        _, top_idx = z_f.topk(fr_topk, dim=-1, sorted=False)  # [N, K]
        has_at = (top_idx == a_t.unsqueeze(1)).any(dim=-1)
        if not bool(has_at.all()):
            # Replace the lowest-logit slot inside top_idx for rows missing a_t
            top_z_tmp = z_f.gather(1, top_idx)
            min_slot = top_z_tmp.argmin(dim=-1)
            miss_rows = torch.nonzero(~has_at, as_tuple=False).squeeze(-1)
            top_idx[miss_rows, min_slot[miss_rows]] = a_t[miss_rows]
            del top_z_tmp, min_slot, miss_rows
        z_sub = z_f.gather(1, top_idx)  # [N, K]
        lp_sub = log_p.gather(1, top_idx)  # [N, K]
        r_sub = (lp_at.unsqueeze(1) - lp_sub).clamp(0.0, float(fr_max_regret))
        inv_tau = 1.0 / max(float(fr_tau), 1e-4)
        q_tilde = F.softmax(z_sub * inv_tau, dim=-1)  # [N, K]
        p_tilde = F.softmax(lp_sub * inv_tau, dim=-1)  # [N, K]
        fr_stu = (q_tilde * r_sub).sum(dim=-1)  # [N]
        fr_tea = (p_tilde * r_sub).sum(dim=-1)  # [N]
        fr_excess = (fr_stu - fr_tea).clamp_min(0.0)
        fr_delta = 0.05
        fr_loss = torch.where(
            fr_excess < fr_delta,
            0.5 * fr_excess * fr_excess / fr_delta,
            fr_excess - 0.5 * fr_delta,
        )
        fr_slope = (fr_excess / fr_delta).clamp_max(1.0)  # 0 at z_s==z_t, 1 for large flips
        d_z_sub = ((float(w_fr) * inv_tau) * fr_slope).unsqueeze(1) * q_tilde * (r_sub - fr_stu.unsqueeze(1))
        d_z.scatter_add_(1, top_idx, d_z_sub)
        del top_idx, z_sub, lp_sub, r_sub, q_tilde, p_tilde, fr_stu, fr_tea, fr_excess, fr_slope, d_z_sub
    else:
        fr_loss = torch.zeros_like(kl_fwd)

    # 4. ReQAT Confident Sharp-Peak Guard: 1[p_at >= thresh] * relu((p_at - margin) - q_at)^2
    #    dL/dz_i = 2 * w_peak * mask * err * q_at * (q_i - 1[i == a_t])
    if w_peak > 0.0:
        peak_mask = (p_at >= float(peak_p_thresh)).float()
        err = ((p_at - float(peak_margin)) - q_at).clamp_min(0.0) * peak_mask
        peak_loss = err * err
        coeff = (2.0 * float(w_peak)) * err * q_at  # [N]
        if bool((coeff > 0.0).any()):
            d_z.add_(q * coeff.unsqueeze(1))
            d_z.scatter_add_(1, a_t.unsqueeze(1), -coeff.unsqueeze(1))
        del peak_mask, err, coeff
    else:
        peak_loss = torch.zeros_like(kl_fwd)

    # Apply per-position weights (`w_logit_eff * inv_global_mb / n_pos`)
    d_z.mul_(pos_weights.unsqueeze(1))

    del log_p, log_q, p, q, lp_at, a_t, p_at, q_at
    return d_z, {"kl_fwd": kl_fwd, "kl_rev": kl_rev, "fr": fr_loss, "peak": peak_loss}


@torch.no_grad()
def tokenwise_audit_fp64(ref_lg: torch.Tensor, stu_lg: torch.Tensor, chunk: int = 256, true_vocab_size: int = 129280):
    """Exact FP64 audit arrays matching `diag_kld_breakdown_16gpu.py` (kl_fwd, kl_rev, tv, top1, fr, leak95_80)."""
    v_cut = min(int(true_vocab_size), int(ref_lg.shape[-1]), int(stu_lg.shape[-1]))
    ref_lg = ref_lg[:, :v_cut]
    stu_lg = stu_lg[:, :v_cut]
    N = ref_lg.shape[0]
    kl_out = torch.empty((N,), dtype=torch.float64, device=ref_lg.device)
    klr_out = torch.empty((N,), dtype=torch.float64, device=ref_lg.device)
    tv_out = torch.empty((N,), dtype=torch.float64, device=ref_lg.device)
    t1_out = torch.empty((N,), dtype=torch.float64, device=ref_lg.device)
    freg_out = torch.empty((N,), dtype=torch.float64, device=ref_lg.device)
    leak_out = torch.empty((N,), dtype=torch.float64, device=ref_lg.device)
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

        a_t = log_p.argmax(dim=-1)
        lp_at = log_p.max(dim=-1).values
        pmax = torch.exp(lp_at)
        qat = q.gather(-1, a_t.unsqueeze(-1)).squeeze(-1)

        s_max = s.max(dim=-1, keepdim=True).values
        s_ties = (s == s_max)
        s_tie_cnt = s_ties.sum(dim=-1).to(torch.float64)
        lp_as_tie = torch.where(s_ties, log_p, zero).sum(dim=-1) / s_tie_cnt
        freg_out[s0:s1] = (lp_at - lp_as_tie).clamp_min(0.0)

        r_max = r.max(dim=-1, keepdim=True).values
        r_ties = (r == r_max)
        t1 = (r_ties & s_ties).sum(dim=-1).to(torch.float64) / s_tie_cnt
        t1_out[s0:s1] = t1
        leak_out[s0:s1] = ((pmax >= 0.95) & (t1 >= 0.999) & (qat < 0.80)).to(torch.float64)
    assert torch.isfinite(kl_out).all() and torch.isfinite(klr_out).all(), 'Non-finite KL in FP64 audit!'
    return kl_out, klr_out, tv_out, t1_out, freg_out, leak_out


def _load_dp2_step_microbatches(
    teacher_dir: Path,
    hfinal_dir: Path,
    kind: str,
    n_mb_local: int,
    seq_ids_node: list[int],
    local_rank: int,
    ep_world: int,
    dim: int,
    hasher: EngramHasher,
    engram_tables: dict[int, FastEngramTable],
    engram_layer_ids: list[int],
) -> list[dict[str, Any]]:
    """Load `n_mb_local` sequences for this GPU (input_ids + roles + has_bos + engram + idx + h_final)."""
    mbs: list[dict[str, Any]] = []
    for mb in range(n_mb_local):
        sid = int(seq_ids_node[mb * ep_world + local_rank])
        pt_p = teacher_dir / f"{kind}_{sid:05d}.pt"
        d = torch.load(pt_p, map_location="cpu", weights_only=True)
        _fadvise_dontneed(pt_p)
        in_ids = d["input_ids"].unsqueeze(0)
        S = int(in_ids.shape[1])
        ids_np = in_ids[0].numpy()
        has_bos = bool(int(ids_np[0]) == TOK_BOS)
        target_roles = torch.from_numpy(classify_target_roles_fast(ids_np))  # int8 [S-1]

        hf_p = hfinal_dir / f"{kind}_{sid:05d}.bf16"
        raw = np.fromfile(str(hf_p), dtype=np.uint16)
        _fadvise_dontneed(hf_p)
        h_final = torch.from_numpy(raw).view(torch.bfloat16).reshape(1, S - 1, dim)

        hashes = hasher.hash_ids(in_ids)
        engram_parts: dict[int, tuple] = {}
        for lid, tbl in engram_tables.items():
            h_idx = engram_layer_ids.index(lid)
            engram_parts[lid] = tbl.lookup_cpu_parts(hashes[:, :, h_idx, :])

        mbs.append({
            "S": S,
            "input_ids": in_ids,
            "has_bos": has_bos,
            "target_roles": target_roles,
            "idx_topk_ids": d["idx_topk_ids"].unsqueeze(0),
            "idx_topk_probs": d["idx_topk_probs"].unsqueeze(0),
            "idx_stride": int(d.get("idx_stride", 4)),
            "h_final": h_final,
            "engram_parts": engram_parts,
        })
    return mbs


class DS41RooftopLayer(nn.Module):
    def __init__(
        self,
        layer_id: int,
        cfg: DS41Config,
        loader: _ShardLoader,
        sidecar_dir: Path,
        device: torch.device,
        local_rank: int,
        ep_world: int,
        ep_group,
        engram_tables: dict[int, FastEngramTable],
        *,
        store_packed_w: bool = True,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.cfg = cfg
        self.device = device
        self.local_rank = local_rank
        self.ep_world = ep_world
        self.ep_group = ep_group
        self.compress_ratio = cfg.compress_ratios[layer_id]
        self.is_kv_source = layer_id in cfg.kv_source_layers
        self.is_index_source = layer_id in cfg.index_source_layers
        self.is_candidate_source = layer_id == cfg.candidate_source_layer
        self.uses_candidates = 0 <= cfg.candidate_source_layer < layer_id
        self.softmax_scale = cfg.head_dim**-0.5

        pfx = f"layers.{layer_id}"
        self.attn_norm_w = nn.Parameter(loader.get(f"{pfx}.attn_norm.weight").to(device, dtype=torch.float32))
        self.ffn_norm_w = nn.Parameter(loader.get(f"{pfx}.ffn_norm.weight").to(device, dtype=torch.float32))
        self.q_norm_w = nn.Parameter(loader.get(f"{pfx}.attn.q_norm.weight").to(device, dtype=torch.float32))
        self.kv_norm_w = nn.Parameter(loader.get(f"{pfx}.attn.kv_norm.weight").to(device, dtype=torch.float32))
        self.hc_attn_fn = nn.Parameter(loader.get(f"{pfx}.hc_attn_fn").to(device, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(loader.get(f"{pfx}.hc_attn_base").to(device, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(loader.get(f"{pfx}.hc_attn_scale").to(device, dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(loader.get(f"{pfx}.hc_ffn_fn").to(device, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(loader.get(f"{pfx}.hc_ffn_base").to(device, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(loader.get(f"{pfx}.hc_ffn_scale").to(device, dtype=torch.float32))
        self.attn_sink = nn.Parameter(loader.get(f"{pfx}.attn.attn_sink").contiguous().to(device, dtype=torch.float32))

        ckw = dict(store_packed_w=store_packed_w)
        self.wq_a = StageMXFP8CarrierRooftop(loader.get_fp8_as_bf16(f"{pfx}.attn.wq_a.weight", device), local_rank, ep_world, ep_group, **ckw)
        self.wq_b = StageMXFP8CarrierRooftop(loader.get_fp8_as_bf16(f"{pfx}.attn.wq_b.weight", device), local_rank, ep_world, ep_group, **ckw)
        self.wkv = StageMXFP8CarrierRooftop(loader.get_fp8_as_bf16(f"{pfx}.attn.wkv.weight", device), local_rank, ep_world, ep_group, **ckw)
        self.wo_a = StageMXFP8CarrierRooftop(loader.get_fp8_as_bf16(f"{pfx}.attn.wo_a.weight", device), local_rank, ep_world, ep_group, **ckw)
        self.wo_b = StageMXFP8CarrierRooftop(loader.get_fp8_as_bf16(f"{pfx}.attn.wo_b.weight", device), local_rank, ep_world, ep_group, **ckw)
        self.shared_w1 = StageMXFP8CarrierRooftop(loader.get_fp8_as_bf16(f"{pfx}.ffn.shared_experts.w1.weight", device), local_rank, ep_world, ep_group, **ckw)
        self.shared_w3 = StageMXFP8CarrierRooftop(loader.get_fp8_as_bf16(f"{pfx}.ffn.shared_experts.w3.weight", device), local_rank, ep_world, ep_group, **ckw)
        self.shared_w2 = StageMXFP8CarrierRooftop(loader.get_fp8_as_bf16(f"{pfx}.ffn.shared_experts.w2.weight", device), local_rank, ep_world, ep_group, **ckw)

        self.register_buffer("gate_bias", loader.get(f"{pfx}.ffn.gate.bias").to(device, dtype=torch.float32), persistent=False)
        self.gate_w = nn.Parameter(loader.get(f"{pfx}.ffn.gate.weight").to(device, dtype=torch.float32), requires_grad=False)
        self.register_buffer("gate_w_ref", self.gate_w.detach().to(torch.bfloat16).clone(), persistent=False)
        self.wave2_active = False

        self.engram_table = engram_tables.get(layer_id)
        if self.engram_table is not None:
            self.engram_hash_idx = cfg.engram_layer_ids.index(layer_id)
            self.engram_wkv = StageMXFP8CarrierRooftop(loader.get_fp8_as_bf16(f"{pfx}.engram.wkv.weight", device), local_rank, ep_world, ep_group, **ckw)
            self.engram_wkv.w_master_shard.requires_grad_(False)
            self.engram_q_w = nn.Parameter(loader.get(f"{pfx}.engram.q_weight").to(device, dtype=torch.float32), requires_grad=False)
            self.engram_k_w = nn.Parameter(loader.get(f"{pfx}.engram.k_weight").to(device, dtype=torch.float32), requires_grad=False)

        if self.is_kv_source:
            self.register_buffer("comp_norm_w", loader.get(f"{pfx}.attn.compressor.norm.weight").to(device), persistent=False)
            wkv_dtype = torch.float32 if self.compress_ratio > 1 else torch.bfloat16
            self.register_buffer("comp_wkv", loader.get(f"{pfx}.attn.compressor.wkv.weight").to(device, dtype=wkv_dtype), persistent=False)
            if self.compress_ratio > 1:
                self.register_buffer("comp_wgate", loader.get(f"{pfx}.attn.compressor.wgate.weight").to(device, dtype=torch.float32), persistent=False)

        if self.is_index_source:
            self.idx_wq_b = nn.Parameter(loader.get_fp8_as_bf16(f"{pfx}.attn.indexer.wq_b.weight", device).float(), requires_grad=False)
            self.idx_weights_proj = nn.Parameter(loader.get(f"{pfx}.attn.indexer.weights_proj.weight").contiguous().to(device, dtype=torch.float32), requires_grad=False)
            if self.is_kv_source:
                self.register_buffer("idx_wk", loader.get(f"{pfx}.attn.indexer.wk.weight").to(device), persistent=False)
                self.register_buffer("idx_k_norm_w", loader.get(f"{pfx}.attn.indexer.k_norm.weight").to(device), persistent=False)

        n_local = cfg.n_routed_experts // ep_world
        e0 = local_rank * n_local
        self.expert_store = Bvt4HybLayerExpertStore(layer_id, n_local, cfg.dim, cfg.moe_inter_dim, device)
        self.expert_store.load_from_bvt32_sidecars(sidecar_dir, e0)

    def carriers(self) -> list[StageMXFP8CarrierRooftop]:
        return [self.wq_a, self.wq_b, self.wkv, self.wo_a, self.wo_b, self.shared_w1, self.shared_w3, self.shared_w2]

    def norm_hc_params(self) -> list[nn.Parameter]:
        return [
            self.attn_norm_w, self.ffn_norm_w, self.q_norm_w, self.kv_norm_w,
            self.hc_attn_fn, self.hc_attn_base, self.hc_attn_scale,
            self.hc_ffn_fn, self.hc_ffn_base, self.hc_ffn_scale, self.attn_sink,
        ]

    def _hc_mixes(self, x: torch.Tensor, hc_fn, hc_scale, hc_base):
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.cfg.norm_eps)
        mixes = F.linear(xf, hc_fn) * rsqrt
        return hc_split_sinkhorn(mixes, hc_scale, hc_base, self.cfg.hc_mult, self.cfg.hc_sinkhorn_iters, self.cfg.hc_eps)

    def _run_engram(self, h: torch.Tensor, emb_gpu: torch.Tensor) -> torch.Tensor:
        if self.wave2_active and self.engram_wkv.w_master_shard.requires_grad:
            kv = stage_mxfp8_linear(emb_gpu, self.engram_wkv)
            key, value = kv.split([self.cfg.hc_mult * self.cfg.dim, self.cfg.dim], dim=-1)
            key = key.float().unflatten(-1, (self.cfg.hc_mult, self.cfg.dim))
            qw_ste = self.engram_q_w + (self.engram_q_w.detach().to(torch.bfloat16).float() - self.engram_q_w.detach())
            kw_ste = self.engram_k_w + (self.engram_k_w.detach().to(torch.bfloat16).float() - self.engram_k_w.detach())
            weight = qw_ste * kw_ste
        else:
            with torch.no_grad():
                kv = stage_mxfp8_linear(emb_gpu, self.engram_wkv)
                key, value = kv.split([self.cfg.hc_mult * self.cfg.dim, self.cfg.dim], dim=-1)
                key = key.float().unflatten(-1, (self.cfg.hc_mult, self.cfg.dim))
                weight = self.engram_q_w.detach().to(torch.bfloat16).float() * self.engram_k_w.detach().to(torch.bfloat16).float()
        hf = h.float()
        rstd = torch.rsqrt(hf.square().mean(-1) + self.cfg.norm_eps) * torch.rsqrt(key.square().mean(-1) + self.cfg.norm_eps)
        dot = (hf * weight * key).sum(-1) * rstd * (self.cfg.dim**-0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        return (hf + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(h.dtype)

    def _run_attn_block(
        self, h: torch.Tensor, pre_mix: torch.Tensor, emb_gpu: torch.Tensor | None,
        freqs_swa: torch.Tensor, freqs_comp: torch.Tensor, shared_state: dict[str, Any],
        *, is_backward_recompute: bool = False, compress_kv_grad: bool = False,
        bwd_extras: dict[str, Any] | None = None,
    ):
        if emb_gpu is not None:
            h = self._run_engram(h, emb_gpu)
        residual = h
        attn_pre, attn_post, attn_comb = self._hc_mixes(h, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        x = torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=2).to(h.dtype)
        x = _ste_rmsnorm(x, self.attn_norm_w, self.cfg.norm_eps)

        bsz, seqlen, _ = x.shape
        rd = self.cfg.rope_head_dim
        freqs_cis = freqs_comp[:seqlen] if self.compress_ratio else freqs_swa[:seqlen]

        qr = _ste_rmsnorm(stage_mxfp8_linear(x, self.wq_a), self.q_norm_w, self.cfg.norm_eps)
        q = stage_mxfp8_linear(qr, self.wq_b).unflatten(-1, (self.cfg.n_heads, self.cfg.head_dim))
        q = _apply_rope_tail_fast(q, rd, freqs_cis)

        kv_win = _ste_rmsnorm(stage_mxfp8_linear(x, self.wkv), self.kv_norm_w, self.cfg.norm_eps)
        kv_win = _apply_rope_tail_fast(kv_win, rd, freqs_cis)
        kv_win_q = act_quant_qdq(kv_win, block_size=32, inplace=False)
        kv_win = kv_win + (kv_win_q - kv_win).detach()
        topk_idxs = _get_window_topk_idxs(self.cfg.window_size, bsz, seqlen, self.device)

        use_comp_grad = False
        if self.compress_ratio:
            ratio = self.compress_ratio
            compress_len = seqlen // ratio
            if not is_backward_recompute:
                with torch.no_grad():
                    latent = None
                    if self.is_kv_source:
                        if ratio == 1:
                            latent = _rms_norm(F.linear(x, self.comp_wkv), self.comp_norm_w, self.cfg.norm_eps)
                        else:
                            xf = x.float()
                            cutoff = seqlen - (seqlen % ratio)
                            if cutoff > 0:
                                kvc = F.linear(xf[:, :cutoff], self.comp_wkv).unflatten(1, (-1, ratio))
                                scc = F.linear(xf[:, :cutoff], self.comp_wgate).unflatten(1, (-1, ratio))
                                pooled = (kvc * scc.softmax(dim=2)).sum(dim=2)
                                latent = _rms_norm(pooled.to(x.dtype), self.comp_norm_w, self.cfg.norm_eps)
                    if self.is_index_source:
                        if compress_len == 0:
                            comp_idxs = torch.empty(bsz, seqlen, 0, dtype=torch.int32, device=self.device)
                        else:
                            if self.is_kv_source and latent is not None:
                                freqs_k = freqs_cis[: seqlen - (seqlen % ratio) : ratio]
                                k_idx = _rms_norm(F.linear(latent, self.idx_wk), self.idx_k_norm_w, self.cfg.norm_eps)
                                k_idx = _apply_rope_tail(k_idx, rd, freqs_k)
                                k_idx = fp4_act_quant_qdq(k_idx, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu)
                                shared_state["index_k"] = k_idx
                            idx_wqb_bf16 = _ste_mxfp8_32x32(self.idx_wq_b.detach()).to(qr.dtype)
                            q_idx = _fp8_linear(qr, idx_wqb_bf16).unflatten(-1, (self.cfg.index_n_heads, self.cfg.index_head_dim))
                            q_idx = _apply_rope_tail(q_idx, rd, freqs_cis)
                            q_idx = fp4_act_quant_qdq(q_idx, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu)
                            index_k = shared_state["index_k"]
                            weights = F.linear(x, self.idx_weights_proj.detach().to(x.dtype)) * (
                                (self.cfg.index_head_dim**-0.5) * (self.cfg.index_n_heads**-0.5)
                            )
                            idx_score = torch.einsum("bshd,btd->bsht", q_idx, index_k)
                            idx_score = (idx_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
                            compress_lens = (torch.arange(1, seqlen + 1, device=self.device) // ratio).unsqueeze(-1)
                            idx_score.masked_fill_(torch.arange(compress_len, device=self.device) >= compress_lens, -torch.inf)
                            if self.is_candidate_source:
                                shared_state["candidates"] = _select_candidate_blocks(
                                    idx_score, compress_lens, self.cfg.candidate_topk_blocks, self.cfg.candidate_block_size
                                )
                            elif self.uses_candidates:
                                idx_score = idx_score.masked_fill(~shared_state["candidates"], -torch.inf)
                            topk = min(self.cfg.index_topk, compress_len)
                            idxs = idx_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
                            comp_idxs = torch.where(idxs < compress_lens, idxs + kv_win.size(1), -1).int()
                        shared_state["topk_idxs"] = comp_idxs
                    else:
                        comp_idxs = shared_state["topk_idxs"]
                    if self.is_kv_source and latent is not None:
                        freqs_k = freqs_cis[: seqlen - (seqlen % ratio) : ratio]
                        lat_rot = _apply_rope_tail(latent, rd, freqs_k)
                        lat_q = fp4_act_quant_qdq(lat_rot, block_size=16, inplace=False, scale_dtype=torch.float8_e4m3fn)
                        shared_state["compress_kv"] = lat_q
            else:
                comp_idxs = shared_state["topk_idxs"]

            if compress_len > 0:
                if is_backward_recompute and compress_kv_grad:
                    use_comp_grad = True
                    if self.is_kv_source:
                        if ratio == 1:
                            lat = _rms_norm(F.linear(x, self.comp_wkv), self.comp_norm_w, self.cfg.norm_eps)
                        else:
                            xf = x.float()
                            cutoff = seqlen - (seqlen % ratio)
                            kvc = F.linear(xf[:, :cutoff], self.comp_wkv).unflatten(1, (-1, ratio))
                            scc = F.linear(xf[:, :cutoff], self.comp_wgate).unflatten(1, (-1, ratio))
                            pooled = (kvc * scc.softmax(dim=2)).sum(dim=2)
                            lat = _rms_norm(pooled.to(x.dtype), self.comp_norm_w, self.cfg.norm_eps)
                        freqs_k = freqs_cis[: seqlen - (seqlen % ratio) : ratio]
                        lat_rot = _apply_rope_tail(lat, rd, freqs_k)
                        lat_q = fp4_act_quant_qdq(lat_rot, block_size=16, inplace=False, scale_dtype=torch.float8_e4m3fn)
                        comp_kv_used = lat_rot + (lat_q - lat_rot).detach()
                        k_idx_used = None
                        if self.is_index_source:
                            k_idx_raw = _rms_norm(F.linear(lat, self.idx_wk), self.idx_k_norm_w, self.cfg.norm_eps)
                            k_idx_rot = _apply_rope_tail(k_idx_raw, rd, freqs_k)
                            k_idx_q = fp4_act_quant_qdq(k_idx_rot, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu)
                            k_idx_used = k_idx_rot + (k_idx_q - k_idx_rot).detach()
                        if bwd_extras is not None:
                            bwd_extras["kind"] = "source"
                            bwd_extras["comp_kv"] = comp_kv_used
                            bwd_extras["index_k"] = k_idx_used
                    else:
                        comp_kv_used = shared_state["compress_kv"].detach().requires_grad_(True)
                        if bwd_extras is not None:
                            bwd_extras["kind"] = "leaf"
                            bwd_extras["comp_kv"] = comp_kv_used
                    kv_all = torch.cat((kv_win, comp_kv_used), dim=1)
                else:
                    kv_all = torch.cat((kv_win, shared_state["compress_kv"]), dim=1)
                topk_idxs = torch.cat((topk_idxs, comp_idxs), dim=-1)
            else:
                kv_all = kv_win
        else:
            kv_all = kv_win

        if use_comp_grad:
            o = sparse_attn_rooftop_v41(
                q, kv_all, self.attn_sink, topk_idxs, self.softmax_scale,
                kv_grad_limit=kv_all.shape[1], window_size=self.cfg.window_size,
            )
        else:
            o = sparse_attn_rooftop(
                q, kv_all, self.attn_sink, topk_idxs, self.softmax_scale,
                kv_grad_limit=seqlen, window_size=self.cfg.window_size,
            )
        o = _apply_rope_tail_fast(o, rd, freqs_cis, inverse=True)
        o = o.view(bsz, seqlen, self.cfg.o_groups, -1)
        o_q = act_quant_qdq(o, block_size=32, inplace=False)
        o = o + (o_q - o).detach()
        o = stage_mxfp8_wo_a(o, self.wo_a, self.cfg.o_groups, self.cfg.o_lora_rank)
        attn_out = stage_mxfp8_linear(o.flatten(2), self.wo_b)

        h_mid = (
            attn_post.unsqueeze(-1) * attn_out.float().unsqueeze(-2)
            + torch.sum(attn_comb.unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2)
        ).to(h.dtype)

        x_moe_in = torch.sum(attn_pre.unsqueeze(-1) * h_mid.float(), dim=2).to(h.dtype)
        x_moe_in = _ste_rmsnorm(x_moe_in, self.ffn_norm_w, self.cfg.norm_eps)
        return h_mid, attn_pre, x_moe_in, (qr, x)

    def _compute_idx_aux_grads(
        self, qr_det: torch.Tensor, x_det: torch.Tensor, freqs_comp: torch.Tensor,
        shared_state: dict[str, Any], t_idx_ids: torch.Tensor, t_idx_probs: torch.Tensor,
        stride: int, scale: float, *, dk_idx_out: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, float]:
        ratio = self.compress_ratio
        seqlen = x_det.shape[1]
        compress_len = seqlen // ratio
        if compress_len <= 0 or scale <= 0.0:
            return None, None, 0.0
        rd = self.cfg.rope_head_dim
        freqs_cis = freqs_comp[:seqlen]
        qr_sub = qr_det[:, stride - 1 :: stride]
        x_sub = x_det[:, stride - 1 :: stride]
        freqs_sub = freqs_cis[stride - 1 :: stride]
        pos_sub = torch.arange(stride, seqlen + 1, stride, device=self.device)
        compress_lens_sub = (pos_sub // ratio).unsqueeze(-1)
        invalid_all = torch.arange(compress_len, device=self.device)[None, :] >= compress_lens_sub
        valid_q_all = (~invalid_all).any(dim=-1)
        n_valid_tot = int(valid_q_all.sum().item())
        if n_valid_tot == 0:
            return None, None, 0.0

        d_qr_full = torch.zeros_like(qr_det)
        d_x_full = torch.zeros_like(x_det)
        want_dk = dk_idx_out is not None
        d_ik_acc = torch.zeros_like(shared_state["index_k"], dtype=torch.float32) if want_dk else None
        loss_val = 0.0
        s_sub = qr_sub.shape[1]
        index_k_base = shared_state["index_k"].detach().float()
        with torch.enable_grad():
            for c0 in range(0, s_sub, 256):
                c1 = min(c0 + 256, s_sub)
                vq_c = valid_q_all[c0:c1]
                if not vq_c.any():
                    continue
                vq_c_cpu = vq_c.cpu()
                qr_c = qr_sub[:, c0:c1].detach().requires_grad_(True)
                x_c = x_sub[:, c0:c1].detach().requires_grad_(True)
                ik_c = index_k_base.detach().requires_grad_(True) if want_dk else index_k_base
                fr_c = freqs_sub[c0:c1]
                qr_c_q = act_quant_qdq(qr_c, block_size=32, inplace=False)
                qr_c_q = qr_c + (qr_c_q - qr_c).detach()
                wqb_ste = _ste_mxfp8_32x32(self.idx_wq_b).to(qr_c_q.dtype)
                q_idx = F.linear(qr_c_q, wqb_ste).unflatten(-1, (self.cfg.index_n_heads, self.cfg.index_head_dim))
                q_idx = _apply_rope_tail(q_idx, rd, fr_c)
                q_idx_q = fp4_act_quant_qdq(q_idx, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu)
                q_idx = q_idx + (q_idx_q - q_idx).detach()
                wp_ste = self.idx_weights_proj + (self.idx_weights_proj.detach().to(torch.bfloat16).float() - self.idx_weights_proj.detach())
                weights = F.linear(x_c.float(), wp_ste) * ((self.cfg.index_head_dim**-0.5) * (self.cfg.index_n_heads**-0.5))
                idx_sc = torch.einsum("bshd,btd->bsht", q_idx.float(), ik_c)
                idx_sc = (F.relu(idx_sc) * weights.float().unsqueeze(-1)).sum(dim=2)
                idx_sc = idx_sc.masked_fill(invalid_all[c0:c1].unsqueeze(0), -1e9)
                sc_v = idx_sc[:, vq_c].reshape(-1, compress_len)
                ti_v = t_idx_ids[:, c0:c1][:, vq_c_cpu].reshape(-1, t_idx_ids.shape[-1]).to(device=self.device, dtype=torch.long).clamp(0, compress_len - 1)
                tp_v = t_idx_probs[:, c0:c1][:, vq_c_cpu].reshape(-1, t_idx_probs.shape[-1]).to(device=self.device, dtype=torch.float32)
                w_c = float(vq_c.sum().item()) / float(n_valid_tot)
                l_c = tail_exact_sparse_kl_dense(sc_v, ti_v, tp_v) * w_c
                loss_val += float(l_c.item())
                grad_inputs = [qr_c, x_c]
                if want_dk:
                    grad_inputs.append(ik_c)
                if self.wave2_active and self.idx_wq_b.requires_grad:
                    grad_inputs.extend([self.idx_wq_b, self.idx_weights_proj])
                gs = torch.autograd.grad(l_c * scale, grad_inputs)
                g_qr, g_x = gs[0], gs[1]
                off = 2
                if want_dk:
                    d_ik_acc.add_(gs[off])
                    off += 1
                if self.wave2_active and self.idx_wq_b.requires_grad:
                    g_wqb, g_wp = gs[off], gs[off + 1]
                    self.idx_wq_b.grad = g_wqb if self.idx_wq_b.grad is None else self.idx_wq_b.grad.add_(g_wqb)
                    self.idx_weights_proj.grad = g_wp if self.idx_weights_proj.grad is None else self.idx_weights_proj.grad.add_(g_wp)
                d_qr_full[:, stride - 1 :: stride][:, c0:c1] = g_qr
                d_x_full[:, stride - 1 :: stride][:, c0:c1] = g_x
                del qr_c, x_c, ik_c, qr_c_q, wqb_ste, q_idx, q_idx_q, wp_ste, weights, idx_sc, sc_v, ti_v, tp_v, l_c, gs, g_qr, g_x
        if want_dk and d_ik_acc is not None:
            dk_idx_out.append(d_ik_acc)
        return d_qr_full, d_x_full, loss_val

    def _run_shared_and_combine(self, h_mid: torch.Tensor, x_moe_in: torch.Tensor, y_routed: torch.Tensor):
        ffn_pre, ffn_post, ffn_comb = self._hc_mixes(h_mid, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        g_sh = stage_mxfp8_linear(x_moe_in, self.shared_w1).float().clamp(max=self.cfg.swiglu_limit)
        u_sh = stage_mxfp8_linear(x_moe_in, self.shared_w3).float().clamp(min=-self.cfg.swiglu_limit, max=self.cfg.swiglu_limit)
        y_sh = stage_mxfp8_linear((F.silu(g_sh) * u_sh).to(x_moe_in.dtype), self.shared_w2)
        y_ffn = y_sh.float() + y_routed.float()
        h_out = (
            ffn_post.unsqueeze(-1) * y_ffn.unsqueeze(-2)
            + torch.sum(ffn_comb.unsqueeze(-1) * h_mid.float().unsqueeze(-2), dim=2)
        ).to(h_mid.dtype)
        return h_out, ffn_pre, ffn_post.detach()

    @torch.no_grad()
    def route_tokens(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = F.linear(x_flat.float(), self.gate_w.detach().to(torch.bfloat16).float())
        scores = F.softplus(scores).sqrt()
        indices = (scores + self.gate_bias).topk(self.cfg.n_activated_experts, dim=-1).indices
        weights = scores.gather(1, indices)
        weights = (weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)) * self.cfg.route_scale
        return indices, weights


class DS41RooftopFullModel(nn.Module):
    """Full 40-layer DS-4.1 model on 16 GPUs (`EP=16`), replicated `DP=2` across 2 nodes (`0%` pipeline bubble!)."""

    def __init__(
        self,
        snapshot_dir: Path,
        sidecar_dir: Path,
        device: torch.device,
        local_rank: int,
        ep_world: int,
        dp_rank: int,
        dp_world: int,
        ep_group,
        dp_group,
        *,
        max_seq_len: int = 8192,
        alloc_act_cache: bool = True,
        freeze_engram: bool = True,
    ):
        super().__init__()
        self.cfg = DS41Config.from_snapshot(snapshot_dir)
        self.device = device
        self.local_rank = local_rank
        self.ep_world = ep_world
        self.dp_rank = dp_rank
        self.dp_world = dp_world
        self.ep_group = ep_group
        self.dp_group = dp_group
        self.n_layers = 40
        self.freeze_engram = bool(freeze_engram)

        loader = _ShardLoader(snapshot_dir)
        self.hasher = EngramHasher(self.cfg, snapshot_dir)
        self.engram_tables: dict[int, FastEngramTable] = {}
        for lid in self.cfg.engram_layer_ids:
            wk = f"layers.{lid}.engram.embed.weight"
            sk = f"layers.{lid}.engram.embed.scale"
            tbl = FastEngramTable(loader.shard_path(wk), wk, loader.shard_path(sk), sk)
            assert "DeepSeek-V4.1-Flash-1214" in str(tbl._source_path.resolve())
            self.engram_tables[lid] = tbl
        self.embed_w_cpu = loader.get("embed.weight").contiguous().to(dtype=torch.bfloat16)
        self.register_buffer("head_w", loader.get("head.weight").contiguous().to(device, dtype=torch.bfloat16), persistent=False)
        self.norm_w = nn.Parameter(loader.get("norm.weight").to(device, dtype=torch.float32))

        t0 = time.perf_counter()
        self.layers = nn.ModuleList([
            DS41RooftopLayer(
                lid, self.cfg, loader, sidecar_dir, device, local_rank, ep_world, ep_group,
                self.engram_tables, store_packed_w=False,
            )
            for lid in range(self.n_layers)
        ])
        torch.cuda.synchronize(device)
        if local_rank == 0:
            vram = torch.cuda.memory_allocated(device) / (1024**3)
            print(
                f"[DP={dp_rank} FULL-40L QAD-v2] Loaded 40L (EP={ep_world}, packed_codes={_rooftop_moe.PACKED_CODES_MODE}, "
                f"freeze_engram={self.freeze_engram}) in {time.perf_counter()-t0:.1f}s | VRAM={vram:.2f} GiB",
                flush=True,
            )

        self.freqs_swa = _precompute_freqs_cis(
            self.cfg.rope_head_dim, max_seq_len, 0, self.cfg.rope_theta,
            self.cfg.rope_factor, self.cfg.beta_fast, self.cfg.beta_slow, device,
        )
        self.freqs_comp = _precompute_freqs_cis(
            self.cfg.rope_head_dim, max_seq_len, self.cfg.original_seq_len, self.cfg.compress_rope_theta,
            self.cfg.rope_factor, self.cfg.beta_fast, self.cfg.beta_slow, device,
        )

        if alloc_act_cache:
            self._h_in_gpu = [torch.empty((max_seq_len, self.cfg.hc_mult, self.cfg.dim), dtype=torch.bfloat16, device=device) for _ in range(self.n_layers)]
            self._pre_mix_gpu = [torch.empty((max_seq_len, self.cfg.hc_mult), dtype=torch.float32, device=device) for _ in range(self.n_layers)]
            self._x_orig_gpu = [torch.empty((max_seq_len, self.cfg.dim), dtype=torch.bfloat16, device=device) for _ in range(self.n_layers)]
            self._x_packed_gpu = [torch.empty((max_seq_len, self.cfg.dim + self.cfg.dim // 32), dtype=torch.uint8, device=device) for _ in range(self.n_layers)]
            self._y_routed_gpu = [torch.empty((max_seq_len, self.cfg.dim), dtype=torch.bfloat16, device=device) for _ in range(self.n_layers)]
            self._ffn_post_gpu = [torch.empty((max_seq_len, self.cfg.hc_mult), dtype=torch.float32, device=device) for _ in range(self.n_layers)]
        else:
            self._h_in_gpu = self._pre_mix_gpu = self._x_orig_gpu = self._x_packed_gpu = self._y_routed_gpu = self._ffn_post_gpu = []

    @torch.no_grad()
    def init_from_qad_ckpt(self, ckpt_s0: Path, ckpt_s1: Path, *, load_experts: bool = False) -> None:
        """Warm-start dense carriers, norms, mHC, and Wave-2 params (optionally experts too) from an earlier stage."""
        dev = self.device
        for s_idx, ckpt_dir, l0, l1 in ((0, ckpt_s0, 0, 20), (1, ckpt_s1, 20, 40)):
            if load_experts:
                for lid in range(l0, l1):
                    p_exp = ckpt_dir / "trellismx_experts" / f"layer-{lid:03d}-rank-{self.local_rank:02d}.pt"
                    rec = torch.load(p_exp, map_location="cpu", weights_only=False)
                    self.layers[lid].expert_store.restore_local_packed(rec["bvt32_packed"])
            sf_path = ckpt_dir / f"stage{s_idx}_carriers_and_norms.safetensors"
            sd = load_file(str(sf_path), device="cpu")
            if s_idx == 1 and "norm.weight" in sd:
                self.norm_w.data.copy_(sd["norm.weight"].to(dev, dtype=torch.float32))
            for lid in range(l0, l1):
                layer = self.layers[lid]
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
                    w_bf16 = mxfp8_dequant_carrier_triton(wq, ws)
                    n_loc = carrier.N_loc
                    carrier.w_master_shard.data.copy_(w_bf16.narrow(0, self.local_rank * n_loc, n_loc).float())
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
                    self._wave2_ever_active = True
                if layer.is_index_source and f"{pfx}.attn.indexer.wq_b.weight" in sd:
                    iq = sd[f"{pfx}.attn.indexer.wq_b.weight"].to(dev)
                    isc = sd[f"{pfx}.attn.indexer.wq_b.scale"].to(dev)
                    N_i, K_i = iq.shape
                    sc_f = isc.to(torch.float32) if isc.dtype == torch.float8_e8m0fnu else torch.exp2(isc.to(torch.float32) - 127.0)
                    w_i = iq.to(torch.float32).view(N_i // 32, 32, K_i // 32, 32) * sc_f[:, None, :, None]
                    layer.idx_wq_b.data.copy_(w_i.reshape(N_i, K_i))
                    self._wave2_ever_active = True
                if layer.is_index_source and f"{pfx}.attn.indexer.weights_proj.weight" in sd:
                    layer.idx_weights_proj.data.copy_(sd[f"{pfx}.attn.indexer.weights_proj.weight"].to(dev, dtype=torch.float32))
                if layer.engram_table is not None:
                    if f"{pfx}.engram.q_weight" in sd:
                        layer.engram_q_w.data.copy_(sd[f"{pfx}.engram.q_weight"].to(dev, dtype=torch.float32))
                    if f"{pfx}.engram.k_weight" in sd:
                        layer.engram_k_w.data.copy_(sd[f"{pfx}.engram.k_weight"].to(dev, dtype=torch.float32))
        self.refresh_all_carriers_and_scales()
        if self.local_rank == 0:
            print(f"[DP={self.dp_rank} WARM-START] Loaded dense/norm/Wave-2 weights from {ckpt_s0} & {ckpt_s1} (load_experts={load_experts})", flush=True)

    def all_carriers(self) -> list[StageMXFP8CarrierRooftop]:
        return [c for l in self.layers for c in l.carriers()]

    def carrier_params(self) -> list[nn.Parameter]:
        return [c.w_master_shard for c in self.all_carriers()]

    def non_source_norm_hc_params(self) -> list[nn.Parameter]:
        out = [self.norm_w]
        for l in self.layers:
            for p in l.norm_hc_params():
                if l.is_index_source and p is l.attn_norm_w:
                    continue
                out.append(p)
        return out

    def source_attn_norm_params(self) -> list[nn.Parameter]:
        return [l.attn_norm_w for l in self.layers if l.is_index_source]

    def norm_hc_params(self) -> list[nn.Parameter]:
        return self.non_source_norm_hc_params() + self.source_attn_norm_params()

    def coupled_local_scale_params(self) -> list[nn.Parameter]:
        return [p for l in self.layers for p in l.expert_store.coupled_local_params()]

    def router_params(self) -> list[nn.Parameter]:
        return [l.gate_w for l in self.layers]

    def indexer_params(self) -> list[nn.Parameter]:
        return [p for l in self.layers if l.is_index_source for p in (l.idx_wq_b, l.idx_weights_proj)]

    def engram_sharded_carriers(self) -> list[StageMXFP8CarrierRooftop]:
        if self.freeze_engram:
            return []
        return [l.engram_wkv for l in self.layers if l.engram_table is not None]

    def engram_sharded_params(self) -> list[nn.Parameter]:
        return [c.w_master_shard for c in self.engram_sharded_carriers()]

    def engram_replicated_params(self) -> list[nn.Parameter]:
        if self.freeze_engram:
            return []
        return [p for l in self.layers if l.engram_table is not None for p in (l.engram_q_w, l.engram_k_w)]

    def set_wave2_active(self, active: bool) -> None:
        self._wave2_active = active
        for l in self.layers:
            l.wave2_active = active
            l.gate_w.requires_grad_(active)
            if l.is_index_source:
                l.idx_wq_b.requires_grad_(active)
                l.idx_weights_proj.requires_grad_(active)
            if l.engram_table is not None:
                en_act = active and (not self.freeze_engram)
                l.engram_wkv.w_master_shard.requires_grad_(en_act)
                l.engram_q_w.requires_grad_(en_act)
                l.engram_k_w.requires_grad_(en_act)

    @torch.no_grad()
    def refresh_carriers_only(self) -> None:
        carriers = self.all_carriers()
        if (not self.freeze_engram) and (getattr(self, "_wave2_ever_active", False) or getattr(self, "_wave2_active", False)):
            carriers = carriers + self.engram_sharded_carriers()
        batch_refresh_rooftop_carriers(carriers, self.ep_group, self.ep_world)

    @torch.no_grad()
    def refresh_all_carriers_and_scales(self) -> None:
        for l in self.layers:
            l.expert_store.sync_scales_and_coscale_()
        self.refresh_carriers_only()

    def forward_backward_microbatch(
        self,
        mb: dict[str, Any],
        *,
        inv_global_mb: float,
        w_logit_prompt: float,
        w_logit_asst: float,
        w_logit_raw: float,
        w_logit_norm: float,
        hmse_prompt: float,
        hmse_asst: float,
        hmse_raw: float,
        nobos_mask_len: int,
        w_kl_fwd: float,
        w_kl_rev: float,
        rev_eps: float,
        w_fr: float,
        fr_tau: float,
        fr_topk: int,
        w_peak: float,
        peak_p_thresh: float,
        peak_margin: float,
        idx_aux_weight: float,
        router_kl_weight: float,
        fp8_grad_a2a: bool,
        compress_kv_grad: bool,
        step_state: TrellisMoEStepState,
    ) -> dict[str, float]:
        ids_cpu = mb["input_ids"]
        B, S = ids_cpu.shape
        T = B * S
        engram_embs = {
            lid: FastEngramTable.dequant_parts_to_device(parts, self.device)
            for lid, parts in mb["engram_parts"].items()
        }
        # When engram_wkv is frozen, Wave-2 adds only ~0.15 GiB, so CACHE_X_RECV_IN_META stays ON for all 4K steps!
        prev_cache_flag = _rooftop_moe.CACHE_X_RECV_IN_META
        w2_heavy = getattr(self, "_wave2_active", False) and (not self.freeze_engram)
        _rooftop_moe.CACHE_X_RECV_IN_META = prev_cache_flag and (T <= 4096) and (not w2_heavy)

        with torch.no_grad():
            h = F.embedding(ids_cpu.long(), self.embed_w_cpu).to(device=self.device)
            h = h.unsqueeze(2).repeat(1, 1, self.cfg.hc_mult, 1)
            pre_mix = h.new_zeros(B, S, self.cfg.hc_mult, dtype=torch.float32)
            pre_mix[:, :, 0] = 1.0

            shared_snaps: list[dict[str, Any]] = []
            routing_meta: list[tuple] = []
            shared_state: dict[str, Any] = {}
            for idx_l, layer in enumerate(self.layers):
                self._h_in_gpu[idx_l][:T].copy_(h.reshape(T, self.cfg.hc_mult, self.cfg.dim))
                self._pre_mix_gpu[idx_l][:T].copy_(pre_mix.reshape(T, self.cfg.hc_mult))
                h_mid, _, x_moe_in, _ = layer._run_attn_block(
                    h, pre_mix, engram_embs.get(layer.layer_id), self.freqs_swa, self.freqs_comp, shared_state,
                    is_backward_recompute=False,
                )
                shared_snaps.append({k: shared_state[k] for k in ("compress_kv", "topk_idxs", "index_k", "candidates") if k in shared_state})
                x_flat = x_moe_in.reshape(T, self.cfg.dim)
                self._x_orig_gpu[idx_l][:T].copy_(x_flat)
                indices, route_w = layer.route_tokens(x_flat)
                y_routed_flat, r_meta, x_packed_l = _stage_bvt4_moe_forward_only(
                    x_flat, indices, route_w, layer.expert_store, self.ep_group, self.ep_world,
                    None, None, return_x_packed=True,
                )
                routing_meta.append(r_meta)
                if not _rooftop_moe.CACHE_X_RECV_IN_META and x_packed_l is not None:
                    self._x_packed_gpu[idx_l][:T].copy_(x_packed_l)
                del x_packed_l
                self._y_routed_gpu[idx_l][:T].copy_(y_routed_flat)
                h, pre_mix, ffn_post_f = layer._run_shared_and_combine(h_mid, x_moe_in, y_routed_flat.view(B, S, self.cfg.dim))
                self._ffn_post_gpu[idx_l][:T].copy_(ffn_post_f.reshape(T, self.cfg.hc_mult))

        _rooftop_moe.CACHE_X_RECV_IN_META = prev_cache_flag

        # --- QAD v2 Role-Decoupled Composite Loss & Head Backward ---
        h_last = h.detach().requires_grad_(True)
        pm_last = pre_mix.detach().requires_grad_(True)
        h_out_pre = torch.sum(pm_last.unsqueeze(-1) * h_last.float(), dim=2).to(h_last.dtype)
        h_out = _ste_rmsnorm(h_out_pre, self.norm_w, self.cfg.norm_eps)
        h_pred = h_out[:, :-1, :].reshape(-1, self.cfg.dim)
        n_pos = int(h_pred.shape[0])
        d_h_pred = torch.empty_like(h_pred)
        h_t_flat = mb["h_final"].reshape(-1, self.cfg.dim).to(self.device, non_blocking=True)
        roles_gpu = mb["target_roles"].to(self.device, non_blocking=True)  # int8 [n_pos]

        is_prompt = roles_gpu <= 2
        is_asst = (roles_gpu == 3) | (roles_gpu == 4)
        is_raw = roles_gpu == 5

        w_logit_pos = torch.empty((n_pos,), dtype=torch.float32, device=self.device)
        w_logit_pos[is_prompt] = float(w_logit_prompt)
        w_logit_pos[is_asst] = float(w_logit_asst)
        w_logit_pos[is_raw] = float(w_logit_raw)

        w_hmse_pos = torch.empty((n_pos,), dtype=torch.float32, device=self.device)
        w_hmse_pos[is_prompt] = float(hmse_prompt)
        w_hmse_pos[is_asst] = float(hmse_asst)
        w_hmse_pos[is_raw] = float(hmse_raw)

        valid_pos = torch.ones((n_pos,), dtype=torch.bool, device=self.device)
        if (not mb["has_bos"]) and nobos_mask_len > 0:
            m_end = min(int(nobos_mask_len), n_pos)
            w_logit_pos[:m_end] = 0.0
            w_hmse_pos[:m_end] = 0.0
            valid_pos[:m_end] = False

        # Scale per-position logit weights by fixed corpus mean `w_logit_norm` and global step normalizer
        pos_logit_scale = w_logit_pos * (inv_global_mb / (float(n_pos) * max(float(w_logit_norm), 1e-6)))
        h_t_norm2 = float(h_t_flat.float().pow(2).mean().clamp_min(1e-6).item())
        hmse_base = inv_global_mb * (2.0 / (float(n_pos * self.cfg.dim) * h_t_norm2))
        pos_hmse_scale = w_hmse_pos * hmse_base

        # Accumulators for clean per-role & composite diagnostics
        kl_all_s, rev_all_s, fr_all_s, peak_all_s, hmse_s = 0.0, 0.0, 0.0, 0.0, 0.0
        n_asst_v, kl_asst_s, rev_asst_s = 0.0, 0.0, 0.0
        n_raw_v, kl_raw_s = 0.0, 0.0
        n_prm_v, kl_prm_s = 0.0, 0.0
        n_val_tot = 0.0
        chunk_sz = 512

        with torch.no_grad():
            for s0 in range(0, n_pos, chunk_sz):
                s1 = min(s0 + chunk_sz, n_pos)
                hc_bf = h_pred[s0:s1].to(torch.bfloat16)
                ht_bf = h_t_flat[s0:s1].to(torch.bfloat16)
                diff_h = hc_bf.float() - ht_bf.float()
                hmse_s += float(diff_h.pow(2).mean().item()) / h_t_norm2 * (float(s1 - s0) / float(n_pos))

                z_t = F.linear(ht_bf, self.head_w)
                z_s = F.linear(hc_bf, self.head_w)
                d_z, m_c = compute_composite_logit_loss_and_grad(
                    z_t, z_s, pos_logit_scale[s0:s1],
                    w_kl_fwd=w_kl_fwd, w_kl_rev=w_kl_rev, rev_eps=rev_eps,
                    w_fr=w_fr, fr_tau=fr_tau, fr_topk=fr_topk,
                    w_peak=w_peak, peak_p_thresh=peak_p_thresh, peak_margin=peak_margin,
                )
                del z_t, z_s

                vc = valid_pos[s0:s1]
                nv = float(vc.sum().item())
                if nv > 0.0:
                    n_val_tot += nv
                    kl_c = m_c["kl_fwd"]
                    rev_c = m_c["kl_rev"]
                    kl_all_s += float(kl_c[vc].sum().item())
                    rev_all_s += float(rev_c[vc].sum().item())
                    fr_all_s += float(m_c["fr"][vc].sum().item())
                    peak_all_s += float(m_c["peak"][vc].sum().item())

                    ma = is_asst[s0:s1] & vc
                    if bool(ma.any()):
                        n_asst_v += float(ma.sum().item())
                        kl_asst_s += float(kl_c[ma].sum().item())
                        rev_asst_s += float(rev_c[ma].sum().item())
                    mr = is_raw[s0:s1] & vc
                    if bool(mr.any()):
                        n_raw_v += float(mr.sum().item())
                        kl_raw_s += float(kl_c[mr].sum().item())
                    mp = is_prompt[s0:s1] & vc
                    if bool(mp.any()):
                        n_prm_v += float(mp.sum().item())
                        kl_prm_s += float(kl_c[mp].sum().item())
                del m_c

                d_h_c = torch.matmul(d_z.to(torch.bfloat16), self.head_w).float()
                del d_z
                w_hc = pos_hmse_scale[s0:s1]
                if bool((w_hc > 0.0).any()):
                    d_h_c.add_(diff_h * w_hc.unsqueeze(1))
                d_h_pred[s0:s1] = d_h_c.to(d_h_pred.dtype)
                del hc_bf, ht_bf, diff_h, d_h_c
        del h_t_flat, roles_gpu, is_prompt, is_asst, is_raw, w_logit_pos, w_hmse_pos, valid_pos, pos_logit_scale, pos_hmse_scale

        d_h_out = torch.zeros_like(h_out)
        d_h_out[:, :-1, :] = d_h_pred.view(B, S - 1, self.cfg.dim)
        torch.autograd.backward([h_out], [d_h_out])
        d_h = h_last.grad.detach()
        d_pre_mix = pm_last.grad.detach()
        del h_last, pm_last, h_out, h_out_pre, h_pred, d_h_pred, d_h_out

        # --- Full 40-Layer Backward Sweep ---
        idx_aux_total = 0.0
        idx_ids_mb, idx_probs_mb, idx_stride = mb["idx_topk_ids"], mb["idx_topk_probs"], mb["idx_stride"]
        d_comp_kv_acc: torch.Tensor | None = None
        d_index_k_acc: torch.Tensor | None = None
        for idx_l in range(self.n_layers - 1, -1, -1):
            layer = self.layers[idx_l]
            x_orig_l = self._x_orig_gpu[idx_l][:T]
            x_packed_l = self._x_packed_gpu[idx_l][:T]
            y_out_l = self._y_routed_gpu[idx_l][:T]
            ffn_post_l = self._ffn_post_gpu[idx_l][:T].view(B, S, self.cfg.hc_mult)
            d_y_routed = (d_h.float() * ffn_post_l.unsqueeze(-1)).sum(dim=2).reshape(T, self.cfg.dim)
            del ffn_post_l

            rm_l = routing_meta[idx_l]
            routing_meta[idx_l] = ()
            wave2_router = bool(layer.wave2_active and layer.gate_w.requires_grad)
            moe_bwd_out = _stage_bvt4_moe_backward_and_step(
                x_orig_l, x_packed_l, y_out_l, d_y_routed, rm_l, layer.expert_store,
                step_state, self.ep_group, self.ep_world, None, None,
                fp8_grad_a2a=fp8_grad_a2a, return_d_wts=wave2_router,
            )
            if wave2_router:
                d_x_moe_routed_flat, d_wts_l = moe_bwd_out
                indices_l = rm_l[0]
                with torch.enable_grad():
                    x_r = x_orig_l.detach().float().requires_grad_(True)
                    gw_ste = layer.gate_w + (layer.gate_w.detach().to(torch.bfloat16).float() - layer.gate_w.detach())
                    sc_r = F.softplus(F.linear(x_r, gw_ste)).clamp_min(1e-12).sqrt()
                    w_sel = sc_r.gather(1, indices_l)
                    w_norm = (w_sel / (w_sel.sum(dim=-1, keepdim=True) + 1e-20)) * layer.cfg.route_scale
                    g_gw, g_xr = torch.autograd.grad((w_norm * d_wts_l).sum(), [layer.gate_w, x_r])
                    if router_kl_weight > 0.0:
                        gw_ste_r = layer.gate_w + (layer.gate_w.detach().to(torch.bfloat16).float() - layer.gate_w.detach())
                        sc_q = F.softplus(F.linear(x_r.detach(), gw_ste_r)).clamp_min(1e-12).sqrt()
                        with torch.no_grad():
                            sc_ref = F.softplus(F.linear(x_r.detach(), layer.gate_w_ref.float())).clamp_min(1e-12).sqrt()
                            p_ref = sc_ref / (sc_ref.sum(dim=-1, keepdim=True) + 1e-20)
                        log_p_q = torch.log((sc_q / (sc_q.sum(dim=-1, keepdim=True) + 1e-20)).clamp_min(1e-20))
                        rtr_reg = F.kl_div(log_p_q, p_ref, reduction="batchmean") + 0.5 * F.mse_loss(sc_q, sc_ref)
                        (g_gw_reg,) = torch.autograd.grad((router_kl_weight * inv_global_mb) * rtr_reg, [layer.gate_w])
                        g_gw = g_gw + g_gw_reg
                    layer.gate_w.grad = g_gw if layer.gate_w.grad is None else layer.gate_w.grad.add_(g_gw)
                    d_x_moe_routed = (d_x_moe_routed_flat.float() + g_xr).to(torch.bfloat16).view(B, S, self.cfg.dim)
            else:
                d_x_moe_routed = moe_bwd_out.view(B, S, self.cfg.dim)
            del d_y_routed, rm_l

            h_in = self._h_in_gpu[idx_l][:T].view(B, S, self.cfg.hc_mult, self.cfg.dim).detach().requires_grad_(True)
            pm_in = self._pre_mix_gpu[idx_l][:T].view(B, S, self.cfg.hc_mult).detach().requires_grad_(True)
            y_routed_det = y_out_l.view(B, S, self.cfg.dim)

            bwd_extras: dict[str, Any] = {}
            h_mid, _, x_moe_in, (qr_l, x_attn_l) = layer._run_attn_block(
                h_in, pm_in, engram_embs.get(layer.layer_id), self.freqs_swa, self.freqs_comp, shared_snaps[idx_l],
                is_backward_recompute=True, compress_kv_grad=compress_kv_grad, bwd_extras=bwd_extras,
            )
            h_out_l, ffn_pre_l, _ = layer._run_shared_and_combine(h_mid, x_moe_in, y_routed_det)

            outs_bwd = [h_out_l, ffn_pre_l, x_moe_in]
            grads_bwd = [d_h, d_pre_mix, d_x_moe_routed]
            if layer.is_index_source and idx_aux_weight > 0.0 and layer.compress_ratio:
                ipos = INDEX_SOURCE_POS[layer.layer_id]
                dk_list: list[torch.Tensor] | None = [] if compress_kv_grad else None
                d_qr_aux, d_x_aux, idx_l_val = layer._compute_idx_aux_grads(
                    qr_l.detach(), x_attn_l.detach(), self.freqs_comp, shared_snaps[idx_l],
                    idx_ids_mb[:, ipos], idx_probs_mb[:, ipos], idx_stride,
                    scale=(idx_aux_weight * inv_global_mb / 8.0),
                    dk_idx_out=dk_list,
                )
                if d_qr_aux is not None:
                    outs_bwd.extend([qr_l, x_attn_l])
                    grads_bwd.extend([d_qr_aux, d_x_aux])
                    idx_aux_total += idx_l_val
                if dk_list:
                    d_index_k_acc = dk_list[0] if d_index_k_acc is None else d_index_k_acc.add_(dk_list[0])

            if compress_kv_grad and bwd_extras.get("kind") == "source":
                if d_comp_kv_acc is not None:
                    outs_bwd.append(bwd_extras["comp_kv"])
                    grads_bwd.append(d_comp_kv_acc.to(bwd_extras["comp_kv"].dtype))
                    d_comp_kv_acc = None
                if d_index_k_acc is not None and bwd_extras.get("index_k") is not None:
                    outs_bwd.append(bwd_extras["index_k"])
                    grads_bwd.append(d_index_k_acc.to(bwd_extras["index_k"].dtype))
                    d_index_k_acc = None

            torch.autograd.backward(outs_bwd, grads_bwd)

            if compress_kv_grad and bwd_extras.get("kind") == "leaf":
                g_ck = bwd_extras["comp_kv"].grad
                if g_ck is not None:
                    d_comp_kv_acc = g_ck.float() if d_comp_kv_acc is None else d_comp_kv_acc.add_(g_ck.float())

            d_h = h_in.grad.detach()
            d_pre_mix = pm_in.grad.detach()
            shared_snaps[idx_l] = {}
            del h_in, pm_in, y_routed_det, h_mid, x_moe_in, qr_l, x_attn_l, h_out_l, ffn_pre_l, d_x_moe_routed, outs_bwd, grads_bwd, bwd_extras

        if compress_kv_grad:
            assert d_comp_kv_acc is None and d_index_k_acc is None, "Unconsumed compressed-KV / index-K gradient!"

        return {
            "n_val": n_val_tot,
            "kl_sum": kl_all_s,
            "rev_sum": rev_all_s,
            "fr_sum": fr_all_s,
            "peak_sum": peak_all_s,
            "hmse": hmse_s,
            "idx_aux": idx_aux_total,
            "n_asst": n_asst_v, "kl_asst_sum": kl_asst_s, "rev_asst_sum": rev_asst_s,
            "n_raw": n_raw_v, "kl_raw_sum": kl_raw_s,
            "n_prm": n_prm_v, "kl_prm_sum": kl_prm_s,
        }

    @torch.no_grad()
    def sync_all_grads_ep_and_dp(self) -> None:
        """1 flat EP reduce_scatter + 1 flat 400Gb/s NDR IB DP all_reduce for ALL trainable grads!"""
        carriers = self.all_carriers() + self.engram_sharded_carriers()
        batch_flush_rooftop_carrier_grads(
            carriers, self.ep_group, self.ep_world, dp_group=(self.dp_group if self.dp_world > 1 else None),
        )
        rep_grads = [
            p.grad for p in (self.norm_hc_params() + self.router_params() + self.indexer_params() + self.engram_replicated_params())
            if p.grad is not None
        ]
        if rep_grads:
            flat = torch.cat([g.reshape(-1) for g in rep_grads])
            if self.ep_world > 1:
                dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=self.ep_group)
            if self.dp_world > 1:
                dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=self.dp_group)
            off = 0
            for g in rep_grads:
                n = g.numel()
                g.copy_(flat[off : off + n].view_as(g))
                off += n
            del flat

        if self.dp_world > 1:
            sc_grads = [p.grad for p in self.coupled_local_scale_params() if p.grad is not None]
            if sc_grads:
                flat_s = torch.cat([g.reshape(-1) for g in sc_grads])
                dist.all_reduce(flat_s, op=dist.ReduceOp.SUM, group=self.dp_group)
                off = 0
                for g in sc_grads:
                    n = g.numel()
                    g.copy_(flat_s[off : off + n].view_as(g))
                    off += n
                del flat_s

    @torch.inference_mode()
    def _forward_full_inference(self, input_ids_cpu: torch.Tensor) -> torch.Tensor:
        B, S = input_ids_cpu.shape
        T = B * S
        engram_hashes_cpu = self.hasher.hash_ids(input_ids_cpu)
        h = F.embedding(input_ids_cpu.long(), self.embed_w_cpu).to(device=self.device).unsqueeze(2).repeat(1, 1, self.cfg.hc_mult, 1)
        pre_mix = h.new_zeros(B, S, self.cfg.hc_mult, dtype=torch.float32)
        pre_mix[:, :, 0] = 1.0
        shared_state: dict[str, Any] = {}
        for layer in self.layers:
            emb_gpu = layer.engram_table.lookup_to_device(engram_hashes_cpu[:, :, layer.engram_hash_idx, :], self.device) if layer.engram_table is not None else None
            h_mid, _, x_moe_in, _ = layer._run_attn_block(
                h, pre_mix, emb_gpu, self.freqs_swa, self.freqs_comp, shared_state, is_backward_recompute=False,
            )
            x_flat = x_moe_in.reshape(T, self.cfg.dim)
            indices, route_w = layer.route_tokens(x_flat)
            y_routed, _, _ = _stage_bvt4_moe_forward_only(
                x_flat, indices, route_w, layer.expert_store, self.ep_group, self.ep_world,
                None, None, return_x_packed=False,
            )
            h, pre_mix, _ = layer._run_shared_and_combine(h_mid, x_moe_in, y_routed.view(B, S, self.cfg.dim))
        h_out = torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=2).to(h.dtype)
        return _ste_rmsnorm(h_out, self.norm_w, self.cfg.norm_eps)

    @torch.inference_mode()
    def eval_16x2k_8x8k_dp2(self, b200_dir: Path, ood_dir: Path | None = None) -> dict[str, float]:
        """Exact FP32 head + FP64 audit eval across 16x2K, 8x8K, 16xOOD (including ALL_ASSISTANT, ASST_VIS, DAG-KL, rev, ReQAT leaks)."""
        assert self.ep_world == 16 and self.dp_world in (1, 2)
        has_ood = ood_dir is not None and (ood_dir / "cuts-2048" / "ood2k-000.safetensors").is_file()

        head_w_f32 = self.head_w.float()
        # Standard sequence means (same keys as v1 for dashboard!)
        k2 = a2 = tv2 = k8 = a8 = tv8 = ko = ao = tvo = 0.0
        # Exact token-weighted audit sums:
        #   [n_asst, kl_a, rev_a, fr_a, t1_a, leak_a, n_vis, kl_v, t1_v,
        #    n_ood, kl_o, rev_o, fr_o, leak_o, n_ood64, kl_o64]
        aud = [0.0] * 16

        def _accum_chat(ids_1d: torch.Tensor, kl_t, klr_t, t1_t, fr_t, lk_t):
            roles = torch.from_numpy(classify_target_roles_fast(ids_1d.numpy())).to(self.device)
            ma = (roles == 3) | (roles == 4)
            if bool(ma.any()):
                aud[0] += float(ma.sum().item())
                aud[1] += float(kl_t[ma].sum().item())
                aud[2] += float(klr_t[ma].sum().item())
                aud[3] += float(fr_t[ma].sum().item())
                aud[4] += float(t1_t[ma].sum().item())
                aud[5] += float(lk_t[ma].sum().item())
            mv = roles == 4
            if bool(mv.any()):
                aud[6] += float(mv.sum().item())
                aud[7] += float(kl_t[mv].sum().item())
                aud[8] += float(t1_t[mv].sum().item())

        run_2k = (self.dp_world == 1) or (self.dp_rank == 0)
        run_ood = has_ood and ((self.dp_world == 1) or (self.dp_rank == 1))

        if run_2k:
            cut_id, _ = CUTS_2K[self.local_rank]
            ref = load_file(str(b200_dir / "cuts-2048" / f"eval2k-{cut_id:03d}.safetensors"))
            ids_2k = ref["input_ids"]
            h_2k = self._forward_full_inference(ids_2k.unsqueeze(0))
            lg = F.linear(h_2k[0].float(), head_w_f32)[:-1]
            rlg = ref["logits"].to(self.device)[:-1]
            kl_t, klr_t, tv_t, t1_t, fr_t, lk_t = tokenwise_audit_fp64(rlg, lg, chunk=256)
            k2, a2, tv2 = float(kl_t.mean()), float(t1_t.mean()), float(tv_t.mean())
            _accum_chat(ids_2k, kl_t, klr_t, t1_t, fr_t, lk_t)
            del ref, h_2k, lg, rlg, kl_t, klr_t, tv_t, t1_t, fr_t, lk_t

        if run_ood and ood_dir is not None:
            ref = load_file(str(ood_dir / "cuts-2048" / f"ood2k-{self.local_rank:03d}.safetensors"))
            h_o = self._forward_full_inference(ref["input_ids"].unsqueeze(0))
            lg = F.linear(h_o[0].float(), head_w_f32)[:-1]
            rlg = ref["logits"].to(self.device)[:-1]
            kl_t, klr_t, tv_t, t1_t, fr_t, lk_t = tokenwise_audit_fp64(rlg, lg, chunk=256)
            ko, ao, tvo = float(kl_t.mean()), float(t1_t.mean()), float(tv_t.mean())
            aud[9] += float(kl_t.numel())
            aud[10] += float(kl_t.sum().item())
            aud[11] += float(klr_t.sum().item())
            aud[12] += float(fr_t.sum().item())
            aud[13] += float(lk_t.sum().item())
            aud[14] += float(kl_t[64:].numel())
            aud[15] += float(kl_t[64:].sum().item())
            del ref, h_o, lg, rlg, kl_t, klr_t, tv_t, t1_t, fr_t, lk_t

        w_idx = (self.dp_rank * 4 + (self.local_rank % 4)) if self.dp_world == 2 else (self.local_rank % 8)
        win_id, _ = WINS_8K[w_idx]
        p8k = str(b200_dir / "windows-8192" / f"eval-{win_id:03d}.safetensors")
        with safe_open(p8k, framework="pt", device="cpu") as f:
            ids_8k = f.get_tensor("input_ids")
        h_8k = self._forward_full_inference(ids_8k.unsqueeze(0))
        is_scorer = (self.local_rank < 4) if self.dp_world == 2 else (self.local_rank < 8)
        if is_scorer:
            ref_lg = load_file(p8k)["logits"]
            n8 = h_8k.shape[1] - 1
            kl_l, klr_l, tv_l, t1_l, fr_l, lk_l = [], [], [], [], [], []
            for s0 in range(0, n8, 256):
                s1 = min(s0 + 256, n8)
                lc = F.linear(h_8k[0, s0:s1].float(), head_w_f32)
                rb = ref_lg[s0:s1].to(self.device)
                kl_c, klr_c, tv_c, t1_c, fr_c, lk_c = tokenwise_audit_fp64(rb, lc, chunk=256)
                kl_l.append(kl_c); klr_l.append(klr_c); tv_l.append(tv_c)
                t1_l.append(t1_c); fr_l.append(fr_c); lk_l.append(lk_c)
            kl_all = torch.cat(kl_l); klr_all = torch.cat(klr_l); tv_all = torch.cat(tv_l)
            t1_all = torch.cat(t1_l); fr_all = torch.cat(fr_l); lk_all = torch.cat(lk_l)
            k8, a8, tv8 = float(kl_all.mean()), float(t1_all.mean()), float(tv_all.mean())
            _accum_chat(ids_8k, kl_all, klr_all, t1_all, fr_all, lk_all)
            del ref_lg, kl_all, klr_all, tv_all, t1_all, fr_all, lk_all
        del h_8k, head_w_f32

        vec = torch.tensor([k2, a2, tv2, k8, a8, tv8, ko, ao, tvo] + aud, dtype=torch.float64, device=self.device)
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        torch.cuda.empty_cache()

        v = vec.tolist()
        n_a = max(v[9], 1.0)
        n_v = max(v[15], 1.0)
        asst_kl = v[10] / n_a
        asst_rev = v[11] / n_a
        asst_fr = v[12] / n_a
        out = {
            "2k_b200": float(v[0] / 16.0),
            "2k_top1": float(v[1] / 16.0) * 100.0,
            "2k_tv": float(v[2] / 16.0),
            "8k_b200": float(v[3] / 8.0),
            "8k_top1": float(v[4] / 8.0) * 100.0,
            "8k_tv": float(v[5] / 8.0),
            "asst_n": int(round(v[9])),
            "asst_kl": float(asst_kl),
            "asst_rev": float(asst_rev),
            "asst_fr": float(asst_fr),
            "asst_dag": float(asst_kl + asst_fr),
            "asst_top1": float(v[13] / n_a) * 100.0,
            "asst_leaks": int(round(v[14])),
            "asst_vis_kl": float(v[16] / n_v),
            "asst_vis_top1": float(v[17] / n_v) * 100.0,
        }
        if has_ood:
            n_o = max(v[18], 1.0)
            ood_kl = v[19] / n_o
            ood_rev = v[20] / n_o
            ood_fr = v[21] / n_o
            out["ood_kl"] = float(v[6] / 16.0)
            out["ood_top1"] = float(v[7] / 16.0) * 100.0
            out["ood_tv"] = float(v[8] / 16.0)
            out["ood_rev"] = float(ood_rev)
            out["ood_fr"] = float(ood_fr)
            out["ood_dag"] = float(ood_kl + ood_fr)
            out["ood_leaks"] = int(round(v[22]))
            out["ood_p64_kl"] = float(v[24] / max(v[23], 1.0))
        return out

    @torch.no_grad()
    def save_dp0_checkpoint(self, out_dir_s0: Path, out_dir_s1: Path, step: int) -> None:
        """Save in EXACT stage0 (L0..19) + stage1 (L20..39) format compatible with `pack_bvt4_qad_checkpoint.py`."""
        if self.dp_rank != 0:
            return
        for s_idx, d_out, l0, l1 in ((0, out_dir_s0, 0, 20), (1, out_dir_s1, 20, 40)):
            if self.local_rank == 0:
                d_out.mkdir(parents=True, exist_ok=True)
                (d_out / "trellismx_experts").mkdir(exist_ok=True)
            dist.barrier(group=self.ep_group)
            for lid in range(l0, l1):
                st = self.layers[lid].expert_store
                p = d_out / "trellismx_experts" / f"layer-{lid:03d}-rank-{self.local_rank:02d}.pt"
                rec = {
                    "layer": lid, "experts_start": self.local_rank * st.n_local, "n_local": st.n_local,
                    "rates": list(st.rates), "alphabets": list(st.alphabets), "frozen_moe": True,
                    "bvt32_packed": st.export_local_packed(),
                }
                tmp = p.with_suffix(".pt.tmp")
                torch.save(rec, tmp)
                os.replace(tmp, p)

            ct: dict[str, torch.Tensor] = {}
            if s_idx == 1 and self.local_rank == 0:
                ct["norm.weight"] = self.norm_w.data.to(torch.bfloat16).cpu().contiguous()
            for lid in range(l0, l1):
                layer = self.layers[lid]
                pfx = f"layers.{lid}"
                c_list = [
                    ("attn.wq_a", layer.wq_a), ("attn.wq_b", layer.wq_b), ("attn.wkv", layer.wkv),
                    ("attn.wo_a", layer.wo_a), ("attn.wo_b", layer.wo_b),
                    ("ffn.shared_experts.w1", layer.shared_w1), ("ffn.shared_experts.w3", layer.shared_w3),
                    ("ffn.shared_experts.w2", layer.shared_w2),
                ]
                if (not self.freeze_engram) and getattr(self, "_wave2_ever_active", False) and layer.engram_table is not None:
                    c_list.append(("engram.wkv", layer.engram_wkv))
                for cname, mod in c_list:
                    qf, sf = mod.gather_export_mxfp8()
                    if self.local_rank == 0:
                        ct[f"{pfx}.{cname}.weight"] = qf.contiguous()
                        ct[f"{pfx}.{cname}.scale"] = sf.contiguous()
                if self.local_rank == 0:
                    ct[f"{pfx}.attn_norm.weight"] = layer.attn_norm_w.data.to(torch.bfloat16).cpu().contiguous()
                    ct[f"{pfx}.ffn_norm.weight"] = layer.ffn_norm_w.data.to(torch.bfloat16).cpu().contiguous()
                    ct[f"{pfx}.attn.q_norm.weight"] = layer.q_norm_w.data.to(torch.bfloat16).cpu().contiguous()
                    ct[f"{pfx}.attn.kv_norm.weight"] = layer.kv_norm_w.data.to(torch.bfloat16).cpu().contiguous()
                    ct[f"{pfx}.hc_attn_fn"] = layer.hc_attn_fn.data.cpu().contiguous()
                    ct[f"{pfx}.hc_attn_base"] = layer.hc_attn_base.data.cpu().contiguous()
                    ct[f"{pfx}.hc_attn_scale"] = layer.hc_attn_scale.data.cpu().contiguous()
                    ct[f"{pfx}.hc_ffn_fn"] = layer.hc_ffn_fn.data.cpu().contiguous()
                    ct[f"{pfx}.hc_ffn_base"] = layer.hc_ffn_base.data.cpu().contiguous()
                    ct[f"{pfx}.hc_ffn_scale"] = layer.hc_ffn_scale.data.cpu().contiguous()
                    ct[f"{pfx}.attn.attn_sink"] = layer.attn_sink.data.cpu().contiguous()
                    if getattr(self, "_wave2_ever_active", False):
                        ct[f"{pfx}.ffn.gate.weight"] = layer.gate_w.data.to(torch.bfloat16).cpu().contiguous()
                        if layer.is_index_source:
                            iq, isc = _quant_mxfp8_32x32_export(layer.idx_wq_b.data)
                            ct[f"{pfx}.attn.indexer.wq_b.weight"] = iq
                            ct[f"{pfx}.attn.indexer.wq_b.scale"] = isc
                            ct[f"{pfx}.attn.indexer.weights_proj.weight"] = layer.idx_weights_proj.data.to(torch.bfloat16).cpu().contiguous()
                        if (not self.freeze_engram) and layer.engram_table is not None:
                            ct[f"{pfx}.engram.q_weight"] = layer.engram_q_w.data.to(torch.bfloat16).cpu().contiguous()
                            ct[f"{pfx}.engram.k_weight"] = layer.engram_k_w.data.to(torch.bfloat16).cpu().contiguous()
            if self.local_rank == 0:
                save_file(ct, str(d_out / f"stage{s_idx}_carriers_and_norms.safetensors"))
                (d_out / f"meta_stage{s_idx}.json").write_text(json.dumps({
                    "step": step, "stage": s_idx, "layer_start": l0, "layer_end": l1,
                    "codec": "bvt41_hyb_e4m3_n32k64_rooftop_dp2_qadv22_0ulp",
                    "ep_world": self.ep_world, "pp_world": 1, "dp_world": self.dp_world,
                    "freeze_engram": self.freeze_engram,
                }, indent=2) + "\n")
                print(f"[CKPT-DP2-v2 stage={s_idx}] Saved step {step} -> {d_out}", flush=True)
            dist.barrier(group=self.ep_group)


class ContinuousParamEMA:
    def __init__(self, model: DS41RooftopFullModel, decay: float = 0.99):
        self.decay = float(decay)
        self.enabled = self.decay > 0.0
        self.n_upd_w1 = 0
        self.n_upd_w2 = 0
        self.w1_params = model.carrier_params() + model.norm_hc_params() + model.coupled_local_scale_params()
        self.w2_params = model.router_params() + model.indexer_params() + model.engram_sharded_params() + model.engram_replicated_params()
        self.w1_shadow = [p.data.detach().clone() for p in self.w1_params] if self.enabled else []
        self.w2_shadow: list[torch.Tensor] = []
        self._w2_inited = False

    @torch.no_grad()
    def update(self, wave2_on: bool = False) -> None:
        if not self.enabled:
            return
        self.n_upd_w1 += 1
        b1 = min(self.decay, float(self.n_upd_w1 + 1) / float(self.n_upd_w1 + 10))
        for p, sh in zip(self.w1_params, self.w1_shadow):
            sh.mul_(b1).add_(p.data, alpha=1.0 - b1)
        if wave2_on and self.w2_params:
            if not self._w2_inited:
                self.w2_shadow = [p.data.detach().clone() for p in self.w2_params]
                self._w2_inited = True
                self.n_upd_w2 = 0
            else:
                self.n_upd_w2 += 1
                b2 = min(self.decay, float(self.n_upd_w2 + 1) / float(self.n_upd_w2 + 10))
                for p, sh in zip(self.w2_params, self.w2_shadow):
                    sh.mul_(b2).add_(p.data, alpha=1.0 - b2)

    @contextmanager
    def apply_shadow(self, model: DS41RooftopFullModel):
        if not self.enabled or self.n_upd_w1 == 0:
            yield
            return
        pairs = list(zip(self.w1_params, self.w1_shadow)) + (list(zip(self.w2_params, self.w2_shadow)) if self._w2_inited else [])
        backups = []
        with torch.no_grad():
            for p, sh in pairs:
                backups.append(p.data.detach().clone())
                p.data.copy_(sh)
            model.refresh_carriers_only()
        try:
            yield
        finally:
            with torch.no_grad():
                for (p, _), bkp in zip(pairs, backups):
                    p.data.copy_(bkp)
                model.refresh_carriers_only()


@torch.no_grad()
def _clip_param_group(params: list[nn.Parameter], max_norm: float, *, sharded_ep_group=None, device: torch.device) -> float:
    """Independent per-group L2 gradient clipping (exact global norm across EP if sharded!)."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0
    sq = torch.stack([g.float().pow(2).sum() for g in grads]).sum().to(torch.float64)
    if sharded_ep_group is not None:
        dist.all_reduce(sq, op=dist.ReduceOp.SUM, group=sharded_ep_group)
    gn = math.sqrt(float(sq.item()))
    if max_norm > 0.0 and gn > max_norm:
        torch._foreach_mul_(grads, max_norm / (gn + 1e-12))
    return gn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidecar-dir", type=str, required=True)
    ap.add_argument("--snapshot-dir", type=str, default=str(DEFAULT_SNAPSHOT))
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--init-ckpt-stage0", type=str, default="", help="Optional Stage-0 ckpt for Stage 3B warm-start")
    ap.add_argument("--init-ckpt-stage1", type=str, default="", help="Optional Stage-1 ckpt for Stage 3B warm-start")
    ap.add_argument("--init-load-experts", action="store_true", help="Also load experts from init-ckpt (False for fresh Ridge-LDLQ sidecars)")
    ap.add_argument("--dp0-teacher-dir", type=str, default="/data/bvt33_pair8k/teacher_idx_268m_onpolicy")
    ap.add_argument("--dp1-teacher-dir", type=str, default="/data/trellismx-1214-250bpw-v8-onpolicy/teacher_idx_268m_onpolicy")
    ap.add_argument("--dp0-hfinal-dir", type=str, default=os.environ.get("DP0_HFINAL_DIR", "./teacher_hfinal_dp0"))
    ap.add_argument("--dp1-hfinal-dir", type=str, default="/data/trellismx-1214-250bpw-v8-onpolicy/teacher_hfinal_268m_onpolicy")
    ap.add_argument("--b200-dir", type=str, default="/data/trellismx-1214-250bpw-v8-onpolicy/eval/ref_1214_clean")
    ap.add_argument("--ood-dir", type=str, default="/data/trellismx-1214-250bpw-v8-onpolicy/eval/ood_val_16_clean")
    ap.add_argument("--n-short", type=int, default=32768)
    ap.add_argument("--n-long", type=int, default=16384)
    ap.add_argument("--mb-short", type=int, default=4)
    ap.add_argument("--mb-long", type=int, default=2)
    ap.add_argument("--curriculum-offset", type=int, default=0, help="Skip first K curriculum steps (e.g. 600 for Stage 3B)")
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--warmup-steps", type=int, default=30)
    ap.add_argument("--decay-start-step", type=int, default=-1, help="WSD decay start step (-1 = 70%% of max_steps)")
    # ULP-fixed learning rates
    ap.add_argument("--scale-lr", type=float, default=5.0e-4)
    ap.add_argument("--scale-lr-min", type=float, default=2.5e-5)
    ap.add_argument("--carrier-lr", type=float, default=5.0e-6)
    ap.add_argument("--carrier-lr-min", type=float, default=2.5e-7)
    ap.add_argument("--norm-lr", type=float, default=5.0e-5)
    ap.add_argument("--norm-lr-min", type=float, default=2.5e-6)
    ap.add_argument("--source-norm-lr", type=float, default=1.5e-5)
    ap.add_argument("--source-norm-lr-min", type=float, default=7.5e-7)
    # Early Wave-2 (routers + indexers ONLY; engram permanently frozen unless --unfreeze-engram!)
    ap.add_argument("--wave2-start-step", type=int, default=300)
    ap.add_argument("--wave2-warmup-steps", type=int, default=40)
    ap.add_argument("--router-lr", type=float, default=1.5e-6)
    ap.add_argument("--router-lr-min", type=float, default=7.5e-8)
    ap.add_argument("--indexer-lr", type=float, default=2.5e-6)
    ap.add_argument("--indexer-lr-min", type=float, default=1.25e-7)
    ap.add_argument("--engram-lr", type=float, default=0.0)
    ap.add_argument("--engram-lr-min", type=float, default=0.0)
    ap.add_argument("--unfreeze-engram", action="store_true", help="Allow Wave-2 to train engram_wkv (OFF by default)")
    ap.add_argument("--router-kl-weight", type=float, default=0.02)
    # Role-decoupled weights + No-BOS prefix mask
    ap.add_argument("--w-logit-prompt", type=float, default=0.08)
    ap.add_argument("--w-logit-asst", type=float, default=4.0)
    ap.add_argument("--w-logit-raw", type=float, default=1.2)
    ap.add_argument("--w-logit-norm", type=float, default=1.584, help="Fixed corpus mean weight normalizer")
    ap.add_argument("--nobos-mask-len", type=int, default=32, help="Mask first K positions on sequences with id0 != BOS")
    # Composite logit loss
    ap.add_argument("--w-kl-fwd", type=float, default=0.72)
    ap.add_argument("--w-kl-rev", type=float, default=0.28)
    ap.add_argument("--rev-eps", type=float, default=1e-3)
    ap.add_argument("--w-fr", type=float, default=0.20)
    ap.add_argument("--fr-tau", type=float, default=0.25)
    ap.add_argument("--fr-topk", type=int, default=64)
    ap.add_argument("--w-peak", type=float, default=1.50)
    ap.add_argument("--peak-p-thresh", type=float, default=0.90)
    ap.add_argument("--peak-margin", type=float, default=0.015)
    # Role-decoupled HMSE annealing
    ap.add_argument("--hmse-prompt", type=float, default=2.0)
    ap.add_argument("--hmse-asst-start", type=float, default=2.0)
    ap.add_argument("--hmse-asst-end", type=float, default=0.0)
    ap.add_argument("--hmse-raw-start", type=float, default=2.0)
    ap.add_argument("--hmse-raw-end", type=float, default=0.20)
    ap.add_argument("--hmse-anneal-end", type=int, default=450)
    # EMA, aux, eval, clipping, precision cooldown
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--idx-aux-weight", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-every-late", type=int, default=50)
    ap.add_argument("--eval-late-start", type=int, default=400)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--moe-gemm-mode", choices=("bf16", "fp8_rowwise"), default="bf16")
    ap.add_argument("--no-packed-codes", action="store_true")
    ap.add_argument("--fp8-fwd-y-a2a", action="store_true")
    ap.add_argument("--bf16-cooldown-start", type=int, default=-1, help="Disable FP8 A2A for exact BF16 cooldown (-1 = 80%% of max_steps)")
    ap.add_argument("--no-cache-x-recv", action="store_true")
    ap.add_argument("--compress-kv-grad", action="store_true", help="Backprop exact dCompressKV + dIndexK through L2/L8/L14/L20 KV-source layers")
    ap.add_argument("--skip-step0-eval", action="store_true")
    ap.add_argument("--no-save-ckpt", action="store_true")
    args = ap.parse_args()

    freeze_engram = (not bool(args.unfreeze_engram)) or (args.engram_lr <= 0.0)
    _rooftop_moe.MOE_GEMM_MODE = str(args.moe_gemm_mode)
    _rooftop_moe.PACKED_CODES_MODE = not bool(args.no_packed_codes)
    _rooftop_moe.FP8_FWD_Y_A2A = bool(args.fp8_fwd_y_a2a)
    _rooftop_moe.CACHE_X_RECV_IN_META = not bool(args.no_cache_x_recv)

    dist.init_process_group("nccl")
    global_rank = dist.get_rank()
    global_world = dist.get_world_size()
    assert global_world in (16, 32), f"Expected 16 (DP=1xEP=16) or 32 (DP=2xEP=16), got {global_world}"
    ep_world = 16
    dp_world = global_world // ep_world
    dp_rank = global_rank // ep_world
    local_rank = global_rank % ep_world
    gpu_id = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    ep_groups = [dist.new_group(ranks=list(range(d * ep_world, (d + 1) * ep_world))) for d in range(dp_world)]
    ep_group = ep_groups[dp_rank]
    dp_group = None
    if dp_world > 1:
        dp_groups = [dist.new_group(ranks=[r, r + ep_world]) for r in range(ep_world)]
        dp_group = dp_groups[local_rank]

    out_dir = Path(args.out_dir)
    if global_rank == 0:
        (out_dir / "stage0").mkdir(parents=True, exist_ok=True)
        (out_dir / "stage1").mkdir(parents=True, exist_ok=True)
    dist.barrier()

    model = DS41RooftopFullModel(
        Path(args.snapshot_dir), Path(args.sidecar_dir), device, local_rank, ep_world, dp_rank, dp_world, ep_group, dp_group,
        freeze_engram=freeze_engram,
    )
    if args.init_ckpt_stage0 and args.init_ckpt_stage1:
        model.init_from_qad_ckpt(Path(args.init_ckpt_stage0), Path(args.init_ckpt_stage1), load_experts=bool(args.init_load_experts))
    dist.barrier()

    b200_dir = Path(args.b200_dir)
    ood_dir = Path(args.ood_dir) if args.ood_dir else None
    log_fp = open(out_dir / "stage0" / "train_log.jsonl", "a") if global_rank == 0 else None

    def _score(ev_d: dict[str, float]) -> float:
        if "asst_dag" in ev_d and "ood_dag" in ev_d:
            return 0.5 * (ev_d["asst_dag"] / 0.020) + 0.5 * (ev_d["ood_dag"] / 0.065)
        ref_kl = 0.5 * (ev_d["2k_b200"] + ev_d["8k_b200"])
        return (0.5 * (ref_kl / 0.085) + 0.5 * (ev_d["ood_kl"] / 0.025)) if "ood_kl" in ev_d else ref_kl

    def _fmt_eval(prefix: str, ev_d: dict[str, float], dt_s: float) -> str:
        return (
            f"{prefix} 2K_B200={ev_d['2k_b200']:.6f} ({ev_d['2k_top1']:.2f}%) | "
            f"8K_B200={ev_d['8k_b200']:.6f} ({ev_d['8k_top1']:.2f}%) | "
            f"ASST={ev_d['asst_kl']:.5f} [DAG={ev_d['asst_dag']:.5f} rev={ev_d['asst_rev']:.5f} T1={ev_d['asst_top1']:.2f}% lk={ev_d['asst_leaks']} VIS={ev_d['asst_vis_kl']:.5f}] | "
            f"OOD_16={ev_d.get('ood_kl',0):.5f} [DAG={ev_d.get('ood_dag',0):.5f} rev={ev_d.get('ood_rev',0):.5f} p64+={ev_d.get('ood_p64_kl',0):.5f} T1={ev_d.get('ood_top1',0):.2f}% lk={ev_d.get('ood_leaks',0)}] "
            f"({dt_s:.1f}s)"
        )

    ema = ContinuousParamEMA(model, decay=args.ema_decay)
    best_score = 1e9
    ev: dict[str, float] = {}
    if not args.skip_step0_eval:
        t_ev = time.perf_counter()
        ev0 = model.eval_16x2k_8x8k_dp2(b200_dir, ood_dir)
        ev = ev0
        best_score = _score(ev0)
        if global_rank == 0:
            print(_fmt_eval("[EVAL STEP 0000]", ev0, time.perf_counter() - t_ev), flush=True)
            log_fp.write(json.dumps({"eval_step": 0, **ev0}) + "\n")
            log_fp.flush()
        torch.cuda.reset_peak_memory_stats(device)

    opt_carriers = torch.optim.AdamW(model.carrier_params(), lr=args.carrier_lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    opt_norms = torch.optim.AdamW(
        [
            {"params": model.non_source_norm_hc_params(), "lr": args.norm_lr, "kind": "norm"},
            {"params": model.source_attn_norm_params(), "lr": args.source_norm_lr, "kind": "src_norm"},
        ],
        betas=(0.9, 0.95), weight_decay=0.0, fused=True,
    )
    opt_scales = torch.optim.AdamW(model.coupled_local_scale_params(), lr=args.scale_lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    w2_groups = [
        {"params": model.router_params(), "lr": 0.0, "kind": "router"},
        {"params": model.indexer_params(), "lr": 0.0, "kind": "indexer"},
    ]
    if not freeze_engram:
        w2_groups.append({"params": model.engram_sharded_params() + model.engram_replicated_params(), "lr": 0.0, "kind": "engram"})
    opt_wave2 = torch.optim.AdamW(w2_groups, betas=(0.9, 0.95), weight_decay=0.0, fused=True)

    teacher_dir = Path(args.dp0_teacher_dir if dp_rank == 0 else args.dp1_teacher_dir)
    hfinal_dir = Path(args.dp0_hfinal_dir if dp_rank == 0 else args.dp1_hfinal_dir)
    full_curriculum = _build_pp2_curriculum_v7(args.n_short, args.n_long, ep_world, args.mb_short, args.mb_long)
    c_off = int(args.curriculum_offset) % len(full_curriculum)
    rotated = full_curriculum[c_off:] + full_curriculum[:c_off]
    total_steps = args.max_steps if args.max_steps > 0 else len(rotated)
    curriculum = rotated[:total_steps]
    decay_start = args.decay_start_step if args.decay_start_step >= 0 else int(round(0.70 * total_steps))
    bf16_cd_start = args.bf16_cooldown_start if args.bf16_cooldown_start >= 0 else int(round(0.80 * total_steps))

    if global_rank == 0:
        print(
            f"[QAD-v2 CONFIG] steps={total_steps} (offset={c_off}) | WSD warmup={args.warmup_steps} decay_start={decay_start} | "
            f"Wave2@{args.wave2_start_step} (freeze_engram={freeze_engram}) | BF16-cooldown@{bf16_cd_start} | compress_kv_grad={bool(args.compress_kv_grad)} | "
            f"Roles(p/a/r)=({args.w_logit_prompt}/{args.w_logit_asst}/{args.w_logit_raw}, norm={args.w_logit_norm}, noBOS_mask={args.nobos_mask_len}) | "
            f"Loss(fwd={args.w_kl_fwd}, rev={args.w_kl_rev}@{args.rev_eps}, fr={args.w_fr}@{args.fr_tau}, peak={args.w_peak}@{args.peak_p_thresh}) | "
            f"LRs(car={args.carrier_lr}, nrm={args.norm_lr}, snrm={args.source_norm_lr}, scl={args.scale_lr}, rtr={args.router_lr}, idx={args.indexer_lr}) | ema={args.ema_decay}",
            flush=True,
        )

    step_state = TrellisMoEStepState(enabled=False, scales_enabled=True)
    loader_pool = ThreadPoolExecutor(max_workers=2)

    def _submit_step(c_idx: int) -> Future:
        k_i, n_mb_tot, s_all = curriculum[c_idx]
        n_mb_loc = n_mb_tot // dp_world
        half_n = n_mb_loc * ep_world
        s_node = s_all[dp_rank * half_n : (dp_rank + 1) * half_n]
        return loader_pool.submit(
            _load_dp2_step_microbatches, teacher_dir, hfinal_dir, k_i, n_mb_loc, s_node,
            local_rank, ep_world, model.cfg.dim, model.hasher, model.engram_tables, model.cfg.engram_layer_ids,
        )

    next_fut: Future | None = _submit_step(0) if total_steps > 0 else None
    tokens_seen = 0
    t_train0 = time.perf_counter()
    bf16_cd_logged = False

    for step_idx in range(1, total_steps + 1):
        kind, n_mb_tot, _ = curriculum[step_idx - 1]
        n_mb_loc = n_mb_tot // dp_world
        inv_global_mb = 1.0 / float(ep_world * n_mb_tot)
        t_s = time.perf_counter()

        # BF16 Precision Cooldown switch
        in_bf16_cd = (bf16_cd_start > 0 and step_idx >= bf16_cd_start)
        if in_bf16_cd:
            _rooftop_moe.FP8_FWD_Y_A2A = False
            fp8_grad_a2a = False
            if not bf16_cd_logged and global_rank == 0:
                print(f"[BF16 PRECISION COOLDOWN @ STEP {step_idx}] Disabled FP8_FWD_Y_A2A & fp8_grad_a2a for exact BF16 convergence!", flush=True)
                bf16_cd_logged = True
        else:
            _rooftop_moe.FP8_FWD_Y_A2A = bool(args.fp8_fwd_y_a2a)
            fp8_grad_a2a = True

        # WSD LR schedule
        lr_car = _wsd_lr(step_idx, total_steps, args.warmup_steps, decay_start, args.carrier_lr, args.carrier_lr_min)
        lr_nrm = _wsd_lr(step_idx, total_steps, args.warmup_steps, decay_start, args.norm_lr, args.norm_lr_min)
        lr_snrm = _wsd_lr(step_idx, total_steps, args.warmup_steps, decay_start, args.source_norm_lr, args.source_norm_lr_min)
        lr_scl = _wsd_lr(step_idx, total_steps, args.warmup_steps, decay_start, args.scale_lr, args.scale_lr_min)
        for pg in opt_carriers.param_groups: pg["lr"] = lr_car
        for pg in opt_norms.param_groups: pg["lr"] = lr_snrm if pg["kind"] == "src_norm" else lr_nrm
        for pg in opt_scales.param_groups: pg["lr"] = lr_scl

        wave2_on = (args.wave2_start_step >= 0 and step_idx > args.wave2_start_step)
        if wave2_on and not getattr(model, "_wave2_ever_active", False):
            model._wave2_ever_active = True
            torch.cuda.empty_cache()
            if global_rank == 0:
                print(f"[WAVE-2 UNFREEZE @ STEP {step_idx}] Enabling routers + indexers (freeze_engram={freeze_engram}, CACHE_X_RECV_IN_META preserved)!", flush=True)
        model.set_wave2_active(wave2_on)
        if wave2_on:
            w2_s = step_idx - args.wave2_start_step
            w2_t = max(1, total_steps - args.wave2_start_step)
            w2_d0 = max(args.wave2_warmup_steps, decay_start - args.wave2_start_step)
            for pg in opt_wave2.param_groups:
                k = pg["kind"]
                pg["lr"] = _wsd_lr(w2_s, w2_t, args.wave2_warmup_steps, w2_d0, getattr(args, f"{k}_lr"), getattr(args, f"{k}_lr_min"))
        else:
            for pg in opt_wave2.param_groups: pg["lr"] = 0.0

        # Role-decoupled HMSE annealing (ASST: 2.0 -> 0.0, RAW: 2.0 -> 0.20, PROMPT: constant 2.0)
        if args.hmse_anneal_end > 0:
            hp = min(1.0, float(step_idx) / float(args.hmse_anneal_end))
            c_fac = 0.5 * (1.0 + math.cos(math.pi * hp))
        else:
            c_fac = 0.0
        hmse_asst = args.hmse_asst_end + (args.hmse_asst_start - args.hmse_asst_end) * c_fac
        hmse_raw = args.hmse_raw_end + (args.hmse_raw_start - args.hmse_raw_end) * c_fac
        hmse_prm = args.hmse_prompt

        opt_carriers.zero_grad(set_to_none=True)
        opt_norms.zero_grad(set_to_none=True)
        opt_scales.zero_grad(set_to_none=True)
        if wave2_on:
            opt_wave2.zero_grad(set_to_none=True)

        assert next_fut is not None
        mbs = next_fut.result()
        next_fut = _submit_step(step_idx) if step_idx < total_steps else None

        acc = {k: 0.0 for k in ("n_val", "kl_sum", "rev_sum", "fr_sum", "peak_sum", "hmse", "idx_aux", "n_asst", "kl_asst_sum", "rev_asst_sum", "n_raw", "kl_raw_sum", "n_prm", "kl_prm_sum")}
        for mb in mbs:
            st_mb = model.forward_backward_microbatch(
                mb,
                inv_global_mb=inv_global_mb,
                w_logit_prompt=args.w_logit_prompt,
                w_logit_asst=args.w_logit_asst,
                w_logit_raw=args.w_logit_raw,
                w_logit_norm=args.w_logit_norm,
                hmse_prompt=hmse_prm,
                hmse_asst=hmse_asst,
                hmse_raw=hmse_raw,
                nobos_mask_len=args.nobos_mask_len,
                w_kl_fwd=args.w_kl_fwd,
                w_kl_rev=args.w_kl_rev,
                rev_eps=args.rev_eps,
                w_fr=args.w_fr,
                fr_tau=args.fr_tau,
                fr_topk=args.fr_topk,
                w_peak=args.w_peak,
                peak_p_thresh=args.peak_p_thresh,
                peak_margin=args.peak_margin,
                idx_aux_weight=args.idx_aux_weight,
                router_kl_weight=args.router_kl_weight,
                fp8_grad_a2a=fp8_grad_a2a,
                compress_kv_grad=bool(args.compress_kv_grad),
                step_state=step_state,
            )
            for k in ("n_val", "kl_sum", "rev_sum", "fr_sum", "peak_sum", "n_asst", "kl_asst_sum", "rev_asst_sum", "n_raw", "kl_raw_sum", "n_prm", "kl_prm_sum"):
                acc[k] += st_mb[k]
            acc["hmse"] += st_mb["hmse"] / n_mb_loc
            acc["idx_aux"] += st_mb["idx_aux"] / n_mb_loc

        model.sync_all_grads_ep_and_dp()

        # Per-group independent gradient clipping!
        gn_car = _clip_param_group(model.carrier_params(), args.grad_clip, sharded_ep_group=ep_group, device=device)
        gn_scl = _clip_param_group(model.coupled_local_scale_params(), args.grad_clip, sharded_ep_group=ep_group, device=device)
        gn_nrm = _clip_param_group(model.norm_hc_params(), args.grad_clip, sharded_ep_group=None, device=device)
        gn_w2 = 0.0
        if wave2_on:
            gn_w2_r = _clip_param_group(model.router_params() + model.indexer_params() + model.engram_replicated_params(), args.grad_clip, sharded_ep_group=None, device=device)
            gn_w2_s = _clip_param_group(model.engram_sharded_params(), args.grad_clip, sharded_ep_group=ep_group, device=device) if not freeze_engram else 0.0
            gn_w2 = max(gn_w2_r, gn_w2_s)
        gnorm = max(gn_car, gn_scl, gn_nrm, gn_w2)

        opt_carriers.step()
        opt_norms.step()
        opt_scales.step()
        if wave2_on:
            opt_wave2.step()
        model.refresh_all_carriers_and_scales()
        ema.update(wave2_on=wave2_on)
        if step_idx == 1 or torch.cuda.memory_reserved(device) > 90 * (1024**3):
            torch.cuda.empty_cache()

        torch.cuda.synchronize(device)
        dt_step = time.perf_counter() - t_s
        step_toks = mbs[0]["S"] * n_mb_tot * ep_world
        tokens_seen += step_toks

        m_keys = ["n_val", "kl_sum", "rev_sum", "fr_sum", "peak_sum", "hmse", "idx_aux", "n_asst", "kl_asst_sum", "rev_asst_sum", "n_raw", "kl_raw_sum", "n_prm", "kl_prm_sum"]
        m_vec = torch.tensor([acc[k] for k in m_keys], dtype=torch.float64, device=device)
        dist.all_reduce(m_vec, op=dist.ReduceOp.SUM)
        mv = m_vec.tolist()
        nv_g = max(mv[0], 1.0)
        kl_g = mv[1] / nv_g
        rev_g = mv[2] / nv_g
        fr_g = mv[3] / nv_g
        pk_g = mv[4] / nv_g
        hmse_g = mv[5] / global_world
        idx_g = mv[6] / (8.0 * global_world)
        kl_asst_g = mv[8] / max(mv[7], 1.0)
        rev_asst_g = mv[9] / max(mv[7], 1.0)
        kl_raw_g = mv[11] / max(mv[10], 1.0)
        kl_prm_g = mv[13] / max(mv[12], 1.0)

        peak_t = torch.tensor([torch.cuda.max_memory_allocated(device) / (1024**3)], dtype=torch.float64, device=device)
        dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
        peak_gib = float(peak_t[0].item())
        tok_s = step_toks / max(dt_step, 1e-6)
        el_m = (time.perf_counter() - t_train0) / 60.0
        if global_rank == 0:
            cd_tag = " BF16" if in_bf16_cd else ""
            print(
                f"[BVT41-QAD22 {step_idx:04d}/{total_steps:04d} {kind:5s}{cd_tag}] tok={tokens_seen/1e6:6.2f}M "
                f"asst={kl_asst_g:.5f}(r={rev_asst_g:.5f}) raw={kl_raw_g:.5f} prm={kl_prm_g:.4f} | "
                f"kl={kl_g:.5f} fr={fr_g:.5f} pk={pk_g:.5f} hmse={hmse_g:.5f} | "
                f"gn(c/s/n/w2)={gn_car:.2f}/{gn_scl:.2f}/{gn_nrm:.2f}/{gn_w2:.2f} | "
                f"{dt_step:.2f}s {tok_s:,.0f} tok/s peak={peak_gib:.1f}GiB ({el_m:.1f}m)",
                flush=True,
            )
            log_fp.write(json.dumps({
                "step": step_idx, "kind": kind, "mb": n_mb_tot, "tokens": tokens_seen,
                "kl": kl_g, "tv": fr_g, "rev": rev_g, "fr": fr_g, "peak": pk_g,
                "kl_asst": kl_asst_g, "rev_asst": rev_asst_g, "kl_raw": kl_raw_g, "kl_prm": kl_prm_g,
                "hmse": hmse_g, "idx_aux": idx_g,
                "gnorm": gnorm, "gn_car": gn_car, "gn_scl": gn_scl, "gn_nrm": gn_nrm, "gn_w2": gn_w2,
                "bf16_cd": in_bf16_cd, "step_sec": dt_step, "tok_s": tok_s, "peak_gib": peak_gib,
            }) + "\n")
            log_fp.flush()

        ev_cad = args.eval_every_late if (args.eval_every_late > 0 and step_idx >= args.eval_late_start) else args.eval_every
        if step_idx % max(1, ev_cad) == 0 or step_idx == total_steps:
            t_ev = time.perf_counter()
            with ema.apply_shadow(model):
                ev = model.eval_16x2k_8x8k_dp2(b200_dir, ood_dir)
                if global_rank == 0:
                    print(_fmt_eval(f"[EVAL STEP {step_idx:04d}] [EMA]", ev, time.perf_counter() - t_ev), flush=True)
                    log_fp.write(json.dumps({"eval_step": step_idx, "ema": True, "hmse_asst": hmse_asst, "hmse_raw": hmse_raw, **ev}) + "\n")
                    log_fp.flush()
                if not args.no_save_ckpt:
                    sc = _score(ev)
                    if sc < best_score:
                        best_score = sc
                        model.save_dp0_checkpoint(out_dir / "stage0" / "ckpt_best", out_dir / "stage1" / "ckpt_best", step_idx)

    with ema.apply_shadow(model):
        for l in model.layers:
            l.expert_store.quantize_scales_fp16_()
        t_fin = time.perf_counter()
        ev_fin = model.eval_16x2k_8x8k_dp2(b200_dir, ood_dir)
        if global_rank == 0:
            print(_fmt_eval("[FINAL SERVED FP16]", ev_fin, time.perf_counter() - t_fin), flush=True)
            log_fp.write(json.dumps({"eval_step": total_steps, "final_served_fp16": True, "ema": True, **ev_fin}) + "\n")
            log_fp.flush()
            (out_dir / "stage0" / "final_eval_16x2k_8x8k.json").write_text(json.dumps(ev_fin, indent=2) + "\n")
        if not args.no_save_ckpt:
            model.save_dp0_checkpoint(out_dir / "stage0" / "ckpt_final_fp16", out_dir / "stage1" / "ckpt_final_fp16", total_steps)

    loader_pool.shutdown(wait=True)
    if log_fp is not None:
        log_fp.close()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
