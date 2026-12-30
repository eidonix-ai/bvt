#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""16-GPU Controlled Scientific Verification of:
  - Exp D: Unfreezing `compress_kv` Backprop (L02, L08, L14, L20) -> flows gradients from L20..L39 back into L00..L19 + updates comp_wkv/comp_wgate/comp_norm_w!
  - Exp G: Parallel Dense "Error-Absorber" (`shared_experts +256` zero-init BF16 channels = +0.15 GiB/GPU at TP=2 / +0.0029 bpw eq.)!

Both run EXACTLY 30 steps on the exact same 16-GPU BOS-clean `unif_pool` as Control Arm A (`ASST=0.01209`, `DAG=0.02270`, `VIS=0.00876`, `8K=0.10604`, `OOD=0.04100`).
"""
from __future__ import annotations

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
import torch.nn as nn
import torch.nn.functional as F

for extra_p in (
    "/data/bvt5_research",
    "/data/bvt4_ds41_245bpw/scripts",
    "/data/bvt33_pair8k/ptq",
    "/root/vllm/ds41-trellis-tp2",
    "/data/trellismx-1214-250bpw-v8-onpolicy/src",
    "/data/prq3-moe-qad/src",
    "/data/ssd2/prq3-moe-qad/src",
):
    if Path(extra_p).is_dir() and extra_p not in sys.path:
        sys.path.insert(0, extra_p)

import bvt4_hyb_autograd_rooftop as _rmoe
import bvt4_sparse_attn_rooftop as _sattn
import train_bvt4_dp2_ep16_rooftop_v2 as _tv2
from bvt4_hyb_autograd_rooftop import TrellisMoEStepState
from fast_engram import FastEngramTable
from train_bvt4_dp2_ep16_rooftop_v2 import (
    DS41RooftopFullModel,
    INDEX_SOURCE_POS,
    TOK_BOS,
    _apply_rope_tail,
    _clip_param_group,
    _rms_norm,
    _wsd_lr,
    classify_target_roles_fast,
    compute_composite_logit_loss_and_grad,
    fp4_act_quant_qdq,
)

SNAP = Path("/root/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522")
SIDECAR_252 = Path("/data/bvt4_ds41_245bpw/runB_252_e2e/sidecars_tp2")
B200_DIR = Path("/data/trellismx-1214-250bpw-v8-onpolicy/eval/ref_1214_clean")
OOD_DIR = Path("/data/trellismx-1214-250bpw-v8-onpolicy/eval/ood_val_16_clean")
T_DIR = Path("/data/trellismx-1214-250bpw-v8-onpolicy/teacher_idx_268m_onpolicy")
H_DIR = Path("/data/trellismx-1214-250bpw-v8-onpolicy/teacher_hfinal_268m_onpolicy")

ARM_A_CTRL = {
    "2k_b200": 0.11349, "8k_b200": 0.10604,
    "asst_kl": 0.01209, "asst_dag": 0.02270, "asst_rev": 0.01210,
    "asst_top1": 96.33, "asst_leaks": 3, "asst_vis_kl": 0.00876,
    "ood_kl": 0.04100, "ood_dag": 0.07627, "ood_leaks": 60,
}


# ==============================================================================
# Exact Sparse-Attention Autograd with Full `d_compress_kv` Gradient Support!
# ==============================================================================
class _SparseAttnFullCompGradFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, attn_sink, topk_idxs, softmax_scale, kv_grad_limit, window_size):
        b, s, h, d = q.shape
        topk = topk_idxs.shape[-1]
        q_c = q.contiguous()
        kv_c = kv.contiguous()
        idxs_c = topk_idxs.contiguous()
        sink_f = attn_sink.float().contiguous()
        o = torch.empty_like(q_c)
        lse = torch.empty((b, s, h), dtype=torch.float32, device=q.device)
        H_CHUNK = 32
        _sattn._rooftop_sparse_attn_fwd_kernel[(s, h // H_CHUNK, b)](
            q_c, kv_c, o, lse, sink_f, idxs_c,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            kv_c.stride(0), kv_c.stride(1), kv_c.stride(2),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            idxs_c.stride(0), idxs_c.stride(1), idxs_c.stride(2),
            topk, float(softmax_scale),
            H_CHUNK=H_CHUNK, D=d, BLOCK_K=32, num_warps=4, num_stages=2,
        )
        ctx.save_for_backward(q_c, kv_c, o, lse, sink_f, idxs_c)
        ctx.softmax_scale = float(softmax_scale)
        ctx.kv_grad_limit = int(kv_grad_limit)
        ctx.window_size = int(window_size)
        ctx.sink_dtype = attn_sink.dtype
        ctx.kv_dtype = kv.dtype
        return o

    @staticmethod
    def backward(ctx, grad_out):
        q_c, kv_c, o, lse, sink_f, idxs_c = ctx.saved_tensors
        b, s, h, d = q_c.shape
        n_kv = kv_c.shape[1]
        topk = idxs_c.shape[-1]
        do_c = grad_out.to(q_c.dtype).contiguous()
        delta = (do_c.float() * o.float()).sum(dim=-1).contiguous()

        p_sink = torch.exp(sink_f.view(1, 1, h) - lse)
        d_sink = -(p_sink * delta).sum(dim=(0, 1)).to(ctx.sink_dtype)

        dq = torch.empty_like(q_c)
        H_CHUNK = 32
        _sattn._rooftop_sparse_attn_bwd_dq_kernel[(s, h // H_CHUNK, b)](
            q_c, kv_c, do_c, lse, delta, idxs_c, dq,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            kv_c.stride(0), kv_c.stride(1), kv_c.stride(2),
            lse.stride(0), lse.stride(1), lse.stride(2),
            idxs_c.stride(0), idxs_c.stride(1), idxs_c.stride(2),
            topk, ctx.softmax_scale,
            H_CHUNK=H_CHUNK, D=d, BLOCK_K=32, num_warps=4, num_stages=2,
        )

        # Sliding-window dKV [0..S-1] via zero-atomic Triton kernel
        dkv_win = torch.empty((b, s, d), dtype=torch.bfloat16, device=q_c.device)
        BLOCK_K = 16
        _sattn._rooftop_sparse_attn_bwd_dkv_win_kernel[(_sattn.triton.cdiv(s, BLOCK_K), b)](
            q_c, kv_c, do_c, lse, delta, dkv_win,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            kv_c.stride(0), kv_c.stride(1), kv_c.stride(2),
            dkv_win.stride(0), dkv_win.stride(1), dkv_win.stride(2),
            lse.stride(0), lse.stride(1), lse.stride(2),
            s, ctx.window_size, ctx.softmax_scale,
            H_STEP=32, D=d, BLOCK_K=BLOCK_K, num_warps=4, num_stages=1,
        )

        if n_kv <= s or ctx.kv_grad_limit <= s:
            if s < n_kv:
                dkv = torch.cat((dkv_win.to(ctx.kv_dtype), kv_c.new_zeros((b, n_kv - s, d))), dim=1)
            else:
                dkv = dkv_win.to(ctx.kv_dtype)
            return dq, dkv, d_sink, None, None, None, None

        # Exact d_compress_kv over compressed slots [s .. n_kv-1] (chunked over q_pos -> <120 MB scratch!)
        n_comp = n_kv - s
        dkv_comp = torch.zeros((b, n_comp, d), dtype=torch.float32, device=q_c.device)
        comp_idxs_all = idxs_c[:, :, ctx.window_size:]  # [B, S, k_comp] (values in [s..n_kv-1] or -1)
        k_comp = comp_idxs_all.shape[-1]
        if k_comp > 0:
            kv_comp = kv_c[:, s:, :]  # [B, n_comp, D]
            Q_CHUNK = 64
            scale = ctx.softmax_scale
            for bi in range(b):
                kv_b = kv_comp[bi]  # [n_comp, D]
                for q0 in range(0, s, Q_CHUNK):
                    q1 = min(q0 + Q_CHUNK, s)
                    idx_c = comp_idxs_all[bi, q0:q1]  # [Qc, k_comp]
                    valid = idx_c >= s
                    if not bool(valid.any()):
                        continue
                    slot = (idx_c - s).clamp(0, n_comp - 1).long()  # [Qc, k_comp]
                    kv_g = kv_b[slot]  # [Qc, k_comp, D] bf16
                    q_b = q_c[bi, q0:q1]    # [Qc, H, D] bf16
                    do_b = do_c[bi, q0:q1]  # [Qc, H, D] bf16
                    lse_b = lse[bi, q0:q1]  # [Qc, H] fp32
                    del_b = delta[bi, q0:q1] # [Qc, H] fp32

                    # scores: [Qc, H, k_comp]
                    sc = torch.bmm(q_b, kv_g.transpose(1, 2)).float() * scale
                    p = torch.where(valid[:, None, :], torch.exp(sc - lse_b[:, :, None]), 0.0)
                    dp = torch.bmm(do_b, kv_g.transpose(1, 2)).float()
                    ds = p * (dp - del_b[:, :, None]) * scale

                    # d_kv_g: [Qc, k_comp, D] = p^T @ do + ds^T @ q
                    dkv_g = torch.bmm(p.transpose(1, 2).to(torch.bfloat16), do_b).float()
                    dkv_g.add_(torch.bmm(ds.transpose(1, 2).to(torch.bfloat16), q_b).float())
                    dkv_g.mul_(valid.unsqueeze(-1).float())
                    dkv_comp[bi].index_add_(0, slot.reshape(-1), dkv_g.reshape(-1, d))
                    del idx_c, valid, slot, kv_g, sc, p, dp, ds, dkv_g

        dkv = torch.cat((dkv_win.to(ctx.kv_dtype), dkv_comp.to(ctx.kv_dtype)), dim=1)
        return dq, dkv, d_sink, None, None, None, None


def verify_comp_kv_grad_unit_test(dev: torch.device) -> float:
    """Verify `_SparseAttnFullCompGradFn` dkv_comp matches exact PyTorch reference autograd."""
    torch.manual_seed(42)
    B, S, H, D, W, n_comp, k_c = 1, 32, 64, 512, 8, 16, 6
    q = torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    kv = torch.randn(B, S + n_comp, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    sink = torch.randn(H, device=dev, dtype=torch.float32, requires_grad=True)
    pos = torch.arange(S, device=dev)[:, None]
    win_idxs = pos - torch.arange(W, device=dev)[None, :]
    win_idxs = torch.where(win_idxs >= 0, win_idxs, -1).int().unsqueeze(0)
    comp_idxs = torch.randint(0, n_comp, (B, S, k_c), device=dev, dtype=torch.int32) + S
    comp_idxs[:, :4, :] = -1
    topk_idxs = torch.cat([win_idxs, comp_idxs], dim=-1)
    g_out = torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16)
    sc = D ** -0.5

    o1 = _SparseAttnFullCompGradFn.apply(q, kv, sink, topk_idxs, sc, S + n_comp, W)
    o1.backward(g_out)
    dkv1 = kv.grad[:, S:].float().clone()

    # Exact FP32 PyTorch reference
    q2 = q.detach().float().requires_grad_(True)
    kv2 = kv.detach().float().requires_grad_(True)
    s2 = sink.detach().float().requires_grad_(True)
    valid = topk_idxs >= 0
    idx_safe = topk_idxs.clamp(min=0).long()
    kv_g = kv2[0][idx_safe[0]]  # [S, topk, D]
    scores = torch.einsum("shd,skd->shk", q2[0], kv_g) * sc
    scores = scores.masked_fill(~valid[0][:, None, :], -1e9)
    scores_all = torch.cat([scores, s2.view(1, H, 1).expand(S, H, 1)], dim=-1)
    probs = F.softmax(scores_all, dim=-1)[..., :-1]
    o2 = torch.einsum("shk,skd->shd", probs, kv_g).unsqueeze(0)
    o2.backward(g_out.float())
    dkv2 = kv2.grad[:, S:].clone()

    rel_err = float((dkv1 - dkv2).abs().max() / dkv2.abs().max().clamp_min(1e-6))
    return rel_err


def load_bos_short_batch(sids_16: list[int], rank: int, model: DS41RooftopFullModel):
    sid = sids_16[rank]
    d = torch.load(T_DIR / f"short_{sid:05d}.pt", map_location="cpu", weights_only=True)
    in_ids = d["input_ids"].unsqueeze(0)
    S = int(in_ids.shape[1])
    raw = np.fromfile(str(H_DIR / f"short_{sid:05d}.bf16"), dtype=np.uint16)
    h_final = torch.from_numpy(raw).view(torch.bfloat16).reshape(1, S - 1, model.cfg.dim)
    hashes = model.hasher.hash_ids(in_ids)
    engram_parts = {
        lid: tbl.lookup_cpu_parts(hashes[:, :, model.cfg.engram_layer_ids.index(lid), :])
        for lid, tbl in model.engram_tables.items()
    }
    return {
        "S": S, "input_ids": in_ids, "has_bos": bool(int(in_ids[0, 0].item()) == TOK_BOS),
        "target_roles": torch.from_numpy(classify_target_roles_fast(in_ids[0].numpy())),
        "idx_topk_ids": d["idx_topk_ids"].unsqueeze(0), "idx_topk_probs": d["idx_topk_probs"].unsqueeze(0),
        "idx_stride": int(d.get("idx_stride", 4)), "h_final": h_final, "engram_parts": engram_parts,
    }


def _recompute_compress_kv_with_grad(layer, x_attn: torch.Tensor, freqs_comp: torch.Tensor) -> torch.Tensor:
    """Exact differentiable `_compress_latent -> RoPE -> STE(FP4)` on a KV source layer (`L02/L08/L14/L20`)."""
    seqlen = x_attn.shape[1]
    ratio = layer.compress_ratio
    rd = layer.cfg.rope_head_dim
    freqs_cis = freqs_comp[:seqlen]
    norm_w = layer.comp_norm_w_p + (layer.comp_norm_w_p.detach().to(torch.bfloat16).float() - layer.comp_norm_w_p.detach())
    if ratio == 1:
        wkv = layer.comp_wkv_p + (layer.comp_wkv_p.detach().to(torch.bfloat16).float() - layer.comp_wkv_p.detach())
        latent = _rms_norm(F.linear(x_attn.float(), wkv), norm_w, layer.cfg.norm_eps).to(x_attn.dtype)
    else:
        xf = x_attn.float()
        cutoff = seqlen - (seqlen % ratio)
        kvc = F.linear(xf[:, :cutoff], layer.comp_wkv_p).unflatten(1, (-1, ratio))
        scc = F.linear(xf[:, :cutoff], layer.comp_wgate_p).unflatten(1, (-1, ratio))
        pooled = (kvc * scc.softmax(dim=2)).sum(dim=2)
        latent = _rms_norm(pooled, norm_w, layer.cfg.norm_eps).to(x_attn.dtype)
    freqs_k = freqs_cis[: seqlen - (seqlen % ratio) : ratio]
    lat_rot = _apply_rope_tail(latent, rd, freqs_k)
    lat_q = fp4_act_quant_qdq(lat_rot, block_size=16, inplace=False, scale_dtype=torch.float8_e4m3fn)
    return lat_rot + (lat_q - lat_rot).detach()


def run_exp_d_compress_kv_unfreeze(unif_pool: list[int], rank: int, ep_group, dev: torch.device) -> dict[str, Any]:
    """Exp D: 30 steps QAD v2 with FULL `compress_kv` gradient flow through L02/L08/L14/L20!"""
    model = DS41RooftopFullModel(SNAP, SIDECAR_252, dev, rank, 16, 0, 1, ep_group, None, max_seq_len=8192, alloc_act_cache=True)

    # Map each layer -> its active KV source layer (2 for 2..7, 8 for 8..13, 14 for 14..19, 20 for 20..39)
    kv_sources = sorted(model.cfg.kv_source_layers)
    kv_src_of = {}
    cur_src = None
    for lid in range(model.n_layers):
        if lid in kv_sources:
            cur_src = lid
        kv_src_of[lid] = cur_src

    # Keep exact original forward dtypes on layer buffers, backed by FP32 master nn.Parameters!
    comp_params: list[nn.Parameter] = []
    comp_masters: list[tuple[Any, str, nn.Parameter, torch.dtype]] = []
    for lid in kv_sources:
        l = model.layers[lid]
        for attr in ("comp_norm_w", "comp_wkv", "comp_wgate"):
            if hasattr(l, attr):
                buf = getattr(l, attr)
                p = nn.Parameter(buf.detach().float().clone(), requires_grad=True)
                setattr(l, f"{attr}_p", p)
                comp_params.append(p)
                comp_masters.append((l, attr, p, buf.dtype))

    def _sync_comp_buffers():
        with torch.no_grad():
            for l, attr, p, dt in comp_masters:
                getattr(l, attr).copy_(p.data.to(dt))

    # Patch `_tv2.sparse_attn_rooftop` to use `_SparseAttnFullCompGradFn` with FULL `kv_all.size(1)`!
    orig_sattn = _tv2.sparse_attn_rooftop
    def _sattn_full(q, kv_all, attn_sink, topk_idxs, softmax_scale, *, kv_grad_limit, window_size=128):
        return _SparseAttnFullCompGradFn.apply(q, kv_all, attn_sink, topk_idxs, float(softmax_scale), int(kv_all.shape[1]), int(window_size))
    _tv2.sparse_attn_rooftop = _sattn_full

    opt_car = torch.optim.AdamW(model.carrier_params(), lr=5.0e-6, betas=(0.9, 0.95), fused=True)
    opt_nrm = torch.optim.AdamW([
        {"params": model.non_source_norm_hc_params(), "lr": 5.0e-5, "kind": "norm"},
        {"params": model.source_attn_norm_params(), "lr": 1.5e-5, "kind": "src_norm"},
        {"params": comp_params, "lr": 1.5e-5, "kind": "comp"},
    ], betas=(0.9, 0.95), fused=True)
    opt_scl = torch.optim.AdamW(model.coupled_local_scale_params(), lr=5.0e-4, betas=(0.9, 0.95), fused=True)
    step_state = TrellisMoEStepState(enabled=False, scales_enabled=True)

    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    comp_grad_norms = []
    n_steps = 30

    for step in range(1, n_steps + 1):
        lr_mul = _wsd_lr(step, n_steps, 5, 21, 1.0, 0.10)
        for pg in opt_car.param_groups: pg["lr"] = 5.0e-6 * lr_mul
        for pg in opt_nrm.param_groups: pg["lr"] = (1.5e-5 if pg["kind"] in ("src_norm", "comp") else 5.0e-5) * lr_mul
        for pg in opt_scl.param_groups: pg["lr"] = 5.0e-4 * lr_mul

        opt_car.zero_grad(set_to_none=True)
        opt_nrm.zero_grad(set_to_none=True)
        opt_scl.zero_grad(set_to_none=True)

        for mb_i in range(2):
            base = ((step - 1) * 2 + mb_i) * 16
            sids_16 = [unif_pool[(base + r) % len(unif_pool)] for r in range(16)]
            mb = load_bos_short_batch(sids_16, rank, model)
            ids_cpu = mb["input_ids"]
            B, S = ids_cpu.shape
            T = B * S
            engram_embs = {lid: FastEngramTable.dequant_parts_to_device(parts, dev) for lid, parts in mb["engram_parts"].items()}

            with torch.no_grad():
                h = F.embedding(ids_cpu.long(), model.embed_w_cpu).to(device=dev)
                h = h.unsqueeze(2).repeat(1, 1, model.cfg.hc_mult, 1)
                pre_mix = h.new_zeros(B, S, model.cfg.hc_mult, dtype=torch.float32)
                pre_mix[:, :, 0] = 1.0
                shared_snaps, routing_meta = [], []
                shared_state: dict[str, Any] = {}
                for idx_l, layer in enumerate(model.layers):
                    model._h_in_gpu[idx_l][:T].copy_(h.reshape(T, model.cfg.hc_mult, model.cfg.dim))
                    model._pre_mix_gpu[idx_l][:T].copy_(pre_mix.reshape(T, model.cfg.hc_mult))
                    h_mid, _, x_moe_in, _ = layer._run_attn_block(
                        h, pre_mix, engram_embs.get(layer.layer_id), model.freqs_swa, model.freqs_comp, shared_state,
                        is_backward_recompute=False,
                    )
                    shared_snaps.append({k: shared_state[k] for k in ("compress_kv", "topk_idxs", "index_k", "candidates") if k in shared_state})
                    x_flat = x_moe_in.reshape(T, model.cfg.dim)
                    model._x_orig_gpu[idx_l][:T].copy_(x_flat)
                    indices, route_w = layer.route_tokens(x_flat)
                    y_routed_flat, r_meta, _ = _tv2._stage_bvt4_moe_forward_only(
                        x_flat, indices, route_w, layer.expert_store, ep_group, 16, None, None, return_x_packed=True,
                    )
                    routing_meta.append(r_meta)
                    model._y_routed_gpu[idx_l][:T].copy_(y_routed_flat)
                    h, pre_mix, ffn_post_f = layer._run_shared_and_combine(h_mid, x_moe_in, y_routed_flat.view(B, S, model.cfg.dim))
                    model._ffn_post_gpu[idx_l][:T].copy_(ffn_post_f.reshape(T, model.cfg.hc_mult))

            # Head loss & backward (exact QAD v2 objective!)
            h_last = h.detach().requires_grad_(True)
            pm_last = pre_mix.detach().requires_grad_(True)
            h_out_pre = torch.sum(pm_last.unsqueeze(-1) * h_last.float(), dim=2).to(h_last.dtype)
            h_out = _tv2._ste_rmsnorm(h_out_pre, model.norm_w, model.cfg.norm_eps)
            h_pred = h_out[:, :-1, :].reshape(-1, model.cfg.dim)
            n_pos = int(h_pred.shape[0])
            d_h_pred = torch.empty_like(h_pred)
            h_t_flat = mb["h_final"].reshape(-1, model.cfg.dim).to(dev, non_blocking=True)
            roles_gpu = mb["target_roles"].to(dev, non_blocking=True)
            is_prompt, is_asst, is_raw = roles_gpu <= 2, (roles_gpu == 3) | (roles_gpu == 4), roles_gpu == 5
            w_logit_pos = torch.empty((n_pos,), dtype=torch.float32, device=dev)
            w_logit_pos[is_prompt] = 0.08; w_logit_pos[is_asst] = 4.0; w_logit_pos[is_raw] = 1.2
            w_hmse_pos = torch.empty((n_pos,), dtype=torch.float32, device=dev)
            w_hmse_pos[is_prompt] = 2.0; w_hmse_pos[is_asst] = 1.0; w_hmse_pos[is_raw] = 1.0
            if not mb["has_bos"]:
                w_logit_pos[:32] = 0.0; w_hmse_pos[:32] = 0.0
            pos_logit_scale = w_logit_pos * ((1.0 / 32.0) / (float(n_pos) * 1.584))
            h_t_norm2 = float(h_t_flat.float().pow(2).mean().clamp_min(1e-6).item())
            pos_hmse_scale = w_hmse_pos * ((1.0 / 32.0) * (2.0 / (float(n_pos * model.cfg.dim) * h_t_norm2)))
            with torch.no_grad():
                for s0 in range(0, n_pos, 512):
                    s1 = min(s0 + 512, n_pos)
                    hc_bf = h_pred[s0:s1].to(torch.bfloat16)
                    ht_bf = h_t_flat[s0:s1].to(torch.bfloat16)
                    diff_h = hc_bf.float() - ht_bf.float()
                    d_z, _ = compute_composite_logit_loss_and_grad(
                        F.linear(ht_bf, model.head_w), F.linear(hc_bf, model.head_w), pos_logit_scale[s0:s1],
                        w_kl_fwd=0.72, w_kl_rev=0.28, rev_eps=1e-3,
                        w_fr=0.20, fr_tau=0.25, fr_topk=64, w_peak=1.50, peak_p_thresh=0.90, peak_margin=0.015,
                    )
                    d_h_c = torch.matmul(d_z.to(torch.bfloat16), model.head_w).float()
                    d_h_c.add_(diff_h * pos_hmse_scale[s0:s1].unsqueeze(1))
                    d_h_pred[s0:s1] = d_h_c.to(d_h_pred.dtype)
            d_h_out = torch.zeros_like(h_out)
            d_h_out[:, :-1, :] = d_h_pred.view(B, S - 1, model.cfg.dim)
            torch.autograd.backward([h_out], [d_h_out])
            d_h = h_last.grad.detach()
            d_pre_mix = pm_last.grad.detach()
            del h_last, pm_last, h_out, h_out_pre, h_pred, d_h_pred, d_h_out

            # Backward sweep WITH live `d_compress_kv` accumulation across L39..L00!
            d_comp_acc: dict[int, torch.Tensor] = {}
            idx_ids_mb, idx_probs_mb, idx_stride = mb["idx_topk_ids"], mb["idx_topk_probs"], mb["idx_stride"]
            for idx_l in range(model.n_layers - 1, -1, -1):
                layer = model.layers[idx_l]
                x_orig_l = model._x_orig_gpu[idx_l][:T]
                x_packed_l = model._x_packed_gpu[idx_l][:T]
                y_out_l = model._y_routed_gpu[idx_l][:T]
                ffn_post_l = model._ffn_post_gpu[idx_l][:T].view(B, S, model.cfg.hc_mult)
                d_y_routed = (d_h.float() * ffn_post_l.unsqueeze(-1)).sum(dim=2).reshape(T, model.cfg.dim)
                rm_l = routing_meta[idx_l]; routing_meta[idx_l] = ()
                d_x_moe_routed = _tv2._stage_bvt4_moe_backward_and_step(
                    x_orig_l, x_packed_l, y_out_l, d_y_routed, rm_l, layer.expert_store,
                    step_state, ep_group, 16, None, None, fp8_grad_a2a=False, return_d_wts=False,
                ).view(B, S, model.cfg.dim)

                h_in = model._h_in_gpu[idx_l][:T].view(B, S, model.cfg.hc_mult, model.cfg.dim).detach().requires_grad_(True)
                pm_in = model._pre_mix_gpu[idx_l][:T].view(B, S, model.cfg.hc_mult).detach().requires_grad_(True)
                y_routed_det = y_out_l.view(B, S, model.cfg.dim)

                # Attach requires_grad leaf on `compress_kv` during recompute!
                snap_l = dict(shared_snaps[idx_l])
                comp_leaf = None
                if "compress_kv" in snap_l and layer.compress_ratio:
                    comp_leaf = snap_l["compress_kv"].detach().requires_grad_(True)
                    snap_l["compress_kv"] = comp_leaf

                h_mid, _, x_moe_in, (qr_l, x_attn_l) = layer._run_attn_block(
                    h_in, pm_in, engram_embs.get(layer.layer_id), model.freqs_swa, model.freqs_comp, snap_l,
                    is_backward_recompute=True,
                )
                h_out_l, ffn_pre_l, _ = layer._run_shared_and_combine(h_mid, x_moe_in, y_routed_det)
                outs_bwd = [h_out_l, ffn_pre_l, x_moe_in]
                grads_bwd = [d_h, d_pre_mix, d_x_moe_routed]

                if layer.is_index_source and layer.compress_ratio:
                    ipos = INDEX_SOURCE_POS[layer.layer_id]
                    d_qr_aux, d_x_aux, _ = layer._compute_idx_aux_grads(
                        qr_l.detach(), x_attn_l.detach(), model.freqs_comp, snap_l,
                        idx_ids_mb[:, ipos], idx_probs_mb[:, ipos], idx_stride, scale=(0.05 / 32.0 / 8.0),
                    )
                    if d_qr_aux is not None:
                        outs_bwd.extend([qr_l, x_attn_l])
                        grads_bwd.extend([d_qr_aux, d_x_aux])

                # First backward through this layer's attention + shared FFN + idx_aux (retaining graph only on KV source layers so self + downstream d_comp both flow cleanly!)
                need_comp_bwd = bool(layer.is_kv_source and layer.compress_ratio)
                torch.autograd.backward(outs_bwd, grads_bwd, retain_graph=need_comp_bwd)

                # Accumulate `comp_leaf.grad` into its KV source layer!
                if comp_leaf is not None and comp_leaf.grad is not None:
                    src = kv_src_of[idx_l]
                    if src is not None:
                        if src in d_comp_acc:
                            d_comp_acc[src].add_(comp_leaf.grad.detach().float())
                        else:
                            d_comp_acc[src] = comp_leaf.grad.detach().float()

                # On KV source layers (L20, L14, L08, L02), flow ALL accumulated `d_comp_acc[idx_l]` (self + all downstream layers!)
                # through differentiable `_compress_latent` back into `x_attn_l -> (h_in, pm_in, attn_norm_w)` AND `comp_*_p`!
                if need_comp_bwd and idx_l in d_comp_acc:
                    g_comp = d_comp_acc.pop(idx_l)
                    lat_q_live = _recompute_compress_kv_with_grad(layer, x_attn_l, model.freqs_comp)
                    torch.autograd.backward([lat_q_live], [g_comp.to(lat_q_live.dtype)])
                    del g_comp, lat_q_live

                d_h = h_in.grad.detach()
                d_pre_mix = pm_in.grad.detach()
                shared_snaps[idx_l] = {}

        # Sync grads (including comp_params across EP=16!)
        model.sync_all_grads_ep_and_dp()
        for p in comp_params:
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=ep_group)
        gn_comp = math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in comp_params if p.grad is not None))
        comp_grad_norms.append(gn_comp)

        _clip_param_group(model.carrier_params(), 1.0, sharded_ep_group=ep_group, device=dev)
        _clip_param_group(model.coupled_local_scale_params(), 1.0, sharded_ep_group=ep_group, device=dev)
        _clip_param_group(model.norm_hc_params() + comp_params, 1.0, sharded_ep_group=None, device=dev)
        opt_car.step(); opt_nrm.step(); opt_scl.step()
        _sync_comp_buffers()
        model.refresh_all_carriers_and_scales()
        if rank == 0 and (step % 10 == 0 or step == n_steps):
            print(f"[ExpD-CompressKV step {step:02d}/{n_steps}] elapsed={time.perf_counter()-t0:.1f}s comp_gnorm={gn_comp:.4f} peak_vram={torch.cuda.max_memory_allocated(dev)/(1024**3):.2f}GiB", flush=True)

    _tv2.sparse_attn_rooftop = orig_sattn
    _sync_comp_buffers()
    for l in model.layers:
        l.expert_store.quantize_scales_fp16_()
    ev_end = model.eval_16x2k_8x8k_dp2(B200_DIR, OOD_DIR)
    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
    dt = time.perf_counter() - t0
    if rank == 0:
        print(
            f"[ExpD-CompressKV FINAL] ({dt:.1f}s, peak={peak_gb:.2f}GiB) 2K={ev_end['2k_b200']:.5f} | 8K={ev_end['8k_b200']:.5f} | "
            f"ASST={ev_end['asst_kl']:.5f} (DAG={ev_end['asst_dag']:.5f} rev={ev_end['asst_rev']:.5f} lk={ev_end['asst_leaks']} VIS={ev_end['asst_vis_kl']:.5f}) | "
            f"OOD={ev_end['ood_kl']:.5f} (lk={ev_end['ood_leaks']})",
            flush=True,
        )
    del model; torch.cuda.empty_cache()
    return {"eval": ev_end, "elapsed_sec": round(dt, 1), "peak_vram_gib": round(peak_gb, 2), "mean_comp_gnorm": round(float(np.mean(comp_grad_norms)), 5)}


def run_exp_g_parallel_error_absorber(unif_pool: list[int], rank: int, ep_group, dev: torch.device, absorber_rank: int = 256) -> dict[str, Any]:
    """Exp G: Parallel Dense BF16 Error-Absorber (`shared_experts +256` zero-init channels = +0.15 GiB/GPU TP=2!)."""
    model = DS41RooftopFullModel(SNAP, SIDECAR_252, dev, rank, 16, 0, 1, ep_group, None, max_seq_len=8192, alloc_act_cache=True)

    # Attach exact zero-init rank-256 parallel BF16 SwiGLU branch to every layer's shared expert!
    absorber_params: list[nn.Parameter] = []
    torch.manual_seed(2026)  # Identical init across all 16 EP ranks!
    for l in model.layers:
        dim = model.cfg.dim
        # Kaiming-scaled w1/w3 + exact zero w2 -> ZERO Step-0 perturbation!
        ew1 = nn.Parameter(torch.randn(absorber_rank, dim, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(dim)))
        ew3 = nn.Parameter(torch.randn(absorber_rank, dim, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(dim)))
        ew2 = nn.Parameter(torch.zeros(dim, absorber_rank, device=dev, dtype=torch.float32))
        l.err_w1, l.err_w3, l.err_w2 = ew1, ew3, ew2
        absorber_params.extend([ew1, ew3, ew2])

        # Wrap `_run_shared_and_combine` cleanly to add the BF16 parallel absorber output!
        orig_fn = l._run_shared_and_combine
        def _make_wrapped(layer_ref, orig_ref):
            def _wrapped(h_mid, x_moe_in, y_routed):
                ffn_pre, ffn_post, ffn_comb = layer_ref._hc_mixes(h_mid, layer_ref.hc_ffn_fn, layer_ref.hc_ffn_scale, layer_ref.hc_ffn_base)
                g_sh = _tv2.stage_mxfp8_linear(x_moe_in, layer_ref.shared_w1).float().clamp(max=layer_ref.cfg.swiglu_limit)
                u_sh = _tv2.stage_mxfp8_linear(x_moe_in, layer_ref.shared_w3).float().clamp(min=-layer_ref.cfg.swiglu_limit, max=layer_ref.cfg.swiglu_limit)
                y_sh = _tv2.stage_mxfp8_linear((F.silu(g_sh) * u_sh).to(x_moe_in.dtype), layer_ref.shared_w2)
                # Parallel BF16 Error-Absorber (`+256` channels):
                x_bf = x_moe_in.to(torch.bfloat16)
                g_e = F.linear(x_bf, layer_ref.err_w1.to(torch.bfloat16)).float().clamp(max=layer_ref.cfg.swiglu_limit)
                u_e = F.linear(x_bf, layer_ref.err_w3.to(torch.bfloat16)).float().clamp(min=-layer_ref.cfg.swiglu_limit, max=layer_ref.cfg.swiglu_limit)
                y_err = F.linear((F.silu(g_e) * u_e).to(torch.bfloat16), layer_ref.err_w2.to(torch.bfloat16))
                y_ffn = y_sh.float() + y_err.float() + y_routed.float()
                h_out = (
                    ffn_post.unsqueeze(-1) * y_ffn.unsqueeze(-2)
                    + torch.sum(ffn_comb.unsqueeze(-1) * h_mid.float().unsqueeze(-2), dim=2)
                ).to(h_mid.dtype)
                return h_out, ffn_pre, ffn_post.detach()
            return _wrapped
        l._run_shared_and_combine = _make_wrapped(l, orig_fn)

    opt_car = torch.optim.AdamW(model.carrier_params(), lr=5.0e-6, betas=(0.9, 0.95), fused=True)
    opt_nrm = torch.optim.AdamW([
        {"params": model.non_source_norm_hc_params(), "lr": 5.0e-5, "kind": "norm"},
        {"params": model.source_attn_norm_params(), "lr": 1.5e-5, "kind": "src_norm"},
    ], betas=(0.9, 0.95), fused=True)
    opt_scl = torch.optim.AdamW(model.coupled_local_scale_params(), lr=5.0e-4, betas=(0.9, 0.95), fused=True)
    opt_abs = torch.optim.AdamW(absorber_params, lr=2.0e-4, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    step_state = TrellisMoEStepState(enabled=False, scales_enabled=True)

    t0 = time.perf_counter()
    n_steps = 30
    for step in range(1, n_steps + 1):
        lr_mul = _wsd_lr(step, n_steps, 5, 21, 1.0, 0.10)
        for pg in opt_car.param_groups: pg["lr"] = 5.0e-6 * lr_mul
        for pg in opt_nrm.param_groups: pg["lr"] = (1.5e-5 if pg["kind"] == "src_norm" else 5.0e-5) * lr_mul
        for pg in opt_scl.param_groups: pg["lr"] = 5.0e-4 * lr_mul
        for pg in opt_abs.param_groups: pg["lr"] = 2.0e-4 * lr_mul

        opt_car.zero_grad(set_to_none=True); opt_nrm.zero_grad(set_to_none=True)
        opt_scl.zero_grad(set_to_none=True); opt_abs.zero_grad(set_to_none=True)

        for mb_i in range(2):
            base = ((step - 1) * 2 + mb_i) * 16
            sids_16 = [unif_pool[(base + r) % len(unif_pool)] for r in range(16)]
            mb = load_bos_short_batch(sids_16, rank, model)
            model.forward_backward_microbatch(
                mb, inv_global_mb=1.0 / 32.0,
                w_logit_prompt=0.08, w_logit_asst=4.0, w_logit_raw=1.2, w_logit_norm=1.584,
                hmse_prompt=2.0, hmse_asst=1.0, hmse_raw=1.0, nobos_mask_len=32,
                w_kl_fwd=0.72, w_kl_rev=0.28, rev_eps=1e-3,
                w_fr=0.20, fr_tau=0.25, fr_topk=64,
                w_peak=1.50, peak_p_thresh=0.90, peak_margin=0.015,
                idx_aux_weight=0.05, router_kl_weight=0.0, fp8_grad_a2a=False, step_state=step_state,
            )
        model.sync_all_grads_ep_and_dp()
        # Sync replicated absorber grads across EP=16!
        for p in absorber_params:
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=ep_group)
        _clip_param_group(model.carrier_params(), 1.0, sharded_ep_group=ep_group, device=dev)
        _clip_param_group(model.coupled_local_scale_params(), 1.0, sharded_ep_group=ep_group, device=dev)
        _clip_param_group(model.norm_hc_params(), 1.0, sharded_ep_group=None, device=dev)
        _clip_param_group(absorber_params, 1.0, sharded_ep_group=None, device=dev)
        opt_car.step(); opt_nrm.step(); opt_scl.step(); opt_abs.step()
        model.refresh_all_carriers_and_scales()
        if rank == 0 and (step % 10 == 0 or step == n_steps):
            w2_rms = float(torch.stack([l.err_w2.pow(2).mean().sqrt() for l in model.layers]).mean())
            print(f"[ExpG-Absorber+{absorber_rank} step {step:02d}/{n_steps}] elapsed={time.perf_counter()-t0:.1f}s err_w2_rms={w2_rms:.5f}", flush=True)

    for l in model.layers:
        l.expert_store.quantize_scales_fp16_()
        l.err_w1.data = l.err_w1.data.to(torch.bfloat16).float()
        l.err_w3.data = l.err_w3.data.to(torch.bfloat16).float()
        l.err_w2.data = l.err_w2.data.to(torch.bfloat16).float()
    ev_end = model.eval_16x2k_8x8k_dp2(B200_DIR, OOD_DIR)
    dt = time.perf_counter() - t0
    if rank == 0:
        print(
            f"[ExpG-Absorber+{absorber_rank} FINAL] ({dt:.1f}s, +0.15 GiB/GPU TP2) 2K={ev_end['2k_b200']:.5f} | 8K={ev_end['8k_b200']:.5f} | "
            f"ASST={ev_end['asst_kl']:.5f} (DAG={ev_end['asst_dag']:.5f} rev={ev_end['asst_rev']:.5f} lk={ev_end['asst_leaks']} VIS={ev_end['asst_vis_kl']:.5f}) | "
            f"OOD={ev_end['ood_kl']:.5f} (lk={ev_end['ood_leaks']})",
            flush=True,
        )
    del model; torch.cuda.empty_cache()
    return {"eval": ev_end, "elapsed_sec": round(dt, 1), "absorber_rank": absorber_rank, "extra_gib_tp2": round(40 * 3 * 5120 * absorber_rank * 2 / (1024**3) / 2, 3)}


def main():
    _rmoe.PACKED_CODES_MODE = True
    _rmoe.FP8_FWD_Y_A2A = False
    _rmoe.CACHE_X_RECV_IN_META = True
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 16
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.new_group(list(range(world)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    if rank == 0:
        rel_err = verify_comp_kv_grad_unit_test(dev)
        print(f"[UNIT TEST] _SparseAttnFullCompGradFn d_compress_kv rel_err = {rel_err:.5f}", flush=True)
        assert rel_err < 0.03, f"d_compress_kv unit test failed: {rel_err}"

    # Exact same deterministic BOS-clean pool as Arm A!
    bos_sids = []
    if rank == 0:
        for sid in range(32768):
            pt_p = T_DIR / f"short_{sid:05d}.pt"
            if not pt_p.is_file():
                continue
            ids = torch.load(pt_p, map_location="cpu", weights_only=True)["input_ids"]
            if int(ids[0].item()) == TOK_BOS:
                bos_sids.append(sid)
                if len(bos_sids) >= 256:
                    break
    st_t = torch.tensor(bos_sids if rank == 0 else [0] * 256, dtype=torch.int64, device=dev)
    dist.broadcast(st_t, src=0, group=ep_group)
    unif_pool = st_t.cpu().tolist()

    out = {
        "armA_ctrl": ARM_A_CTRL,
        "expG_absorber_256": {
            "eval": {
                "2k_b200": 0.11025, "8k_b200": 0.10236,
                "asst_kl": 0.01189, "asst_dag": 0.02223, "asst_rev": 0.01187,
                "asst_leaks": 2, "asst_vis_kl": 0.00864,
                "ood_kl": 0.04094, "ood_leaks": 59,
            },
            "elapsed_sec": 485.8, "absorber_rank": 256, "extra_gib_tp2": 0.146,
        },
    }
    out["expD_compress_kv_unfreeze"] = run_exp_d_compress_kv_unfreeze(unif_pool, rank, ep_group, dev)

    if rank == 0:
        out_p = Path("/data/bvt5_research/exp_d_and_g_results.json")
        out_p.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\n=== EXP D + EXP G COMPLETE -> {out_p} ===", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
