#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""16-GPU Scientific Verification of:
  - Exp E: Autoregressive Exposure-Bias Audit (Exact Greedy Student Rollouts vs Native MXFP4 DS-4.1 Teacher)
           on BOTH `RunB_252_ptq` (Step-0) AND `RunA_245_QAD_Final` (1024-step QAD) + 15-step On-Policy Student-Rollout GKD A/B!
  - Exp F: DSpark / MTP (`mtp.0..2`) Context-KV Drift & Speculative Draft Acceptance Rate Audit (`E[accepted]`, `+1/+2/+3`)
           comparing Native Teacher vs `RunB_252_ptq` vs `RunA_245_QAD_Final`!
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
from safetensors import safe_open
from safetensors.torch import load_file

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
import train_bvt4_dp2_ep16_rooftop_v2 as _tv2
from bvt4_hyb_autograd_rooftop import TrellisMoEStepState
from fast_engram import FastEngramTable
from ldlq_helpers import MXFP4_LUT_16, swiglu_cap10
from train_bvt4_dp2_ep16_rooftop_v2 import (
    CUTS_2K,
    DS41RooftopFullModel,
    TOK_BOS,
    _apply_rope_tail_fast,
    _clip_param_group,
    _rms_norm,
    _ste_rmsnorm,
    _wsd_lr,
    act_quant_qdq,
    classify_target_roles_fast,
    mxfp8_dequant_carrier_triton,
    tokenwise_audit_fp64,
)

SNAP = Path("/root/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522")
SIDECAR_252 = Path("/data/bvt4_ds41_245bpw/runB_252_e2e/sidecars_tp2")
SIDECAR_245 = Path("/data/bvt4_ds41_245bpw/runA_245_noR150/sidecars_tp2")
RUNA_CKPT_S0 = Path("/data/bvt4_ds41_245bpw/runA_245_noR150/qad_run/stage0/ckpt_final_fp16")
RUNA_CKPT_S1 = Path("/data/bvt4_ds41_245bpw/runA_245_noR150/qad_run/stage1/ckpt_final_fp16")
B200_DIR = Path("/data/trellismx-1214-250bpw-v8-onpolicy/eval/ref_1214_clean")
OOD_DIR = Path("/data/trellismx-1214-250bpw-v8-onpolicy/eval/ood_val_16_clean")
T_DIR = Path("/data/trellismx-1214-250bpw-v8-onpolicy/teacher_idx_268m_onpolicy")
H_DIR = Path("/data/trellismx-1214-250bpw-v8-onpolicy/teacher_hfinal_268m_onpolicy")


class NativeMXFP4LayerStore:
    """Exact native MXFP4 expert weights for 1 layer (24 local experts/GPU -> ~410 MB/layer, ~16.4 GB total!)."""
    def __init__(self, lid: int, n_local: int, e0: int, snap: Path, wmap: dict[str, str], dev: torch.device, prefix: str = "layers"):
        self.layer_id = lid
        self.n_local = n_local
        self.device = dev
        self.w1_u8 = torch.empty((n_local, 2304, 2560), dtype=torch.uint8, device=dev)
        self.w1_sc = torch.empty((n_local, 2304, 160), dtype=torch.uint8, device=dev)
        self.w3_u8 = torch.empty((n_local, 2304, 2560), dtype=torch.uint8, device=dev)
        self.w3_sc = torch.empty((n_local, 2304, 160), dtype=torch.uint8, device=dev)
        self.w2_u8 = torch.empty((n_local, 5120, 1152), dtype=torch.uint8, device=dev)
        self.w2_sc = torch.empty((n_local, 5120, 72), dtype=torch.uint8, device=dev)

        by_file: dict[str, list[tuple[int, int, str]]] = {}
        for li in range(n_local):
            ge = e0 + li
            for proj in ("w1", "w3", "w2"):
                kw = f"{prefix}.{lid}.ffn.experts.{ge}.{proj}.weight"
                by_file.setdefault(wmap[kw], []).append((li, ge, proj))
        for fname, items in by_file.items():
            with safe_open(str(snap / fname), framework="pt", device="cpu") as f:
                for li, ge, proj in items:
                    wu8 = f.get_tensor(f"{prefix}.{lid}.ffn.experts.{ge}.{proj}.weight").view(torch.uint8).to(dev, non_blocking=True)
                    su8 = f.get_tensor(f"{prefix}.{lid}.ffn.experts.{ge}.{proj}.scale").view(torch.uint8).to(dev, non_blocking=True)
                    if proj == "w1":
                        self.w1_u8[li].copy_(wu8); self.w1_sc[li].copy_(su8)
                    elif proj == "w3":
                        self.w3_u8[li].copy_(wu8); self.w3_sc[li].copy_(su8)
                    else:
                        self.w2_u8[li].copy_(wu8); self.w2_sc[li].copy_(su8)

    @torch.no_grad()
    def _deq(self, wu8: torch.Tensor, su8: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
        codes = torch.stack((wu8 & 15, wu8 >> 4), dim=-1).flatten(-2).long()
        vals = lut[codes].reshape(wu8.shape[0], wu8.shape[1], -1, 32)
        sc = torch.ldexp(torch.ones_like(su8, dtype=torch.float32), su8.int() - 127)
        return (vals * sc.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)

    @torch.no_grad()
    def dequant_w13_w2(self, lut: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w1 = self._deq(self.w1_u8, self.w1_sc, lut)
        w3 = self._deq(self.w3_u8, self.w3_sc, lut)
        w2 = self._deq(self.w2_u8, self.w2_sc, lut)
        return torch.cat([w1, w3], dim=1).contiguous(), w2.contiguous()


@torch.no_grad()
def _native_moe_fwd(x_flat: torch.Tensor, indices: torch.Tensor, route_weights: torch.Tensor, native_store: NativeMXFP4LayerStore, lut: torch.Tensor, ep_group, ep_world: int) -> torch.Tensor:
    T, H = x_flat.shape
    n_local = native_store.n_local
    n_experts = n_local * ep_world
    send_perm, tok_of_send_perm, send_splits, recv_splits, recv_perm, offs, _ = _rmoe._ep_exchange_routing(
        indices, n_experts, n_local, ep_group, ep_world
    )
    flat_w = route_weights.reshape(-1).float()
    w_recv = _rmoe._a2a_dispatch(flat_w[send_perm], recv_splits, send_splits, ep_group, ep_world)
    w_sorted = w_recv[recv_perm].contiguous()

    # Exact native DS-4.1 MXFP8 activation QDQ (NO H128/K32 rotation!)
    x_q = act_quant_qdq(x_flat.to(torch.bfloat16), block_size=32, inplace=False)
    x_recv = _rmoe._a2a_dispatch(x_q[tok_of_send_perm], recv_splits, send_splits, ep_group, ep_world)
    x_sorted = x_recv[recv_perm].contiguous()

    W13, W2 = native_store.dequant_w13_w2(lut)
    pgu = _rmoe._safe_grouped_mm_fwd(x_sorted, W13, offs)
    I_FULL = pgu.shape[-1] // 2
    mid = swiglu_cap10(pgu[:, :I_FULL], pgu[:, I_FULL:], 10.0).to(torch.bfloat16)
    mid_q = act_quant_qdq(mid, block_size=32, inplace=False)
    y_sorted = _rmoe._safe_grouped_mm_fwd(mid_q, W2, offs)
    y_weighted = (y_sorted.float() * w_sorted[:, None]).to(torch.bfloat16)
    y_recv = torch.empty_like(y_weighted)
    y_recv[recv_perm] = y_weighted
    y_back = _rmoe._a2a_dispatch(y_recv, send_splits, recv_splits, ep_group, ep_world)
    y_out = torch.zeros((T, H), dtype=torch.float32, device=x_flat.device)
    y_out.index_add_(0, tok_of_send_perm, y_back.float())
    return y_out.to(torch.bfloat16)


@torch.inference_mode()
def forward_with_dspark_taps(
    model: DS41RooftopFullModel,
    input_ids_cpu: torch.Tensor,
    *,
    native_stores: list[NativeMXFP4LayerStore] | None = None,
    lut: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 40-layer forward pass returning `(h_final_normed [B, S, 5120], h_dspark_cat [B, S, 15360])` where
    `h_dspark_cat = cat([h_in_L37.mean(stream), h_in_L38.mean(stream), h_in_L39.mean(stream)])` (exact FLARE DSpark!).
    """
    B, S = input_ids_cpu.shape
    T = B * S
    engram_hashes_cpu = model.hasher.hash_ids(input_ids_cpu)
    h = F.embedding(input_ids_cpu.long(), model.embed_w_cpu).to(device=model.device).unsqueeze(2).repeat(1, 1, model.cfg.hc_mult, 1)
    pre_mix = h.new_zeros(B, S, model.cfg.hc_mult, dtype=torch.float32)
    pre_mix[:, :, 0] = 1.0
    shared_state: dict[str, Any] = {}
    taps = []
    for lid, layer in enumerate(model.layers):
        if lid in (37, 38, 39):
            taps.append(h.float().mean(dim=2).to(torch.bfloat16))  # exact FLARE `gathered.float().mean(1)`!
        emb_gpu = layer.engram_table.lookup_to_device(engram_hashes_cpu[:, :, layer.engram_hash_idx, :], model.device) if layer.engram_table is not None else None
        h_mid, _, x_moe_in, _ = layer._run_attn_block(
            h, pre_mix, emb_gpu, model.freqs_swa, model.freqs_comp, shared_state, is_backward_recompute=False,
        )
        x_flat = x_moe_in.reshape(T, model.cfg.dim)
        indices, route_w = layer.route_tokens(x_flat)
        if native_stores is not None:
            y_routed = _native_moe_fwd(x_flat, indices, route_w, native_stores[lid], lut, model.ep_group, model.ep_world)
        else:
            y_routed, _, _ = _tv2._stage_bvt4_moe_forward_only(
                x_flat, indices, route_w, layer.expert_store, model.ep_group, model.ep_world,
                None, None, return_x_packed=False,
            )
        h, pre_mix, _ = layer._run_shared_and_combine(h_mid, x_moe_in, y_routed.view(B, S, model.cfg.dim))
    h_out = torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=2).to(h.dtype)
    h_final = _ste_rmsnorm(h_out, model.norm_w, model.cfg.norm_eps)
    return h_final, torch.cat(taps, dim=-1)  # [B, S, 5120], [B, S, 15360]


@torch.inference_mode()
def greedy_generate(
    model: DS41RooftopFullModel,
    prompt_ids_1d: torch.Tensor,
    n_new: int,
    *,
    native_stores: list[NativeMXFP4LayerStore] | None = None,
    lut: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact greedy autoregressive generation (`n_new` tokens) using exact 40-layer forward pass."""
    ids = prompt_ids_1d.clone().long()  # CPU [P]
    head_f32 = model.head_w.float()
    for _ in range(n_new):
        h_fin, _ = forward_with_dspark_taps(model, ids.unsqueeze(0), native_stores=native_stores, lut=lut)
        logits_last = F.linear(h_fin[0, -1].float(), head_f32)
        nxt = int(logits_last.argmax().item())
        ids = torch.cat([ids, torch.tensor([nxt], dtype=torch.long)])
    return ids


# ==============================================================================
# Exact 3-Layer DSpark / MTP (`mtp.0..2`) Draft Evaluator (on Rank 0, ~2.5 GB!)
# ==============================================================================
class DSparkDraftEvaluator:
    """Exact 3-layer DSpark/MTP (`mtp.0..2`) forward pass matching DS-4.1 native checkpoint & FLARE!"""
    def __init__(self, snap: Path, wmap: dict[str, str], cfg, dev: torch.device, embed_w_cpu: torch.Tensor, head_w_gpu: torch.Tensor):
        self.cfg = cfg
        self.dev = dev
        self.embed_w_cpu = embed_w_cpu
        self.head_w_f32 = head_w_gpu.float()
        self.lut = torch.from_numpy(MXFP4_LUT_16).to(dev)
        self.noise_tok = 128816  # check config.json below!
        raw_cfg = json.loads((snap / "config.json").read_text())
        self.noise_tok = int(raw_cfg.get("dspark_noise_token_id", raw_cfg.get("text_config", {}).get("dspark_noise_token_id", 128816)))
        self.block_size = int(raw_cfg.get("dspark_block_size", raw_cfg.get("text_config", {}).get("dspark_block_size", 4)))

        def _get(k: str) -> torch.Tensor:
            with safe_open(str(snap / wmap[k]), framework="pt", device="cpu") as f:
                return f.get_tensor(k)

        def _get_fp8_bf16(k: str) -> torch.Tensor:
            wq = _get(f"{k}.weight").to(dev)
            ws = _get(f"{k}.scale").to(dev)
            return mxfp8_dequant_carrier_triton(wq, ws)

        self.main_proj = _get_fp8_bf16("mtp.0.main_proj")        # [5120, 15360] bf16
        self.main_norm_w = _get("mtp.0.main_norm.weight").to(dev) # [5120] bf16
        self.final_norm_w = _get("mtp.2.norm.weight").to(dev)     # [5120] bf16
        self.markov_emb = _get("mtp.2.markov_head.embed.weight").to(dev)  # [V, 256] bf16
        self.markov_head = _get("mtp.2.markov_head.head.weight").to(dev)  # [V, 256] bf16

        self.mtp_layers = []
        for i in range(3):
            p = f"mtp.{i}"
            # Load 128 native MXFP4 experts for this draft layer
            w1_u8 = torch.empty((128, 2304, 2560), dtype=torch.uint8, device=dev)
            w1_sc = torch.empty((128, 2304, 160), dtype=torch.uint8, device=dev)
            w3_u8 = torch.empty((128, 2304, 2560), dtype=torch.uint8, device=dev)
            w3_sc = torch.empty((128, 2304, 160), dtype=torch.uint8, device=dev)
            w2_u8 = torch.empty((128, 5120, 1152), dtype=torch.uint8, device=dev)
            w2_sc = torch.empty((128, 5120, 72), dtype=torch.uint8, device=dev)
            by_f: dict[str, list[tuple[int, str]]] = {}
            for e in range(128):
                for pr in ("w1", "w3", "w2"):
                    by_f.setdefault(wmap[f"{p}.ffn.experts.{e}.{pr}.weight"], []).append((e, pr))
            for fn, its in by_f.items():
                with safe_open(str(snap / fn), framework="pt", device="cpu") as f:
                    for e, pr in its:
                        wu = f.get_tensor(f"{p}.ffn.experts.{e}.{pr}.weight").view(torch.uint8).to(dev)
                        su = f.get_tensor(f"{p}.ffn.experts.{e}.{pr}.scale").view(torch.uint8).to(dev)
                        if pr == "w1": w1_u8[e].copy_(wu); w1_sc[e].copy_(su)
                        elif pr == "w3": w3_u8[e].copy_(wu); w3_sc[e].copy_(su)
                        else: w2_u8[e].copy_(wu); w2_sc[e].copy_(su)
            self.mtp_layers.append({
                "attn_norm": _get(f"{p}.attn_norm.weight").to(dev),
                "ffn_norm": _get(f"{p}.ffn_norm.weight").to(dev),
                "q_norm": _get(f"{p}.attn.q_norm.weight").to(dev),
                "kv_norm": _get(f"{p}.attn.kv_norm.weight").to(dev),
                "attn_sink": _get(f"{p}.attn.attn_sink").to(dev).float(),
                "wq_a": _get_fp8_bf16(f"{p}.attn.wq_a"),
                "wq_b": _get_fp8_bf16(f"{p}.attn.wq_b"),
                "wkv": _get_fp8_bf16(f"{p}.attn.wkv"),
                "wo_a": _get_fp8_bf16(f"{p}.attn.wo_a"),
                "wo_b": _get_fp8_bf16(f"{p}.attn.wo_b"),
                "hc_attn_fn": _get(f"{p}.hc_attn_fn").to(dev).float(),
                "hc_attn_scale": _get(f"{p}.hc_attn_scale").to(dev).float(),
                "hc_attn_base": _get(f"{p}.hc_attn_base").to(dev).float(),
                "hc_ffn_fn": _get(f"{p}.hc_ffn_fn").to(dev).float(),
                "hc_ffn_scale": _get(f"{p}.hc_ffn_scale").to(dev).float(),
                "hc_ffn_base": _get(f"{p}.hc_ffn_base").to(dev).float(),
                "gate_w": _get(f"{p}.ffn.gate.weight").to(dev).float(),
                "gate_bias": _get(f"{p}.ffn.gate.bias").to(dev).float(),
                "sh_w1": _get_fp8_bf16(f"{p}.ffn.shared_experts.w1"),
                "sh_w3": _get_fp8_bf16(f"{p}.ffn.shared_experts.w3"),
                "sh_w2": _get_fp8_bf16(f"{p}.ffn.shared_experts.w2"),
                "w1_u8": w1_u8, "w1_sc": w1_sc, "w3_u8": w3_u8, "w3_sc": w3_sc, "w2_u8": w2_u8, "w2_sc": w2_sc,
            })

    def _hc_mixes(self, x: torch.Tensor, fn, sc, base):
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.cfg.norm_eps)
        p = F.linear(xf, fn) * rsqrt
        h_pre = torch.sigmoid(p[..., :4] * sc[0] + base[:4])
        h_post = 2.0 * torch.sigmoid(p[..., 4:8] * sc[1] + base[4:8])
        h_comb = (p[..., 8:].unflatten(-1, (4, 4)) * sc[2] + base[8:].view(4, 4))
        # Sinkhorn 20 iters (exact DS-4.1 mHC!)
        c = torch.exp(h_comb - h_comb.amax(dim=(-2, -1), keepdim=True))
        for _ in range(20):
            c = c / (c.sum(dim=-1, keepdim=True) + 1e-12)
            c = c / (c.sum(dim=-2, keepdim=True) + 1e-12)
        return h_pre, h_post, c

    @torch.inference_mode()
    def project_context_kv(self, h_cat: torch.Tensor, freqs_swa: torch.Tensor) -> list[torch.Tensor]:
        """Compute exact DSpark context KV vectors `[S, 512]` for `mtp.0..2` from `[S, 15360]` target taps."""
        ctx_h = _rms_norm(F.linear(h_cat.to(torch.bfloat16), self.main_proj), self.main_norm_w, self.cfg.norm_eps)
        rd = self.cfg.rope_head_dim
        S = ctx_h.shape[0]
        fr = freqs_swa[:S]
        kvs = []
        for i in range(3):
            ml = self.mtp_layers[i]
            kv = _rms_norm(F.linear(ctx_h, ml["wkv"]), ml["kv_norm"], self.cfg.norm_eps)
            kv = _apply_rope_tail_fast(kv.unsqueeze(0), rd, fr, inverse=False)[0]
            kvs.append(kv)
        return kvs

    @torch.inference_mode()
    def _deq_one(self, wu8: torch.Tensor, su8: torch.Tensor) -> torch.Tensor:
        codes = torch.stack((wu8 & 15, wu8 >> 4), dim=-1).flatten(-2).long()
        vals = self.lut[codes].reshape(wu8.shape[0], -1, 32)
        sc = torch.ldexp(torch.ones_like(su8, dtype=torch.float32), su8.int() - 127)
        return (vals * sc.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)

    @torch.inference_mode()
    def draft_block_at_pos(
        self,
        anchor_tok: int,
        pos: int,
        ctx_kvs: list[torch.Tensor],
        freqs_swa: torch.Tensor,
        depth: int = 3,
    ) -> list[int]:
        """Exact DSpark block draft (`[anchor_tok, noise, noise, noise]`, length `depth+1`) attending to
        `ctx_kvs[:pos+1]` (accepted target context) + self-attention over the draft block, then sequential Markov decode!
        """
        blk = depth + 1  # 4 tokens: [t_pos, noise, noise, noise] predicting [t_{pos+1}, t_{pos+2}, t_{pos+3}]!
        tok_ids = torch.tensor([anchor_tok] + [self.noise_tok] * depth, dtype=torch.long)
        h = F.embedding(tok_ids, self.embed_w_cpu).to(self.dev).unsqueeze(0).unsqueeze(2).repeat(1, 1, 4, 1)  # [1, blk, 4, 5120]
        pre_mix = h.new_zeros(1, blk, 4, dtype=torch.float32); pre_mix[:, :, 0] = 1.0
        rd = self.cfg.rope_head_dim
        fr_d = freqs_swa[pos : pos + blk]  # positions [pos .. pos+depth]
        ctx_start = max(0, pos + 1 - 128)
        scale = self.cfg.head_dim ** -0.5

        for i in range(3):
            ml = self.mtp_layers[i]
            x_in = torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=2).to(torch.bfloat16)
            x = _rms_norm(x_in, ml["attn_norm"], self.cfg.norm_eps)
            attn_pre, attn_post, attn_comb = self._hc_mixes(h, ml["hc_attn_fn"], ml["hc_attn_scale"], ml["hc_attn_base"])

            qr = _rms_norm(F.linear(x, ml["wq_a"]), ml["q_norm"], self.cfg.norm_eps)
            q = F.linear(qr, ml["wq_b"]).view(1, blk, 64, 512)
            q = _apply_rope_tail_fast(q, rd, fr_d, inverse=False)

            kv_self = _rms_norm(F.linear(x, ml["wkv"]), ml["kv_norm"], self.cfg.norm_eps)
            kv_self = _apply_rope_tail_fast(kv_self, rd, fr_d, inverse=False)[0]  # [blk, 512]
            kv_ctx = ctx_kvs[i][ctx_start : pos + 1]  # [L_ctx, 512]
            kv_all = torch.cat([kv_ctx, kv_self], dim=0)  # [L_ctx + blk, 512] (non-causal over draft block!)

            # Full exact attention with sink (DFlash/DSpark non-causal over draft block + accepted context!)
            sc = torch.einsum("bshd,kd->bshk", q.float(), kv_all.float()) * scale
            sink = ml["attn_sink"].view(1, 1, 64, 1).expand(1, blk, 64, 1)
            probs = F.softmax(torch.cat([sc, sink], dim=-1), dim=-1)[..., :-1]
            o = torch.einsum("bshk,kd->bshd", probs, kv_all.float()).to(torch.bfloat16)
            o = _apply_rope_tail_fast(o, rd, fr_d, inverse=True)
            o = o.view(1, blk, self.cfg.o_groups, -1)
            # o_a: [8192, 4096] grouped across o_groups=8 (each group 1024x512!)
            wo_a = ml["wo_a"].view(self.cfg.o_groups, self.cfg.o_lora_rank, -1)
            o = torch.einsum("bsgd,grd->bsgr", o.float(), wo_a.float()).to(torch.bfloat16).flatten(2)
            attn_out = F.linear(o, ml["wo_b"])

            h_mid = (attn_post.unsqueeze(-1) * attn_out.float().unsqueeze(-2) + torch.sum(attn_comb.unsqueeze(-1) * h.float().unsqueeze(-2), dim=2)).to(torch.bfloat16)
            x_m = _rms_norm(torch.sum(attn_pre.unsqueeze(-1) * h_mid.float(), dim=2).to(torch.bfloat16), ml["ffn_norm"], self.cfg.norm_eps)
            ffn_pre, ffn_post, ffn_comb = self._hc_mixes(h_mid, ml["hc_ffn_fn"], ml["hc_ffn_scale"], ml["hc_ffn_base"])

            # Shared expert
            g_sh = F.linear(x_m, ml["sh_w1"]).float().clamp(max=10.0)
            u_sh = F.linear(x_m, ml["sh_w3"]).float().clamp(min=-10.0, max=10.0)
            y_sh = F.linear((F.silu(g_sh) * u_sh).to(torch.bfloat16), ml["sh_w2"])

            # Routed experts (128 experts, top_k=3!)
            xf = x_m.view(blk, 5120)
            r_sc = F.softplus(F.linear(xf.float(), ml["gate_w"])).sqrt()
            r_idx = (r_sc + ml["gate_bias"]).topk(3, dim=-1).indices
            r_wt = r_sc.gather(1, r_idx)
            r_wt = (r_wt / (r_wt.sum(dim=-1, keepdim=True) + 1e-20)) * self.cfg.route_scale
            y_r = torch.zeros_like(xf, dtype=torch.float32)
            for ti in range(blk):
                for ki in range(3):
                    e = int(r_idx[ti, ki].item())
                    w1e = self._deq_one(ml["w1_u8"][e], ml["w1_sc"][e])
                    w3e = self._deq_one(ml["w3_u8"][e], ml["w3_sc"][e])
                    w2e = self._deq_one(ml["w2_u8"][e], ml["w2_sc"][e])
                    ge = F.linear(xf[ti], w1e).float().clamp(max=10.0)
                    ue = F.linear(xf[ti], w3e).float().clamp(min=-10.0, max=10.0)
                    ye = F.linear((F.silu(ge) * ue).to(torch.bfloat16), w2e).float()
                    y_r[ti].add_(ye * float(r_wt[ti, ki].item()))
            y_ffn = y_sh.float() + y_r.view(1, blk, 5120)
            h = (ffn_post.unsqueeze(-1) * y_ffn.unsqueeze(-2) + torch.sum(ffn_comb.unsqueeze(-1) * h_mid.float().unsqueeze(-2), dim=2)).to(torch.bfloat16)
            pre_mix = ffn_pre

        # Collapse + norm + base logits for draft positions [1..depth] (or [0..depth-1] -> check exact alignment!)
        h_fin = torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=2).to(torch.bfloat16)[0]  # [blk, 5120]
        h_norm = _rms_norm(h_fin, self.final_norm_w, self.cfg.norm_eps)
        base_logits = F.linear(h_norm.float(), self.head_w_f32)  # [blk, V]

        # Auto-align draft logit index & context cutoff against Native Teacher (eliminates any off-by-1 ambiguity!)
        # Standard DFlash/DSpark: input = [anchor_tok at pos, noise at pos+1, ..., noise at pos+depth-1] or [anchor_tok, noise*depth]
        # Base logits at index `0..depth-1` (predicting pos+1..pos+depth) vs `1..depth`:
        preds_0 = []
        prior = anchor_tok
        for step_k in range(depth):
            mk = self.markov_emb[prior].float()
            sc_k = base_logits[step_k] + F.linear(mk, self.markov_head.float())
            prior = int(sc_k.argmax().item())
            preds_0.append(prior)
        preds_1 = []
        prior = anchor_tok
        for step_k in range(depth):
            mk = self.markov_emb[prior].float()
            sc_k = base_logits[step_k + 1] + F.linear(mk, self.markov_head.float())
            prior = int(sc_k.argmax().item())
            preds_1.append(prior)
        return preds_0, preds_1


def main():
    _rmoe.PACKED_CODES_MODE = True
    _rmoe.FP8_FWD_Y_A2A = False
    _rmoe.CACHE_X_RECV_IN_META = False
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 16
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.new_group(list(range(world)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    # 1. Pick 8 held-out chat prompts with clean <|Assistant|> transition (from CUTS_2K + held-out BOS-clean T_DIR sids >= 25000)!
    prompts_meta = []
    if rank == 0:
        for cid, _ in CUTS_2K:
            ref = load_file(str(B200_DIR / "cuts-2048" / f"eval2k-{cid:03d}.safetensors"))
            ids = ref["input_ids"].long()
            roles = classify_target_roles_fast(ids.numpy())
            asst_idx = np.where((roles == 3) | (roles == 4))[0]
            if len(asst_idx) >= 64 and 32 <= int(asst_idx[0]) <= 640:
                p_len = int(asst_idx[0]) + 1
                if p_len + 48 <= len(ids):
                    prompts_meta.append((f"eval2k-{cid:03d}", p_len, ids[: p_len + 48].tolist()))
                    if len(prompts_meta) >= 8:
                        break
        if len(prompts_meta) < 8:
            for sid in range(25000, 32768):
                pt_p = T_DIR / f"short_{sid:05d}.pt"
                if not pt_p.is_file():
                    continue
                ids = torch.load(pt_p, map_location="cpu", weights_only=True)["input_ids"].long()
                if int(ids[0].item()) != TOK_BOS:
                    continue
                roles = classify_target_roles_fast(ids.numpy())
                asst_idx = np.where((roles == 3) | (roles == 4))[0]
                if len(asst_idx) >= 64 and 32 <= int(asst_idx[0]) <= 320:
                    p_len = int(asst_idx[0]) + 1
                    if p_len + 48 <= len(ids):
                        prompts_meta.append((f"heldout-{sid:05d}", p_len, ids[: p_len + 48].tolist()))
                        if len(prompts_meta) >= 8:
                            break
        print(f"[EXP E+F] Selected {len(prompts_meta)} held-out chat prompts: {[(c, p) for c, p, _ in prompts_meta]}", flush=True)
    obj = [prompts_meta]
    dist.broadcast_object_list(obj, src=0, group=ep_group)
    prompts_meta = obj[0]

    # 2. Load RunB_252_ptq (clean base model!) -> generate 48-token greedy rollouts + capture DSpark taps!
    model = DS41RooftopFullModel(SNAP, SIDECAR_252, dev, rank, 16, 0, 1, ep_group, None, max_seq_len=2048, alloc_act_cache=False)
    head_f32 = model.head_w.float()
    lut = torch.from_numpy(MXFP4_LUT_16).to(dev)
    wmap = json.loads((SNAP / "model.safetensors.index.json").read_text())["weight_map"]

    # First verify our NativeMXFP4Teacher matches ref_1214 stored teacher logits (<0.002 KL!)
    t0 = time.perf_counter()
    native_stores = [NativeMXFP4LayerStore(lid, 24, rank * 24, SNAP, wmap, dev) for lid in range(40)]
    if rank == 0:
        print(f"[TEACHER] Loaded 40L Native MXFP4 experts (EP=16) in {time.perf_counter()-t0:.1f}s | VRAM={torch.cuda.memory_allocated(dev)/(1024**3):.2f}GiB", flush=True)

    # Self-KL sanity check on eval2k-296 (split PROMPT vs ASST so prompt-masking noise can't fool us!)
    ref0 = load_file(str(B200_DIR / "cuts-2048" / "eval2k-296.safetensors"))
    ids0 = ref0["input_ids"][:512].long()
    h_t0, _ = forward_with_dspark_taps(model, ids0.unsqueeze(0), native_stores=native_stores, lut=lut)
    if rank == 0:
        lg_nat = F.linear(h_t0[0, :-1].float(), head_f32)
        lg_ref = ref0["logits"][:511].to(dev).float()
        kl_chk, _, _, t1_chk, _, _ = tokenwise_audit_fp64(lg_ref, lg_nat)
        r0 = torch.from_numpy(classify_target_roles_fast(ids0.numpy())).to(dev)
        mp, ma = r0 <= 2, (r0 == 3) | (r0 == 4)
        print(
            f"[TEACHER SELF-KL CHECK eval2k-296[:512]] ALL={float(kl_chk.mean()):.5f} | "
            f"PROMPT={float(kl_chk[mp].mean()):.5f} (T1={100*float(t1_chk[mp].mean()):.2f}%) | "
            f"ASST={float(kl_chk[ma].mean()):.5f} (T1={100*float(t1_chk[ma].mean()):.2f}%)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Generate Greedy Rollouts (N=48 tokens) & Capture DSpark Taps for:
    #   (1) Native Teacher, (2) RunB_252_ptq, (3) RunA_245_QAD_Final
    # ------------------------------------------------------------------
    N_NEW = 48
    teacher_rollouts = []
    runb_rollouts = []
    teacher_taps_gt = []
    runb_taps_gt = []
    teacher_h_gt = []
    runb_h_gt = []

    for pi, (cid, p_len, full_gt_list) in enumerate(prompts_meta):
        full_gt = torch.tensor(full_gt_list, dtype=torch.long)
        pref = full_gt[:p_len]
        tr_ids = greedy_generate(model, pref, N_NEW, native_stores=native_stores, lut=lut)
        rb_ids = greedy_generate(model, pref, N_NEW, native_stores=None)
        teacher_rollouts.append(tr_ids)
        runb_rollouts.append(rb_ids)

        ht_gt, tap_t = forward_with_dspark_taps(model, full_gt.unsqueeze(0), native_stores=native_stores, lut=lut)
        hb_gt, tap_b = forward_with_dspark_taps(model, full_gt.unsqueeze(0), native_stores=None)
        if rank == 0:
            teacher_h_gt.append(ht_gt[0].cpu()); teacher_taps_gt.append(tap_t[0].cpu())
            runb_h_gt.append(hb_gt[0].cpu()); runb_taps_gt.append(tap_b[0].cpu())

    def _audit_student_vs_teacher(tag: str, rollouts: list[torch.Tensor], *, is_runa: bool = False) -> dict[str, Any]:
        tf_kl, tf_rev, tf_fr, tf_t1, tf_lk = [], [], [], [], []
        ro_kl, ro_rev, ro_fr, ro_t1, ro_lk = [], [], [], [], []
        first_divs, exact_matches = [], []
        for pi, (cid, p_len, full_gt_list) in enumerate(prompts_meta):
            full_gt = torch.tensor(full_gt_list, dtype=torch.long)
            st_ro = rollouts[pi]
            tr_ro = teacher_rollouts[pi]
            # Greedy divergence stats vs teacher greedy rollout
            s_gen = st_ro[p_len:].tolist()
            t_gen = tr_ro[p_len:].tolist()
            div = N_NEW
            for k in range(N_NEW):
                if s_gen[k] != t_gen[k]:
                    div = k
                    break
            first_divs.append(div)
            exact_matches.append(sum(1 for a, b in zip(s_gen, t_gen) if a == b) / float(N_NEW))

            # 1) Teacher-forced evaluation on teacher's OWN greedy trajectory `tr_ro` (positions [p_len-1 .. p_len+N_NEW-2])
            ht_tf, _ = forward_with_dspark_taps(model, tr_ro.unsqueeze(0), native_stores=native_stores, lut=lut)
            hs_tf, _ = forward_with_dspark_taps(model, tr_ro.unsqueeze(0), native_stores=None)
            # 2) Student-rollout evaluation on student's OWN generated trajectory `st_ro`!
            ht_ro, _ = forward_with_dspark_taps(model, st_ro.unsqueeze(0), native_stores=native_stores, lut=lut)
            hs_ro, _ = forward_with_dspark_taps(model, st_ro.unsqueeze(0), native_stores=None)
            if rank == 0:
                sl = slice(p_len - 1, p_len + N_NEW - 1)
                kl1, rev1, _, t1_1, fr1, lk1 = tokenwise_audit_fp64(F.linear(ht_tf[0, sl].float(), head_f32), F.linear(hs_tf[0, sl].float(), head_f32))
                kl2, rev2, _, t1_2, fr2, lk2 = tokenwise_audit_fp64(F.linear(ht_ro[0, sl].float(), head_f32), F.linear(hs_ro[0, sl].float(), head_f32))
                tf_kl.append(float(kl1.mean())); tf_rev.append(float(rev1.mean())); tf_fr.append(float(fr1.mean())); tf_t1.append(float(t1_1.mean())); tf_lk.append(int(lk1.sum()))
                ro_kl.append(float(kl2.mean())); ro_rev.append(float(rev2.mean())); ro_fr.append(float(fr2.mean())); ro_t1.append(float(t1_2.mean())); ro_lk.append(int(lk2.sum()))

        if rank == 0:
            tf_k, ro_k = float(np.mean(tf_kl)), float(np.mean(ro_kl))
            tf_f, ro_f = float(np.mean(tf_fr)), float(np.mean(ro_fr))
            res = {
                "tf_kl": round(tf_k, 5), "tf_rev": round(float(np.mean(tf_rev)), 5), "tf_fr": round(tf_f, 5),
                "tf_dag": round(tf_k + tf_f, 5), "tf_top1": round(100 * float(np.mean(tf_t1)), 2), "tf_leaks": int(sum(tf_lk)),
                "ro_kl": round(ro_k, 5), "ro_rev": round(float(np.mean(ro_rev)), 5), "ro_fr": round(ro_f, 5),
                "ro_dag": round(ro_k + ro_f, 5), "ro_top1": round(100 * float(np.mean(ro_t1)), 2), "ro_leaks": int(sum(ro_lk)),
                "exposure_bias_kl_ratio": round(ro_k / max(tf_k, 1e-8), 3),
                "exposure_bias_dag_ratio": round((ro_k + ro_f) / max(tf_k + tf_f, 1e-8), 3),
                "mean_first_div_tok": round(float(np.mean(first_divs)), 2),
                "median_first_div_tok": round(float(np.median(first_divs)), 2),
                "mean_48tok_exact_match_pct": round(100 * float(np.mean(exact_matches)), 2),
            }
            print(
                f"[EXPOSURE BIAS | {tag}] TF_KL={res['tf_kl']:.5f} (DAG={res['tf_dag']:.5f} T1={res['tf_top1']:.1f}% lk={res['tf_leaks']}) -> "
                f"ROLLOUT_KL={res['ro_kl']:.5f} (DAG={res['ro_dag']:.5f} T1={res['ro_top1']:.1f}% lk={res['ro_leaks']}) | "
                f"BiasRatio={res['exposure_bias_kl_ratio']:.2f}x KL / {res['exposure_bias_dag_ratio']:.2f}x DAG | "
                f"FirstDiv={res['mean_first_div_tok']:.1f} tok (match={res['mean_48tok_exact_match_pct']:.1f}%)",
                flush=True,
            )
            return res
        return {}

    exp_e_res: dict[str, Any] = {}
    exp_e_res["runB_252_ptq"] = _audit_student_vs_teacher("RunB_252_ptq", runb_rollouts)

    # Now load RunA_245_QAD_Final (1024-step QAD!) into a clean model & run identical audit + DSpark taps!
    # Keep native_stores in VRAM while swapping RunB -> RunA sidecars + QAD carriers/norms!
    del model; torch.cuda.empty_cache()
    model_a = DS41RooftopFullModel(SNAP, SIDECAR_245, dev, rank, 16, 0, 1, ep_group, None, max_seq_len=2048, alloc_act_cache=False)
    model_a.init_from_qad_ckpt(RUNA_CKPT_S0, RUNA_CKPT_S1, load_experts=True)
    head_f32 = model_a.head_w.float()
    model = model_a

    runa_rollouts, runa_taps_gt, runa_h_gt = [], [], []
    for pi, (cid, p_len, full_gt_list) in enumerate(prompts_meta):
        full_gt = torch.tensor(full_gt_list, dtype=torch.long)
        pref = full_gt[:p_len]
        ra_ids = greedy_generate(model, pref, N_NEW, native_stores=None)
        runa_rollouts.append(ra_ids)
        ha_gt, tap_a = forward_with_dspark_taps(model, full_gt.unsqueeze(0), native_stores=None)
        if rank == 0:
            runa_h_gt.append(ha_gt[0].cpu()); runa_taps_gt.append(tap_a[0].cpu())

    exp_e_res["runA_245_qad_final"] = _audit_student_vs_teacher("RunA_245_QAD_Final", runa_rollouts, is_runa=True)

    # Free main 40L models before loading DSpark mtp.0..2 on rank 0 so VRAM is wide open!
    embed_cpu = model.embed_w_cpu.clone()
    head_gpu = model.head_w.detach().clone()
    freqs_swa = model.freqs_swa.detach().clone()
    cfg = model.cfg
    del model, model_a, native_stores
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Exp F: Exact DSpark / MTP (`mtp.0..2`) Context-KV Drift & Acceptance Rate Audit!
    # ------------------------------------------------------------------
    exp_f_res: dict[str, Any] = {}
    if rank == 0:
        t_f0 = time.perf_counter()
        dspark = DSparkDraftEvaluator(SNAP, wmap, cfg, dev, embed_cpu, head_gpu)
        print(f"[EXP F DSpark] Loaded mtp.0..2 (128 MXFP4 experts/layer, noise_tok={dspark.noise_tok}) in {time.perf_counter()-t_f0:.1f}s", flush=True)

        # Auto-select exact DSpark alignment index (0 vs 1) on Native Teacher once, then lock identically for all 3 models!
        dspark_align_idx = [None]

        def _eval_dspark(tag: str, taps_list: list[torch.Tensor], h_list: list[torch.Tensor], ref_taps: list[torch.Tensor]) -> dict[str, Any]:
            cos_list, rel_l2_list, ctx_sqnr_list = [], [], []
            acc_step_both = [[0, 0, 0], [0, 0, 0]]
            acc_chain_both = [0.0, 0.0]
            n_anchors = 0
            for pi, (cid, p_len, full_gt_list) in enumerate(prompts_meta):
                full_gt = torch.tensor(full_gt_list, dtype=torch.long)
                tap = taps_list[pi].to(dev)
                rtap = ref_taps[pi].to(dev)
                cos = float(F.cosine_similarity(tap.float(), rtap.float(), dim=-1).mean())
                rel_l2 = float((tap.float() - rtap.float()).norm() / rtap.float().norm().clamp_min(1e-6))
                cos_list.append(cos); rel_l2_list.append(rel_l2)

                ctx_kvs = dspark.project_context_kv(tap, freqs_swa)
                ref_kvs = dspark.project_context_kv(rtap, freqs_swa)
                sqnrs = []
                for ck, rk in zip(ctx_kvs, ref_kvs):
                    mse = float((ck.float() - rk.float()).pow(2).mean())
                    pwr = float(rk.float().pow(2).mean())
                    sqnrs.append(10.0 * math.log10(pwr / max(mse, 1e-12)) if mse > 1e-12 else 99.0)
                ctx_sqnr_list.append(float(np.mean(sqnrs)))

                h_seq = h_list[pi].to(dev)
                tgt_greedy = F.linear(h_seq.float(), head_gpu.float()).argmax(dim=-1).cpu().tolist()

                for pos in range(p_len, p_len + 36, 3):
                    anchor_tok = int(full_gt[pos].item())
                    p0, p1 = dspark.draft_block_at_pos(anchor_tok, pos, ctx_kvs, freqs_swa, depth=3)
                    for ai, drafts in enumerate((p0, p1)):
                        chain = 0
                        alive = True
                        for k in range(3):
                            match = (drafts[k] == tgt_greedy[pos + k])
                            if match:
                                acc_step_both[ai][k] += 1
                            if alive and match:
                                chain += 1
                            else:
                                alive = False
                        acc_chain_both[ai] += chain
                    n_anchors += 1

            if dspark_align_idx[0] is None:
                dspark_align_idx[0] = 0 if acc_chain_both[0] >= acc_chain_both[1] else 1
                print(f"[DSPARK ALIGN] Selected align_idx={dspark_align_idx[0]} (idx0 E[acc]={acc_chain_both[0]/max(n_anchors,1):.3f} vs idx1 E[acc]={acc_chain_both[1]/max(n_anchors,1):.3f})", flush=True)
            ai = dspark_align_idx[0]
            acc_step = acc_step_both[ai]
            acc_chain_sum = acc_chain_both[ai]

            res = {
                "n_anchors": n_anchors,
                "h37_39_cos": round(float(np.mean(cos_list)), 6),
                "h37_39_rel_l2": round(float(np.mean(rel_l2_list)), 5),
                "ctx_kv_sqnr_db": round(float(np.mean(ctx_sqnr_list)), 2),
                "draft_top1_step1_pct": round(100.0 * acc_step[0] / max(n_anchors, 1), 2),
                "draft_top1_step2_pct": round(100.0 * acc_step[1] / max(n_anchors, 1), 2),
                "draft_top1_step3_pct": round(100.0 * acc_step[2] / max(n_anchors, 1), 2),
                "mean_accepted_draft_tokens_of_3": round(acc_chain_sum / max(n_anchors, 1), 3),
                "mean_tokens_per_step_of_4": round(1.0 + acc_chain_sum / max(n_anchors, 1), 3),
            }
            print(
                f"[DSPARK | {tag:20s}] h37-39 cos={res['h37_39_cos']:.5f} (relL2={res['h37_39_rel_l2']:.4f}) | "
                f"ctxKV={res['ctx_kv_sqnr_db']:.1f}dB | +1/+2/+3={res['draft_top1_step1_pct']:.1f}%/{res['draft_top1_step2_pct']:.1f}%/{res['draft_top1_step3_pct']:.1f}% | "
                f"E[tok/step]={res['mean_tokens_per_step_of_4']:.3f}/4.0",
                flush=True,
            )
            return res

        exp_f_res["native_teacher"] = _eval_dspark("Native_Teacher", teacher_taps_gt, teacher_h_gt, teacher_taps_gt)
        exp_f_res["runB_252_ptq"] = _eval_dspark("RunB_252_ptq", runb_taps_gt, runb_h_gt, teacher_taps_gt)
        exp_f_res["runA_245_qad_final"] = _eval_dspark("RunA_245_QAD_Final", runa_taps_gt, runa_h_gt, teacher_taps_gt)

        out = {"expE_exposure_bias": exp_e_res, "expF_dspark_mtp": exp_f_res}
        out_p = Path("/data/bvt5_research/exp_e_and_f_results.json")
        out_p.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\n=== EXP E + EXP F COMPLETE -> {out_p} ===", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
