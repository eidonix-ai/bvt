#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""32-GPU Zero-Bubble QAD v2.2 Trainer for Kimi-K3.1-Pro TP=8 BVT v4.1 (`HYB-E4M3`, `DP=2 x EP=16`).

Upgrades over `train_kimi31_tp8_qad_32gpu.py` (aligned with verified DS-4.1 BVT v4.1 QAD v2.2):
  1. **0-ULP Raw-E4M3 FLARE Scale Parity (`kimi31_bvt41_moe_autograd.py`)**:
     - EP=16 packed-codes `HYB-E4M3` routed experts (`P1_8K_D2`, `hyb_n32k64`, `hash_msb_d2`, `sfb=127`) with
       exact `H128 + K32_PERM + MXFP8(bs=32)` activations on `x_lat` and fused SM120 warp-butterfly `SiTU`.
     - Trainable FP32 `w1_gain` / `w2_gain` quantized directly on the raw-E4M3 FP16 grid (`FLARE_RS_MIN=1e-7`),
       exporting `L{l:03d}_w1_rs_flare` / `L{l:03d}_w2_rs_flare` for 0-ULP FLARE serving parity!
  2. **QAD v2.2 Composite Logit Loss (`w_kl_fwd=0.72 + w_kl_rev=0.28 + w_fr=0.20 + w_peak=1.50`) + Clean Role Masking**:
     - Role-decoupled weights (`0=raw: 1.2`, `1=prompt: 0.08`, `2=asst: 4.0`) + role-decoupled `h_mse` cosine
       annealing (`prompt=2.0`, `asst: 2.0 -> 0.0`, `raw: 2.0 -> 0.20`).
     - No-BOS prefix mask (`--nobos-mask-len 32`): masks `0..31` on sequences lacking `BOS_TOKEN_ID (163584)`.
  3. **Exact Global Per-Group Gradient Clipping Across `ep_group` + `ContinuousParamEMA` (`decay=0.99`)**:
     - Fixes local-only gradient clipping on sharded EP=16 carrier/scale/router tensors!
     - Tracks Wave-1 & Wave-2 EMA shadows, evaluates EMA shadow on exact FP64 reference qualification, and saves
       best EMA checkpoint!
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

for _p in (
    str(Path(__file__).resolve().parent),
    "/data/kimi31_bvt_hyb_int8",
    "/data/bvt4_ds41_245bpw/scripts",
):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

from kimi31_bvt41_moe_autograd import Kimi31Bvt41LayerExpertStore, TP_SIZE, kimi31_bvt41_moe_forward
from kimi31_common import (
    ATTN_RES_BLOCK_SIZE,
    BOS_TOKEN_ID,
    DEFAULT_MODEL_DIR,
    FIRST_K_DENSE,
    H_MOE,
    HIDDEN_SIZE,
    MLA_HEADS,
    MLA_KV_LORA,
    MLA_NORM_EPS,
    MLA_QK_DIM,
    MLA_QK_NOPE,
    MLA_SCALE,
    MLA_V_DIM,
    NUM_EXPERTS,
    NUM_LAYERS,
    NUM_RES_BLOCKS,
    PREFIX,
    RES_ADD,
    RES_REPLACE,
    RMS_NORM_EPS,
    ROUTED_SCALING_FACTOR,
    SEQ_LEN,
    TOP_K,
    is_dsa_layer,
    load_weight_map,
    situ_f32,
)
from kimi31_kda_autograd import run_kda_attention_autograd


# ==============================================================================
# 1. Exact Differentiable Kimi-K3.1-Pro Primitives (STE BF16-rounding faithful!)
# ==============================================================================
def ste_bf16(x_f32: torch.Tensor) -> torch.Tensor:
    return x_f32 + (x_f32.detach().to(torch.bfloat16).float() - x_f32.detach())


def rms_norm_autograd(x: torch.Tensor, weight_f32: torch.Tensor, eps: float = RMS_NORM_EPS) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + float(eps))
    normed = ste_bf16(xf * inv_rms)
    w_ste = ste_bf16(weight_f32.float())
    return (w_ste * normed).to(x.dtype)


def situ_autograd(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return situ_f32(gate, up).to(gate.dtype)


def attn_res_mix_autograd(
    prefix: torch.Tensor,
    blocks: torch.Tensor,
    delta: torch.Tensor,
    mode: int,
    *,
    sources: int,
    norm_w: torch.Tensor,
    proj_w: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float = RMS_NORM_EPS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if mode == RES_REPLACE:
        current = delta
    else:
        current = (prefix.float() + delta.float()).to(prefix.dtype)

    if sources == 0:
        mixed = current.float()
    else:
        score = ste_bf16(norm_w.float()) * ste_bf16(proj_w.float().reshape(-1))
        vals = torch.cat([blocks, current.unsqueeze(1)], dim=1).float()
        inv_rms = torch.rsqrt((vals * vals).mean(dim=-1, keepdim=True) + float(eps))
        scores = (vals * inv_rms * score[None, None, :]).sum(dim=-1)
        probs = torch.softmax(scores, dim=-1)
        mixed = ste_bf16((probs.unsqueeze(-1) * vals).sum(dim=1))

    out_inv = torch.rsqrt((mixed * mixed).mean(dim=-1, keepdim=True) + float(eps))
    out_normed = (ste_bf16(out_norm_w.float()) * ste_bf16(mixed * out_inv)).to(prefix.dtype)
    return current, out_normed


def run_dsa_attention_autograd(hidden: torch.Tensor, w: Dict[str, torch.Tensor]) -> torch.Tensor:
    B, S, _ = hidden.shape
    q_a = F.linear(hidden, w["q_a_proj"])
    q_norm = rms_norm_autograd(q_a, w["q_a_layernorm"], eps=MLA_NORM_EPS)
    q = F.linear(q_norm, w["q_b_proj"]).view(B, S, MLA_HEADS, MLA_QK_DIM)

    kv_a = F.linear(hidden, w["kv_a_proj_with_mqa"])
    kv_c = rms_norm_autograd(kv_a[..., :MLA_KV_LORA], w["kv_a_layernorm"], eps=MLA_NORM_EPS)
    k_tail = kv_a[..., MLA_KV_LORA:]

    kv = F.linear(kv_c, w["kv_b_proj"]).view(B, S, MLA_HEADS, MLA_QK_NOPE + MLA_V_DIM)
    k_nope = kv[..., :MLA_QK_NOPE]
    v = kv[..., MLA_QK_NOPE:]
    k = torch.cat([k_nope, k_tail.unsqueeze(2).expand(-1, -1, MLA_HEADS, -1)], dim=-1)
    v_pad = F.pad(v, (0, MLA_QK_DIM - MLA_V_DIM))
    attn_out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v_pad.transpose(1, 2),
        is_causal=True, scale=MLA_SCALE,
    )[..., :MLA_V_DIM]
    expanded = attn_out.transpose(1, 2).contiguous().view(B, S, MLA_HEADS * MLA_V_DIM)
    gate = F.linear(hidden, w["g_proj"])
    g_sig = ste_bf16(torch.sigmoid(gate.float()))
    expanded = (expanded.float() * g_sig).to(hidden.dtype)
    return F.linear(expanded, w["o_proj"])


def route_noaux_tc_autograd(
    hidden_flat: torch.Tensor,
    gate_w: torch.Tensor,
    correction_bias: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logits = F.linear(hidden_flat.float(), gate_w.float())
    scores = torch.sigmoid(logits)
    with torch.no_grad():
        sel = scores.detach() + correction_bias.float()[None, :]
        rev_ids = sel.flip(-1).argsort(dim=-1, descending=True, stable=True)[:, :TOP_K]
        topk_ids = ((NUM_EXPERTS - 1) - rev_ids).to(torch.int32)
    topk_w = scores.gather(1, topk_ids.long())
    topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
    if ROUTED_SCALING_FACTOR != 1.0:
        topk_w = topk_w * float(ROUTED_SCALING_FACTOR)
    return topk_ids, topk_w


# ==============================================================================
# 2. ZeRO-3 Intra-Node (`ep_group`) Sharded Dense Weight Container
# ==============================================================================
class ShardedDenseWeight(nn.Module):
    def __init__(
        self,
        full_tensor_cpu: torch.Tensor,
        ep_rank: int,
        ep_world: int,
        ep_group,
        device: torch.device,
        *,
        trainable: bool = False,
        initially_frozen: bool = False,
    ):
        super().__init__()
        self.full_shape = tuple(full_tensor_cpu.shape)
        self.ep_rank = ep_rank
        self.ep_world = ep_world
        self.ep_group = ep_group
        self.trainable = trainable
        self.is_sharded = (
            ep_world > 1
            and full_tensor_cpu.ndim >= 2
            and (full_tensor_cpu.shape[0] % ep_world == 0)
            and full_tensor_cpu.numel() >= 500_000
        )
        if self.is_sharded:
            n_loc = full_tensor_cpu.shape[0] // ep_world
            s0 = ep_rank * n_loc
            shard_cpu = full_tensor_cpu[s0 : s0 + n_loc].contiguous()
        else:
            shard_cpu = full_tensor_cpu.contiguous()

        if trainable:
            self.weight_shard = nn.Parameter(
                shard_cpu.to(device=device, dtype=torch.float32),
                requires_grad=not initially_frozen,
            )
            self.register_buffer("frozen_shard", None, persistent=False)
        else:
            self.weight_shard = None
            self.register_buffer("frozen_shard", shard_cpu.to(device=device, dtype=torch.bfloat16), persistent=False)

    @torch.no_grad()
    def gather_bf16(self) -> torch.Tensor:
        loc_bf16 = self.weight_shard.detach().to(torch.bfloat16).contiguous() if self.trainable else self.frozen_shard
        if not self.is_sharded:
            return loc_bf16
        full = torch.empty(self.full_shape, dtype=torch.bfloat16, device=loc_bf16.device)
        dist.all_gather_into_tensor(full, loc_bf16, group=self.ep_group)
        return full

    @torch.no_grad()
    def reduce_scatter_grad_(self, dW_full: torch.Tensor) -> None:
        assert self.trainable and self.weight_shard is not None
        if not self.weight_shard.requires_grad:
            return
        g_f32 = dW_full.float().contiguous()
        if self.is_sharded:
            g_loc = torch.empty_like(self.weight_shard.data)
            dist.reduce_scatter_tensor(g_loc, g_f32, op=dist.ReduceOp.SUM, group=self.ep_group)
        else:
            if self.ep_world > 1:
                dist.all_reduce(g_f32, op=dist.ReduceOp.SUM, group=self.ep_group)
            g_loc = g_f32
        if self.weight_shard.grad is None:
            self.weight_shard.grad = g_loc
        else:
            self.weight_shard.grad.add_(g_loc)

    @torch.no_grad()
    def gather_full_cpu_bf16(self) -> torch.Tensor:
        return self.gather_bf16().cpu()


# ==============================================================================
# 3. Per-Layer Kimi-K3.1-Pro QAD Module (93 Layers: L0 Dense + L1..L92 Latent-MoE)
# ==============================================================================
class Kimi31Bvt41QADLayer(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        model_dir: Path,
        wmap: Dict[str, str],
        sidecar_dir: Path,
        ep_rank: int,
        ep_world: int,
        ep_group,
        device: torch.device,
    ):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_dsa = is_dsa_layer(layer_idx)
        self.is_moe = (layer_idx >= FIRST_K_DENSE)
        self.ep_rank = ep_rank
        self.ep_world = ep_world
        self.ep_group = ep_group
        self.device = device

        lp = f"{PREFIX}.layers.{layer_idx}"
        keys_needed: List[Tuple[str, str]] = [
            ("input_layernorm", f"{lp}.input_layernorm.weight"),
            ("post_attention_layernorm", f"{lp}.post_attention_layernorm.weight"),
            ("self_attention_res_norm", f"{lp}.self_attention_res_norm.weight"),
            ("self_attention_res_proj", f"{lp}.self_attention_res_proj.weight"),
            ("mlp_res_norm", f"{lp}.mlp_res_norm.weight"),
            ("mlp_res_proj", f"{lp}.mlp_res_proj.weight"),
        ]
        ap = f"{lp}.self_attn"
        if self.is_dsa:
            keys_needed.extend([
                ("q_a_proj", f"{ap}.q_a_proj.weight"),
                ("q_a_layernorm", f"{ap}.q_a_layernorm.weight"),
                ("q_b_proj", f"{ap}.q_b_proj.weight"),
                ("kv_a_proj_with_mqa", f"{ap}.kv_a_proj_with_mqa.weight"),
                ("kv_a_layernorm", f"{ap}.kv_a_layernorm.weight"),
                ("kv_b_proj", f"{ap}.kv_b_proj.weight"),
                ("g_proj", f"{ap}.g_proj.weight"),
                ("o_proj", f"{ap}.o_proj.weight"),
            ])
        else:
            keys_needed.extend([
                ("q_proj", f"{ap}.q_proj.weight"),
                ("k_proj", f"{ap}.k_proj.weight"),
                ("v_proj", f"{ap}.v_proj.weight"),
                ("q_conv1d", f"{ap}.q_conv1d.weight"),
                ("k_conv1d", f"{ap}.k_conv1d.weight"),
                ("v_conv1d", f"{ap}.v_conv1d.weight"),
                ("f_a_proj", f"{ap}.f_a_proj.weight"),
                ("f_b_proj", f"{ap}.f_b_proj.weight"),
                ("b_proj", f"{ap}.b_proj.weight"),
                ("g_proj", f"{ap}.g_proj.weight"),
                ("A_log", f"{ap}.A_log"),
                ("dt_bias", f"{ap}.dt_bias"),
                ("o_norm", f"{ap}.o_norm.weight"),
                ("o_proj", f"{ap}.o_proj.weight"),
            ])

        if not self.is_moe:
            mp = f"{lp}.mlp"
            keys_needed.extend([
                ("mlp_gate_proj", f"{mp}.gate_proj.weight"),
                ("mlp_up_proj", f"{mp}.up_proj.weight"),
                ("mlp_down_proj", f"{mp}.down_proj.weight"),
            ])
        else:
            mp = f"{lp}.block_sparse_moe"
            keys_needed.extend([
                ("router_weight", f"{mp}.gate.weight"),
                ("correction_bias", f"{mp}.gate.e_score_correction_bias"),
                ("routed_expert_down_proj", f"{mp}.routed_expert_down_proj.weight"),
                ("routed_expert_up_proj", f"{mp}.routed_expert_up_proj.weight"),
                ("routed_expert_norm", f"{mp}.routed_expert_norm.weight"),
                ("shared_gate_proj", f"{mp}.shared_experts.gate_proj.weight"),
                ("shared_up_proj", f"{mp}.shared_experts.up_proj.weight"),
                ("shared_down_proj", f"{mp}.shared_experts.down_proj.weight"),
            ])

        by_file: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for sk, fk in keys_needed:
            by_file[wmap[fk]].append((sk, fk))
        raw: Dict[str, torch.Tensor] = {}
        for fname, items in by_file.items():
            with safe_open(str(model_dir / fname), framework="pt", device="cpu") as fh:
                for sk, fk in items:
                    raw[sk] = fh.get_tensor(fk)

        self.input_layernorm = nn.Parameter(raw.pop("input_layernorm").to(device=device, dtype=torch.float32))
        self.post_attention_layernorm = nn.Parameter(raw.pop("post_attention_layernorm").to(device=device, dtype=torch.float32))
        self.self_attention_res_norm = nn.Parameter(raw.pop("self_attention_res_norm").to(device=device, dtype=torch.float32))
        self.self_attention_res_proj = nn.Parameter(raw.pop("self_attention_res_proj").to(device=device, dtype=torch.float32))
        self.mlp_res_norm = nn.Parameter(raw.pop("mlp_res_norm").to(device=device, dtype=torch.float32))
        self.mlp_res_proj = nn.Parameter(raw.pop("mlp_res_proj").to(device=device, dtype=torch.float32))

        self.sharded_frozen = nn.ModuleDict()
        self.sharded_trainable = nn.ModuleDict()

        if self.is_dsa:
            self.register_buffer("q_a_layernorm", raw.pop("q_a_layernorm").to(device=device, dtype=torch.float32), persistent=False)
            self.register_buffer("kv_a_layernorm", raw.pop("kv_a_layernorm").to(device=device, dtype=torch.float32), persistent=False)
            for k in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "g_proj", "o_proj"):
                self.sharded_frozen[k] = ShardedDenseWeight(raw.pop(k), ep_rank, ep_world, ep_group, device, trainable=False)
        else:
            for k in ("q_conv1d", "k_conv1d", "v_conv1d", "A_log", "dt_bias", "o_norm"):
                self.register_buffer(k, raw.pop(k).to(device=device, dtype=torch.float32), persistent=False)
            for k in ("q_proj", "k_proj", "v_proj", "f_a_proj", "f_b_proj", "b_proj", "g_proj", "o_proj"):
                self.sharded_frozen[k] = ShardedDenseWeight(raw.pop(k), ep_rank, ep_world, ep_group, device, trainable=False)

        if not self.is_moe:
            for k in ("mlp_gate_proj", "mlp_up_proj", "mlp_down_proj"):
                self.sharded_frozen[k] = ShardedDenseWeight(raw.pop(k), ep_rank, ep_world, ep_group, device, trainable=False)
            self.expert_store: Optional[Kimi31Bvt41LayerExpertStore] = None
        else:
            self.register_buffer("correction_bias", raw.pop("correction_bias").to(device=device, dtype=torch.float32), persistent=False)
            self.routed_expert_norm = nn.Parameter(raw.pop("routed_expert_norm").to(device=device, dtype=torch.float32))
            for k in ("routed_expert_down_proj", "routed_expert_up_proj", "shared_gate_proj", "shared_up_proj", "shared_down_proj"):
                self.sharded_trainable[k] = ShardedDenseWeight(raw.pop(k), ep_rank, ep_world, ep_group, device, trainable=True, initially_frozen=False)
            rw_cpu = raw.pop("router_weight")
            self.sharded_trainable["router_weight"] = ShardedDenseWeight(rw_cpu, ep_rank, ep_world, ep_group, device, trainable=True, initially_frozen=True)
            rw_mod = self.sharded_trainable["router_weight"]
            self.register_buffer("router_ref_shard", rw_mod.weight_shard.detach().to(torch.bfloat16).clone(), persistent=False)

            self.expert_store = Kimi31Bvt41LayerExpertStore(layer_idx, ep_rank, ep_world, device)
            self.expert_store.load_from_sidecar(sidecar_dir)

    def norm_params(self) -> List[nn.Parameter]:
        ps = [
            self.input_layernorm, self.post_attention_layernorm,
            self.self_attention_res_norm, self.self_attention_res_proj,
            self.mlp_res_norm, self.mlp_res_proj,
        ]
        if self.is_moe:
            ps.append(self.routed_expert_norm)
        return ps

    def carrier_params(self) -> List[nn.Parameter]:
        if not self.is_moe:
            return []
        return [
            self.sharded_trainable[k].weight_shard
            for k in ("routed_expert_down_proj", "routed_expert_up_proj", "shared_gate_proj", "shared_up_proj", "shared_down_proj")
        ]

    def router_params(self) -> List[nn.Parameter]:
        if not self.is_moe:
            return []
        return [self.sharded_trainable["router_weight"].weight_shard]

    def gain_params(self) -> List[nn.Parameter]:
        if self.expert_store is None:
            return []
        return [self.expert_store.w1_gain, self.expert_store.w2_gain]

    def _gather_layer_weights(self, require_grad_trainable: bool) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        w: Dict[str, torch.Tensor] = {}
        trainable_leafs: Dict[str, torch.Tensor] = {}
        for k, mod in self.sharded_frozen.items():
            w[k] = mod.gather_bf16()
        if self.is_dsa:
            w["q_a_layernorm"] = self.q_a_layernorm
            w["kv_a_layernorm"] = self.kv_a_layernorm
        else:
            for k in ("q_conv1d", "k_conv1d", "v_conv1d", "A_log", "dt_bias", "o_norm"):
                w[k] = getattr(self, k)
        for k, mod in self.sharded_trainable.items():
            full = mod.gather_bf16()
            if require_grad_trainable and mod.weight_shard.requires_grad:
                full = full.detach().requires_grad_(True)
                trainable_leafs[k] = full
            w[k] = full
        return w, trainable_leafs

    def forward_body(
        self,
        prefix: torch.Tensor,
        blocks_view: torch.Tensor,
        delta: torch.Tensor,
        w: Dict[str, torch.Tensor],
        *,
        B: int,
        S: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        l = self.layer_idx
        committed = (l + ATTN_RES_BLOCK_SIZE - 1) // ATTN_RES_BLOCK_SIZE
        boundary = (l % ATTN_RES_BLOCK_SIZE == 0)
        res_mode = RES_REPLACE if l == 0 else RES_ADD
        att_mode = RES_REPLACE if boundary else RES_ADD

        curr_pre, h_attn_in = attn_res_mix_autograd(
            prefix, blocks_view[:, :committed, :], delta, res_mode,
            sources=committed,
            norm_w=self.self_attention_res_norm,
            proj_w=self.self_attention_res_proj,
            out_norm_w=self.input_layernorm,
            eps=RMS_NORM_EPS,
        )
        committed_blk = curr_pre if boundary else None

        h_attn_3d = h_attn_in.view(B, S, HIDDEN_SIZE)
        if self.is_dsa:
            attn_out = run_dsa_attention_autograd(h_attn_3d, w).view(B * S, HIDDEN_SIZE)
        else:
            attn_out = run_kda_attention_autograd(h_attn_3d, w).view(B * S, HIDDEN_SIZE)

        if boundary:
            blks_post = torch.cat([blocks_view[:, :committed, :], curr_pre.unsqueeze(1)], dim=1)
        else:
            blks_post = blocks_view[:, :committed, :]
        curr_post, h_mlp_in = attn_res_mix_autograd(
            curr_pre, blks_post, attn_out, att_mode,
            sources=blks_post.shape[1],
            norm_w=self.mlp_res_norm,
            proj_w=self.mlp_res_proj,
            out_norm_w=self.post_attention_layernorm,
            eps=RMS_NORM_EPS,
        )

        if not self.is_moe:
            g_out = F.linear(h_mlp_in, w["mlp_gate_proj"])
            u_out = F.linear(h_mlp_in, w["mlp_up_proj"])
            mlp_out = F.linear(situ_autograd(g_out, u_out), w["mlp_down_proj"])
        else:
            sg = F.linear(h_mlp_in, w["shared_gate_proj"])
            su = F.linear(h_mlp_in, w["shared_up_proj"])
            shared_out = F.linear(situ_autograd(sg, su), w["shared_down_proj"])

            topk_ids, topk_w = route_noaux_tc_autograd(h_mlp_in, w["router_weight"], self.correction_bias)
            x_lat = F.linear(h_mlp_in, w["routed_expert_down_proj"])
            latent_sum = kimi31_bvt41_moe_forward(
                x_lat, topk_ids, topk_w, self.expert_store, self.ep_group, self.ep_world
            )
            latent_normed = rms_norm_autograd(latent_sum, self.routed_expert_norm, eps=RMS_NORM_EPS)
            routed_out = F.linear(latent_normed, w["routed_expert_up_proj"])
            mlp_out = (routed_out.float() + shared_out.float()).to(h_mlp_in.dtype)

        return curr_post, mlp_out, committed_blk


# ==============================================================================
# 4. Role-Aware Composite QAD v2.2 Logit Loss & Exact FP64 Audit
# ==============================================================================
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
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    log_p = F.log_softmax(z_t.float(), dim=-1)
    log_q = F.log_softmax(z_s.float(), dim=-1)
    p = torch.exp(log_p)
    q = torch.exp(log_q)

    kl_fwd = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
    d_z = (q - p) * float(w_kl_fwd) if w_kl_fwd > 0.0 else torch.zeros_like(q)

    log_1meps = math.log(1.0 - float(rev_eps))
    log_eps = math.log(float(rev_eps))
    lp_a = log_p + log_1meps
    lq_b = log_q + log_eps
    log_m = torch.logaddexp(lp_a, lq_b)
    diff_qm = log_q - log_m
    kl_rev = (q * diff_qm).sum(dim=-1).clamp_min(0.0)
    if w_kl_rev > 0.0:
        frac_q = torch.sigmoid(lq_b - lp_a)
        g_rev = diff_qm - frac_q
        eq_g = (q * g_rev).sum(dim=-1, keepdim=True)
        d_z.addcmul_(q, g_rev - eq_g, value=float(w_kl_rev))
        del frac_q, g_rev, eq_g
    del lp_a, lq_b, log_m, diff_qm

    lp_at, a_t = log_p.max(dim=-1)
    p_at = torch.exp(lp_at)
    q_at = q.gather(1, a_t.unsqueeze(1)).squeeze(1)

    if w_fr > 0.0:
        z_f = z_s.float()
        _, top_idx = z_f.topk(fr_topk, dim=-1, sorted=False)
        has_at = (top_idx == a_t.unsqueeze(1)).any(dim=-1)
        if not bool(has_at.all()):
            min_slot = z_f.gather(1, top_idx).argmin(dim=-1)
            miss_rows = torch.nonzero(~has_at, as_tuple=False).squeeze(-1)
            top_idx[miss_rows, min_slot[miss_rows]] = a_t[miss_rows]
        z_sub = z_f.gather(1, top_idx)
        lp_sub = log_p.gather(1, top_idx)
        r_sub = (lp_at.unsqueeze(1) - lp_sub).clamp(0.0, float(fr_max_regret))
        inv_tau = 1.0 / max(float(fr_tau), 1e-4)
        q_tilde = F.softmax(z_sub * inv_tau, dim=-1)
        p_tilde = F.softmax(lp_sub * inv_tau, dim=-1)
        fr_stu = (q_tilde * r_sub).sum(dim=-1)
        fr_tea = (p_tilde * r_sub).sum(dim=-1)
        fr_excess = (fr_stu - fr_tea).clamp_min(0.0)
        fr_delta = 0.05
        fr_loss = torch.where(fr_excess < fr_delta, 0.5 * fr_excess * fr_excess / fr_delta, fr_excess - 0.5 * fr_delta)
        fr_slope = (fr_excess / fr_delta).clamp_max(1.0)
        d_z_sub = ((float(w_fr) * inv_tau) * fr_slope).unsqueeze(1) * q_tilde * (r_sub - fr_stu.unsqueeze(1))
        d_z.scatter_add_(1, top_idx, d_z_sub)
    else:
        fr_loss = torch.zeros_like(kl_fwd)

    if w_peak > 0.0:
        peak_mask = (p_at >= float(peak_p_thresh)).float()
        err = ((p_at - float(peak_margin)) - q_at).clamp_min(0.0) * peak_mask
        peak_loss = err * err
        coeff = (2.0 * float(w_peak)) * err * q_at
        if bool((coeff > 0.0).any()):
            d_z.add_(q * coeff.unsqueeze(1))
            d_z.scatter_add_(1, a_t.unsqueeze(1), -coeff.unsqueeze(1))
    else:
        peak_loss = torch.zeros_like(kl_fwd)

    d_z.mul_(pos_weights.unsqueeze(1))
    return d_z, {"kl_fwd": kl_fwd, "kl_rev": kl_rev, "fr": fr_loss, "peak": peak_loss}


@torch.no_grad()
def tokenwise_audit_fp64(ref_lg: torch.Tensor, stu_lg: torch.Tensor, chunk: int = 128):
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
        s_ties = (s == s.max(dim=-1, keepdim=True).values)
        s_tie_cnt = s_ties.sum(dim=-1).to(torch.float64)
        lp_as_tie = torch.where(s_ties, log_p, zero).sum(dim=-1) / s_tie_cnt
        freg_out[s0:s1] = (lp_at - lp_as_tie).clamp_min(0.0)
        r_ties = (r == r.max(dim=-1, keepdim=True).values)
        t1 = (r_ties & s_ties).sum(dim=-1).to(torch.float64) / s_tie_cnt
        t1_out[s0:s1] = t1
        leak_out[s0:s1] = ((pmax >= 0.95) & (t1 >= 0.999) & (qat < 0.80)).to(torch.float64)
    return kl_out, klr_out, tv_out, t1_out, freg_out, leak_out


def _wsd_lr(step: int, total_steps: int, warmup_steps: int, decay_start: int, lr_peak: float, lr_min: float) -> float:
    if lr_peak <= 0.0:
        return 0.0
    if warmup_steps > 0 and step <= warmup_steps:
        return lr_peak * (float(step) / float(warmup_steps))
    d0 = max(warmup_steps, decay_start)
    if step <= d0:
        return lr_peak
    if total_steps <= d0:
        return lr_min
    prog = min(1.0, float(step - d0) / float(total_steps - d0))
    return lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def _clip_param_group(params: List[nn.Parameter], max_norm: float, *, sharded_ep_group=None) -> float:
    """Exact global L2 gradient clipping across `ep_group` for sharded parameters."""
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


# ==============================================================================
# 5. Full 93-Layer Model Wrapper + ContinuousParamEMA
# ==============================================================================
class Kimi31Bvt41TP8QADModel(nn.Module):
    def __init__(
        self,
        model_dir: Path,
        sidecar_dir: Path,
        ep_rank: int,
        ep_world: int,
        ep_group,
        device: torch.device,
        max_layers: int = NUM_LAYERS,
    ):
        super().__init__()
        self.model_dir = model_dir
        self.sidecar_dir = sidecar_dir
        self.ep_rank = ep_rank
        self.ep_world = ep_world
        self.ep_group = ep_group
        self.device = device
        self.max_layers = max_layers
        wmap = load_weight_map(model_dir)

        emb_k = f"{PREFIX}.embed_tokens.weight"
        with safe_open(str(model_dir / wmap[emb_k]), framework="pt", device="cpu") as fh:
            self.embed_weight_cpu = fh.get_tensor(emb_k).to(torch.bfloat16).contiguous()

        lm_k = "language_model.lm_head.weight"
        with safe_open(str(model_dir / wmap[lm_k]), framework="pt", device="cpu") as fh:
            lm_cpu = fh.get_tensor(lm_k)
        self.lm_head = ShardedDenseWeight(lm_cpu, ep_rank, ep_world, ep_group, device, trainable=False)
        del lm_cpu

        fn_keys = [
            ("final_norm", f"{PREFIX}.norm.weight"),
            ("output_attn_res_norm", f"{PREFIX}.output_attn_res_norm.weight"),
            ("output_attn_res_proj", f"{PREFIX}.output_attn_res_proj.weight"),
        ]
        for attr, k in fn_keys:
            with safe_open(str(model_dir / wmap[k]), framework="pt", device="cpu") as fh:
                setattr(self, attr, nn.Parameter(fh.get_tensor(k).to(device=device, dtype=torch.float32)))

        t0 = time.perf_counter()
        self.layers = nn.ModuleList()
        for l in range(max_layers):
            self.layers.append(
                Kimi31Bvt41QADLayer(l, model_dir, wmap, sidecar_dir, ep_rank, ep_world, ep_group, device)
            )
            if ep_rank == 0 and (l % 15 == 0 or l == max_layers - 1):
                alloc_gb = torch.cuda.memory_allocated(device) / (1024**3)
                print(f"  [Load L{l:02d}/{max_layers - 1:02d}] {time.perf_counter() - t0:.1f}s | VRAM={alloc_gb:.2f} GiB", flush=True)

    def embed_tokens(self, input_ids_cpu: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids_cpu.long(), self.embed_weight_cpu).to(device=self.device, dtype=torch.bfloat16)

    def scale_params(self) -> List[nn.Parameter]:
        out: List[nn.Parameter] = []
        for layer in self.layers:
            out.extend(layer.gain_params())
        return out

    def norm_params(self) -> List[nn.Parameter]:
        out: List[nn.Parameter] = [self.final_norm, self.output_attn_res_norm, self.output_attn_res_proj]
        for layer in self.layers:
            out.extend(layer.norm_params())
        return out

    def carrier_params(self) -> List[nn.Parameter]:
        out: List[nn.Parameter] = []
        for layer in self.layers:
            out.extend(layer.carrier_params())
        return out

    def router_params(self) -> List[nn.Parameter]:
        out: List[nn.Parameter] = []
        for layer in self.layers:
            out.extend(layer.router_params())
        return out

    @torch.no_grad()
    def forward_eval(self, input_ids_cpu: torch.Tensor) -> torch.Tensor:
        B, S = input_ids_cpu.shape
        T = B * S
        delta = self.embed_tokens(input_ids_cpu).view(T, HIDDEN_SIZE)
        prefix = torch.zeros_like(delta)
        blocks = torch.zeros((T, NUM_RES_BLOCKS, HIDDEN_SIZE), dtype=torch.bfloat16, device=self.device)
        for l in range(self.max_layers):
            layer: Kimi31Bvt41QADLayer = self.layers[l]
            w, _ = layer._gather_layer_weights(require_grad_trainable=False)
            prefix, delta, committed_blk = layer.forward_body(prefix, blocks, delta, w, B=B, S=S)
            if committed_blk is not None:
                blocks[:, l // ATTN_RES_BLOCK_SIZE, :].copy_(committed_blk)
            del w
        sources = (self.max_layers + ATTN_RES_BLOCK_SIZE - 1) // ATTN_RES_BLOCK_SIZE
        _, h_fin = attn_res_mix_autograd(
            prefix, blocks[:, :sources, :], delta, RES_ADD,
            sources=sources,
            norm_w=self.output_attn_res_norm,
            proj_w=self.output_attn_res_proj,
            out_norm_w=self.final_norm,
            eps=RMS_NORM_EPS,
        )
        return h_fin.view(B, S, HIDDEN_SIZE)[:, :-1, :].contiguous()

    def forward_and_backward_step(
        self,
        input_ids_cpu: torch.Tensor,
        h_teacher_cpu: torch.Tensor,
        roles_cpu: torch.Tensor,
        *,
        inv_global_mb: float,
        w_kl_fwd: float,
        w_kl_rev: float,
        rev_eps: float,
        w_fr: float,
        fr_tau: float,
        fr_topk: int,
        w_peak: float,
        peak_p_thresh: float,
        peak_margin: float,
        w_logit_prompt: float,
        w_logit_asst: float,
        w_logit_raw: float,
        w_hmse_raw: float,
        w_hmse_asst: float,
        w_hmse_prompt: float = 2.0,
        nobos_mask_len: int = 32,
        logit_chunk: int = 256,
        router_l2_anchor: float = 1e-4,
    ) -> Dict[str, float]:
        B, S = input_ids_cpu.shape
        T = B * S
        dev = self.device

        saved_prefix: List[Optional[torch.Tensor]] = []
        saved_delta: List[Optional[torch.Tensor]] = []
        blocks = torch.zeros((T, NUM_RES_BLOCKS, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev)

        with torch.no_grad():
            delta = self.embed_tokens(input_ids_cpu).view(T, HIDDEN_SIZE)
            prefix = torch.zeros_like(delta)
            for l in range(self.max_layers):
                saved_prefix.append(prefix)
                saved_delta.append(delta)
                layer: Kimi31Bvt41QADLayer = self.layers[l]
                w, _ = layer._gather_layer_weights(require_grad_trainable=False)
                prefix, delta, committed_blk = layer.forward_body(prefix, blocks, delta, w, B=B, S=S)
                if committed_blk is not None:
                    blocks[:, l // ATTN_RES_BLOCK_SIZE, :].copy_(committed_blk)
                del w

        sources = (self.max_layers + ATTN_RES_BLOCK_SIZE - 1) // ATTN_RES_BLOCK_SIZE
        prefix_leaf = prefix.detach().requires_grad_(True)
        delta_leaf = delta.detach().requires_grad_(True)
        blocks_leaf = blocks[:, :sources, :].detach().requires_grad_(True)

        _, h_fin_all = attn_res_mix_autograd(
            prefix_leaf, blocks_leaf, delta_leaf, RES_ADD,
            sources=sources,
            norm_w=self.output_attn_res_norm,
            proj_w=self.output_attn_res_proj,
            out_norm_w=self.final_norm,
            eps=RMS_NORM_EPS,
        )
        h_s = h_fin_all[:-1, :].contiguous()
        h_t = h_teacher_cpu[0].to(device=dev, dtype=torch.bfloat16)
        roles = roles_cpu.to(device=dev)

        # Clean role weights (0=raw, 1=prompt, 2=asst) + No-BOS prefix sink guard
        w_logit = torch.where(
            roles == 2, float(w_logit_asst),
            torch.where(roles == 1, float(w_logit_prompt), float(w_logit_raw)),
        ).float()
        w_hmse = torch.where(
            roles == 2, float(w_hmse_asst),
            torch.where(roles == 1, float(w_hmse_prompt), float(w_hmse_raw)),
        ).float()
        has_bos = int(input_ids_cpu[0, 0].item()) == BOS_TOKEN_ID
        if (not has_bos) and nobos_mask_len > 0:
            k_mask = min(int(nobos_mask_len), S - 1)
            w_logit[:k_mask] = 0.0
            w_hmse[:k_mask] = 0.0
            valid_pos = max(float(S - 1 - k_mask), 1.0)
        else:
            valid_pos = float(S - 1)

        pos_w_logit = w_logit * (float(inv_global_mb) / valid_pos)
        pos_w_hmse = w_hmse * (float(inv_global_mb) / (valid_pos * float(HIDDEN_SIZE)))

        lm_w = self.lm_head.gather_bf16()
        d_h_s = torch.empty_like(h_s, dtype=torch.float32)
        kl_fwd_sum = kl_rev_sum = fr_sum = peak_sum = hmse_sum = 0.0
        with torch.no_grad():
            for c0 in range(0, S - 1, logit_chunk):
                c1 = min(S - 1, c0 + logit_chunk)
                hs_c = h_s[c0:c1]
                ht_c = h_t[c0:c1]
                z_s = F.linear(hs_c, lm_w)
                z_t = F.linear(ht_c, lm_w)
                d_z, m = compute_composite_logit_loss_and_grad(
                    z_t, z_s, pos_w_logit[c0:c1],
                    w_kl_fwd=w_kl_fwd, w_kl_rev=w_kl_rev, rev_eps=rev_eps,
                    w_fr=w_fr, fr_tau=fr_tau, fr_topk=fr_topk,
                    w_peak=w_peak, peak_p_thresh=peak_p_thresh, peak_margin=peak_margin,
                )
                dh_logit = torch.matmul(d_z.to(torch.bfloat16), lm_w).float()
                diff_h = hs_c.float() - ht_c.float()
                dh_mse = (2.0 * pos_w_hmse[c0:c1, None]) * diff_h
                d_h_s[c0:c1] = dh_logit + dh_mse
                kl_fwd_sum += float(m["kl_fwd"].sum().item())
                kl_rev_sum += float(m["kl_rev"].sum().item())
                fr_sum += float(m["fr"].sum().item())
                peak_sum += float(m["peak"].sum().item())
                hmse_sum += float(diff_h.pow(2).mean(dim=-1).sum().item())
                del z_s, z_t, d_z, dh_logit, diff_h, dh_mse
        del lm_w, h_t

        d_h_fin_all = torch.zeros_like(h_fin_all, dtype=torch.bfloat16)
        d_h_fin_all[:-1, :] = d_h_s.to(torch.bfloat16)
        del d_h_s
        torch.autograd.backward(h_fin_all, d_h_fin_all)
        del h_fin_all, d_h_fin_all

        d_prefix = prefix_leaf.grad.to(torch.bfloat16)
        d_delta = delta_leaf.grad.to(torch.bfloat16)
        d_blocks = torch.zeros((T, NUM_RES_BLOCKS, HIDDEN_SIZE), dtype=torch.float32, device=dev)
        d_blocks[:, :sources, :].copy_(blocks_leaf.grad.float())
        del prefix_leaf, delta_leaf, blocks_leaf

        for l in range(self.max_layers - 1, -1, -1):
            layer = self.layers[l]
            committed = (l + ATTN_RES_BLOCK_SIZE - 1) // ATTN_RES_BLOCK_SIZE
            boundary = (l % ATTN_RES_BLOCK_SIZE == 0)
            blk_idx = l // ATTN_RES_BLOCK_SIZE

            p_in = saved_prefix[l].detach().requires_grad_(True)
            d_in = saved_delta[l].detach().requires_grad_(True)
            b_in = blocks[:, :committed, :].detach().requires_grad_(True) if committed > 0 else blocks[:, :0, :]

            w, trainable_leafs = layer._gather_layer_weights(require_grad_trainable=True)
            p_out, mlp_out, committed_blk = layer.forward_body(p_in, b_in, d_in, w, B=B, S=S)

            outs = [p_out, mlp_out]
            grads = [d_prefix, d_delta]
            if boundary:
                assert committed_blk is not None
                outs.append(committed_blk)
                grads.append(d_blocks[:, blk_idx, :].to(torch.bfloat16))
                d_blocks[:, blk_idx, :].zero_()

            torch.autograd.backward(outs, grads)

            for k, leaf in trainable_leafs.items():
                if leaf.grad is not None:
                    layer.sharded_trainable[k].reduce_scatter_grad_(leaf.grad)
                    leaf.grad = None
            if layer.is_moe and layer.sharded_trainable["router_weight"].weight_shard.requires_grad and router_l2_anchor > 0.0:
                rw_p = layer.sharded_trainable["router_weight"].weight_shard
                if rw_p.grad is not None:
                    rw_p.grad.add_(rw_p.data - layer.router_ref_shard.float(), alpha=2.0 * float(router_l2_anchor))

            d_prefix = p_in.grad.to(torch.bfloat16) if p_in.grad is not None else torch.zeros_like(p_in)
            d_delta = d_in.grad.to(torch.bfloat16) if d_in.grad is not None else torch.zeros_like(d_in)
            if committed > 0 and b_in.grad is not None:
                d_blocks[:, :committed, :].add_(b_in.grad.float())

            saved_prefix[l] = None
            saved_delta[l] = None
            del p_in, d_in, b_in, w, trainable_leafs, p_out, mlp_out, committed_blk, outs, grads

        del saved_prefix, saved_delta, blocks, d_blocks, d_prefix, d_delta
        n_pos = float(S - 1)
        return {
            "kl_fwd": kl_fwd_sum / n_pos,
            "kl_rev": kl_rev_sum / n_pos,
            "fr": fr_sum / n_pos,
            "peak": peak_sum / n_pos,
            "hmse": hmse_sum / n_pos,
        }


class ContinuousParamEMA:
    def __init__(self, model: Kimi31Bvt41TP8QADModel, decay: float = 0.99):
        self.decay = float(decay)
        self.enabled = self.decay > 0.0
        self.n_upd_w1 = 0
        self.n_upd_w2 = 0
        self.w1_params = model.scale_params() + model.norm_params() + model.carrier_params()
        self.w2_params = model.router_params()
        # Keep EMA shadows on CPU to free ~4 GiB/GPU of permanent VRAM for backward + AdamW headroom.
        self.w1_shadow = [p.data.detach().cpu().clone() for p in self.w1_params] if self.enabled else []
        self.w2_shadow: List[torch.Tensor] = []
        self._w2_inited = False

    @torch.no_grad()
    def update(self, wave2_on: bool = False) -> None:
        if not self.enabled:
            return
        self.n_upd_w1 += 1
        b1 = min(self.decay, float(self.n_upd_w1 + 1) / float(self.n_upd_w1 + 10))
        for p, sh in zip(self.w1_params, self.w1_shadow):
            sh.mul_(b1).add_(p.data.detach().cpu(), alpha=1.0 - b1)
        if wave2_on and self.w2_params:
            if not self._w2_inited:
                self.w2_shadow = [p.data.detach().cpu().clone() for p in self.w2_params]
                self._w2_inited = True
                self.n_upd_w2 = 0
            else:
                self.n_upd_w2 += 1
                b2 = min(self.decay, float(self.n_upd_w2 + 1) / float(self.n_upd_w2 + 10))
                for p, sh in zip(self.w2_params, self.w2_shadow):
                    sh.mul_(b2).add_(p.data.detach().cpu(), alpha=1.0 - b2)

    @contextmanager
    def apply_shadow(self):
        if not self.enabled or self.n_upd_w1 == 0:
            yield
            return
        pairs = list(zip(self.w1_params, self.w1_shadow)) + (
            list(zip(self.w2_params, self.w2_shadow)) if self._w2_inited else []
        )
        backups = []
        with torch.no_grad():
            for p, sh in pairs:
                backups.append(p.data.detach().cpu().clone())
                p.data.copy_(sh.to(device=p.device, non_blocking=True))
        try:
            yield
        finally:
            with torch.no_grad():
                for (p, _), bkp in zip(pairs, backups):
                    p.data.copy_(bkp.to(device=p.device, non_blocking=True))


# ==============================================================================
# 6. FP64 Qualification Eval & 0-ULP Checkpoint Save
# ==============================================================================
@torch.no_grad()
def evaluate_qualification_fp64(
    model: Kimi31Bvt41TP8QADModel,
    qual_pack: Dict[str, Any],
    ep_rank: int,
    ep_world: int,
    ep_group,
    max_ctxs: int = 64,
) -> Dict[str, float]:
    tok_all = qual_pack["token_ids"][:max_ctxs]
    ht_all = qual_pack["h_final"][:max_ctxs]
    n_tot = int(tok_all.shape[0])
    assert n_tot % ep_world == 0
    n_per = n_tot // ep_world

    lm_w = model.lm_head.gather_bf16()
    sums = torch.zeros((7,), dtype=torch.float64, device=model.device)
    for ci in range(ep_rank * n_per, (ep_rank + 1) * n_per):
        h_s = model.forward_eval(tok_all[ci : ci + 1])[0]
        h_t = ht_all[ci].to(device=model.device, dtype=torch.bfloat16)
        for s0 in range(0, h_s.shape[0], 256):
            s1 = min(h_s.shape[0], s0 + 256)
            ref_lg = F.linear(h_t[s0:s1], lm_w)
            stu_lg = F.linear(h_s[s0:s1], lm_w)
            kl, klr, tv, t1, fr, leak = tokenwise_audit_fp64(ref_lg, stu_lg, chunk=128)
            sums[0] += float(s1 - s0)
            sums[1] += float(kl.sum().item())
            sums[2] += float(klr.sum().item())
            sums[3] += float(tv.sum().item())
            sums[4] += float(t1.sum().item())
            sums[5] += float(fr.sum().item())
            sums[6] += float(leak.sum().item())
            del ref_lg, stu_lg
        del h_s, h_t
    del lm_w

    if ep_world > 1:
        dist.all_reduce(sums, op=dist.ReduceOp.SUM, group=ep_group)
    n_tok = max(float(sums[0].item()), 1.0)
    kl_m = float(sums[1].item()) / n_tok
    klr_m = float(sums[2].item()) / n_tok
    tv_m = float(sums[3].item()) / n_tok
    t1_m = float(sums[4].item()) / n_tok
    fr_m = float(sums[5].item()) / n_tok
    leak_m = float(sums[6].item()) / n_tok
    return {
        "n_tokens": int(round(n_tok)),
        "kl_fwd": kl_m,
        "kl_rev": klr_m,
        "flip_regret": fr_m,
        "dag_kl": kl_m + fr_m,
        "tv": tv_m,
        "top1": t1_m,
        "reqat_leak95_80": leak_m,
    }


@torch.no_grad()
def save_qad_checkpoint(
    model: Kimi31Bvt41TP8QADModel,
    out_dir: Path,
    tag: str,
    step: int,
    metrics: Dict[str, Any],
    dp_rank: int,
    ep_rank: int,
    ep_world: int,
    ep_group,
) -> None:
    if dp_rank != 0:
        return
    ckpt_dir = out_dir / f"ckpt_{tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save each EP rank's 0-ULP FLARE raw-E4M3 FP16 scales
    scales_loc: Dict[str, torch.Tensor] = {}
    for l in range(FIRST_K_DENSE, model.max_layers):
        st = model.layers[l].expert_store
        w1_fl, w2_fl = st.export_fp16_scales()
        scales_loc[f"L{l:03d}_w1_rs_flare"] = w1_fl
        scales_loc[f"L{l:03d}_w2_rs_flare"] = w2_fl
    tmp_sc = ckpt_dir / f"expert_scales_ep{ep_rank:02d}.pt.tmp"
    torch.save({
        "ep_rank": ep_rank,
        "ep_world": ep_world,
        "codec_contract": "bvt_pair_e4m3_v1",
        "row_scale_domain": "raw_e4m3_sfb127",
        "scale_parity": "0ulp_exact_fp16",
        "scales": scales_loc,
    }, tmp_sc)
    tmp_sc.replace(ckpt_dir / f"expert_scales_ep{ep_rank:02d}.pt")

    # 2. Gather trained non-expert weights to ep_rank 0
    non_expert: Dict[str, torch.Tensor] = {}
    if ep_rank == 0:
        non_expert[f"{PREFIX}.norm.weight"] = model.final_norm.detach().to(torch.bfloat16).cpu()
        non_expert[f"{PREFIX}.output_attn_res_norm.weight"] = model.output_attn_res_norm.detach().to(torch.bfloat16).cpu()
        non_expert[f"{PREFIX}.output_attn_res_proj.weight"] = model.output_attn_res_proj.detach().to(torch.bfloat16).cpu()
    for l in range(model.max_layers):
        layer = model.layers[l]
        lp = f"{PREFIX}.layers.{l}"
        if ep_rank == 0:
            non_expert[f"{lp}.input_layernorm.weight"] = layer.input_layernorm.detach().to(torch.bfloat16).cpu()
            non_expert[f"{lp}.post_attention_layernorm.weight"] = layer.post_attention_layernorm.detach().to(torch.bfloat16).cpu()
            non_expert[f"{lp}.self_attention_res_norm.weight"] = layer.self_attention_res_norm.detach().to(torch.bfloat16).cpu()
            non_expert[f"{lp}.self_attention_res_proj.weight"] = layer.self_attention_res_proj.detach().to(torch.bfloat16).cpu()
            non_expert[f"{lp}.mlp_res_norm.weight"] = layer.mlp_res_norm.detach().to(torch.bfloat16).cpu()
            non_expert[f"{lp}.mlp_res_proj.weight"] = layer.mlp_res_proj.detach().to(torch.bfloat16).cpu()
        if layer.is_moe:
            mp = f"{lp}.block_sparse_moe"
            if ep_rank == 0:
                non_expert[f"{mp}.routed_expert_norm.weight"] = layer.routed_expert_norm.detach().to(torch.bfloat16).cpu()
            key_map = {
                "routed_expert_down_proj": f"{mp}.routed_expert_down_proj.weight",
                "routed_expert_up_proj": f"{mp}.routed_expert_up_proj.weight",
                "shared_gate_proj": f"{mp}.shared_experts.gate_proj.weight",
                "shared_up_proj": f"{mp}.shared_experts.up_proj.weight",
                "shared_down_proj": f"{mp}.shared_experts.down_proj.weight",
                "router_weight": f"{mp}.gate.weight",
            }
            for sk, fk in key_map.items():
                full_cpu = layer.sharded_trainable[sk].gather_full_cpu_bf16()
                if ep_rank == 0:
                    non_expert[fk] = full_cpu
    if ep_rank == 0:
        tmp_ne = ckpt_dir / "non_expert_trained.pt.tmp"
        torch.save(non_expert, tmp_ne)
        tmp_ne.replace(ckpt_dir / "non_expert_trained.pt")
        (ckpt_dir / "meta.json").write_text(json.dumps({
            "step": step, "tag": tag, "codec_contract": "bvt_pair_e4m3_v1",
            "scale_parity": "0ulp_exact_fp16", "metrics": metrics,
        }, indent=2) + "\n")
        print(f"  [CKPT SAVED] {ckpt_dir} (step={step})", flush=True)
    if ep_world > 1:
        dist.barrier(group=ep_group)


@torch.no_grad()
def load_qad_checkpoint(
    model: Kimi31Bvt41TP8QADModel,
    ckpt_dir: Path,
    ep_rank: int,
    ep_world: int,
) -> Tuple[int, float]:
    """Restore 0-ULP FLARE FP16 scales + all trained non-expert weights across all EP/DP ranks."""
    meta = json.loads((ckpt_dir / "meta.json").read_text())
    step = int(meta["step"])
    best_dag = float(meta.get("metrics", {}).get("dag_kl", float("inf")))

    sc_pack = torch.load(ckpt_dir / f"expert_scales_ep{ep_rank:02d}.pt", map_location="cpu", weights_only=False)
    assert int(sc_pack["ep_rank"]) == ep_rank and int(sc_pack["ep_world"]) == ep_world
    sc_map = sc_pack["scales"]
    for l in range(FIRST_K_DENSE, model.max_layers):
        st = model.layers[l].expert_store
        st.restore_fp16_scales(sc_map[f"L{l:03d}_w1_rs_flare"], sc_map[f"L{l:03d}_w2_rs_flare"])
    del sc_pack, sc_map

    ne = torch.load(ckpt_dir / "non_expert_trained.pt", map_location="cpu", weights_only=False)
    dev = model.device
    model.final_norm.data.copy_(ne[f"{PREFIX}.norm.weight"].to(device=dev, dtype=torch.float32))
    model.output_attn_res_norm.data.copy_(ne[f"{PREFIX}.output_attn_res_norm.weight"].to(device=dev, dtype=torch.float32))
    model.output_attn_res_proj.data.copy_(ne[f"{PREFIX}.output_attn_res_proj.weight"].to(device=dev, dtype=torch.float32))
    for l in range(model.max_layers):
        layer = model.layers[l]
        lp = f"{PREFIX}.layers.{l}"
        layer.input_layernorm.data.copy_(ne[f"{lp}.input_layernorm.weight"].to(device=dev, dtype=torch.float32))
        layer.post_attention_layernorm.data.copy_(ne[f"{lp}.post_attention_layernorm.weight"].to(device=dev, dtype=torch.float32))
        layer.self_attention_res_norm.data.copy_(ne[f"{lp}.self_attention_res_norm.weight"].to(device=dev, dtype=torch.float32))
        layer.self_attention_res_proj.data.copy_(ne[f"{lp}.self_attention_res_proj.weight"].to(device=dev, dtype=torch.float32))
        layer.mlp_res_norm.data.copy_(ne[f"{lp}.mlp_res_norm.weight"].to(device=dev, dtype=torch.float32))
        layer.mlp_res_proj.data.copy_(ne[f"{lp}.mlp_res_proj.weight"].to(device=dev, dtype=torch.float32))
        if layer.is_moe:
            mp = f"{lp}.block_sparse_moe"
            layer.routed_expert_norm.data.copy_(ne[f"{mp}.routed_expert_norm.weight"].to(device=dev, dtype=torch.float32))
            key_map = {
                "routed_expert_down_proj": f"{mp}.routed_expert_down_proj.weight",
                "routed_expert_up_proj": f"{mp}.routed_expert_up_proj.weight",
                "shared_gate_proj": f"{mp}.shared_experts.gate_proj.weight",
                "shared_up_proj": f"{mp}.shared_experts.up_proj.weight",
                "shared_down_proj": f"{mp}.shared_experts.down_proj.weight",
                "router_weight": f"{mp}.gate.weight",
            }
            for sk, fk in key_map.items():
                mod = layer.sharded_trainable[sk]
                full_t = ne[fk]
                if mod.is_sharded:
                    n_loc = full_t.shape[0] // ep_world
                    s0 = ep_rank * n_loc
                    shard_t = full_t[s0 : s0 + n_loc]
                else:
                    shard_t = full_t
                mod.weight_shard.data.copy_(shard_t.to(device=dev, dtype=torch.float32))
    del ne
    return step, best_dag


# ==============================================================================
# 7. Main 32-GPU QAD v2.2 Training Loop (`DP=2 x EP=16`)
# ==============================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--sidecar-dir", type=Path, default=Path("/data/kimi31_bvt41_hyb_e4m3/sidecars_tp8_190bpw"))
    ap.add_argument("--corpus", type=Path, default=Path("/data/kimi31_bvt_hyb_int8/qad_corpus_4096x2048.pt"))
    ap.add_argument("--teacher-dir", type=Path, default=Path("/data/kimi31_bvt_hyb_int8/qad_teacher_hfinal"))
    ap.add_argument("--qual-pack", type=Path, default=Path("/data/kimi31_bvt_hyb_int8/phase0_cal/teacher_qual_hfinal.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("/data/kimi31_bvt41_hyb_e4m3/qadv22_tp8_190bpw_run1"))
    ap.add_argument("--ep-size", type=int, default=16)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--decay-start-step", type=int, default=-1)
    ap.add_argument("--wave2-step", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--lr-scale", type=float, default=5.0e-4)
    ap.add_argument("--lr-norm", type=float, default=5.0e-5)
    ap.add_argument("--lr-carrier", type=float, default=5.0e-6)
    ap.add_argument("--lr-router", type=float, default=1.5e-6)
    # QAD v2.2 composite logit loss & clean role masking
    ap.add_argument("--w-kl-fwd", type=float, default=0.72)
    ap.add_argument("--w-kl-rev", type=float, default=0.28)
    ap.add_argument("--rev-eps", type=float, default=1e-3)
    ap.add_argument("--w-fr", type=float, default=0.20)
    ap.add_argument("--fr-tau", type=float, default=0.25)
    ap.add_argument("--fr-topk", type=int, default=64)
    ap.add_argument("--w-peak", type=float, default=1.50)
    ap.add_argument("--peak-p-thresh", type=float, default=0.90)
    ap.add_argument("--peak-margin", type=float, default=0.015)
    ap.add_argument("--w-logit-prompt", type=float, default=0.08)
    ap.add_argument("--w-logit-asst", type=float, default=4.0)
    ap.add_argument("--w-logit-raw", type=float, default=1.2)
    ap.add_argument("--hmse-prompt", type=float, default=2.0)
    ap.add_argument("--hmse-asst-start", type=float, default=2.0)
    ap.add_argument("--hmse-asst-end", type=float, default=0.0)
    ap.add_argument("--hmse-raw-start", type=float, default=2.0)
    ap.add_argument("--hmse-raw-end", type=float, default=0.20)
    ap.add_argument("--nobos-mask-len", type=int, default=32)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--max-layers", type=int, default=NUM_LAYERS)
    ap.add_argument("--skip-step0-eval", action="store_true")
    ap.add_argument("--resume-ckpt", type=Path, default=None)
    ap.add_argument("--resume-step", type=int, default=-1)
    ap.add_argument("--resume-warmup-steps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank % args.ep_size))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    ep_world = int(args.ep_size)
    assert world_size % ep_world == 0, f"world_size={world_size} not divisible by ep_size={ep_world}"
    dp_world = world_size // ep_world
    dp_rank = rank // ep_world
    ep_rank = rank % ep_world

    ep_groups = [dist.new_group(list(range(d * ep_world, (d + 1) * ep_world))) for d in range(dp_world)]
    dp_groups = [dist.new_group([d * ep_world + e for d in range(dp_world)]) for e in range(ep_world)]
    ep_group = ep_groups[dp_rank]
    dp_group = dp_groups[ep_rank]

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"=== Kimi-K3.1-Pro TP=8 BVT v4.1 (HYB-E4M3 0-ULP) 32-GPU QAD v2.2 ===\n"
            f"  world={world_size} (DP={dp_world} x EP={ep_world}) | steps={args.steps} | "
            f"global_batch={world_size * args.grad_accum} seqs ({world_size * args.grad_accum * SEQ_LEN:,} tok/step)\n"
            f"  Loss(fwd={args.w_kl_fwd}, rev={args.w_kl_rev}@{args.rev_eps}, fr={args.w_fr}@{args.fr_tau}, peak={args.w_peak}@{args.peak_p_thresh}) | ema={args.ema_decay}\n"
            f"  sidecar={args.sidecar_dir}\n  out={args.out_dir}",
            flush=True,
        )

    model = Kimi31Bvt41TP8QADModel(
        args.model_dir, args.sidecar_dir, ep_rank, ep_world, ep_group, device, max_layers=args.max_layers
    )
    start_step = 0
    best_dag = float("inf")
    if args.resume_ckpt is not None:
        r_step, r_best = load_qad_checkpoint(model, args.resume_ckpt, ep_rank, ep_world)
        start_step = int(args.resume_step) if args.resume_step >= 0 else r_step
        best_dag = r_best
        if rank == 0:
            print(f"  [RESUMED] Loaded {args.resume_ckpt} -> start_step={start_step}, best_dag={best_dag:.6f}", flush=True)
    ema = ContinuousParamEMA(model, decay=args.ema_decay)

    corpus = torch.load(args.corpus, map_location="cpu", weights_only=False)
    all_tokens = corpus["tokens"]
    all_roles = corpus["roles"] if "roles" in corpus else corpus["role_mask"]
    n_corpus = int(all_tokens.shape[0])
    qual_pack = torch.load(args.qual_pack, map_location="cpu", weights_only=False) if dp_rank == 0 else None

    log_path = args.out_dir / "train_metrics.jsonl"
    if start_step == 0 and not args.skip_step0_eval and dp_rank == 0 and args.max_layers == NUM_LAYERS:
        t_e0 = time.perf_counter()
        q0 = evaluate_qualification_fp64(model, qual_pack, ep_rank, ep_world, ep_group, max_ctxs=64)
        best_dag = q0["dag_kl"]
        if rank == 0:
            print(
                f"[EVAL step=0000 PTQ] KL_fwd={q0['kl_fwd']:.6f} KL_rev={q0['kl_rev']:.6f} "
                f"FlipReg={q0['flip_regret']:.6f} DAG-KL={q0['dag_kl']:.6f} "
                f"Top1={100*q0['top1']:.2f}% TV={q0['tv']:.5f} leak95={100*q0['reqat_leak95_80']:.3f}% "
                f"({time.perf_counter() - t_e0:.1f}s)",
                flush=True,
            )
            with open(log_path, "a") as fh:
                fh.write(json.dumps({"step": 0, "eval": q0}) + "\n")
    dist.barrier()

    scale_params = model.scale_params()
    norm_params = model.norm_params()
    carrier_params = model.carrier_params()
    router_params = model.router_params()

    opt = torch.optim.AdamW(
        [
            {"name": "scales", "params": scale_params, "lr": args.lr_scale, "weight_decay": 0.0},
            {"name": "norms", "params": norm_params, "lr": args.lr_norm, "weight_decay": 0.0},
            {"name": "carriers", "params": carrier_params, "lr": args.lr_carrier, "weight_decay": 0.0},
            {"name": "routers", "params": router_params, "lr": 0.0, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )

    rng = np.random.default_rng(args.seed)
    n_shards = n_corpus // 64
    shard_cache: Dict[int, torch.Tensor] = {}

    def get_teacher_h(ctx_id: int) -> torch.Tensor:
        sid = ctx_id // 64
        off = ctx_id % 64
        if sid not in shard_cache:
            if len(shard_cache) >= 2:
                shard_cache.clear()
                gc.collect()
            d = torch.load(args.teacher_dir / f"shard_{sid:03d}.pt", map_location="cpu", weights_only=False)
            shard_cache[sid] = d["h_final"]
        return shard_cache[sid][off : off + 1]

    ctx_order: List[int] = []
    while len(ctx_order) < args.steps * world_size * args.grad_accum + world_size * 4:
        perm_s = rng.permutation(n_shards)
        for sid in perm_s:
            perm_c = rng.permutation(64)
            ctx_order.extend([int(sid * 64 + c) for c in perm_c])

    decay_start = int(0.70 * args.steps) if args.decay_start_step < 0 else int(args.decay_start_step)
    inv_global_mb = 1.0 / float(world_size * args.grad_accum)
    wave2_on = False
    cursor = start_step * world_size * args.grad_accum

    for step in range(start_step + 1, args.steps + 1):
        ts0 = time.perf_counter()

        if not wave2_on and step >= args.wave2_step:
            for p in router_params:
                p.requires_grad_(True)
            wave2_on = True
            if rank == 0:
                print(f"  [Wave-2 ACTIVATED @ step {step}] Routers unfrozen (lr={args.lr_router:.1e})", flush=True)

        rw_mult = 1.0
        if start_step > 0 and args.resume_warmup_steps > 0 and (step - start_step) <= args.resume_warmup_steps:
            rw_mult = 0.15 + 0.85 * float(step - start_step) / float(args.resume_warmup_steps)

        opt.param_groups[0]["lr"] = rw_mult * _wsd_lr(step, args.steps, args.warmup_steps, decay_start, args.lr_scale, 0.05 * args.lr_scale)
        opt.param_groups[1]["lr"] = rw_mult * _wsd_lr(step, args.steps, args.warmup_steps, decay_start, args.lr_norm, 0.05 * args.lr_norm)
        opt.param_groups[2]["lr"] = rw_mult * _wsd_lr(step, args.steps, args.warmup_steps, decay_start, args.lr_carrier, 0.05 * args.lr_carrier)
        if wave2_on:
            opt.param_groups[3]["lr"] = rw_mult * _wsd_lr(
                step - args.wave2_step + 1, max(1, args.steps - args.wave2_step + 1),
                15, max(15, decay_start - args.wave2_step + 1), args.lr_router, 0.05 * args.lr_router,
            )

        prog = min(1.0, float(step) / float(max(1, args.steps)))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
        w_hmse_asst = args.hmse_asst_end + (args.hmse_asst_start - args.hmse_asst_end) * cos_f
        w_hmse_raw = args.hmse_raw_end + (args.hmse_raw_start - args.hmse_raw_end) * cos_f

        opt.zero_grad(set_to_none=True)
        step_stats = {"kl_fwd": 0.0, "kl_rev": 0.0, "fr": 0.0, "peak": 0.0, "hmse": 0.0}

        for _mb in range(args.grad_accum):
            ctx_id = ctx_order[cursor + rank]
            cursor += world_size
            in_ids = all_tokens[ctx_id : ctx_id + 1]
            roles = all_roles[ctx_id]
            h_tea = get_teacher_h(ctx_id)

            st = model.forward_and_backward_step(
                in_ids, h_tea, roles,
                inv_global_mb=inv_global_mb,
                w_kl_fwd=args.w_kl_fwd, w_kl_rev=args.w_kl_rev, rev_eps=args.rev_eps,
                w_fr=args.w_fr, fr_tau=args.fr_tau, fr_topk=args.fr_topk,
                w_peak=args.w_peak, peak_p_thresh=args.peak_p_thresh, peak_margin=args.peak_margin,
                w_logit_prompt=args.w_logit_prompt, w_logit_asst=args.w_logit_asst, w_logit_raw=args.w_logit_raw,
                w_hmse_raw=w_hmse_raw, w_hmse_asst=w_hmse_asst, w_hmse_prompt=args.hmse_prompt,
                nobos_mask_len=args.nobos_mask_len,
            )
            for k in step_stats:
                step_stats[k] += st[k] / float(args.grad_accum)

        if ep_world > 1:
            for p in norm_params:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=ep_group)

        if dp_world > 1:
            for grp in opt.param_groups:
                grads = [p.grad for p in grp["params"] if p.grad is not None]
                if not grads:
                    continue
                flat = torch._utils._flatten_dense_tensors(grads)
                dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=dp_group)
                synced_list = torch._utils._unflatten_dense_tensors(flat, grads)
                for g, synced in zip(grads, synced_list):
                    g.copy_(synced)
                del flat, synced_list

        # Exact global per-group L2 clipping across EP for sharded groups (scales/carriers/routers)!
        gnorms: Dict[str, float] = {}
        for grp in opt.param_groups:
            sh_grp = ep_group if (ep_world > 1 and grp["name"] != "norms") else None
            gnorms[grp["name"]] = _clip_param_group(grp["params"], args.grad_clip, sharded_ep_group=sh_grp)

        opt.step()
        for layer in model.layers:
            if layer.expert_store is not None:
                layer.expert_store.clamp_gains_()
        ema.update(wave2_on=wave2_on)

        sv = torch.tensor(
            [step_stats["kl_fwd"], step_stats["kl_rev"], step_stats["fr"], step_stats["peak"], step_stats["hmse"]],
            dtype=torch.float64, device=device,
        )
        dist.all_reduce(sv, op=dist.ReduceOp.SUM)
        sv /= float(world_size)
        dt_step = time.perf_counter() - ts0

        if rank == 0 and (step % 5 == 0 or step <= 5 or step == args.steps):
            vram_pk = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(
                f"[Step {step:04d}/{args.steps:04d}] {dt_step:.2f}s | "
                f"KL_fwd={sv[0].item():.5f} KL_rev={sv[1].item():.5f} FR={sv[2].item():.5f} "
                f"PK={sv[3].item():.5f} hMSE={sv[4].item():.5f} | "
                f"gn=(sc:{gnorms['scales']:.2f},nm:{gnorms['norms']:.2f},cr:{gnorms['carriers']:.2f},rt:{gnorms['routers']:.2f}) | "
                f"pkVRAM={vram_pk:.1f}G",
                flush=True,
            )
            with open(log_path, "a") as fh:
                fh.write(json.dumps({
                    "step": step, "dt_s": round(dt_step, 3),
                    "kl_fwd": sv[0].item(), "kl_rev": sv[1].item(),
                    "fr": sv[2].item(), "peak": sv[3].item(), "hmse": sv[4].item(),
                    "gnorms": gnorms,
                }) + "\n")

        if (step % args.eval_every == 0 or step == args.steps) and args.max_layers == NUM_LAYERS:
            dist.barrier()
            if dp_rank == 0:
                t_ev = time.perf_counter()
                with ema.apply_shadow():
                    qv = evaluate_qualification_fp64(model, qual_pack, ep_rank, ep_world, ep_group, max_ctxs=64)
                    is_best = qv["dag_kl"] < best_dag
                    if is_best:
                        best_dag = qv["dag_kl"]
                    if rank == 0:
                        tag_ema = "EMA" if ema.enabled else "RAW"
                        print(
                            f"[EVAL step={step:04d} {tag_ema}] KL_fwd={qv['kl_fwd']:.6f} KL_rev={qv['kl_rev']:.6f} "
                            f"FlipReg={qv['flip_regret']:.6f} DAG-KL={qv['dag_kl']:.6f} "
                            f"Top1={100*qv['top1']:.2f}% TV={qv['tv']:.5f} leak95={100*qv['reqat_leak95_80']:.3f}% "
                            f"({'NEW BEST!' if is_best else 'ok'}, {time.perf_counter() - t_ev:.1f}s)",
                            flush=True,
                        )
                        with open(log_path, "a") as fh:
                            fh.write(json.dumps({"step": step, "ema": ema.enabled, "eval": qv, "best": is_best}) + "\n")
                    if is_best:
                        save_qad_checkpoint(model, args.out_dir, "best", step, qv, dp_rank, ep_rank, ep_world, ep_group)
                    if step % args.save_every == 0 or step == args.steps:
                        save_qad_checkpoint(model, args.out_dir, f"step{step:04d}", step, qv, dp_rank, ep_rank, ep_world, ep_group)
            dist.barrier()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
