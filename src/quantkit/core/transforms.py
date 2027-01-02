# SPDX-License-Identifier: Apache-2.0
"""100% Vectorized GPU Hessian & Transform Engine for QuantKit.

Implements:
  - Exact activation forward & derivative dispatch (`silu` / `gelu` / `relu` / `situ`) with optional `swiglu_limit`.
  - GPU-vectorized Output-Fisher (`h_per_row=1`) & Within-TP Free SwiGLU Perm (`block_size=128|64`, `snake=True`),
    strictly executed BEFORE pooling `H_mid_pool` so all experts share canonical rank alignment.
  - EB-MoE shrinkage (`eta=0.0`) + `eff_rank` adaptive ridge.
  - Serving-exact fake-quantizers (`mxfp8_bs32`, `fp8`, `bf16`) and protocol-delegated `beta_fold`
    (via `protocol.simulate_serving_linear()` so BVT runs `FWHT128` BEFORE `MXFP8 bs=32`).
  - Fail-closed Bilinear `D^+` safety guard rejecting `swiglu_limit` and non-`silu` activations (`situ`/`geglu`/`reglu`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from bvt.eb_moe_gauge import apply_swiglu_bilinear_gauge, compute_swiglu_bilinear_scales
from quantkit.config import TransformConfig
from .protocol import QuantProtocol
from .types import (
    EncodedMatrix,
    LayerBank,
    LayerContext,
    LayerPlan,
    ModelSpec,
    QuantBlock,
)


def normalize_activation_name(act: str) -> str:
    s = (act or "silu").strip().lower()
    if s in ("silu", "swiglu", "swish"):
        return "silu"
    if s in ("gelu", "geglu", "gelu_pytorch_tanh", "gelu_new"):
        return "gelu"
    if s in ("relu", "reglu"):
        return "relu"
    if s in ("situ",):
        return "situ"
    if s in ("none", "identity", "linear"):
        return "none"
    raise ValueError(f"Unsupported activation {act!r}; expected silu|gelu|relu|situ|none")


def gated_activation_forward(
    z_gate: torch.Tensor,
    z_up: torch.Tensor,
    *,
    activation: str = "silu",
    swiglu_limit: Optional[float] = None,
) -> torch.Tensor:
    """Exact gated activation forward supporting `silu`/`gelu`/`relu`/`situ` and optional `swiglu_limit`."""
    act = normalize_activation_name(activation)
    g = z_gate.float()
    u = z_up.float()
    if swiglu_limit is not None:
        lim = float(swiglu_limit)
        g = g.clamp(max=lim)
        u = u.clamp(min=-lim, max=lim)
    if act == "silu":
        return F.silu(g) * u
    if act == "gelu":
        return F.gelu(g) * u
    if act == "relu":
        return F.relu(g) * u
    if act == "situ":
        # SiTU: SiLU(g) * tanh(u) (non-homogeneous in u -> breaks D^+ scaling!)
        return F.silu(g) * torch.tanh(u)
    return g * u


def gated_activation_and_derivs(
    z_gate: torch.Tensor,
    z_up: torch.Tensor,
    *,
    activation: str = "silu",
    swiglu_limit: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(df/dz_gate, df/dz_up)` for Output-Fisher computation on GPU."""
    act = normalize_activation_name(activation)
    g_raw = z_gate.float()
    u_raw = z_up.float()
    if swiglu_limit is not None:
        lim = float(swiglu_limit)
        gate_active = (g_raw < lim).float()
        g = g_raw.clamp(max=lim)
        u = u_raw.clamp(min=-lim, max=lim)
    else:
        gate_active = torch.ones_like(g_raw)
        g = g_raw
        u = u_raw

    if act == "silu":
        sg = torch.sigmoid(g)
        f_g = g * sg
        df_g = sg * (1.0 + g * (1.0 - sg)) * gate_active
        return df_g * u, f_g
    if act == "gelu":
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
        cdf = 0.5 * (1.0 + torch.erf(g * inv_sqrt2))
        pdf = torch.exp(-0.5 * g * g) * inv_sqrt2pi
        f_g = g * cdf
        df_g = (cdf + g * pdf) * gate_active
        return df_g * u, f_g
    if act == "relu":
        f_g = F.relu(g)
        df_g = (g > 0.0).float() * gate_active
        return df_g * u, f_g
    if act == "situ":
        sg = torch.sigmoid(g)
        f_g = g * sg
        df_g = sg * (1.0 + g * (1.0 - sg)) * gate_active
        tu = torch.tanh(u)
        dtu = 1.0 - tu * tu
        return df_g * tu, f_g * dtu
    return u * gate_active, g


@torch.no_grad()
def compute_swiglu_output_fisher_gpu(
    z_gate: torch.Tensor,
    z_up: torch.Tensor,
    w2_col_norm_sq: torch.Tensor,
    *,
    activation: str = "silu",
    swiglu_limit: Optional[float] = None,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% GPU-vectorized Output-Fisher matching `bvt.swiglu_perm_fisher.compute_swiglu_output_fisher`."""
    dg, du = gated_activation_and_derivs(z_gate, z_up, activation=activation, swiglu_limit=swiglu_limit)
    cf = w2_col_norm_sq.float().clamp_min(0.0)
    imp_gate = cf * dg.pow(2).mean(dim=0).clamp_min(eps)
    imp_up = cf * du.pow(2).mean(dim=0).clamp_min(eps)
    imp_mid = imp_gate + imp_up
    return imp_gate, imp_up, imp_mid


@torch.no_grad()
def normalize_fisher_row_weights_gpu(
    imp_rows: torch.Tensor,
    *,
    power: float = 0.5,
    min_weight: float = 0.30,
    max_weight: float = 3.50,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Vectorized median-normalized Fisher row weights matching `normalize_fisher_row_weights`."""
    raw = imp_rows.float().clamp_min(eps).pow(float(power))
    # Exact median matching sorted list midpoint (average of two middle elements for even N)
    s_raw, _ = torch.sort(raw, dim=-1)
    n = s_raw.shape[-1]
    if n % 2 == 1:
        med = s_raw[..., n // 2 : n // 2 + 1]
    else:
        med = 0.5 * (s_raw[..., n // 2 - 1 : n // 2] + s_raw[..., n // 2 : n // 2 + 1])
    return (raw / med.clamp_min(eps)).clamp(float(min_weight), float(max_weight))


def select_free_perm_block_size(i_local: int, allowed_block_sizes: Sequence[int]) -> Optional[int]:
    """Select the largest protocol-allowed block size dividing `i_local`."""
    for bs in sorted((int(b) for b in allowed_block_sizes if int(b) > 0), reverse=True):
        if i_local % bs == 0:
            return bs
    return None


@torch.no_grad()
def build_within_tp_free_swiglu_perm_gpu(
    imp_mid_rank: torch.Tensor,
    *,
    block_size: int,
    snake: bool = True,
    sub_block_size: Optional[int] = None,
    tp_perm_divisor: Optional[int] = None,
) -> torch.Tensor:
    """100% vectorized GPU Within-TP Free SwiGLU Perm matching `build_within_tp_free_swiglu_perm` bit-for-bit."""
    i_loc = int(imp_mid_rank.shape[-1])
    if i_loc <= 0:
        raise ValueError(f"I_local={i_loc} must be positive")
    if tp_perm_divisor is not None:
        if tp_perm_divisor <= 0 or i_loc % tp_perm_divisor != 0:
            raise ValueError(f"I_local={i_loc} must be divisible by positive tp_perm_divisor={tp_perm_divisor}")
        div_sub = i_loc // tp_perm_divisor
        if sub_block_size is not None and sub_block_size != div_sub:
            raise ValueError(
                f"Conflicting sub_block_size={sub_block_size} and tp_perm_divisor={tp_perm_divisor} for I_local={i_loc}"
            )
        sub_block_size = div_sub
    sub_len = i_loc if sub_block_size is None else int(sub_block_size)
    if sub_len <= 0 or i_loc % sub_len != 0:
        raise ValueError(f"I_local={i_loc} must be divisible by positive sub_block_size={sub_len}")
    if block_size <= 0 or sub_len % block_size != 0:
        raise ValueError(f"sub_block_size={sub_len} must be a positive multiple of block_size={block_size}")

    n_sub = i_loc // sub_len
    n_blocks = sub_len // block_size
    lead = imp_mid_rank.shape[:-1]
    grouped = imp_mid_rank.float().view(*lead, n_sub, sub_len)
    # Stable descending sort preserves exact tie-breaking by ascending index
    desc = torch.argsort(-grouped, dim=-1, stable=True)  # [..., n_sub, sub_len]
    strata = desc.view(*lead, n_sub, block_size, n_blocks)
    if snake and block_size > 1:
        # Reverse block order on odd strata rows (boustrophedon round-robin)
        rev = torch.flip(strata, dims=(-1,))
        row_mask = (torch.arange(block_size, device=imp_mid_rank.device) % 2 == 1).view(
            *([1] * (len(lead) + 1)), block_size, 1
        )
        strata = torch.where(row_mask, rev, strata)
    local_perm = strata.transpose(-1, -2).contiguous().view(*lead, n_sub, sub_len)
    offsets = (torch.arange(n_sub, device=imp_mid_rank.device, dtype=local_perm.dtype) * sub_len).view(
        *([1] * len(lead)), n_sub, 1
    )
    return (local_perm + offsets).view(*lead, i_loc)


@torch.no_grad()
def compute_hessian_eff_rank_gpu(h: torch.Tensor) -> torch.Tensor:
    """Returns scalar tensor `(tr(H))^2 / ||H||_F^2` clamped >= 1.0 (no GPU->CPU sync!)."""
    hf = h.float()
    tr = torch.diagonal(hf, dim1=-2, dim2=-1).sum(dim=-1)
    tr2 = (hf * hf).sum(dim=(-1, -2))
    valid = (tr > 1e-18) & (tr2 > 1e-30)
    ratio = torch.where(valid, (tr * tr) / tr2.clamp_min(1e-30), torch.ones_like(tr))
    return ratio.clamp_min(1.0)


@torch.no_grad()
def finalize_eb_hessian_gpu(
    h_emp: torch.Tensor,
    w_emp: float,
    h_pool: torch.Tensor,
    *,
    n0_prior: float,
    damp: float,
    ledoit_wolf_eta: float = 0.0,
    max_damp: float = 0.50,
) -> torch.Tensor:
    """Empirical-Bayes EB-MoE shrinkage + optional Ledoit-Wolf + `eff_rank` adaptive ridge (zero sync)."""
    d = int(h_pool.shape[-1])
    denom_eb = float(w_emp) + float(n0_prior)
    lam_eb = float(w_emp) / denom_eb if denom_eb > 0.0 else 0.0
    if w_emp > 0.0:
        h = lam_eb * (h_emp.float() / float(w_emp)) + (1.0 - lam_eb) * h_pool.float()
    else:
        h = h_pool.float().clone()
    h = 0.5 * (h + h.t())

    diag = torch.diagonal(h)
    diag_mean = diag.mean()
    eye = torch.eye(d, device=h.device, dtype=torch.float32)

    if ledoit_wolf_eta > 0.0:
        eta = float(ledoit_wolf_eta)
        h = (1.0 - eta) * h + (eta * diag_mean) * eye

    eff_rank = compute_hessian_eff_rank_gpu(h)
    w_eff = torch.tensor(float(w_emp) + float(n0_prior), device=h.device, dtype=torch.float32)
    denom_r = torch.minimum(w_eff, eff_rank * 4.0).clamp_min(1.0)
    lam_r = (float(damp) * (1.0 + 2.0 * float(d) / denom_r)).clamp_max(float(max_damp))
    h = h + (lam_r * diag_mean) * eye

    bad = (~torch.isfinite(diag_mean)) | (diag_mean <= 0.0)
    return torch.where(bad, eye, h)


@torch.no_grad()
def fake_quantize_activations(x: torch.Tensor, act_dtype: str) -> torch.Tensor:
    """Serving-exact activation fake-quantizer (`mxfp8_bs32`, `fp8`, `bf16`, `fp32`)."""
    mode = (act_dtype or "bf16").strip().lower()
    if mode in ("fp32", "float32", "none"):
        return x.float()
    if mode in ("bf16", "bfloat16"):
        return x.to(torch.bfloat16).float()
    if mode in ("fp8", "e4m3", "fp8_e4m3"):
        xf = x.float()
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = amax / 448.0
        q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        return q * scale
    if mode in ("mxfp8_bs32", "mxfp8"):
        xf = x.float()
        orig = xf.shape
        if orig[-1] % 32 != 0:
            raise ValueError(f"mxfp8_bs32 requires last dim % 32 == 0, got {orig[-1]}")
        xb = xf.reshape(-1, orig[-1] // 32, 32)
        amax = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        # UE8M0 power-of-two shared exponent (ceil log2(amax / 448.0))
        exp = torch.ceil(torch.log2((amax / 448.0).clamp_min(2.0 ** -126))).clamp(-127.0, 127.0)
        scale = torch.pow(2.0, exp)
        q = (xb / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        return (q * scale).reshape(orig)
    raise ValueError(f"Unsupported activation quantizer act_dtype={act_dtype!r}")


def enforce_bilinear_gauge_safety(
    cfg: TransformConfig,
    *,
    activation: str,
    swiglu_limit: Optional[float],
    allows_bilinear_gauge: bool,
) -> None:
    """Fail-closed Bilinear `D^+` safety guard (prevents +2.89% error on capped SwiGLU / SiTU)."""
    if not cfg.bilinear_d_plus:
        return
    act_norm = normalize_activation_name(activation)
    if swiglu_limit is not None:
        raise ValueError(
            f"Refusing bilinear_d_plus=True when swiglu_limit={swiglu_limit} is set "
            "(breaks scaling invariance via clamp(s_j * u, +/-L)/s_j). Use Free SwiGLU Perm instead."
        )
    if act_norm != "silu":
        raise ValueError(
            f"Refusing bilinear_d_plus=True on non-SwiGLU activation={activation!r} "
            "(e.g. SiTU/GeGLU/ReGLU breaks D^+ scaling invariance). Use Free SwiGLU Perm instead."
        )
    if not allows_bilinear_gauge:
        raise ValueError("Refusing bilinear_d_plus=True: protocol declares allows_bilinear_gauge=False.")


@dataclass
class LayerTransformResult:
    encoded_by_linear: Dict[str, List[EncodedMatrix]]
    metrics: Dict[str, float]
    gate1_max_rel_l2: float
    gate0_checked_pairs: int


class HessianAndTransformEngine:
    """Protocol-agnostic GPU transform & encoding engine for `SwiGLUMoEBlock` and `DenseMLPBlock`."""

    def __init__(
        self,
        *,
        protocol: QuantProtocol,
        protocol_options: Mapping[str, Any],
        transform_cfg: TransformConfig,
    ):
        self.protocol = protocol
        self.protocol_options = dict(protocol_options)
        self.cfg = transform_cfg
        self.constraints = protocol.transform_constraints(self.protocol_options)

    @torch.no_grad()
    def encode_swiglu_moe_block(
        self,
        *,
        ctx: Any,
        block: QuantBlock,
        bank: LayerBank,
        layer_plan: LayerPlan,
        layer_ctx: LayerContext,
        model_spec: ModelSpec,
        device: torch.device,
        chunk_size: int = 4096,
        w13_batch_size: int = 8,
        w2_batch_size: int = 32,
        gate0_fn: Optional[Any] = None,
        gate1_fn: Optional[Any] = None,
    ) -> LayerTransformResult:
        """Execute full GPU-vectorized SwiGLU-MoE pipeline:
        Bilinear Guard -> H_pool_in -> Output-Fisher & Free SwiGLU Perm (BEFORE H_mid_pool) ->
        Gate 1 -> Pass 1 (W13 EB-MoE + H_mid_pool) -> Pass 2 (W2 EB-MoE + serving-exact beta_fold) -> Gate 0.
        """
        enforce_bilinear_gauge_safety(
            self.cfg,
            activation=block.activation,
            swiglu_limit=block.swiglu_limit,
            allows_bilinear_gauge=self.constraints.allows_bilinear_gauge,
        )

        # Unpack gate/up/down weights from generalized QuantBlock
        if "gate" in block.linears and "up" in block.linears:
            w_gate = block.linears["gate"].weight.clone()
            w_up = block.linears["up"].weight.clone()
        elif "gate_up" in block.linears:
            w_gu = block.linears["gate_up"].weight
            half = w_gu.shape[-2] // 2
            w_gate = w_gu[:, :half, :].clone()
            w_up = w_gu[:, half:, :].clone()
        else:
            raise KeyError("SwiGLUMoEBlock requires ('gate', 'up') or 'gate_up' in block.linears")
        w_down = block.linears["down"].weight.clone()

        n_experts, i_full, h_dim = int(w_gate.shape[0]), int(w_gate.shape[1]), int(w_gate.shape[2])
        tp_eff = max(int(model_spec.tp_size), 1) if self.constraints.requires_tp_sharding else 1
        if i_full % tp_eff != 0:
            raise ValueError(f"i_full={i_full} not divisible by tp_size={tp_eff}")
        i_local = i_full // tp_eff

        # Optional bilinear D^+ gauge (only if explicitly enabled & passed safety guard)
        if self.cfg.bilinear_d_plus:
            for e in range(n_experts):
                sc_list = compute_swiglu_bilinear_scales(
                    w_up[e].float().tolist(),
                    w_down[e].float().tolist(),
                    swiglu_limit=block.swiglu_limit,
                    activation="swiglu",
                )
                wu_new, wd_new = apply_swiglu_bilinear_gauge(
                    w_up[e].float().tolist(),
                    w_down[e].float().tolist(),
                    sc_list,
                    swiglu_limit=block.swiglu_limit,
                    activation="swiglu",
                )
                w_up[e].copy_(torch.tensor(wu_new, dtype=w_up.dtype))
                w_down[e].copy_(torch.tensor(wd_new, dtype=w_down.dtype))

        x_cpu = bank.x_cpu
        n_all = int(x_cpu.shape[0])
        use_reld = (
            layer_plan.pass_reld_weights is not None
            and bank.pass_token_splits is not None
            and len(bank.pass_token_splits) == 2
        )
        half_n = int(bank.pass_token_splits[0]) if use_reld and bank.pass_token_splits else n_all
        w_c0, w_c1 = layer_plan.pass_reld_weights[:2] if use_reld and layer_plan.pass_reld_weights else (1.0, 1.0)

        # 1. Layer-pooled input Hessian H_pool_in
        h_pool_in = torch.zeros((h_dim, h_dim), device=device, dtype=torch.float32)
        pool_w_in = 0.0
        for s in range(0, n_all, chunk_size):
            xc = x_cpu[s : s + chunk_size].to(device=device, dtype=torch.float32)
            if use_reld:
                idx_c = torch.arange(s, s + xc.shape[0], device=device)
                cw = torch.where(idx_c < half_n, float(w_c0), float(w_c1))
                h_pool_in.addmm_(xc.t(), xc * cw[:, None])
                pool_w_in += float(cw.sum().item())
            else:
                h_pool_in.addmm_(xc.t(), xc)
                pool_w_in += float(xc.shape[0])
        h_pool_in.div_(max(pool_w_in, 1.0))
        h_pool_in = 0.5 * (h_pool_in + h_pool_in.t())

        # Index tokens per expert once on CPU
        if bank.route_ids is not None:
            flat_e = bank.route_ids.reshape(-1).to(torch.int64)
            top_k = int(bank.route_ids.shape[1])
            flat_tok = torch.arange(n_all, dtype=torch.int64).repeat_interleave(top_k)
            order = torch.argsort(flat_e, stable=True)
            sorted_e = flat_e[order]
            sorted_tok = flat_tok[order]
            bounds = torch.searchsorted(sorted_e, torch.arange(n_experts + 1, dtype=torch.int64))
            expert_tok_idx = [sorted_tok[int(bounds[e]) : int(bounds[e + 1])] for e in range(n_experts)]
        else:
            all_idx = torch.arange(n_all, dtype=torch.int64)
            expert_tok_idx = [all_idx for _ in range(n_experts)]

        # Deterministic 64-token layer-pooled X_probe for Gate 1 (covers cold experts with n_e == 0!)
        x_probe_g = x_cpu[: min(64, n_all)].to(device=device, dtype=torch.float32)

        # 2. Pre-pass Output-Fisher & Within-TP Free SwiGLU Perm BEFORE H_mid_pool
        perm_bs = (
            select_free_perm_block_size(i_local, self.constraints.allowed_free_perm_block_sizes)
            if self.cfg.free_swiglu_perm
            else None
        )
        resolved_sub_block_size: Optional[int] = None
        if perm_bs is not None:
            if self.cfg.free_swiglu_tp_perm_divisor is not None:
                div = int(self.cfg.free_swiglu_tp_perm_divisor)
                if div <= 0 or i_local % div != 0:
                    raise ValueError(
                        f"I_local={i_local} must be divisible by positive free_swiglu_tp_perm_divisor={div}"
                    )
                div_sub = i_local // div
                if (
                    self.cfg.free_swiglu_sub_block_size is not None
                    and int(self.cfg.free_swiglu_sub_block_size) != div_sub
                ):
                    raise ValueError(
                        f"Conflicting free_swiglu_sub_block_size={self.cfg.free_swiglu_sub_block_size} and "
                        f"free_swiglu_tp_perm_divisor={div} for I_local={i_local}"
                    )
                resolved_sub_block_size = div_sub
            elif self.cfg.free_swiglu_sub_block_size is not None:
                resolved_sub_block_size = int(self.cfg.free_swiglu_sub_block_size)
            else:
                resolved_sub_block_size = i_local
            layer_ctx.state["free_swiglu_perm_block_size"] = int(perm_bs)
            layer_ctx.state["free_swiglu_sub_block_size"] = int(resolved_sub_block_size)
            if self.cfg.free_swiglu_tp_perm_divisor is not None:
                layer_ctx.state["free_swiglu_tp_perm_divisor"] = int(self.cfg.free_swiglu_tp_perm_divisor)
        fisher_w13_list: List[Optional[torch.Tensor]] = [None] * n_experts
        gate1_max_err = 0.0
        gate1_tested = 0
        cold_tested = False

        for e in range(n_experts):
            wg_e = w_gate[e].to(device=device, dtype=torch.float32)
            wu_e = w_up[e].to(device=device, dtype=torch.float32)
            wd_e = w_down[e].to(device=device, dtype=torch.float32)
            w2_col_nsq = wd_e.pow(2).sum(dim=0)
            tok_e = expert_tok_idx[e]
            n_e = int(tok_e.numel())

            if n_e > 0:
                sub_tok = tok_e[: min(n_e, 2048)]
                xs = x_cpu.index_select(0, sub_tok).to(device=device, dtype=torch.float32)
                zg = xs @ wg_e.t()
                zu = xs @ wu_e.t()
                imp_g, imp_u, imp_m = compute_swiglu_output_fisher_gpu(
                    zg, zu, w2_col_nsq, activation=block.activation, swiglu_limit=block.swiglu_limit
                )
            else:
                imp_g = w2_col_nsq.clamp_min(1e-12)
                imp_u = w2_col_nsq.clamp_min(1e-12)
                imp_m = imp_g + imp_u

            if perm_bs is not None:
                imp_m_tp = imp_m.view(tp_eff, i_local)
                perm_tp = build_within_tp_free_swiglu_perm_gpu(
                    imp_m_tp,
                    block_size=perm_bs,
                    snake=self.cfg.free_swiglu_snake,
                    sub_block_size=self.cfg.free_swiglu_sub_block_size,
                    tp_perm_divisor=self.cfg.free_swiglu_tp_perm_divisor,
                )
                offsets = (torch.arange(tp_eff, device=device) * i_local).unsqueeze(1)
                perm_full = (perm_tp + offsets).reshape(i_full)

                wg_p = wg_e.index_select(0, perm_full)
                wu_p = wu_e.index_select(0, perm_full)
                wd_p = wd_e.index_select(1, perm_full)

                # Gate 1: check first 2 active experts + first cold expert (via layer-pooled X_probe!)
                should_check_g1 = (n_e > 0 and gate1_tested < 2) or (n_e == 0 and not cold_tested)
                if should_check_g1 and gate1_fn is not None:
                    x_chk = xs[: min(64, xs.shape[0])] if n_e > 0 else x_probe_g
                    err = float(
                        gate1_fn(
                            x_chk,
                            wg_e,
                            wu_e,
                            wd_e,
                            wg_p,
                            wu_p,
                            wd_p,
                            perm_tp=perm_tp,
                            block_size=perm_bs,
                            activation=block.activation,
                            swiglu_limit=block.swiglu_limit,
                        )
                    )
                    gate1_max_err = max(gate1_max_err, err)
                    if n_e > 0:
                        gate1_tested += 1
                    else:
                        cold_tested = True

                w_gate[e].copy_(wg_p.to(w_gate.dtype).cpu())
                w_up[e].copy_(wu_p.to(w_up.dtype).cpu())
                w_down[e].copy_(wd_p.to(w_down.dtype).cpu())
                imp_g = imp_g.index_select(0, perm_full)
                imp_u = imp_u.index_select(0, perm_full)

            if self.cfg.output_fisher and self.constraints.supports_row_fisher_weights:
                if n_e > 0:
                    imp_13 = torch.cat([imp_g, imp_u], dim=0)
                    rw = normalize_fisher_row_weights_gpu(
                        imp_13,
                        power=self.cfg.fisher_power,
                        min_weight=self.cfg.fisher_min_weight,
                        max_weight=self.cfg.fisher_max_weight,
                    )
                else:
                    rw = torch.ones((2 * i_full,), device=device, dtype=torch.float32)
                fisher_w13_list[e] = rw

        # 3. Pass 1: Batched W13 EB-MoE + Encoding + Canonical-Rank-Aligned H_mid_pool
        w13_rates = layer_plan.role_rates["w13"]
        w2_rates = layer_plan.role_rates["w2"]
        w13_encoded: List[Optional[EncodedMatrix]] = [None] * n_experts
        h_mid_all = torch.zeros((n_experts, tp_eff, i_local, i_local), device=device, dtype=torch.float32)
        h_mid_pool = torch.zeros((tp_eff, i_local, i_local), device=device, dtype=torch.float32)
        w_tot_mid_all = [0.0] * n_experts
        pool_w_mid = 0.0
        w1_nses: List[float] = []
        w1_hnses: List[float] = []

        # Group experts by w13 rate_id for GPU-resident batching
        by_r1: Dict[int, List[int]] = {}
        for e, rid in enumerate(w13_rates):
            by_r1.setdefault(int(rid), []).append(e)

        for rid, e_indices in by_r1.items():
            for b0 in range(0, len(e_indices), max(1, w13_batch_size)):
                batch_e = e_indices[b0 : b0 + w13_batch_size]
                w_batch: List[torch.Tensor] = []
                h_batch: List[torch.Tensor] = []
                rw_batch: List[torch.Tensor] = []
                for e in batch_e:
                    tok_e = expert_tok_idx[e]
                    n_e = int(tok_e.numel())
                    h_emp = torch.zeros((h_dim, h_dim), device=device, dtype=torch.float32)
                    w_tot = 0.0
                    for s in range(0, n_e, chunk_size):
                        idx_c = tok_e[s : s + chunk_size]
                        xc = x_cpu.index_select(0, idx_c).to(device=device, dtype=torch.float32)
                        if use_reld:
                            cw = torch.where(idx_c.to(device) < half_n, float(w_c0), float(w_c1))
                            h_emp.addmm_(xc.t(), xc * cw[:, None])
                            w_tot += float(cw.sum().item())
                        else:
                            h_emp.addmm_(xc.t(), xc)
                            w_tot += float(xc.shape[0])
                    h_eb = finalize_eb_hessian_gpu(
                        h_emp,
                        w_tot,
                        h_pool_in,
                        n0_prior=self.cfg.eb_n0_w1,
                        damp=self.cfg.damp_w1,
                        ledoit_wolf_eta=self.cfg.ledoit_wolf_eta,
                        max_damp=self.cfg.max_damp,
                    )
                    h_batch.append(h_eb)
                    w13_e = torch.cat(
                        [
                            w_gate[e].to(device=device, dtype=torch.float32),
                            w_up[e].to(device=device, dtype=torch.float32),
                        ],
                        dim=0,
                    ).contiguous()
                    w_batch.append(w13_e)
                    if fisher_w13_list[e] is not None:
                        rw_batch.append(fisher_w13_list[e])  # type: ignore[arg-type]

                prepped = (
                    self.protocol.prepare_hessian_batch(ctx, h_batch)
                    if self.constraints.supports_hessian_ldlq
                    else None
                )
                enc_batch = self.protocol.encode_matrix_batch(
                    ctx,
                    w_batch,
                    rid,
                    prepped,
                    row_weights=rw_batch if len(rw_batch) == len(batch_e) else None,
                    role="w13",
                    layer_ctx=layer_ctx,
                    options=self.protocol_options,
                )

                for e, w13_orig, h_eb, enc1 in zip(batch_e, w_batch, h_batch, enc_batch):
                    w13_encoded[e] = enc1
                    diff = w13_orig - enc1.w_hat
                    w1_nses.append(float((diff.pow(2).sum() / w13_orig.pow(2).sum().clamp_min(1e-12)).item()))
                    h_num = (diff @ h_eb * diff).sum()
                    h_den = (w13_orig @ h_eb * w13_orig).sum().clamp_min(1e-12)
                    w1_hnses.append(float((h_num / h_den).item()))

                    # Accumulate quantized intermediate H_mid_all[e, r] in canonical permuted coordinates
                    wg_h = enc1.w_hat[:i_full]
                    wu_h = enc1.w_hat[i_full:]
                    tok_e = expert_tok_idx[e]
                    n_e = int(tok_e.numel())
                    w_tot_m = 0.0
                    for s in range(0, n_e, chunk_size):
                        idx_c = tok_e[s : s + chunk_size]
                        xc = x_cpu.index_select(0, idx_c).to(device=device, dtype=torch.float32)
                        mid_q = gated_activation_forward(
                            xc @ wg_h.t(),
                            xc @ wu_h.t(),
                            activation=block.activation,
                            swiglu_limit=block.swiglu_limit,
                        )
                        if use_reld:
                            cw = torch.where(idx_c.to(device) < half_n, float(w_c0), float(w_c1))
                            w_tot_m += float(cw.sum().item())
                            for r in range(tp_eff):
                                mr = mid_q[:, r * i_local : (r + 1) * i_local]
                                h_mid_all[e, r].addmm_(mr.t(), mr * cw[:, None])
                        else:
                            w_tot_m += float(xc.shape[0])
                            for r in range(tp_eff):
                                mr = mid_q[:, r * i_local : (r + 1) * i_local]
                                h_mid_all[e, r].addmm_(mr.t(), mr)
                    if n_e > 0:
                        h_mid_pool.add_(h_mid_all[e])
                        pool_w_mid += w_tot_m
                    w_tot_mid_all[e] = w_tot_m

        if pool_w_mid > 0.0:
            h_mid_pool.div_(pool_w_mid)
        else:
            eye_loc = torch.eye(i_local, device=device, dtype=torch.float32)
            for r in range(tp_eff):
                h_mid_pool[r].copy_(eye_loc)

        # 4. Pass 2: Batched W2 EB-MoE + Encoding
        w2_encoded: List[List[Optional[EncodedMatrix]]] = [[None] * tp_eff for _ in range(n_experts)]
        w2_nses: List[float] = []
        w2_hnses: List[float] = []
        by_r2: Dict[int, List[Tuple[int, int]]] = {}
        for e, rid in enumerate(w2_rates):
            for r in range(tp_eff):
                by_r2.setdefault(int(rid), []).append((e, r))

        for rid, pairs in by_r2.items():
            for b0 in range(0, len(pairs), max(1, w2_batch_size)):
                batch_er = pairs[b0 : b0 + w2_batch_size]
                w_batch = []
                h_batch = []
                for e, r in batch_er:
                    s0, s1 = r * i_local, (r + 1) * i_local
                    w2_r = w_down[e, :, s0:s1].to(device=device, dtype=torch.float32).contiguous()
                    h_eb = finalize_eb_hessian_gpu(
                        h_mid_all[e, r],
                        w_tot_mid_all[e],
                        h_mid_pool[r],
                        n0_prior=self.cfg.eb_n0_w2,
                        damp=self.cfg.damp_w2,
                        ledoit_wolf_eta=self.cfg.effective_lw_eta_w2(),
                        max_damp=self.cfg.max_damp,
                    )
                    w_batch.append(w2_r)
                    h_batch.append(h_eb)
                prepped = (
                    self.protocol.prepare_hessian_batch(ctx, h_batch)
                    if self.constraints.supports_hessian_ldlq
                    else None
                )
                enc_batch = self.protocol.encode_matrix_batch(
                    ctx,
                    w_batch,
                    rid,
                    prepped,
                    row_weights=None,
                    role="w2",
                    layer_ctx=layer_ctx,
                    options=self.protocol_options,
                )
                for (e, r), w2_orig, h_eb, enc2 in zip(batch_er, w_batch, h_batch, enc_batch):
                    w2_encoded[e][r] = enc2
                    diff = w2_orig - enc2.w_hat
                    w2_nses.append(float((diff.pow(2).sum() / w2_orig.pow(2).sum().clamp_min(1e-12)).item()))
                    h_num = (diff @ h_eb * diff).sum()
                    h_den = (w2_orig @ h_eb * w2_orig).sum().clamp_min(1e-12)
                    w2_hnses.append(float((h_num / h_den).item()))

        # 5. Serving-Exact `beta_fold` via `protocol.simulate_serving_linear()` (FWHT128 -> MXFP8 bs=32 on BVT!)
        eff_act_dtype = (
            self.constraints.native_serving_act_dtype
            if self.cfg.beta_act_dtype == "auto"
            else self.cfg.beta_act_dtype
        )
        betas: List[float] = []
        clipped_count = 0
        active_beta_experts = 0
        b_lo, b_hi = float(self.cfg.beta_clip[0]), float(self.cfg.beta_clip[1])

        gate0_checked = 0
        for e in range(n_experts):
            enc1 = w13_encoded[e]
            if enc1 is None:
                raise RuntimeError(f"Missing encoded w13 payload for expert {e} on layer {block.layer_idx}")
            enc2_ranks = [x for x in w2_encoded[e] if x is not None]
            if len(enc2_ranks) != tp_eff:
                raise RuntimeError(
                    f"Incomplete encoded w2 TP shards for expert {e} on layer {block.layer_idx}: "
                    f"got {len(enc2_ranks)}, expected {tp_eff}"
                )

            # Gate-0 pre-beta spot-check on first 2 experts
            if gate0_fn is not None and e < 2:
                gate0_fn(self.protocol, ctx, enc1, layer_ctx=layer_ctx, options=self.protocol_options, tag=f"L{block.layer_idx}.e{e}.w13")
                gate0_fn(self.protocol, ctx, enc2_ranks[0], layer_ctx=layer_ctx, options=self.protocol_options, tag=f"L{block.layer_idx}.e{e}.w2_r0.pre_beta")
                gate0_checked += 2

            beta_e = 1.0
            tok_e = expert_tok_idx[e]
            if (
                self.cfg.beta_fold
                and self.constraints.supports_scalar_beta_fold
                and int(tok_e.numel()) >= int(self.cfg.beta_min_tokens)
            ):
                active_beta_experts += 1
                sub_tok = tok_e[: min(int(tok_e.numel()), 2048)]
                xs = x_cpu.index_select(0, sub_tok).to(device=device, dtype=torch.float32)
                wg_e = w_gate[e].to(device=device, dtype=torch.float32)
                wu_e = w_up[e].to(device=device, dtype=torch.float32)
                wd_e = w_down[e].to(device=device, dtype=torch.float32)
                y_ref = gated_activation_forward(
                    xs @ wg_e.t(), xs @ wu_e.t(), activation=block.activation, swiglu_limit=block.swiglu_limit
                ) @ wd_e.t()

                y13_hat = self.protocol.simulate_serving_linear(
                    ctx, xs, enc1, act_dtype=eff_act_dtype, options=self.protocol_options
                )
                mid_hat = gated_activation_forward(
                    y13_hat[:, :i_full],
                    y13_hat[:, i_full:],
                    activation=block.activation,
                    swiglu_limit=block.swiglu_limit,
                )
                y_hat = torch.zeros_like(y_ref)
                for r in range(tp_eff):
                    mr = mid_hat[:, r * i_local : (r + 1) * i_local]
                    y_hat.add_(
                        self.protocol.simulate_serving_linear(
                            ctx, mr, enc2_ranks[r], act_dtype=eff_act_dtype, options=self.protocol_options
                        )
                    )

                num = float((y_ref * y_hat).sum().item())
                den = float((y_hat * y_hat).sum().item())
                if den > 1e-12 and math.isfinite(num):
                    raw_beta = num / den
                    if raw_beta <= b_lo + 1e-6 or raw_beta >= b_hi - 1e-6:
                        clipped_count += 1
                    beta_e = max(b_lo, min(b_hi, raw_beta))
                    if abs(beta_e - 1.0) > 1e-4:
                        for r in range(tp_eff):
                            enc2_ranks[r] = self.protocol.apply_scalar_beta_fold(
                                enc2_ranks[r], beta_e, options=self.protocol_options
                            )
                            w2_encoded[e][r] = enc2_ranks[r]

            # Gate-0 post-beta spot-check on first 2 experts (proving FP16 scale update stays bit-exact!)
            if gate0_fn is not None and e < 2:
                gate0_fn(self.protocol, ctx, enc2_ranks[0], layer_ctx=layer_ctx, options=self.protocol_options, tag=f"L{block.layer_idx}.e{e}.w2_r0.post_beta")
                gate0_checked += 1

            betas.append(beta_e)

        # Aggregate direct_closed_frac if reported by protocol
        dcf_vals = [
            float(enc.diagnostics["direct_closed_frac"])
            for enc in w13_encoded
            if enc is not None and "direct_closed_frac" in enc.diagnostics
        ] + [
            float(enc.diagnostics["direct_closed_frac"])
            for row in w2_encoded
            for enc in row
            if enc is not None and "direct_closed_frac" in enc.diagnostics
        ]

        beta_mean = sum(betas) / max(len(betas), 1)
        beta_std = math.sqrt(sum((b - beta_mean) ** 2 for b in betas) / max(len(betas), 1))
        clipped_frac = clipped_count / float(max(active_beta_experts, 1))

        metrics: Dict[str, float] = {
            "mean_w1_nse": sum(w1_nses) / max(len(w1_nses), 1),
            "mean_w2_nse": sum(w2_nses) / max(len(w2_nses), 1),
            "mean_w1_hnse": sum(w1_hnses) / max(len(w1_hnses), 1),
            "mean_w2_hnse": sum(w2_hnses) / max(len(w2_hnses), 1),
            "mean_beta": beta_mean,
            "beta_std": beta_std,
            "clipped_beta_frac": clipped_frac,
            "gate1_max_rel_l2": gate1_max_err,
        }
        if dcf_vals:
            metrics["direct_closed_frac"] = sum(dcf_vals) / len(dcf_vals)

        flat_w2 = [enc for row in w2_encoded for enc in row if enc is not None]
        return LayerTransformResult(
            encoded_by_linear={
                "w13": [enc for enc in w13_encoded if enc is not None],
                "w2": flat_w2,
            },
            metrics=metrics,
            gate1_max_rel_l2=gate1_max_err,
            gate0_checked_pairs=gate0_checked,
        )
