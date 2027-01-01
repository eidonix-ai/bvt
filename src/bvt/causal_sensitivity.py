# SPDX-License-Identifier: Apache-2.0
"""Exact block-perturbation causal logit-KL layer sensitivity for BVT v4.2.

Replaces the broken `residual_rel_delta = ||Δh|| / ||h||` proxy (which inverted Prelude vs Coda
on deep/looped models like GLM-5.4, starving Coda L54-L77 which caused 67.4% of ΔNLL) with direct
block-perturbation causal logit-KL sensitivity:

  1. Partition MoE layers into contiguous blocks (e.g. 10 blocks across the MoE stack).
  2. Inject calibrated unit-relative MoE output noise `sigma = noise_rel * rms(y_moe)`
     (default `noise_rel = 0.133`, matching `R300` `17.5 dB` SNR) into all layers of block `b`.
  3. Measure exact `ΔKL(P_ref || P_perturbed)` over valid (unmasked) tokens, normalize by
     `n_layers_in_block * (noise_rel ** 2)` to obtain per-layer sensitivity density, and
     smoothly interpolate to per-layer `causal_sens[L]` mean-normalized to `1.0`.
  4. Summarize sensitivity shares across architectural stages (e.g., Prelude / Loop / Coda).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

DEFAULT_R300_NOISE_REL: float = 0.133  # 17.5 dB SNR: 10**(-17.5/20) ~= 0.13335, sigma^2 ~= 0.0177


def _hann_smooth_log(log_vals: Sequence[float], radius: int = 2) -> List[float]:
    n = len(log_vals)
    if n == 0 or radius <= 0:
        return [float(x) for x in log_vals]
    taps = [0.5 * (1.0 + math.cos(math.pi * k / (radius + 1))) for k in range(-radius, radius + 1)]
    out: List[float] = []
    for i in range(n):
        num = 0.0
        den = 0.0
        for dk, w in zip(range(-radius, radius + 1), taps):
            j = min(max(i + dk, 0), n - 1)
            num += w * float(log_vals[j])
            den += w
        out.append(num / den)
    return out


@dataclass(frozen=True)
class BlockCausalKLMeasurement:
    """Measured causal logit-KL sensitivity for one contiguous block of layers."""

    block_id: int
    layers: Tuple[int, ...]
    center_layer: float
    delta_kl: float
    per_layer_kl: float
    raw_sensitivity: float
    noise_rel: float
    stage: Optional[str] = None


@dataclass(frozen=True)
class StageSensitivitySummary:
    """Aggregated causal sensitivity statistics for an architectural stage (e.g. Prelude/Loop/Coda)."""

    stage: str
    layers: Tuple[int, ...]
    n_layers: int
    mean_sensitivity: float
    total_sensitivity: float
    sensitivity_share: float
    min_sensitivity: float
    max_sensitivity: float


@dataclass(frozen=True)
class BlockCausalKLResult:
    """Complete block-perturbation causal logit-KL sensitivity result."""

    noise_rel: float
    blocks: Tuple[BlockCausalKLMeasurement, ...]
    layer_sensitivity: Dict[int, float]
    stage_summary: Optional[Dict[str, StageSensitivitySummary]] = None


def partition_layer_blocks(layers: Sequence[int], n_blocks: int = 10) -> List[Tuple[int, ...]]:
    """Partition an ordered sequence of layer indices into `min(n_blocks, len(layers))` contiguous blocks."""
    ordered = [int(l) for l in layers]
    if not ordered:
        raise ValueError("layers must be non-empty")
    if n_blocks <= 0:
        raise ValueError(f"n_blocks must be positive, got {n_blocks}")
    k = min(int(n_blocks), len(ordered))
    base = len(ordered) // k
    rem = len(ordered) % k
    blocks: List[Tuple[int, ...]] = []
    pos = 0
    for b in range(k):
        sz = base + (1 if b < rem else 0)
        blocks.append(tuple(ordered[pos : pos + sz]))
        pos += sz
    return blocks


@torch.no_grad()
def add_calibrated_relative_noise(
    y_moe: torch.Tensor,
    *,
    noise_rel: float = DEFAULT_R300_NOISE_REL,
    per_token: bool = True,
    generator: Optional[torch.Generator] = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Inject calibrated Gaussian MoE output noise `sigma = noise_rel * rms(y_moe)`.

    Default `noise_rel = 0.133` matches `R300` (`17.5 dB` SNR, `sigma^2 ≈ 0.0177`).
    """
    if noise_rel < 0.0:
        raise ValueError(f"noise_rel must be non-negative, got {noise_rel}")
    if noise_rel == 0.0:
        return y_moe
    yf = y_moe.float()
    if per_token and yf.ndim >= 2:
        rms = yf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(eps)
    else:
        rms = yf.pow(2).mean().sqrt().clamp_min(eps)
    z = torch.randn(yf.shape, dtype=torch.float32, device=yf.device, generator=generator)
    return (yf + (float(noise_rel) * rms) * z).to(dtype=y_moe.dtype)


@torch.no_grad()
def compute_logit_kl(
    ref_logits: torch.Tensor,
    pert_logits: torch.Tensor,
    *,
    valid_mask: Optional[torch.Tensor] = None,
) -> float:
    """Compute exact `mean KL(P_ref || P_perturbed)` over valid tokens in FP32."""
    if ref_logits.shape != pert_logits.shape:
        raise ValueError(
            f"ref_logits shape {tuple(ref_logits.shape)} != pert_logits shape {tuple(pert_logits.shape)}"
        )
    if ref_logits.ndim < 1:
        raise ValueError("Logits must have at least 1 dimension (vocab axis)")
    log_p = F.log_softmax(ref_logits.float(), dim=-1)
    log_q = F.log_softmax(pert_logits.float(), dim=-1)
    p = log_p.exp()
    kl_tok = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
    if valid_mask is not None:
        m = valid_mask.to(device=kl_tok.device, dtype=torch.bool)
        if m.shape != kl_tok.shape:
            raise ValueError(f"valid_mask shape {tuple(m.shape)} != token shape {tuple(kl_tok.shape)}")
        denom = int(m.sum().item())
        if denom == 0:
            raise ValueError("valid_mask contains zero active tokens")
        return float(kl_tok[m].mean().item())
    return float(kl_tok.mean().item())


def interpolate_block_to_layer_sensitivity(
    block_layers: Sequence[Sequence[int]],
    block_sensitivities: Sequence[float],
    *,
    all_layers: Optional[Sequence[int]] = None,
    log_space: bool = True,
    smooth_radius: int = 0,
    eps: float = 1e-12,
) -> Dict[int, float]:
    """Smoothly interpolate per-block sensitivity density onto per-layer `causal_sens[L]` (mean = 1.0).

    Each block `b` is anchored at its mean layer index `center_b = mean(block_layers[b])`.
    Interior layers are linearly interpolated between adjacent block centers (in log-space by
    default so multiplicative sensitivity ratios remain smooth and strictly positive); boundary
    layers outside `[center_0, center_{-1}]` clamp cleanly to the nearest endpoint block.
    """
    n_blocks = len(block_layers)
    if n_blocks == 0 or len(block_sensitivities) != n_blocks:
        raise ValueError("block_layers and block_sensitivities must be non-empty and equal length")

    anchors: List[Tuple[float, float]] = []
    covered: List[int] = []
    for blk, val in zip(block_layers, block_sensitivities):
        blk_ids = [int(l) for l in blk]
        if not blk_ids:
            raise ValueError("Every layer block must be non-empty")
        v = float(val)
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"block sensitivity must be finite and non-negative, got {val}")
        center = sum(blk_ids) / float(len(blk_ids))
        anchors.append((center, max(v, eps)))
        covered.extend(blk_ids)

    anchors.sort(key=lambda t: t[0])
    # Merge identical centers if any
    xs: List[float] = []
    ys: List[float] = []
    for c, v in anchors:
        if xs and abs(c - xs[-1]) < 1e-12:
            ys[-1] = 0.5 * (ys[-1] + v)
        else:
            xs.append(c)
            ys.append(v)

    target_layers = sorted({int(l) for l in (all_layers if all_layers is not None else covered)})
    if not target_layers:
        raise ValueError("No target layers to interpolate")

    raw_vals: List[float] = []
    log_ys = [math.log(max(v, eps)) for v in ys]
    for lay in target_layers:
        x = float(lay)
        if len(xs) == 1 or x <= xs[0]:
            v = ys[0]
        elif x >= xs[-1]:
            v = ys[-1]
        else:
            # Find segment xs[k] <= x <= xs[k+1]
            hi = 1
            while hi < len(xs) - 1 and xs[hi] < x:
                hi += 1
            lo = hi - 1
            t = (x - xs[lo]) / max(xs[hi] - xs[lo], eps)
            if log_space:
                v = math.exp((1.0 - t) * log_ys[lo] + t * log_ys[hi])
            else:
                v = (1.0 - t) * ys[lo] + t * ys[hi]
        raw_vals.append(max(v, eps))

    if smooth_radius > 0 and len(raw_vals) > 1:
        lg = [math.log(max(v, eps)) for v in raw_vals]
        lg_sm = _hann_smooth_log(lg, radius=smooth_radius)
        raw_vals = [math.exp(z) for z in lg_sm]

    mean_v = sum(raw_vals) / float(len(raw_vals))
    denom = max(mean_v, eps)
    return {lay: v / denom for lay, v in zip(target_layers, raw_vals)}


def summarize_stage_sensitivity(
    layer_sensitivity: Mapping[int, float],
    stage_map: Mapping[str, Sequence[int]],
) -> Dict[str, StageSensitivitySummary]:
    """Summarize mean, total, min/max, and fractional sensitivity share per architectural stage."""
    if not stage_map:
        raise ValueError("stage_map must be non-empty")

    stage_vals: Dict[str, Tuple[Tuple[int, ...], List[float]]] = {}
    grand_total = 0.0
    for stage_name, stage_layers in stage_map.items():
        lids = tuple(int(l) for l in stage_layers)
        if not lids:
            raise ValueError(f"Stage {stage_name!r} has no layers")
        vals: List[float] = []
        for l in lids:
            if l not in layer_sensitivity:
                raise KeyError(f"Layer {l} from stage {stage_name!r} missing in layer_sensitivity")
            vals.append(float(layer_sensitivity[l]))
        tot = sum(vals)
        stage_vals[str(stage_name)] = (lids, vals)
        grand_total += tot

    denom = grand_total if grand_total > 0.0 else 1.0
    out: Dict[str, StageSensitivitySummary] = {}
    for stage_name, (lids, vals) in stage_vals.items():
        tot = sum(vals)
        out[stage_name] = StageSensitivitySummary(
            stage=stage_name,
            layers=lids,
            n_layers=len(lids),
            mean_sensitivity=tot / float(len(lids)),
            total_sensitivity=tot,
            sensitivity_share=tot / denom,
            min_sensitivity=min(vals),
            max_sensitivity=max(vals),
        )
    return out


def compute_block_causal_kl_sensitivity(
    layer_blocks: Sequence[Sequence[int]],
    *,
    measure_block_kl: Optional[Callable[[Sequence[int], float], float]] = None,
    block_delta_kls: Optional[Sequence[float]] = None,
    run_forward_with_noise: Optional[Callable[[Sequence[int], float], torch.Tensor]] = None,
    ref_logits: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
    noise_rel: float = DEFAULT_R300_NOISE_REL,
    all_layers: Optional[Sequence[int]] = None,
    stage_map: Optional[Mapping[str, Sequence[int]]] = None,
    log_space_interp: bool = True,
    smooth_radius: int = 0,
    eps: float = 1e-12,
) -> BlockCausalKLResult:
    """Measure exact block-perturbation causal logit-KL sensitivity and interpolate per-layer weights.

    Provide exactly one measurement source:
      - `block_delta_kls`: pre-measured `ΔKL(P_ref || P_perturbed)` for each block in `layer_blocks`.
      - `measure_block_kl(block_layers, noise_rel) -> float`: callback returning `ΔKL` for a block.
      - `run_forward_with_noise(block_layers, noise_rel) -> Tensor`: callback returning perturbed
        logits (and if `ref_logits` is omitted, called once with `((), 0.0)` for `P_ref`).

    Normalization per block:
      `raw_sensitivity[b] = ΔKL[b] / (len(block[b]) * (noise_rel ** 2))`
    followed by smooth interpolation to `causal_sens[L]` mean-normalized to `1.0`.
    """
    if not layer_blocks:
        raise ValueError("layer_blocks must be non-empty")
    if noise_rel <= 0.0 or not math.isfinite(noise_rel):
        raise ValueError(f"noise_rel must be finite and strictly positive, got {noise_rel}")

    sources = sum(x is not None for x in (measure_block_kl, block_delta_kls, run_forward_with_noise))
    if sources != 1:
        raise ValueError(
            "Provide exactly one of measure_block_kl, block_delta_kls, or run_forward_with_noise"
        )

    blocks_norm: List[Tuple[int, ...]] = []
    for blk in layer_blocks:
        t = tuple(int(l) for l in blk)
        if not t:
            raise ValueError("Every block in layer_blocks must be non-empty")
        blocks_norm.append(t)

    dkl_list: List[float] = []
    if block_delta_kls is not None:
        if len(block_delta_kls) != len(blocks_norm):
            raise ValueError(
                f"block_delta_kls length {len(block_delta_kls)} != len(layer_blocks) {len(blocks_norm)}"
            )
        dkl_list = [float(v) for v in block_delta_kls]
    elif measure_block_kl is not None:
        for blk in blocks_norm:
            dkl_list.append(float(measure_block_kl(blk, float(noise_rel))))
    else:
        assert run_forward_with_noise is not None
        ref = ref_logits if ref_logits is not None else run_forward_with_noise((), 0.0)
        for blk in blocks_norm:
            pert = run_forward_with_noise(blk, float(noise_rel))
            dkl_list.append(compute_logit_kl(ref, pert, valid_mask=valid_mask))

    layer_to_stage: Dict[int, str] = {}
    if stage_map is not None:
        for st_name, st_layers in stage_map.items():
            for l in st_layers:
                layer_to_stage[int(l)] = str(st_name)

    noise_var = float(noise_rel) ** 2
    measurements: List[BlockCausalKLMeasurement] = []
    raw_block_sens: List[float] = []
    for b_idx, (blk, dkl_raw) in enumerate(zip(blocks_norm, dkl_list)):
        if not math.isfinite(dkl_raw) or dkl_raw < 0.0:
            raise ValueError(f"Block {b_idx} ΔKL must be finite and non-negative, got {dkl_raw}")
        n_lay = len(blk)
        per_lay_kl = dkl_raw / float(n_lay)
        raw_s = dkl_raw / (float(n_lay) * noise_var)
        raw_block_sens.append(raw_s)
        stages_in_blk = {layer_to_stage[l] for l in blk if l in layer_to_stage}
        st_label = next(iter(stages_in_blk)) if len(stages_in_blk) == 1 else (
            "+".join(sorted(stages_in_blk)) if stages_in_blk else None
        )
        measurements.append(
            BlockCausalKLMeasurement(
                block_id=b_idx,
                layers=blk,
                center_layer=sum(blk) / float(n_lay),
                delta_kl=dkl_raw,
                per_layer_kl=per_lay_kl,
                raw_sensitivity=raw_s,
                noise_rel=float(noise_rel),
                stage=st_label,
            )
        )

    layer_sens = interpolate_block_to_layer_sensitivity(
        blocks_norm,
        raw_block_sens,
        all_layers=all_layers,
        log_space=log_space_interp,
        smooth_radius=smooth_radius,
        eps=eps,
    )
    stage_sum = summarize_stage_sensitivity(layer_sens, stage_map) if stage_map is not None else None
    return BlockCausalKLResult(
        noise_rel=float(noise_rel),
        blocks=tuple(measurements),
        layer_sensitivity=layer_sens,
        stage_summary=stage_sum,
    )


__all__ = [
    "BlockCausalKLMeasurement",
    "BlockCausalKLResult",
    "DEFAULT_R300_NOISE_REL",
    "StageSensitivitySummary",
    "add_calibrated_relative_noise",
    "compute_block_causal_kl_sensitivity",
    "compute_logit_kl",
    "interpolate_block_to_layer_sensitivity",
    "partition_layer_blocks",
    "summarize_stage_sensitivity",
]
