# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic causal logit-KL layer sensitivity for BVT v4.2.

Provides two complementary causal sensitivity estimators that replace the broken
`residual_rel_delta = ||Δh|| / ||h||` proxy and hardcoded depth curves:

1. **1-Pass Weight-Space Row-Scaled Backward-Fisher (Recommended Default):**
   Uses an exact zero-mean, exact-Fisher-covariance Rademacher-sqrt(p) logit gradient
   vector `v_t = sqrt(p_t) * xi_t - p_t * <sqrt(p_t), xi_t>` (`xi_t ~ Uniform({-1, +1}^V)`,
   `E[v_t v_t^T] = diag(p_t) - p_t p_t^T = F(z_t)`) in a SINGLE forward+backward pass
   with all model parameters frozen (`requires_grad=False`, 0 bytes of weight gradients,
   compatible with `use_reentrant=False` activation checkpointing).

   For every target linear projection `y = W x` (`W in R^{N x K}`) in layer `L`,
   accumulates the exact 1st-order Taylor weight-quantization logit-KL sensitivity per token:
     `f_t(M) = 0.5 * (sum_{i=1}^N g_{out,t,i}^2 * row_ms_i) * ||x_{in,t}||_2^2`
   where `row_ms_i = ||W_{i,:}||_2^2 / K` matches row-scaled quantization error variance
   `E[(ΔW x)_i^2] = sigma_code^2(R) * row_ms_i * ||x||_2^2`.

   By default (`agg="token_median"`), projections are aggregated via the per-active-token
   median `median_t(f_t(M)) * (N_active / |T|)` (gating on causal gradient activity so
   trailing pad tokens with `g_w == 0` are excluded uniformly across dense and routed MoE
   layers while attended prompt KV-cache tokens under assistant masks are preserved; aligned
   dense loop cycles `C0 + C1` sum per token before taking the median, while unaligned 1D
   routed MoE cycles aggregate additively per cycle). This eliminates `< 1-5%` KV-cache
   attention Jacobian outlier spikes (`max / p50` up to `10^5x`) that can invert arithmetic
   `agg="mean"` at longer context lengths (`T >= 512`) or on chat/multi-turn calibration
   packs. Arithmetic streaming mean (`agg="mean"`) remains available for backwards-compatible
   ablations.

   Why weight-space instead of output-space isotropic noise?
   - Output-space isotropic noise assumes identical relative output error `y_nse` across
     all layers, missing `10x+` layer-to-layer weight-to-output conditioning / cancellation
     variation (`y_nse / w_nse`) and inverting sensitivity against real weight quantization.
   - Weight-space Backward-Fisher automatically captures downstream Jacobian propagation
     (all norms, residual scaling, attention, loop gates, logit softcapping, `lm_head`),
     SwiGLU Jacobians (`W1` + `W2`), multi-cycle loop execution (`C0 + C1` summed naturally
     when physical layers execute multiple times), and exact weight-to-output cancellation,
     with zero weight encoding and zero hardcoded U/J curves.
   - Also supports optional Cholesky-LDLQ coding-gain refinement (`compute_ldlq_coding_gain`)
     and exact local quantized inner-product verification (`accumulate_output_delta_fisher`:
     `0.5 * E[<g_y, Δy_L>^2]`).

2. **Block-Perturbation Forward Causal Logit-KL (`compute_block_causal_kl_sensitivity`):**
   Retained for direct multi-pass block-level causal KL verification and stage attribution.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .jackson_allocator import hann_smooth_log as _hann_smooth_log
from .turbo_codec import RATE_N01_MSE as _RATE_N01_MSE

DEFAULT_R300_NOISE_REL: float = 0.133  # 17.5 dB SNR: 10**(-17.5/20) ~= 0.13335, sigma^2 ~= 0.0177
DEFAULT_R300_CODE_MSE: float = float(_RATE_N01_MSE[5])  # BVT v4.1/v4.2 L=16 R300 N(0,1) MSE (~17.51 dB SNR)
VALID_BACKWARD_FISHER_AGGS: Tuple[str, ...] = ("token_median", "mean")
_F32_MAX: float = float(torch.finfo(torch.float32).max)


def validate_backward_fisher_agg(agg: str, *, param_name: str = "agg") -> str:
    """Validate and normalize Backward-Fisher aggregation mode (`'token_median'` or `'mean'`)."""
    if not isinstance(agg, str):
        raise ValueError(
            f"Unsupported {param_name}={agg!r} "
            f"(valid: {', '.join(repr(a) for a in VALID_BACKWARD_FISHER_AGGS)})"
        )
    agg_l = agg.strip().lower()
    if agg_l not in VALID_BACKWARD_FISHER_AGGS:
        raise ValueError(
            f"Unsupported {param_name}={agg!r} "
            f"(valid: {', '.join(repr(a) for a in VALID_BACKWARD_FISHER_AGGS)})"
        )
    return agg_l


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


@dataclass(frozen=True)
class BackwardFisherLayerMeasurement:
    """Measured 1-pass Weight-Space Backward-Fisher sensitivity for one physical layer.

    Under `agg="token_median"`, `raw_fisher` is the sum of per-matrix typical-token medians
    (so `predicted_r300_kl` estimates typical-token median KL rather than expected mean-token KL,
    while `normalized_sensitivity` remains scale-invariant), `mean_to_median_ratio` is
    `(sum_m mean_m) / (sum_m median_m)`, and `p99_to_median_ratio` is
    `(sum_m p99_m) / (sum_m median_m)`.
    """

    layer_idx: int
    raw_fisher: float
    predicted_r300_kl: float
    normalized_sensitivity: float
    matrix_fisher: Dict[str, float]
    n_executions: int
    stage: Optional[str] = None
    mean_to_median_ratio: Optional[float] = None
    p99_to_median_ratio: Optional[float] = None


@dataclass(frozen=True)
class BackwardFisherResult:
    """Complete 1-pass Weight-Space Backward-Fisher causal sensitivity result."""

    mode: str
    n_tokens: int
    n_draws: int
    reference_code_mse: float
    layers: Tuple[BackwardFisherLayerMeasurement, ...]
    layer_sensitivity: Dict[int, float]
    raw_layer_fisher: Dict[int, float]
    predicted_r300_kl: Dict[int, float]
    stage_summary: Optional[Dict[str, StageSensitivitySummary]] = None
    agg: str = "token_median"

    def to_sensitivity_json(self) -> Dict[str, Any]:
        """Serialize to `LoadedSensitivityJsonProfile`-compatible JSON dictionary."""
        out_layers: Dict[str, Any] = {}
        for m in self.layers:
            entry: Dict[str, Any] = {
                "weight": float(m.normalized_sensitivity),
                "raw_fisher": float(m.raw_fisher),
                "predicted_r300_kl": float(m.predicted_r300_kl),
                "n_executions": int(m.n_executions),
                "stage": m.stage,
                "matrix_fisher": {k: float(v) for k, v in m.matrix_fisher.items()},
            }
            if m.mean_to_median_ratio is not None:
                entry["mean_to_median_ratio"] = float(m.mean_to_median_ratio)
            if m.p99_to_median_ratio is not None:
                entry["p99_to_median_ratio"] = float(m.p99_to_median_ratio)
            out_layers[str(m.layer_idx)] = entry
        stages_d = None
        if self.stage_summary is not None:
            stages_d = {
                name: {
                    "layers": list(s.layers),
                    "n_layers": int(s.n_layers),
                    "mean_sensitivity": float(s.mean_sensitivity),
                    "total_sensitivity": float(s.total_sensitivity),
                    "sensitivity_share": float(s.sensitivity_share),
                    "min_sensitivity": float(s.min_sensitivity),
                    "max_sensitivity": float(s.max_sensitivity),
                }
                for name, s in self.stage_summary.items()
            }
        return {
            "method": "backward_fisher_weight_space_v42",
            "mode": self.mode,
            "agg": self.agg,
            "n_tokens": int(self.n_tokens),
            "n_draws": int(self.n_draws),
            "reference_code_mse": float(self.reference_code_mse),
            "layers": out_layers,
            "stage_summary": stages_d,
        }


# ---------------------------------------------------------------------------
# 1. Exact 1-Pass Backward-Fisher Primitives (Rademacher-sqrt(p) + Weight-Space)
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_rademacher_fisher_grad(
    logits: torch.Tensor,
    *,
    valid_mask: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample an exact zero-mean, exact-Fisher-covariance logit gradient vector `v`.

    Given teacher logits `z` with `p = softmax(z)` (computed in FP32), draws i.i.d.
    Rademacher signs `xi in {-1, +1}^V` and returns:
        `v = sqrt(p) * xi - p * <sqrt(p), xi>`

    Properties (exact for any categorical distribution `p`):
      - `sum(v, dim=-1) == 0` (exact softmax shift invariance),
      - `E[v] == 0`,
      - `E[v v^T] == diag(p) - p p^T == F(z)` (exact softmax Fisher information matrix),
      - Eliminates the rare-event variance spikes of 1-draw categorical sampling (`e_c - p`)
        on confident tokens (`p_top1 -> 1`), cutting 1-pass variance by `100x-10000x`.
    """
    if logits.ndim < 1:
        raise ValueError("logits must have at least 1 dimension (vocab axis)")
    probs = F.softmax(logits.detach().float(), dim=-1)
    sp = probs.sqrt()
    # Keep Rademacher signs in int8 ({-1, +1}) and update sp/probs in-place to cut peak [B, T, V] VRAM
    xi = torch.randint(0, 2, probs.shape, device=probs.device, generator=generator, dtype=torch.int8)
    xi.mul_(2).sub_(1)
    sp.mul_(xi)
    probs.mul_(sp.sum(dim=-1, keepdim=True))
    sp.sub_(probs)
    v = sp
    if valid_mask is not None:
        m = valid_mask.to(device=v.device, dtype=torch.bool)
        if m.shape != v.shape[:-1]:
            raise ValueError(f"valid_mask shape {tuple(m.shape)} != token shape {tuple(v.shape[:-1])}")
        v.mul_(m.unsqueeze(-1))
    return v


def fisher_pseudo_loss(
    logits: torch.Tensor,
    *,
    valid_mask: Optional[torch.Tensor] = None,
    mode: str = "rademacher_sqrt_p",
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, int]:
    """Construct the exact 1-pass teacher-distribution Fisher scalar loss (zero label leakage).

    Backpropagating the returned scalar produces `g_{y_L} = dS/dy_L` whose outer product
    satisfies `E[g_{y_L} g_{y_L}^T] = sum_{t in valid} J_{z_t, y_L}^T F(z_t) J_{z_t, y_L}`.

    Supported modes:
      - `"rademacher_sqrt_p"` (default, recommended): low-variance exact Fisher via
        :func:`sample_rademacher_fisher_grad` (`(logits.float() * v).sum()`).
      - `"categorical"`: teacher-sampled categorical draw `c_t ~ Categorical(p_t)` detached
        (`sum_{t in valid} log_softmax(logits)[t, c_t]`).
    """
    if logits.ndim < 1:
        raise ValueError("logits must have at least 1 dimension (vocab axis)")
    tok_shape = logits.shape[:-1]
    if valid_mask is not None:
        m = valid_mask.to(device=logits.device, dtype=torch.bool)
        if m.shape != tok_shape:
            raise ValueError(f"valid_mask shape {tuple(m.shape)} != token shape {tuple(tok_shape)}")
        n_valid = int(m.sum().item())
    else:
        m = None
        n_valid = math.prod(int(d) for d in tok_shape) if tok_shape else 1
    if n_valid == 0:
        raise ValueError("fisher_pseudo_loss received zero active tokens")

    mode_l = mode.strip().lower()
    if mode_l == "rademacher_sqrt_p":
        v = sample_rademacher_fisher_grad(logits, valid_mask=m, generator=generator)
        # Mask out -inf vocab entries (where v == 0) before multiplying so (-inf) * 0 never yields NaN
        z_f = logits.float()
        z_safe = torch.where(v != 0.0, z_f, torch.zeros((), device=z_f.device, dtype=z_f.dtype))
        loss = (z_safe * v).sum()
        return loss, n_valid
    if mode_l == "categorical":
        with torch.no_grad():
            probs = F.softmax(logits.detach().float(), dim=-1)
            c_samp = torch.multinomial(
                probs.reshape(-1, probs.shape[-1]), num_samples=1, generator=generator
            ).reshape(tok_shape)
        log_p = F.log_softmax(logits.float(), dim=-1)
        picked = log_p.gather(-1, c_samp.unsqueeze(-1)).squeeze(-1)
        if m is not None:
            picked = torch.where(m, picked, torch.zeros((), device=picked.device, dtype=picked.dtype))
        return picked.sum(), n_valid
    raise ValueError(f"Unsupported fisher_pseudo_loss mode={mode!r} (valid: 'rademacher_sqrt_p', 'categorical')")


@torch.no_grad()
def accumulate_linear_weight_fisher(
    x_in: torch.Tensor,
    grad_out: torch.Tensor,
    weight_row_ms: torch.Tensor,
    *,
    valid_mask: Optional[torch.Tensor] = None,
) -> float:
    """Compute exact 1st-order Weight-Space Row-Scaled Backward-Fisher sum for `y = W x`.

    Computes (summed over all active tokens; caller divides by total active token count):
        `0.5 * sum_{s in valid} (sum_{i=1}^N grad_out[s, i]^2 * weight_row_ms[i]) * ||x_in[s]||_2^2`

    where `weight_row_ms[i] = ||W[i, :]||_2^2 / K` is the mean squared weight of output row `i`.
    Under row-scaled weight quantization with normalized code MSE `sigma_code^2(R)`, multiplying
    the per-token average by `sigma_code^2(R)` directly estimates `ΔKL(P_ref || P_quant)` in nats
    without materializing any `[N, K]` weight-gradient matrix.
    """
    xf = x_in.detach().float()
    gf = grad_out.detach().float()
    rv = weight_row_ms.detach().to(device=gf.device, dtype=torch.float32)
    if rv.ndim != 1 or rv.shape[0] != gf.shape[-1]:
        raise ValueError(
            f"weight_row_ms shape {tuple(rv.shape)} must be 1D matching grad_out.shape[-1]={gf.shape[-1]}"
        )
    if xf.shape[:-1] != gf.shape[:-1]:
        raise ValueError(
            f"x_in token shape {tuple(xf.shape[:-1])} != grad_out token shape {tuple(gf.shape[:-1])}"
        )
    x_n2 = xf.pow(2).sum(dim=-1)
    g_w = (gf.pow(2) * rv).sum(dim=-1)
    term = g_w * x_n2
    if valid_mask is not None:
        m = valid_mask.to(device=term.device, dtype=torch.bool)
        if m.shape != term.shape:
            raise ValueError(f"valid_mask shape {tuple(m.shape)} != token shape {tuple(term.shape)}")
        term = term * m.float()
    return 0.5 * float(term.sum().item())


@torch.no_grad()
def accumulate_output_delta_fisher(
    grad_out: torch.Tensor,
    delta_y: torch.Tensor,
    *,
    valid_mask: Optional[torch.Tensor] = None,
) -> float:
    """Compute exact 1st-order Taylor KL inner product `0.5 * sum_s <grad_out_s, delta_y_s>^2`.

    Used when a local quantized perturbation `delta_y = y_quant - y_clean` is available on a
    layer (zero extra full-model forward passes). Caller divides by total active token count.
    """
    gf = grad_out.detach().float()
    dy = delta_y.detach().to(device=gf.device, dtype=torch.float32)
    if gf.shape != dy.shape:
        raise ValueError(f"grad_out shape {tuple(gf.shape)} != delta_y shape {tuple(dy.shape)}")
    dot2 = (gf * dy).sum(dim=-1).pow(2)
    if valid_mask is not None:
        m = valid_mask.to(device=dot2.device, dtype=torch.bool)
        if m.shape != dot2.shape:
            raise ValueError(f"valid_mask shape {tuple(m.shape)} != token shape {tuple(dot2.shape)}")
        dot2 = dot2 * m.float()
    return 0.5 * float(dot2.sum().item())


@torch.no_grad()
def compute_ldlq_coding_gain(
    hessian_rot: torch.Tensor,
    *,
    damp: float = 0.05,
    eps: float = 1e-12,
) -> float:
    """Compute exact Cholesky-LDLQ coding-gain factor `alpha_ldlq in (0, 1]` for a Hessian `H`.

    For damped rotated Hessian `H_d = H + damp * mean(diag(H)) * I = L L^T`:
        `alpha_ldlq = sum_j L_{jj}^2 / trace(H_d)`

    - Isotropic/well-conditioned `H = c * I` -> `alpha_ldlq = 1.0`.
    - Low-rank / correlated `H` -> `alpha_ldlq << 1.0`, quantifying the fraction of unweighted
      MSE remaining after Hessian-weighted Cholesky-LDLQ feedback.
    """
    if hessian_rot.ndim != 2 or hessian_rot.shape[0] != hessian_rot.shape[1]:
        raise ValueError(f"hessian_rot must be square 2D, got shape {tuple(hessian_rot.shape)}")
    if damp < 0.0 or not math.isfinite(damp):
        raise ValueError(f"damp must be finite and non-negative, got {damp}")
    h = hessian_rot.detach().to(dtype=torch.float64)
    k = h.shape[0]
    if k == 0:
        raise ValueError("hessian_rot must be non-empty")
    if not bool(torch.isfinite(h).all()):
        raise ValueError("hessian_rot must contain only finite values")
    h = 0.5 * (h + h.T)
    tr_raw = float(torch.diagonal(h).sum().item())
    if not math.isfinite(tr_raw) or tr_raw <= 0.0:
        raise ValueError(f"hessian_rot must have finite positive trace, got {tr_raw}")
    # Scale-invariant FP64 trace normalization before damping (exact even at 1e-18 * H)
    mean_d = tr_raw / float(k)
    h_unit = h / mean_d
    eye = torch.eye(k, device=h.device, dtype=torch.float64)
    h_d = h_unit + float(damp) * eye
    chol: Optional[torch.Tensor] = None
    for jitter in (0.0, 1e-6, 1e-4, 1e-2, 1e-1, 1.0):
        cand = h_d if jitter == 0.0 else (h_d + jitter * eye)
        l_cand, info = torch.linalg.cholesky_ex(cand)
        if int(info.item()) == 0 and bool(torch.isfinite(l_cand).all()):
            chol = l_cand
            h_d = cand
            break
    if chol is None:
        return 1.0
    tr_d = max(float(torch.diagonal(h_d).sum().item()), eps)
    d2_sum = float(torch.diagonal(chol).pow(2).sum().item())
    return max(min(d2_sum / tr_d, 1.0), eps)


def _concat_and_clear_chunks(chunks: List[torch.Tensor]) -> np.ndarray:
    """Concatenate a list of 1D CPU tensors into a 1D NumPy array and immediately free `chunks`."""
    if not chunks:
        return np.empty((0,), dtype=np.float32)
    try:
        if len(chunks) == 1:
            return chunks[0].numpy()
        if any(c.dtype == torch.float64 for c in chunks):
            cat = torch.cat([c.to(dtype=torch.float64) for c in chunks], dim=0)
        else:
            cat = torch.cat(chunks, dim=0)
        return cat.numpy()
    finally:
        chunks.clear()


class BackwardFisherHookManager:
    """Context manager attaching zero-weight-grad Weight-Space Backward-Fisher hooks to target `nn.Linear`s.

    Works identically with standard forward/backward AND `torch.utils.checkpoint.checkpoint(...,
    use_reentrant=False)` (attaching tensor backward hooks ONLY when `out.requires_grad` is True,
    so each executed layer contributes exactly once per pass, and looped layers that execute
    multiple cycles naturally accumulate across `C0 + C1`).

    Aggregation modes:
      - `agg="token_median"` (default): transfers compact per-token scalars
        `f_t = 0.5 * g_w[t] * ||x_t||_2^2` to CPU once per hook (`0 B` extra VRAM, `< 28 MB`
        CPU RAM for 416 matrices x 16K tokens), gates on causal gradient activity (`f_t > 0`)
        so trailing pad tokens are excluded uniformly across dense and routed MoE projections
        while attended prompt KV-cache tokens are preserved, sums aligned dense `[B, T]` loop
        cycles (`C0 + C1`) in FP64 per token before masking, and keeps unaligned 1D routed MoE
        cycles separate for additive per-cycle median aggregation.
      - `agg="mean"`: `O(1)` streaming FP64 sum per projection (legacy arithmetic mean for ablations).

    Note:
      When using `BackwardFisherHookManager` directly across multiple `backward()` steps under
      `agg="token_median"`, call :meth:`commit_step` after each `backward()` so distinct
      microbatches are not merged as multi-cycle loop executions.
    """

    def __init__(
        self,
        layer_modules: Mapping[int, Mapping[str, nn.Linear]],
        *,
        freeze_model: Optional[nn.Module] = None,
        agg: str = "token_median",
    ) -> None:
        if not layer_modules:
            raise ValueError("layer_modules must be non-empty")
        self.agg: str = validate_backward_fisher_agg(agg)
        self.layer_modules: Dict[int, Dict[str, nn.Linear]] = {
            int(lay): {str(name): mod for name, mod in mods.items()}
            for lay, mods in layer_modules.items()
        }
        for lay, mods in self.layer_modules.items():
            if not mods:
                raise ValueError(f"Layer {lay} has no target linear modules")
            for name, mod in mods.items():
                if not hasattr(mod, "weight") or mod.weight is None or mod.weight.ndim != 2:
                    raise ValueError(f"Layer {lay} module {name!r} must have a 2D weight tensor")
        self._freeze_model = freeze_model
        self._saved_req_grad: List[Tuple[nn.Parameter, bool]] = []
        self._handles: List[Any] = []
        self._row_ms: Dict[Tuple[int, str], torch.Tensor] = {}
        self.matrix_sums: Dict[int, Dict[str, float]] = {
            lay: {name: 0.0 for name in mods} for lay, mods in self.layer_modules.items()
        }
        if self.agg == "token_median":
            self._cycle_token_chunks: Dict[int, Dict[str, List[List[torch.Tensor]]]] = {
                lay: {name: [] for name in mods} for lay, mods in self.layer_modules.items()
            }
            self._step_records: Dict[int, Dict[str, List[torch.Tensor]]] = {
                lay: {name: [] for name in mods} for lay, mods in self.layer_modules.items()
            }
        else:
            self._cycle_token_chunks = {}
            self._step_records = {}
        self.matrix_exec_counts: Dict[int, Dict[str, int]] = {
            lay: {name: 0 for name in mods} for lay, mods in self.layer_modules.items()
        }
        self._step_mat_counts: Dict[int, Dict[str, int]] = {
            lay: {name: 0 for name in mods} for lay, mods in self.layer_modules.items()
        }
        self._committed_layer_execs: Dict[int, int] = {lay: 0 for lay in self.layer_modules}
        self.layer_exec_counts: Dict[int, int] = {lay: 0 for lay in self.layer_modules}

    def _clear_pending_step(self) -> None:
        for m_counts in self._step_mat_counts.values():
            for mname in m_counts:
                m_counts[mname] = 0
        for lay, committed in self._committed_layer_execs.items():
            self.layer_exec_counts[lay] = committed
        if self.agg == "token_median":
            for m_vecs in self._step_records.values():
                for vecs in m_vecs.values():
                    vecs.clear()

    def _append_cycle_chunk(
        self, lay: int, mname: str, cycle_idx: int, chunk: torch.Tensor
    ) -> None:
        if chunk.numel() == 0:
            return
        buckets = self._cycle_token_chunks[lay][mname]
        while len(buckets) <= cycle_idx:
            buckets.append([])
        buckets[cycle_idx].append(chunk)

    def commit_step(self) -> None:
        """Commit per-step execution counts and flush per-token median buffers.

        Must be called after every `backward()` step when running multiple microbatches
        under `agg="token_median"`. Aligned multi-dimensional dense loop cycles (`ndim >= 2`
        with identical `(B, T)` shape) are summed per token in FP64 before masking to active
        tokens (`f_t > 0`); unaligned 1D routed MoE slices (`[N_routed]`) are never summed by
        shape coincidence and are instead stored per forward cycle index for additive combining.
        """
        for lay, m_counts in self._step_mat_counts.items():
            step_max = max(m_counts.values(), default=0)
            self._committed_layer_execs[lay] += step_max
            self.layer_exec_counts[lay] = self._committed_layer_execs[lay]
            for mname in m_counts:
                m_counts[mname] = 0
        if self.agg == "token_median":
            for lay, m_vecs in self._step_records.items():
                for mname, vecs in m_vecs.items():
                    if not vecs:
                        continue
                    try:
                        if len(vecs) == 1:
                            v0 = vecs[0].reshape(-1)
                            self._append_cycle_chunk(lay, mname, 0, v0[v0 > 0.0])
                        elif all(
                            v.ndim >= 2 and v.shape == vecs[0].shape for v in vecs
                        ):
                            # Aligned dense token grid executed across multiple loop cycles (C0 + C1):
                            # sum per token in FP64 before active masking to prevent FP32 overflow
                            # and preserve exact token alignment if one cycle has zero gradient.
                            acc = vecs[0].to(dtype=torch.float64)
                            for v in vecs[1:]:
                                acc.add_(v.to(dtype=torch.float64))
                            if not bool(torch.isfinite(acc).all()):
                                raise ValueError(
                                    f"Non-finite Backward-Fisher loop sum on layer {lay} ({mname})"
                                )
                            active = acc[acc > 0.0]
                            if active.numel() > 0:
                                if float(active.max().item()) <= _F32_MAX:
                                    active = active.to(dtype=torch.float32)
                                self._append_cycle_chunk(lay, mname, 0, active)
                        else:
                            # Unaligned 1D routed MoE slices (or mixed shapes): reverse backward hook
                            # order back to forward cycle order (c = 0..C-1) and keep cycles separate.
                            for c_idx, v in enumerate(reversed(vecs)):
                                vf = v.reshape(-1)
                                self._append_cycle_chunk(lay, mname, c_idx, vf[vf > 0.0])
                    finally:
                        vecs.clear()

    def get_matrix_token_samples(
        self, layer_idx: int, matrix_name: str, *, cycle: Optional[int] = None
    ) -> torch.Tensor:
        """Return committed 1D CPU per-active-token Fisher samples for `(layer_idx, matrix_name)`.

        Only includes samples flushed via :meth:`commit_step` (or context exit). Returns an
        empty FP32 tensor when `agg="mean"` or when no active samples were recorded.
        Pass `cycle=c` to inspect a specific forward loop cycle bucket for routed MoE layers.
        """
        if self.agg != "token_median":
            return torch.empty((0,), dtype=torch.float32)
        buckets = self._cycle_token_chunks[int(layer_idx)][str(matrix_name)]
        if cycle is not None:
            if cycle < 0 or cycle >= len(buckets):
                return torch.empty((0,), dtype=torch.float32)
            chunks = buckets[cycle]
        else:
            chunks = [c for b in buckets for c in b]
        if not chunks:
            return torch.empty((0,), dtype=torch.float32)
        if len(chunks) == 1:
            return chunks[0]
        if any(c.dtype == torch.float64 for c in chunks):
            return torch.cat([c.to(dtype=torch.float64) for c in chunks], dim=0)
        return torch.cat(chunks, dim=0)

    def _pop_matrix_cycle_arrays(self, layer_idx: int, matrix_name: str) -> List[np.ndarray]:
        """Pop and free all per-cycle sample chunks for `(layer_idx, matrix_name)` as 1D NumPy arrays."""
        if self.agg != "token_median":
            return []
        buckets = self._cycle_token_chunks[int(layer_idx)][str(matrix_name)]
        arrays = [_concat_and_clear_chunks(b) for b in buckets if b]
        buckets.clear()
        return [a for a in arrays if a.size > 0]

    def __enter__(self) -> "BackwardFisherHookManager":
        if self._freeze_model is not None:
            self._saved_req_grad = [(p, bool(p.requires_grad)) for p in self._freeze_model.parameters()]
            for p, _ in self._saved_req_grad:
                p.requires_grad_(False)

        for l_idx, mods in self.layer_modules.items():
            for name, mod in mods.items():
                w = mod.weight.detach()
                # Mean squared weight per output row: ||W_{i,:}||_2^2 / K (tiny 1D FP32 vector)
                row_ms = w.float().pow(2).mean(dim=-1)
                self._row_ms[(l_idx, name)] = row_ms

                def _make_hook(lay: int, mname: str, rvec: torch.Tensor):
                    def _fh(module: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                        if not isinstance(out, torch.Tensor) or not out.requires_grad:
                            return
                        # Reduce immediately to scalar [B, T] (or [N_routed]) squared norm so full
                        # [B, T, K] activation tensors are never retained in VRAM during backward!
                        x_n2 = inp[0].detach().float().pow(2).sum(dim=-1)

                        def _gh(grad_out: torch.Tensor) -> None:
                            self.matrix_exec_counts[lay][mname] += 1
                            self._step_mat_counts[lay][mname] += 1
                            self.layer_exec_counts[lay] = self._committed_layer_execs[lay] + max(
                                self._step_mat_counts[lay].values()
                            )
                            gf = grad_out.detach().float()
                            if x_n2.shape != gf.shape[:-1]:
                                raise ValueError(
                                    f"Layer {lay} ({mname}) x_n2 shape {tuple(x_n2.shape)} != "
                                    f"grad_out token shape {tuple(gf.shape[:-1])}"
                                )
                            rv = rvec.to(device=gf.device, dtype=torch.float32)
                            g_w = (gf.pow(2) * rv).sum(dim=-1)
                            x_dev = x_n2.to(device=gf.device)
                            # Gate on (g_w != 0.0) so exact-zero-gradient pad tokens ALWAYS yield
                            # 0.0 (preventing 0.0 * inf = NaN on garbage pad activations) while real
                            # NaN/inf gradients remain in the active branch and fail closed below.
                            f_tok = torch.where(
                                g_w != 0.0,
                                0.5 * g_w * x_dev,
                                torch.zeros_like(g_w),
                            )
                            if self.agg == "mean":
                                val = float(f_tok.sum(dtype=torch.float64).item())
                                if not math.isfinite(val):
                                    raise ValueError(
                                        f"Non-finite Backward-Fisher accumulation on layer {lay} ({mname}): {val}"
                                    )
                                self.matrix_sums[lay][mname] += val
                            else:
                                # Single D2H transfer of compact [B, T] / [N_routed] scalar tensor;
                                # run finiteness check & FP64 sum on CPU (1 sync instead of 3).
                                f_cpu = f_tok.detach().to(device="cpu", dtype=torch.float32)
                                if not bool(torch.isfinite(f_cpu).all()):
                                    raise ValueError(
                                        f"Non-finite Backward-Fisher accumulation on layer {lay} ({mname})"
                                    )
                                val = float(f_cpu.sum(dtype=torch.float64).item())
                                if not math.isfinite(val):
                                    raise ValueError(
                                        f"Non-finite Backward-Fisher sum on layer {lay} ({mname}): {val}"
                                    )
                                self.matrix_sums[lay][mname] += val
                                self._step_records[lay][mname].append(f_cpu)

                        out.register_hook(_gh)

                    return _fh

                self._handles.append(
                    mod.register_forward_hook(_make_hook(l_idx, name, row_ms))
                )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if exc_type is None:
                self.commit_step()
        finally:
            self._clear_pending_step()
            for h in self._handles:
                h.remove()
            self._handles.clear()
            self._row_ms.clear()
            for p, orig in self._saved_req_grad:
                p.requires_grad_(orig)
            self._saved_req_grad.clear()


def compute_backward_fisher_sensitivity(
    layer_modules: Mapping[int, Mapping[str, nn.Linear]],
    batches: Iterable[Any],
    run_forward_logits: Callable[[Any], Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]],
    *,
    freeze_model: Optional[nn.Module] = None,
    mode: str = "rademacher_sqrt_p",
    agg: str = "token_median",
    n_draws: int = 1,
    seed: int = 2026,
    reference_code_mse: float = DEFAULT_R300_CODE_MSE,
    ldlq_alpha: Optional[Mapping[int, Union[float, Mapping[str, float]]]] = None,
    stage_map: Optional[Mapping[str, Sequence[int]]] = None,
    smooth_radius: int = 0,
    eps: float = 1e-12,
) -> BackwardFisherResult:
    """Compute exact 1-pass Weight-Space Row-Scaled Backward-Fisher layer sensitivity.

    Parameters
    ----------
    layer_modules:
        Mapping `layer_idx -> {matrix_name: nn.Linear}` specifying the linear projections to
        score in each layer (e.g. `{"gate_proj": ..., "up_proj": ..., "down_proj": ...}` for
        dense MLPs, or `{"e0.w1": ..., "e0.w2": ..., ...}` for per-expert MoE blocks).
        Looped architectures whose physical `nn.Linear` modules execute multiple times per
        forward pass automatically accumulate sensitivity across all loop cycles (`C0 + C1`).
    batches:
        Iterable of calibration microbatches passed to `run_forward_logits(batch)`.
    run_forward_logits:
        Callable returning either `logits` (`[..., V]`) or `(logits, valid_mask)`.
        **Important:** Because `freeze_model` sets `requires_grad_(False)` on all parameters
        (zero weight-grad memory!), ensure the hidden stream enters the layers with
        `requires_grad_(True)` (e.g. `inputs_embeds = embed(ids).detach().requires_grad_(True)`).
    freeze_model:
        Optional root `nn.Module` whose parameters are temporarily frozen during the backward
        pass so zero parameter gradients are allocated (original flags restored on exit).
    mode:
        `"rademacher_sqrt_p"` (default, proven low-variance exact Fisher) or `"categorical"`.
    agg:
        Per-token aggregation across calibration tokens:
          - `"token_median"` (default): per-active-token median (`median_t(f_t) * N_active / |T|`,
            summed across loop cycles `C0 + C1`), invariant to `< 1-5%` KV-cache Jacobian outlier
            spikes across context lengths and chat/multi-turn calibration packs. Intended for
            `mode="rademacher_sqrt_p"`; when `n_draws > 1`, pools `(token, draw)` samples.
            Note that `predicted_r300_kl` reflects typical-token median KL while
            `layer_sensitivity` remains scale-invariant.
          - `"mean"`: legacy `O(1)` streaming FP64 arithmetic mean (`sum_t(f_t) / |T|`).
    n_draws:
        Number of independent Fisher draws per batch (default `1`; `n_draws=1` with
        `rademacher_sqrt_p` already achieves `r > 0.95` repeatability across 52 layers).
    reference_code_mse:
        Normalized codec MSE used to compute `predicted_r300_kl[L] = raw_fisher[L] * mse`
        (default `0.01775` for BVT `R300`).
    ldlq_alpha:
        Optional per-layer scalar or per-matrix dict of Cholesky-LDLQ coding-gain factors
        from :func:`compute_ldlq_coding_gain` (`alpha in (0, 1]`).
    stage_map:
        Optional mapping `stage_name -> layer_indices` for architectural stage summaries.
    smooth_radius:
        Optional Hann log-domain smoothing radius (default `0`, unsmoothed exact values).
    """
    agg_norm = validate_backward_fisher_agg(agg)
    if n_draws <= 0:
        raise ValueError(f"n_draws must be positive, got {n_draws}")
    if reference_code_mse <= 0.0 or not math.isfinite(reference_code_mse):
        raise ValueError(f"reference_code_mse must be finite and positive, got {reference_code_mse}")

    ordered_layers = sorted(int(lay) for lay in layer_modules.keys())
    if not ordered_layers:
        raise ValueError("layer_modules must be non-empty")

    batch_list = list(batches)
    if not batch_list:
        raise ValueError("batches must be non-empty")

    total_tokens = 0

    with BackwardFisherHookManager(layer_modules, freeze_model=freeze_model, agg=agg_norm) as mgr:
        for draw_idx in range(int(n_draws)):
            gen_by_device: Dict[torch.device, torch.Generator] = {}
            for batch in batch_list:
                out = run_forward_logits(batch)
                if isinstance(out, tuple) and len(out) == 2:
                    logits, valid_mask = out
                else:
                    logits, valid_mask = out, None
                if not isinstance(logits, torch.Tensor):
                    raise TypeError("run_forward_logits must return a Tensor or (Tensor, valid_mask)")
                if not logits.requires_grad:
                    raise RuntimeError(
                        "logits does not require grad; ensure input embeddings / hidden states "
                        "have requires_grad_(True) when model parameters are frozen."
                    )
                dev = logits.device
                gen = gen_by_device.get(dev)
                if gen is None:
                    gen = torch.Generator(device=dev).manual_seed(int(seed) + 1009 * draw_idx)
                    gen_by_device[dev] = gen
                loss, n_valid = fisher_pseudo_loss(
                    logits, valid_mask=valid_mask, mode=mode, generator=gen
                )
                loss.backward()
                mgr.commit_step()
                total_tokens += n_valid

        exec_counts = {lay: int(mgr.layer_exec_counts[lay]) for lay in ordered_layers}

    denom_tok = float(max(total_tokens, 1))
    per_layer_mat: Dict[int, Dict[str, float]] = {}
    raw_layer_fisher: Dict[int, float] = {}
    mean_to_med_by_layer: Dict[int, Optional[float]] = {}
    p99_to_med_by_layer: Dict[int, Optional[float]] = {}

    for lay in ordered_layers:
        a_spec = ldlq_alpha.get(lay) if ldlq_alpha is not None else None
        mat_norm: Dict[str, float] = {}
        layer_tot = 0.0
        layer_mean_tot = 0.0
        layer_p99_tot = 0.0
        for mname in mgr.layer_modules[lay]:
            if isinstance(a_spec, Mapping):
                mult = float(a_spec.get(mname, 1.0))
            elif a_spec is not None:
                mult = float(a_spec)
            else:
                mult = 1.0
            if not math.isfinite(mult) or mult < 0.0:
                raise ValueError(f"ldlq_alpha for layer {lay} ({mname}) must be finite and >= 0, got {mult}")

            if agg_norm == "mean":
                val = mgr.matrix_sums[lay][mname]
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite Backward-Fisher sum on layer {lay} ({mname}): {val}")
                v_tok = val / denom_tok
            else:
                # Pop & free per-cycle chunks one matrix at a time (halves peak CPU RAM vs copying all).
                cycle_arrays = mgr._pop_matrix_cycle_arrays(lay, mname)
                v_tok = 0.0
                mean_m = 0.0
                p99_m = 0.0
                for arr in cycle_arrays:
                    # Active sample fraction: 1.0 for dense & summed-loop layers,
                    # N_active / total_tokens for routed MoE & prompt-KV amortization.
                    scale = float(arr.size) / denom_tok
                    v_tok += float(np.median(arr)) * scale
                    mean_m += float(np.mean(arr, dtype=np.float64)) * scale
                    p99_m += float(np.percentile(arr, 99.0)) * scale
                layer_mean_tot += max(mean_m * mult, 0.0)
                layer_p99_tot += max(p99_m * mult, 0.0)

            v_adj = max(v_tok * mult, 0.0)
            if not math.isfinite(v_adj):
                raise ValueError(f"Non-finite adjusted Fisher on layer {lay} ({mname}): {v_adj}")
            mat_norm[mname] = v_adj
            layer_tot += v_adj

        per_layer_mat[lay] = mat_norm
        raw_layer_fisher[lay] = max(layer_tot, eps)
        if agg_norm == "token_median" and layer_tot > eps:
            m2m = layer_mean_tot / layer_tot
            p99m = layer_p99_tot / layer_tot
            mean_to_med_by_layer[lay] = m2m if math.isfinite(m2m) else None
            p99_to_med_by_layer[lay] = p99m if math.isfinite(p99m) else None
        else:
            mean_to_med_by_layer[lay] = None
            p99_to_med_by_layer[lay] = None

    raw_vals = [raw_layer_fisher[lay] for lay in ordered_layers]
    if smooth_radius > 0 and len(raw_vals) > 1:
        lg = [math.log(max(v, eps)) for v in raw_vals]
        raw_vals_norm_src = [math.exp(z) for z in _hann_smooth_log(lg, radius=smooth_radius)]
    else:
        raw_vals_norm_src = raw_vals

    mean_v = max(sum(raw_vals_norm_src) / float(len(raw_vals_norm_src)), eps)
    layer_sens: Dict[int, float] = {
        lay: v / mean_v for lay, v in zip(ordered_layers, raw_vals_norm_src)
    }
    pred_r300: Dict[int, float] = {
        lay: raw_layer_fisher[lay] * float(reference_code_mse) for lay in ordered_layers
    }

    layer_to_stage: Dict[int, str] = {}
    if stage_map is not None:
        for st_name, st_layers in stage_map.items():
            for lay in st_layers:
                layer_to_stage[int(lay)] = str(st_name)

    measurements = tuple(
        BackwardFisherLayerMeasurement(
            layer_idx=lay,
            raw_fisher=raw_layer_fisher[lay],
            predicted_r300_kl=pred_r300[lay],
            normalized_sensitivity=layer_sens[lay],
            matrix_fisher=per_layer_mat[lay],
            n_executions=exec_counts[lay],
            stage=layer_to_stage.get(lay),
            mean_to_median_ratio=mean_to_med_by_layer[lay],
            p99_to_median_ratio=p99_to_med_by_layer[lay],
        )
        for lay in ordered_layers
    )
    stage_sum = summarize_stage_sensitivity(layer_sens, stage_map) if stage_map is not None else None
    return BackwardFisherResult(
        mode=mode.strip().lower(),
        n_tokens=total_tokens,
        n_draws=int(n_draws),
        reference_code_mse=float(reference_code_mse),
        layers=measurements,
        layer_sensitivity=layer_sens,
        raw_layer_fisher=raw_layer_fisher,
        predicted_r300_kl=pred_r300,
        stage_summary=stage_sum,
        agg=agg_norm,
    )


# ---------------------------------------------------------------------------
# 2. Block-Perturbation Forward Causal Logit-KL Primitives (Retained API)
# ---------------------------------------------------------------------------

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
    term = torch.where(p > 0.0, p * (log_p - log_q), torch.zeros_like(p))
    kl_tok = term.sum(dim=-1).clamp_min(0.0)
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
    """Smoothly interpolate per-block sensitivity density onto per-layer `causal_sens[L]` (mean = 1.0)."""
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
    """Measure exact block-perturbation causal logit-KL sensitivity and interpolate per-layer weights."""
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
        if run_forward_with_noise is None:
            raise RuntimeError("run_forward_with_noise must be provided when no KL callback/values are supplied")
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
    "BackwardFisherHookManager",
    "BackwardFisherLayerMeasurement",
    "BackwardFisherResult",
    "BlockCausalKLMeasurement",
    "BlockCausalKLResult",
    "DEFAULT_R300_CODE_MSE",
    "DEFAULT_R300_NOISE_REL",
    "StageSensitivitySummary",
    "VALID_BACKWARD_FISHER_AGGS",
    "accumulate_linear_weight_fisher",
    "accumulate_output_delta_fisher",
    "add_calibrated_relative_noise",
    "compute_backward_fisher_sensitivity",
    "compute_block_causal_kl_sensitivity",
    "compute_ldlq_coding_gain",
    "compute_logit_kl",
    "fisher_pseudo_loss",
    "interpolate_block_to_layer_sensitivity",
    "partition_layer_blocks",
    "sample_rademacher_fisher_grad",
    "summarize_stage_sensitivity",
    "validate_backward_fisher_agg",
]
