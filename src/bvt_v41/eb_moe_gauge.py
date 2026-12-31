# SPDX-License-Identifier: Apache-2.0
"""BVT v4.1 cold-expert Hessian regularization (EB-MoE), zero-cost bilinear gauges, and tail guards.

Adapted with attribution from empirical boundary laws and formal theorems in:
  - nagisanzenin/nagi-quant (https://github.com/nagisanzenin/nagi-quant), Pillars XV-XXIII:
    * EB-MoE Empirical-Bayes shrinkage of per-expert Hessians toward the full-rank layer-pooled
      Hessian (Pillar XXIII T23d / E26), curing cold-expert Wishart noise without any bitrate floor.
    * Zero-cost SwiGLU Up<->Down (D^+) and V<->O bilinear gauge transforms preserving P_res = I
      (E22, G_stock^eco).
    * Monotone per-layer multi-domain + p99.9 / L_max tail acceptance guard (E23/E25).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Safe FLARE raw-E4M3 FP16 row-scale floor (~1.68x FP16_MIN_SUBNORMAL = 5.960464e-8).
# Strictly positive in float16 while preserving near-dead MoE rows down to 9.88e-7 observed
# across Kimi-K3.1-Pro L01..L36 (preventing catastrophic >=10x clamping blowup from a 1e-5 floor).
FLARE_RS_MIN: float = 1.0e-7

# Recommended Ledoit-Wolf shrinkage for MoE W2 post-activation Hessians (verified at
# +0.05..+0.06 dB SQNR across DeepSeek-V4.1 L22 and Kimi-K3.1-Pro L36/L83).
RECOMMENDED_LW_ETA_W2: float = 0.28


@dataclass(frozen=True)
class EBMoEPriorConfig:
    """Silicon-locked Empirical-Bayes prior strengths for routed-expert Hessians (W1 + W2).

    Validated on Qwen4-35B-A3B exact 2.500 bpw (`c_min = 0`): applying EB-MoE shrinkage to BOTH
    `W1` (gate+up input Hessian, `n0_w1=512`) and `W2` (down input Hessian, `n0_w2=256`) cut
    uniform 2.50 bpw WikiText-2 KL from 0.1809 -> 0.1647 (-9.0%) and OOD-15 KL from 0.1293 -> 0.1192.

    Optional `ledoit_wolf_eta_w2` (default `0.0` for strict backward compatibility; recommended
    `0.28` via `RECOMMENDED_LW_ETA_W2`) applies diagonal Ledoit-Wolf shrinkage specifically to
    MoE `W2` post-activation Hessians (verified `+0.05..+0.06 dB` on DS-4.1 L22 and Kimi L36/L83)
    while leaving `W1` untouched (`ledoit_wolf_eta=0.0`).
    """

    n0_w1: float = 512.0
    n0_w2: float = 256.0
    ledoit_wolf_eta: float = 0.0
    ledoit_wolf_eta_w2: float = 0.0

    def __post_init__(self) -> None:
        if self.n0_w1 < 0.0 or self.n0_w2 < 0.0:
            raise ValueError("n0_w1 and n0_w2 must be non-negative")
        if not (0.0 <= self.ledoit_wolf_eta <= 1.0):
            raise ValueError("ledoit_wolf_eta must lie in [0, 1]")
        if not (0.0 <= self.ledoit_wolf_eta_w2 <= 1.0):
            raise ValueError("ledoit_wolf_eta_w2 must lie in [0, 1]")

    def effective_lw_eta_w2(self) -> float:
        """Return effective Ledoit-Wolf shrinkage for MoE W2 (falls back to `ledoit_wolf_eta`)."""
        return self.ledoit_wolf_eta_w2 if self.ledoit_wolf_eta_w2 > 0.0 else self.ledoit_wolf_eta


def eb_moe_shrink_hessian(
    h_expert: Sequence[Sequence[float]],
    h_layer: Sequence[Sequence[float]],
    n_expert_tokens: float,
    *,
    prior_tokens_n0: float = 512.0,
    ledoit_wolf_eta: float = 0.0,
) -> List[List[float]]:
    """Empirical-Bayes shrinkage of a single expert's Hessian toward the layer-pooled Hessian.

    Computes:
        H_eb = w * H_expert + (1 - w) * H_layer,   w = n_e / (n_e + N0)
    followed by optional Ledoit-Wolf shrinkage toward scaled identity `(tr(H_eb)/d) * I`:
        H_out = (1 - eta) * H_eb + eta * (tr(H_eb) / d) * I
    """
    d = len(h_layer)
    if d == 0 or len(h_expert) != d:
        raise ValueError("h_expert and h_layer must be non-empty square matrices of matching dimension")
    if n_expert_tokens < 0 or prior_tokens_n0 < 0.0:
        raise ValueError("n_expert_tokens and prior_tokens_n0 must be non-negative")
    if not (0.0 <= ledoit_wolf_eta <= 1.0):
        raise ValueError("ledoit_wolf_eta must lie in [0, 1]")

    denom = float(n_expert_tokens) + float(prior_tokens_n0)
    w_emp = float(n_expert_tokens) / denom if denom > 0.0 else 0.0
    w_prior = 1.0 - w_emp

    h_eb = [
        [w_emp * float(h_expert[i][j]) + w_prior * float(h_layer[i][j]) for j in range(d)]
        for i in range(d)
    ]
    if ledoit_wolf_eta == 0.0:
        return h_eb

    mean_diag = sum(h_eb[i][i] for i in range(d)) / d
    keep = 1.0 - ledoit_wolf_eta
    for i in range(d):
        for j in range(d):
            h_eb[i][j] = keep * h_eb[i][j] + (ledoit_wolf_eta * mean_diag if i == j else 0.0)
    return h_eb


def eb_moe_shrink_w2_hessian(
    h_expert: Sequence[Sequence[float]],
    h_layer: Sequence[Sequence[float]],
    n_expert_tokens: float,
    *,
    prior_tokens_n0: float = 256.0,
    ledoit_wolf_eta_w2: float = 0.0,
    match_layer_trace: bool = False,
    min_trace: float = 1e-30,
) -> List[List[float]]:
    """Empirical-Bayes + optional Ledoit-Wolf shrinkage specialized for MoE `W2` Hessians.

    Optionally rescales the rank-aligned layer-pooled prior `h_layer` to match `h_expert`'s
    mean diagonal (`match_layer_trace=True`) before EB blending, and applies trace-preserving
    Ledoit-Wolf diagonal shrinkage (`ledoit_wolf_eta_w2`, recommended `0.28` on MoE W2).
    """
    d = len(h_layer)
    if d == 0 or len(h_expert) != d:
        raise ValueError("h_expert and h_layer must be non-empty square matrices of matching dimension")
    h_prior = h_layer
    if match_layer_trace:
        tr_emp = sum(float(h_expert[i][i]) for i in range(d)) / d
        tr_pl = sum(float(h_layer[i][i]) for i in range(d)) / d
        if tr_emp > min_trace and tr_pl > min_trace:
            scale = tr_emp / tr_pl
            h_prior = [[float(h_layer[i][j]) * scale for j in range(d)] for i in range(d)]
    return eb_moe_shrink_hessian(
        h_expert,
        h_prior,
        n_expert_tokens,
        prior_tokens_n0=prior_tokens_n0,
        ledoit_wolf_eta=ledoit_wolf_eta_w2,
    )


@dataclass(frozen=True)
class RelativeCholeskyResult:
    """Result of strict FP64 trace-normalized relative LDLQ Cholesky preparation.

    Guarantees `l_chol @ l_chol.T == h_damped` in float64 where:
        `h_sym     = 0.5 * (H + H.T)`
        `h_unit    = h_sym / max(mean(diag(h_sym)), min_trace)`
        `h_damped  = h_unit + effective_lam_rel * I`
    """

    h_damped: np.ndarray
    l_chol: np.ndarray
    h_diag_norm: np.ndarray
    mean_diag: float
    effective_lam_rel: float


def prepare_cholesky_fp64_rel(
    h_mat: Any,
    lam_rel: float = 0.03,
    min_trace: float = 1e-30,
    *,
    fallback_jitters: Sequence[float] = (0.0, 0.02, 0.05, 0.15, 0.50, 1.0),
) -> RelativeCholeskyResult:
    """Strict FP64 trace-normalized relative Cholesky prep (ZERO fixed `1e-5`/`1e-6` floor!).

    Normalizes `H_sym = 0.5 * (H + H.T)` by `max(mean_diag, min_trace)` in FP64 BEFORE adding
    relative damping `lam_rel * I`, making LDLQ Cholesky factorization and closed-form row-scale
    polish strictly scale-invariant across arbitrary Hessian magnitudes.

    Proven essential on Kimi-K3.1-Pro, where `H_fc1` spans `1,321x` (`3.36e-4` on L12 to
    `4.44e-1` on L83) and post-SiTU `H_mid` spans `249,041x` (`6.64e-7` on L12 to `1.65e-1` on
    L89; `1.69e-5` on L36, where a fixed `1e-5` absolute damping floor swamps `H_mid` by `59%`
    on L36 and by `1,506%` on L12).
    """
    if lam_rel < 0.0:
        raise ValueError(f"lam_rel must be non-negative, got {lam_rel}")
    if min_trace <= 0.0:
        raise ValueError(f"min_trace must be strictly positive, got {min_trace}")

    h_f64 = np.asarray(h_mat, dtype=np.float64)
    if h_f64.ndim != 2 or h_f64.shape[0] == 0 or h_f64.shape[0] != h_f64.shape[1]:
        raise ValueError(f"h_mat must be a non-empty square 2D matrix, got shape {h_f64.shape}")
    if not bool(np.all(np.isfinite(h_f64))):
        raise ValueError("h_mat contains non-finite values (NaN or Inf)")

    k = int(h_f64.shape[0])
    h_sym = 0.5 * (h_f64 + h_f64.T)
    mean_diag = float(np.mean(np.diag(h_sym)))
    tr_safe = max(mean_diag, float(min_trace))

    h_unit = h_sym / tr_safe
    lam_base = max(float(lam_rel), 1e-12)
    eye_k = np.eye(k, dtype=np.float64)

    l_chol: Optional[np.ndarray] = None
    h_damped: Optional[np.ndarray] = None
    eff_lam = lam_base
    for extra_rel in fallback_jitters:
        cand_lam = lam_base + float(extra_rel)
        cand = h_unit + cand_lam * eye_k
        try:
            l_chol = np.linalg.cholesky(cand)
            h_damped = cand
            eff_lam = cand_lam
            break
        except np.linalg.LinAlgError:
            continue

    if l_chol is None or h_damped is None:
        raise np.linalg.LinAlgError(
            f"FP64 relative Cholesky failed (K={k}, mean_diag={mean_diag:.3e}, lam_rel={lam_rel:.3e})"
        )

    l_diag_sq = np.square(np.maximum(np.diag(l_chol), 1e-12))
    h_diag_norm = l_diag_sq / max(float(np.mean(l_diag_sq)), float(min_trace))

    return RelativeCholeskyResult(
        h_damped=h_damped,
        l_chol=l_chol,
        h_diag_norm=h_diag_norm,
        mean_diag=mean_diag,
        effective_lam_rel=eff_lam,
    )


def compute_swiglu_bilinear_scales(
    w_up: Sequence[Sequence[float]],
    w_down: Sequence[Sequence[float]],
    *,
    alpha: float = 0.5,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
    swiglu_limit: Optional[float] = None,
    activation: str = "swiglu",
) -> List[float]:
    """Compute diagonal D^+ gauge scales `s_j > 0` equalizing `W_up` row norms and `W_down` col norms.

    In uncapped SwiGLU `y = W_down (SiLU(W_gate x) * (W_up x))`, scaling row `j` of `W_up` by `s_j`
    and dividing column `j` of `W_down` by `s_j` is an exact algebraic identity (`0` extra FLOPs,
    `0` extra bytes, `P_res = I`).

    SAFETY GUARD (pre-flight audit catch by Martin Vit on DeepSeek-V4.1):
    Capped SwiGLU (`swiglu_limit is not None`, e.g., `10.0` on DS-4.1) and non-homogeneous
    activations (`SiTU` on Kimi-K3.1-Pro) BREAK scaling invariance (`clamp(s_j * u, ±L) / s_j`
    distorts the effective clip threshold to `±L / s_j`, introducing up to 2.89% unquantized L2
    error before quantization). This function refuses non-invariant configurations fail-closed;
    use `build_within_tp_free_swiglu_perm` instead for capped-SwiGLU / SiTU models.
    """
    if swiglu_limit is not None:
        raise ValueError(
            f"SwiGLU D^+ bilinear gauge is invalid when swiglu_limit={swiglu_limit} is set "
            "(breaks scaling invariance via clamp(s_j * u, ±L)/s_j). Use Free SwiGLU Perm instead."
        )
    if activation.lower() != "swiglu":
        raise ValueError(
            f"SwiGLU D^+ bilinear gauge requires uncapped 'swiglu', got activation={activation!r}. "
            "Use Free SwiGLU Perm for capped SwiGLU / SiTU models."
        )
    d_ff = len(w_up)
    if d_ff == 0 or len(w_down) == 0 or len(w_down[0]) != d_ff:
        raise ValueError("Expected W_up [d_ff, d_in] and W_down [d_out, d_ff] with matching d_ff")
    scales: List[float] = []
    for j in range(d_ff):
        up_norm = math.sqrt(sum(float(v) * float(v) for v in w_up[j]))
        dn_norm = math.sqrt(sum(float(row[j]) * float(row[j]) for row in w_down))
        if up_norm <= 1e-12 or dn_norm <= 1e-12:
            s = 1.0
        else:
            s = (dn_norm / up_norm) ** alpha
        scales.append(min(max(s, min_scale), max_scale))
    return scales


def apply_swiglu_bilinear_gauge(
    w_up: Sequence[Sequence[float]],
    w_down: Sequence[Sequence[float]],
    scales: Sequence[float],
    *,
    swiglu_limit: Optional[float] = None,
    activation: str = "swiglu",
) -> Tuple[List[List[float]], List[List[float]]]:
    """Apply exact `D^+` gauge: `W_up'[j, :] = s_j * W_up[j, :]`, `W_down'[:, j] = W_down[:, j] / s_j`."""
    if swiglu_limit is not None or activation.lower() != "swiglu":
        raise ValueError(
            f"Refusing D^+ bilinear gauge on non-invariant activation={activation!r}, "
            f"swiglu_limit={swiglu_limit!r}."
        )
    d_ff = len(w_up)
    if len(scales) != d_ff or len(w_down[0]) != d_ff:
        raise ValueError("Dimension mismatch between scales, W_up, and W_down")
    if any(s <= 0.0 for s in scales):
        raise ValueError("All bilinear gauge scales must be strictly positive")
    w_up_new = [[float(v) * float(scales[j]) for v in w_up[j]] for j in range(d_ff)]
    w_dn_new = [[float(row[j]) / float(scales[j]) for j in range(d_ff)] for row in w_down]
    return w_up_new, w_dn_new


@dataclass(frozen=True)
class TailGuardVerdict:
    accepted: bool
    reasons: List[str]
    mean_ratio: float
    worst_domain_ratio: float
    p999_ratio: float
    lmax_ratio: float


def monotone_tail_guard(
    baseline_mean: float,
    candidate_mean: float,
    baseline_domains: Mapping[str, float],
    candidate_domains: Mapping[str, float],
    baseline_p999: float,
    candidate_p999: float,
    baseline_lmax: float,
    candidate_lmax: float,
    *,
    max_domain_regress: float = 1.02,
    max_p999_regress: float = 1.05,
    max_lmax_regress: float = 1.10,
) -> TailGuardVerdict:
    """Monotone multi-domain + p99.9 / L_max acceptance guard (nagi-quant E23/E25 discipline)."""
    eps = 1e-12
    mean_r = candidate_mean / max(baseline_mean, eps)
    p999_r = candidate_p999 / max(baseline_p999, eps)
    lmax_r = candidate_lmax / max(baseline_lmax, eps)

    dom_ratios: Dict[str, float] = {}
    for dom, bval in baseline_domains.items():
        cval = candidate_domains[dom]
        dom_ratios[dom] = cval / max(bval, eps)
    worst_dom_r = max(dom_ratios.values()) if dom_ratios else 1.0

    reasons: List[str] = []
    if mean_r >= 1.0:
        reasons.append(f"mean_regress ({mean_r:.4f} >= 1.0)")
    for dom, r in sorted(dom_ratios.items()):
        if r > max_domain_regress:
            reasons.append(f"domain_{dom}_regress ({r:.4f} > {max_domain_regress:.2f})")
    if p999_r > max_p999_regress:
        reasons.append(f"p999_regress ({p999_r:.4f} > {max_p999_regress:.2f})")
    if lmax_r > max_lmax_regress:
        reasons.append(f"lmax_regress ({lmax_r:.4f} > {max_lmax_regress:.2f})")

    return TailGuardVerdict(
        accepted=(len(reasons) == 0),
        reasons=reasons,
        mean_ratio=mean_r,
        worst_domain_ratio=worst_dom_r,
        p999_ratio=p999_r,
        lmax_ratio=lmax_r,
    )
