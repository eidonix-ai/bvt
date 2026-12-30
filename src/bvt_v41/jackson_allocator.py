# SPDX-License-Identifier: Apache-2.0
"""Signal-processing Jackson SNR-normalized depth transfer gain & zero-floor KKT water-filling.

Treats an L-layer transformer as a cascaded fixed-point digital filter (`h_{l+1} = h_l + f_l(h_l) + e_l`)
under Jackson's (1970) roundoff-noise transfer theorem:
  1. Full-L Nyquist-complete SNR-normalized noise-transfer measurements (`G_l^(A)`, `G_l^(B)` from two
     independent stratified probe halves, excluding loss-masked prompt tokens) capture both the natural
     U-shape (early cascade + pre-lm_head boundary) and narrowband architectural poles.
  2. Automatic log-domain (dB) Wiener shrinkage blends the raw 2-half mean toward a raised-cosine
     (Hann) low-pass baseline strictly according to empirical probe-vs-signal variance (`beta`),
     removing finite-batch jitter without blurring repeatable poles or introducing discontinuities.
  3. Exact global KKT reverse water-filling allocates discrete BVT rates across `(layer, expert)`
     with strictly ZERO artificial expert `c_min` floor, letting the calibration mix steer directly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple


def hann_smooth_log(log_vals: Sequence[float], radius: int = 2) -> List[float]:
    """Apply a symmetric raised-cosine (Hann) low-pass FIR filter in log-gain (dB) space."""
    n = len(log_vals)
    if n == 0:
        return []
    if radius <= 0:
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
class WienerGainResult:
    split_half_r_log: float
    var_probe_mean_log: float
    var_signal_log: float
    probe_snr_db: float
    wiener_beta: float
    gains_raw_norm: List[float]
    gains_opt_norm: List[float]


def compute_wiener_transfer_gain(
    gains_half_a: Sequence[float],
    gains_half_b: Sequence[float],
    *,
    hann_radius: int = 2,
    eps: float = 1e-12,
) -> WienerGainResult:
    """Compute empirical 2-half repeatability and automatic dB-domain Wiener-shrunk layer gains."""
    n = len(gains_half_a)
    if n == 0 or len(gains_half_b) != n:
        raise ValueError("gains_half_a and gains_half_b must be non-empty and equal length")

    lg_a = [math.log(max(float(x), eps)) for x in gains_half_a]
    lg_b = [math.log(max(float(x), eps)) for x in gains_half_b]
    lg_mean = [0.5 * (a + b) for a, b in zip(lg_a, lg_b)]

    ma = sum(lg_a) / n
    mb = sum(lg_b) / n
    va = sum((a - ma) ** 2 for a in lg_a)
    vb = sum((b - mb) ** 2 for b in lg_b)
    r_log = sum((a - ma) * (b - mb) for a, b in zip(lg_a, lg_b)) / math.sqrt(va * vb) if va > 0 and vb > 0 else 0.0

    # Variance of one half around true signal: E[(lg_a - lg_b)^2] = 2 * var_single
    # Variance of the 2-half mean: var_probe_mean = 0.5 * var_single = 0.25 * mean((lg_a - lg_b)^2)
    var_probe_mean = sum((a - b) ** 2 for a, b in zip(lg_a, lg_b)) / (4.0 * n)
    m_avg = sum(lg_mean) / n
    var_total = sum((x - m_avg) ** 2 for x in lg_mean) / n
    var_sig = max(0.0, var_total - var_probe_mean)

    beta = var_probe_mean / (var_sig + var_probe_mean) if (var_sig + var_probe_mean) > 0.0 else 1.0
    beta = min(max(beta, 0.0), 1.0)

    lg_hann = hann_smooth_log(lg_mean, radius=hann_radius)
    lg_opt = [(1.0 - beta) * m + beta * h for m, h in zip(lg_mean, lg_hann)]

    # Normalize geometric mean to 1.0 (KKT reverse water-filling depends only on gain ratios)
    geo_raw = math.exp(sum(lg_mean) / n)
    geo_opt = math.exp(sum(lg_opt) / n)
    gains_raw_norm = [math.exp(x) / geo_raw for x in lg_mean]
    gains_opt_norm = [math.exp(x) / geo_opt for x in lg_opt]

    snr_db = 10.0 * math.log10(max(var_sig, eps) / max(var_probe_mean, eps))
    return WienerGainResult(
        split_half_r_log=r_log,
        var_probe_mean_log=var_probe_mean,
        var_signal_log=var_sig,
        probe_snr_db=snr_db,
        wiener_beta=beta,
        gains_raw_norm=gains_raw_norm,
        gains_opt_norm=gains_opt_norm,
    )


@dataclass(frozen=True)
class JacksonAllocationResult:
    rate_indices: List[List[int]]
    layer_mean_bpw: List[float]
    realized_bpw: float
    total_weighted_mse: float
    uniform_weighted_mse: float
    noise_reduction_pct: float
    lagrange_lambda: float


def _lower_convex_hull_rates(rate_bpw: Sequence[float], rate_mse: Sequence[float]) -> List[int]:
    """Return sorted rate indices on the strictly decreasing lower convex hull of (bpw, mse)."""
    pts = sorted(range(len(rate_bpw)), key=lambda i: (rate_bpw[i], rate_mse[i]))
    hull: List[int] = []
    for idx in pts:
        # Enforce strictly decreasing MSE with increasing bitrate
        if hull and rate_mse[idx] >= rate_mse[hull[-1]]:
            continue
        while len(hull) >= 2:
            i0, i1 = hull[-2], hull[-1]
            s_prev = (rate_mse[i1] - rate_mse[i0]) / (rate_bpw[i1] - rate_bpw[i0])
            s_curr = (rate_mse[idx] - rate_mse[i1]) / (rate_bpw[idx] - rate_bpw[i1])
            if s_curr <= s_prev:  # non-convex (steeper drop later) -> pop middle point
                hull.pop()
            else:
                break
        hull.append(idx)
    return hull


def solve_jackson_kkt_waterfill(
    layer_gains: Sequence[float],
    expert_energy: Sequence[Sequence[float]],
    rate_bpw: Sequence[float],
    rate_mse: Sequence[float],
    target_bpw: float,
) -> JacksonAllocationResult:
    """Exact global KKT reverse water-filling across `(layer, expert)` with ZERO expert `c_min` floor.

    Minimizes `sum_{l, e} G_l * w_{l, e} * MSE(r_{l, e})` subject to `mean(bpw(r_{l, e})) <= target_bpw`,
    where `w_{l, e}` is the normalized raw calibration routing/energy share inside layer `l` (no floor).
    """
    n_layers = len(layer_gains)
    if n_layers == 0 or len(expert_energy) != n_layers:
        raise ValueError("layer_gains and expert_energy must match in length")
    if len(rate_bpw) != len(rate_mse) or len(rate_bpw) < 2:
        raise ValueError("rate_bpw and rate_mse must have matching length >= 2")

    hull = _lower_convex_hull_rates(rate_bpw, rate_mse)
    bpws = [float(rate_bpw[i]) for i in hull]
    mses = [float(rate_mse[i]) for i in hull]
    if target_bpw < bpws[0] - 1e-9 or target_bpw > bpws[-1] + 1e-9:
        raise ValueError(f"target_bpw={target_bpw} outside feasible range [{bpws[0]}, {bpws[-1]}]")

    # Normalize within-layer expert routing/energy share (strictly ZERO c_min floor!)
    weights: List[List[float]] = []
    n_total = 0
    for l_idx in range(n_layers):
        row = [max(0.0, float(x)) for x in expert_energy[l_idx]]
        s = sum(row)
        norm = [x / s if s > 0.0 else 1.0 / len(row) for x in row]
        g_l = max(0.0, float(layer_gains[l_idx]))
        weights.append([g_l * w for w in norm])
        n_total += len(row)

    # Marginal slopes (-dMSE / dBPW) are strictly decreasing along the lower convex hull
    slopes = [(mses[k] - mses[k + 1]) / (bpws[k + 1] - bpws[k]) for k in range(len(hull) - 1)]

    # Build exact greedy marginal-gain priority list: upgrading (l, e) from hull[k] -> hull[k+1]
    # gives gain per unit bpw = w_{l,e} * slopes[k], with bpw cost = bpws[k+1] - bpws[k].
    # Because slopes are strictly decreasing, sorting by marginal gain is KKT-exact.
    upgrades: List[Tuple[float, int, int, int]] = []
    for l_idx, w_row in enumerate(weights):
        for e_idx, w in enumerate(w_row):
            for k, sl in enumerate(slopes):
                upgrades.append((w * sl, l_idx, e_idx, k))
    upgrades.sort(key=lambda t: t[0], reverse=True)

    chosen_hull_pos = [[0 for _ in weights[l_idx]] for l_idx in range(n_layers)]
    cur_bpw_sum = bpws[0] * n_total
    budget_sum = target_bpw * n_total
    last_lambda = 0.0

    for marg_gain, l_idx, e_idx, k in upgrades:
        cost = bpws[k + 1] - bpws[k]
        if cur_bpw_sum + cost <= budget_sum + 1e-9:
            chosen_hull_pos[l_idx][e_idx] = k + 1
            cur_bpw_sum += cost
            last_lambda = marg_gain

    rate_indices = [[hull[pos] for pos in row] for row in chosen_hull_pos]
    layer_mean_bpw = [
        sum(rate_bpw[r] for r in row) / len(row) for row in rate_indices
    ]
    realized_bpw = cur_bpw_sum / n_total

    total_mse = sum(
        weights[l_idx][e_idx] * rate_mse[rate_indices[l_idx][e_idx]]
        for l_idx in range(n_layers)
        for e_idx in range(len(weights[l_idx]))
    )

    # Interpolated uniform-rate baseline at exact `realized_bpw` on the lower convex hull
    uni_mse_unit = mses[-1]
    for k in range(len(hull) - 1):
        if bpws[k] - 1e-12 <= realized_bpw <= bpws[k + 1] + 1e-12:
            t = (realized_bpw - bpws[k]) / (bpws[k + 1] - bpws[k])
            uni_mse_unit = (1.0 - t) * mses[k] + t * mses[k + 1]
            break
    total_w = sum(sum(r) for r in weights)
    uniform_mse = total_w * uni_mse_unit
    red_pct = 100.0 * (1.0 - total_mse / uniform_mse) if uniform_mse > 0.0 else 0.0

    return JacksonAllocationResult(
        rate_indices=rate_indices,
        layer_mean_bpw=layer_mean_bpw,
        realized_bpw=realized_bpw,
        total_weighted_mse=total_mse,
        uniform_weighted_mse=uniform_mse,
        noise_reduction_pct=red_pct,
        lagrange_lambda=last_lambda,
    )
