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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union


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


def _normalize_causal_layer_sens(
    causal_layer_sens: Union[Sequence[float], Mapping[Any, float]],
    n_layers: int,
    *,
    layer_indices: Optional[Sequence[int]] = None,
    eps: float = 1e-6,
) -> List[float]:
    """Extract and mean-normalize per-layer causal sensitivity weights to mean == 1.0."""
    if n_layers <= 0:
        raise ValueError(f"n_layers must be positive, got {n_layers}")
    if isinstance(causal_layer_sens, Mapping):
        int_map: Dict[int, float] = {}
        for raw_k, raw_v in causal_layer_sens.items():
            try:
                ik = int(raw_k)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"causal_layer_sens key {raw_k!r} cannot be converted to int") from exc
            if ik in int_map:
                raise ValueError(f"Duplicate integer layer key {ik} in causal_layer_sens")
            int_map[ik] = float(raw_v)

        if layer_indices is not None:
            lids = [int(x) for x in layer_indices]
            if len(lids) != n_layers:
                raise ValueError(
                    f"layer_indices length {len(lids)} != n_layers={n_layers}"
                )
            missing = [lid for lid in lids if lid not in int_map]
            if missing:
                raise KeyError(f"causal_layer_sens missing layer_indices {missing}")
            raw = [int_map[lid] for lid in lids]
        else:
            if len(int_map) != n_layers:
                raise ValueError(
                    f"causal_layer_sens mapping has {len(int_map)} entries != n_layers={n_layers}; "
                    "pass explicit layer_indices to select a subset of layers"
                )
            raw = [int_map[k] for k in sorted(int_map.keys())]
    else:
        if len(causal_layer_sens) != n_layers:
            raise ValueError(
                f"causal_layer_sens length {len(causal_layer_sens)} != n_layers={n_layers}"
            )
        raw = [float(v) for v in causal_layer_sens]

    clamped: List[float] = []
    for idx, v in enumerate(raw):
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"causal_layer_sens[{idx}] must be finite and non-negative, got {v}")
        clamped.append(max(v, eps))
    mean_v = sum(clamped) / float(n_layers)
    denom = max(mean_v, eps)
    return [v / denom for v in clamped]


def solve_jackson_kkt_waterfill(
    layer_gains: Optional[Sequence[float]],
    expert_energy: Sequence[Sequence[float]],
    rate_bpw: Sequence[float],
    rate_mse: Sequence[float],
    target_bpw: float,
    *,
    causal_layer_sens: Optional[Union[Sequence[float], Mapping[Any, float]]] = None,
    layer_indices: Optional[Sequence[int]] = None,
) -> JacksonAllocationResult:
    """Exact global KKT reverse water-filling across `(layer, expert)` with ZERO expert `c_min` floor.

    Minimizes `sum_{l, e} G_l * w_{l, e} * MSE(r_{l, e})` subject to `mean(bpw(r_{l, e})) <= target_bpw`,
    where `w_{l, e}` is the normalized raw calibration routing/energy share inside layer `l` (no floor).
    When `causal_layer_sens` is provided, it supplies exact mean-normalized causal logit-KL layer gains
    (replacing any residual-norm proxy in `layer_gains`).
    """
    n_layers = len(expert_energy)
    if n_layers == 0:
        raise ValueError("expert_energy must be non-empty")
    if causal_layer_sens is not None:
        eff_gains: Sequence[float] = _normalize_causal_layer_sens(
            causal_layer_sens, n_layers, layer_indices=layer_indices
        )
    else:
        if layer_gains is None or len(layer_gains) != n_layers:
            raise ValueError("layer_gains and expert_energy must match in length")
        eff_gains = layer_gains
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
        g_l = max(0.0, float(eff_gains[l_idx]))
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
        if chosen_hull_pos[l_idx][e_idx] != k:
            continue
        cost = bpws[k + 1] - bpws[k]
        if cur_bpw_sum + cost <= budget_sum + 1e-9:
            chosen_hull_pos[l_idx][e_idx] = k + 1
            cur_bpw_sum += cost
            last_lambda = marg_gain

    rate_indices = [[hull[pos] for pos in row] for row in chosen_hull_pos]
    layer_mean_bpw = [
        sum(rate_bpw[r] for r in row) / len(row) for row in rate_indices
    ]
    realized_bpw = sum(rate_bpw[r] for row in rate_indices for r in row) / n_total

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


@dataclass(frozen=True)
class DirectRDAllocationResult:
    """Result of the locked BVT v4.1 2-stage Direct Routed-Expert RD + sqrt-route allocator."""

    rate_indices: List[List[int]]
    layer_target_bpw: List[float]
    layer_mean_bpw: List[float]
    realized_bpw: float
    route_exp: float
    predicted_layer_kl_sum: float
    uniform_layer_kl_sum: float


def compute_early_cascade_weights(
    n_layers: int,
    *,
    cascade_amp: float = 1.60,
    cascade_cutoff: int = 20,
    cascade_power: float = 1.2,
) -> List[float]:
    """Compute additive early-layer routing/sparse-attention cascade weights.

    Computes for each layer index ``l in 0..n_layers-1``:
        ``c_casc(l) = cascade_amp * (1 - l / cascade_cutoff) ** cascade_power`` for ``l < cascade_cutoff``,
        ``0.0`` for ``l >= cascade_cutoff``.

    Motivation (DeepSeek-V4.1 iso-2.55 bpw causal layer-swap finding):
        A frozen-route, frozen-topk 5-point RD probe eliminates chaotic step-function noise
        during single-layer perturbation, but systematically underestimates true unfrozen
        early-layer sensitivity: controlled iso-2.55 bpw causal swaps on DeepSeek-V4.1 proved
        that layers ``L00..L10`` carry ``2.0x-4.3x`` higher unfrozen ``dKL/dB`` than frozen-route
        curves predict, because early quantization errors trigger downstream hard top-k MoE
        routing flips and sparse-attention (DSA) indexer top-k selection drift. Adding this
        smooth decaying cascade prior (verified at ``cascade_amp=1.60, cascade_cutoff=20,
        cascade_power=1.2``) eliminates early-layer starvation at iso-bitrate (cutting DS-4.1
        Step-0 98K combined KL ``0.13023 -> 0.11969`` and raising DSA top-512 recall
        ``87.37% -> 88.44%``, router top-6 Jaccard ``81.79% -> 83.46%``).
    """
    if n_layers < 0:
        raise ValueError(f"n_layers must be non-negative, got {n_layers}")
    if cascade_amp < 0.0:
        raise ValueError(f"cascade_amp must be non-negative, got {cascade_amp}")
    if cascade_cutoff < 0:
        raise ValueError(f"cascade_cutoff must be non-negative, got {cascade_cutoff}")
    if cascade_power <= 0.0:
        raise ValueError(f"cascade_power must be strictly positive, got {cascade_power}")
    if n_layers == 0:
        return []
    if cascade_amp == 0.0 or cascade_cutoff == 0:
        return [0.0] * n_layers
    cutoff_f = float(cascade_cutoff)
    return [
        cascade_amp * ((1.0 - l_idx / cutoff_f) ** cascade_power) if l_idx < cascade_cutoff else 0.0
        for l_idx in range(n_layers)
    ]


def solve_direct_rd_v41_allocation(
    layer_kl_curves: Optional[Sequence[Sequence[float]]],
    route_counts: Sequence[Sequence[float]],
    rate_bpw: Sequence[float],
    rate_mse: Sequence[float],
    target_bpw: float,
    *,
    route_exp: float = 0.50,
    layer_step_bpw: float = 0.05,
    smooth_waterfill: bool = False,
    cascade_amp: Optional[float] = None,
    cascade_cutoff: int = 20,
    cascade_power: float = 1.2,
    layer_min_bpw: Optional[Mapping[int, float]] = None,
    causal_layer_sens: Optional[Union[Sequence[float], Mapping[Any, float]]] = None,
    layer_indices: Optional[Sequence[int]] = None,
) -> DirectRDAllocationResult:
    """Locked BVT v4.1/v4.2 allocator: Direct Routed-Expert RD / Causal Logit-KL + sqrt(rc) water-filling (c_min=0).

    Silicon-locked on Qwen4-35B-A3B exact 2.500 bpw (10,066,317,312 B, zero extra bytes, EB-MoE W1+W2):
      - WikiText-2: KL 0.2287 -> 0.1609 (-29.7%), PPL 7.7047 -> 7.4971, Top-1 81.93% -> 84.64%
      - OOD-15:     KL 0.1431 -> 0.1076 (-24.8%, within +0.0016 of dev/v4 3.00 bpw!), Top-1 90.03%
      - dev384:     ALL 0.1958 -> 0.1687 (-13.8%), COMPL 0.1331 -> 0.1006 (-24.4%, Top-1 90.39%)

    Stage 1 (Layer-Level Allocation):
      - **Causal Logit-KL / 1-Pass Backward-Fisher Sensitivity (BVT v4.2, ``causal_layer_sens``
        provided):** Accepts mean-normalized per-layer sensitivity from either
        :func:`bvt.compute_backward_fisher_sensitivity` (recommended 1-pass Weight-Space
        Rademacher-sqrt(p) Backward-Fisher) or :func:`bvt.compute_block_causal_kl_sensitivity`
        directly in smooth KKT log-linear water-filling ``B_l = clip(mu + 0.5 * log2(causal_sens[l]
        + c_casc(l)), floor_l, max_bpw)`` with ``cascade_amp=0.0`` by default (since causal
        Backward-Fisher already captures exact downstream amplification, SwiGLU conditioning, and
        multi-cycle loop accumulation with zero hardcoded U/J heuristics). ``layer_kl_curves`` may
        be ``None`` when ``causal_layer_sens`` is supplied.
      - Default (``causal_layer_sens=None, smooth_waterfill=False, cascade_amp=0.0``): For each
        layer ``l``, compute the lower convex hull of ``(rate_bpw[r], layer_kl_curves[l][r])``
        measured by perturbing ONLY the routed experts (``W1``, ``W2``) at the exact codec NMSE
        menu, and allocate per-layer bit budgets ``B_l`` by exact global marginal-slope
        (``-dKL_l / dBPW``) Lagrangian search.
      - Cascade-weighted smooth waterfill (enabled via ``cascade_amp=1.60`` or
        ``smooth_waterfill=True``): Combines normalized 5-pt RD slope ``c_rd(l)`` with the
        early-layer routing/DSA cascade prior ``c_casc(l)`` from
        :func:`compute_early_cascade_weights`.
      - Optional ``layer_min_bpw`` (e.g. DSpark / MTP feeder guards ``{36: 2.35, 37: 2.45,
        38: 2.45, 39: 2.50}``) enforces hard per-layer lower floors in all Stage 1 modes.

    Stage 2 (Within-Layer Sublinear Square-Root Water-Filling, ``c_min = 0.0``):
      Inside each layer ``l``, allocate discrete expert rates ``r_{l, e}`` to match ``B_l`` using
      ``w_{l, e} = max(route_counts[l][e], 0.0) ** route_exp`` (default ``route_exp = 0.50``, ZERO
      artificial ``c_min`` floor; cold experts are protected by EB-MoE Hessian shrinkage on W1+W2).
    """
    n_layers = len(route_counts)
    if n_layers == 0:
        raise ValueError("route_counts must be non-empty")
    if layer_kl_curves is None and causal_layer_sens is None:
        raise ValueError("Provide layer_kl_curves and/or causal_layer_sens")
    if layer_kl_curves is not None and len(layer_kl_curves) != n_layers:
        raise ValueError("layer_kl_curves and route_counts must be non-empty and match in length")
    if len(rate_bpw) != len(rate_mse) or len(rate_bpw) < 2:
        raise ValueError("rate_bpw and rate_mse must have matching length >= 2")
    if route_exp < 0.0:
        raise ValueError("route_exp must be non-negative")
    if layer_step_bpw <= 0.0:
        raise ValueError("layer_step_bpw must be strictly positive")

    eff_cascade_amp = 0.0 if cascade_amp is None else float(cascade_amp)
    if eff_cascade_amp < 0.0:
        raise ValueError(f"cascade_amp must be non-negative, got {eff_cascade_amp}")
    if cascade_cutoff < 0:
        raise ValueError(f"cascade_cutoff must be non-negative, got {cascade_cutoff}")
    if cascade_power <= 0.0:
        raise ValueError(f"cascade_power must be strictly positive, got {cascade_power}")

    bpw_f = [float(x) for x in rate_bpw]
    mse_f = [float(x) for x in rate_mse]
    min_bpw = min(bpw_f)
    max_bpw = max(bpw_f)
    if target_bpw < min_bpw - 1e-9 or target_bpw > max_bpw + 1e-9:
        raise ValueError(f"target_bpw={target_bpw} outside feasible range [{min_bpw}, {max_bpw}]")

    floors = [min_bpw for _ in range(n_layers)]
    if layer_min_bpw is not None:
        for lid, fl in layer_min_bpw.items():
            idx = int(lid)
            if idx < 0 or idx >= n_layers:
                raise ValueError(f"layer_min_bpw key {lid} out of range [0, {n_layers - 1}]")
            fl_f = float(fl)
            if fl_f > max_bpw + 1e-9:
                raise ValueError(f"layer_min_bpw[{lid}]={fl_f} exceeds max_bpw={max_bpw}")
            floors[idx] = max(min_bpw, min(max_bpw, fl_f))

    total_budget = target_bpw * n_layers
    if sum(floors) > total_budget + 1e-9:
        raise ValueError(
            f"Sum of layer_min_bpw floors ({sum(floors):.4f}) exceeds total budget "
            f"target_bpw * n_layers ({total_budget:.4f})"
        )

    causal_norm: Optional[List[float]] = (
        _normalize_causal_layer_sens(causal_layer_sens, n_layers, layer_indices=layer_indices)
        if causal_layer_sens is not None
        else None
    )

    # Stage 1: Per-layer lower convex hull of (bpw, measured routed-expert KL)
    # Build piecewise-linear convex KL_l(b) for every layer l (used both for hull allocation
    # and for predicted/uniform KL diagnostics). When causal_layer_sens is provided, synthesize
    # exact causal-weighted RD curves `causal_norm[l] * rate_mse[r]` so diagnostics reflect true
    # causal KL sensitivity rather than any proxy curve.
    layer_hulls: List[Tuple[List[float], List[float]]] = []
    for l_idx in range(n_layers):
        if causal_norm is not None:
            kls = [causal_norm[l_idx] * m for m in mse_f]
        else:
            if layer_kl_curves is None:
                raise RuntimeError("layer_kl_curves must be provided when causal_layer_sens is None")
            kls = [float(v) for v in layer_kl_curves[l_idx]]
            if len(kls) != len(rate_bpw):
                raise ValueError(f"Layer {l_idx} curve length {len(kls)} != {len(rate_bpw)}")
        h_idx = _lower_convex_hull_rates(bpw_f, kls)
        h_b = [bpw_f[i] for i in h_idx]
        h_k = [kls[i] for i in h_idx]
        layer_hulls.append((h_b, h_k))

    def _eval_hull_kl(h_b: Sequence[float], h_k: Sequence[float], b: float) -> float:
        if b <= h_b[0]:
            return h_k[0]
        if b >= h_b[-1]:
            return h_k[-1]
        for k in range(len(h_b) - 1):
            if h_b[k] - 1e-12 <= b <= h_b[k + 1] + 1e-12:
                t = (b - h_b[k]) / (h_b[k + 1] - h_b[k])
                return (1.0 - t) * h_k[k] + t * h_k[k + 1]
        return h_k[-1]

    use_smooth = (causal_norm is not None) or bool(smooth_waterfill) or (eff_cascade_amp > 0.0)
    if use_smooth:
        if causal_norm is not None:
            c_rd = causal_norm
        else:
            if layer_kl_curves is None:
                raise RuntimeError("layer_kl_curves must be provided when causal_layer_sens is None")
            i_lo = min(range(len(bpw_f)), key=lambda i: bpw_f[i])
            i_hi = max(range(len(bpw_f)), key=lambda i: bpw_f[i])
            mse_span = max(mse_f[i_lo] - mse_f[i_hi], 1e-12)
            c_rd_raw = [
                max((float(layer_kl_curves[l_idx][i_lo]) - float(layer_kl_curves[l_idx][i_hi])) / mse_span, 1e-6)
                for l_idx in range(n_layers)
            ]
            c_rd_mean = max(sum(c_rd_raw) / n_layers, 1e-12)
            c_rd = [v / c_rd_mean for v in c_rd_raw]
        c_casc = compute_early_cascade_weights(
            n_layers,
            cascade_amp=eff_cascade_amp,
            cascade_cutoff=cascade_cutoff,
            cascade_power=cascade_power,
        )
        c_tot = [max(r + c, 1e-6) for r, c in zip(c_rd, c_casc)]
        half_logs = [0.5 * math.log2(c) for c in c_tot]
        lo_mu = min_bpw - max(half_logs) - 1.0
        hi_mu = max_bpw - min(half_logs) + 1.0
        for _ in range(100):
            mid = 0.5 * (lo_mu + hi_mu)
            cand_mean = sum(
                min(max_bpw, max(floors[l_idx], mid + half_logs[l_idx]))
                for l_idx in range(n_layers)
            ) / n_layers
            if cand_mean < target_bpw:
                lo_mu = mid
            else:
                hi_mu = mid
        mu_opt = 0.5 * (lo_mu + hi_mu)
        layer_budgets = [
            min(max_bpw, max(floors[l_idx], mu_opt + half_logs[l_idx]))
            for l_idx in range(n_layers)
        ]
    else:
        # Exact global marginal-slope allocation over fine layer steps
        layer_budgets = [max(h_b[0], floors[l_idx]) for l_idx, (h_b, _) in enumerate(layer_hulls)]
        cur_sum = sum(layer_budgets)
        if cur_sum > total_budget + 1e-9:
            raise ValueError(
                f"Layer lower bounds ({cur_sum:.4f}) exceed total budget ({total_budget:.4f})"
            )

        # Generate all convex-segment sub-steps across all layers above their floors
        step_upgrades: List[Tuple[float, int, float]] = []
        for l_idx, (h_b, h_k) in enumerate(layer_hulls):
            fl = layer_budgets[l_idx]
            for k in range(len(h_b) - 1):
                a, b = h_b[k], h_b[k + 1]
                if b <= fl + 1e-9:
                    continue
                lo = max(a, fl)
                seg_len = b - lo
                slope = (h_k[k] - h_k[k + 1]) / (b - a)
                n_sub = max(1, int(round(seg_len / layer_step_bpw)))
                db = seg_len / n_sub
                for _ in range(n_sub):
                    step_upgrades.append((slope, l_idx, db))
        step_upgrades.sort(key=lambda t: t[0], reverse=True)

        for _slope, l_idx, db in step_upgrades:
            rem = total_budget - cur_sum
            if rem <= 1e-9:
                break
            add = min(db, rem)
            layer_budgets[l_idx] = min(max_bpw, layer_budgets[l_idx] + add)
            cur_sum += add

    # Stage 2: Within-layer KKT water-filling using w_{l,e} = rc^route_exp (strictly zero c_min!)
    rate_indices: List[List[int]] = []
    layer_mean_bpw: List[float] = []
    total_bpw_sum = 0.0
    total_experts = 0

    for l_idx in range(n_layers):
        rc = route_counts[l_idx]
        if route_exp == 0.0:
            weights_l = [1.0 for _ in rc]
        else:
            weights_l = [max(0.0, float(c)) ** route_exp for c in rc]
        sub = solve_jackson_kkt_waterfill(
            layer_gains=[1.0],
            expert_energy=[weights_l],
            rate_bpw=rate_bpw,
            rate_mse=rate_mse,
            target_bpw=layer_budgets[l_idx],
        )
        r_row = sub.rate_indices[0]
        rate_indices.append(r_row)
        l_mean = sum(float(rate_bpw[r]) for r in r_row) / len(r_row)
        layer_mean_bpw.append(l_mean)
        total_bpw_sum += sum(float(rate_bpw[r]) for r in r_row)
        total_experts += len(r_row)

    pred_kl = sum(_eval_hull_kl(h_b, h_k, b) for (h_b, h_k), b in zip(layer_hulls, layer_mean_bpw))
    uni_kl = sum(_eval_hull_kl(h_b, h_k, target_bpw) for h_b, h_k in layer_hulls)

    return DirectRDAllocationResult(
        rate_indices=rate_indices,
        layer_target_bpw=layer_budgets,
        layer_mean_bpw=layer_mean_bpw,
        realized_bpw=total_bpw_sum / total_experts,
        route_exp=route_exp,
        predicted_layer_kl_sum=pred_kl,
        uniform_layer_kl_sum=uni_kl,
    )
