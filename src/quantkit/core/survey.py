# SPDX-License-Identifier: Apache-2.0
"""Zero-magic-number BPW Operating-Point Survey (`quantkit bpw-survey`).

Evaluates a protocol's exact Joint Global KKT rate-distortion frontier across a
requested (or menu-derived) bitrate sweep, reporting exact TP-sharded weight
storage, VRAM/KV headroom, dual-plane compute/bandwidth tradeoffs, and geometric
Pareto knee recommendations.

Key architectural guarantees:
  - Reuses `ModelAdapter.inspect_model()`, `QuantProtocol`, and
    `solve_joint_kkt_allocation()` directly — zero duplicated KKT math.
  - When `--sensitivity` is provided, runs 100% on CPU in < 1 second.
  - When `--calib` is provided without `--sensitivity`, computes 1-pass
    Weight-Space Backward-Fisher sensitivity (`rademacher_sqrt_p`, frozen
    weights) and writes `layer_sensitivity.json` (`LoadedSensitivityJsonProfile`-
    compatible) for zero-waste reuse by `quantkit quant --sensitivity ...`.
  - Fail-closed validation on all inputs (`bpw <= 0`, `gpu_vram_gb <= 0`,
    `max_dual_plane_frac not in [0, 1]`, `floor_bpw > max_primary`,
    empty/infeasible grids).
"""

from __future__ import annotations

import inspect
import json
import math
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from quantkit.config import AllocatorPolicy
from quantkit.core.allocator import (
    ROLE_PARAM_UNITS,
    DepthProfileResult,
    compute_expert_sensitivities,
    effective_shard_shapes,
    resolve_depth_profile,
    solve_joint_kkt_allocation,
)
from quantkit.core.protocol import QuantProtocol
from quantkit.core.types import AllocationPlan, ModelSpec, RatePoint

# First-order 2-pass MMA prefill FLOP estimate for dual-plane weights:
# dual-plane matrices run a second lo-plane MMA pass while amortizing activation
# prep and epilogue (`est_prefill_flop_mult = 1.0 + 0.85 * dual_plane_param_frac`).
DUAL_PLANE_PREFILL_SECOND_PASS_WEIGHT: float = 0.85

# Default fraction of `--gpu-vram-gb` reserved for runtime, non-quantized weights,
# and KV-cache headroom when flagging `fits_vram` / `best_vram_fit`.
DEFAULT_VRAM_RESERVE_FRAC: float = 0.10

_BYTES_PER_GIB: float = float(1024**3)
_PARETO_KNEE_MIN_DIST: float = 1e-9
_NON_ROUTED_LINEAR_PREFIXES: Tuple[str, ...] = (
    "self_attn",
    "attn",
    "attention",
    "router",
    "shared_expert",
    "shared_experts",
)


@dataclass(frozen=True)
class SurveyPoint:
    """Exact metrics for one operating point on the BPW sweep."""

    target_bpw: float
    realized_eff_bpw: float
    saturated: bool
    total_linear_gib: float
    per_gpu_gib: float
    kv_headroom_gib: Optional[float]
    fits_vram: Optional[bool]
    dual_plane_param_frac: float
    est_prefill_flop_mult: float
    est_decode_bytes_ratio: float
    predicted_weighted_mse: float
    gap_closed_vs_baseline_pct: float
    marginal_gain_per_0p05_bpw: Optional[float]
    w13_hist: Dict[int, int]
    w2_hist: Dict[int, int]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BpwSurveyResult:
    """Complete output of `run_bpw_survey` / `quantkit bpw-survey`."""

    model_id: str
    protocol: str
    tp: int
    num_layers: int
    quant_layers: int
    num_experts: int
    loop_layers: Tuple[int, ...]
    mtp_layers: Tuple[int, ...]
    sensitivity_source: str
    sensitivity_path: Optional[str]
    floor_bpw: float
    max_dual_plane_frac: float
    gpu_vram_gb: Optional[float]
    vram_reserve_frac: float
    min_feasible_bpw: float
    max_feasible_bpw: float
    baseline: Dict[str, float]
    points: Tuple[SurveyPoint, ...]
    skipped_infeasible: Tuple[Dict[str, Any], ...]
    recommendations: Dict[str, Optional[Dict[str, Any]]]

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["loop_layers"] = list(self.loop_layers)
        data["mtp_layers"] = list(self.mtp_layers)
        data["points"] = list(data["points"])
        data["skipped_infeasible"] = list(data["skipped_infeasible"])
        data["prefill_model"] = (
            f"first-order 2-pass estimate: 1.0 + {DUAL_PLANE_PREFILL_SECOND_PASS_WEIGHT} * dual_plane_param_frac"
        )
        return data

    def format_table(self) -> str:
        """Render a compact, readable CLI summary table and Pareto recommendations."""
        has_vram = self.gpu_vram_gb is not None
        vram_hdr = f" {'kvGiB':>8s} {'fit':>4s}" if has_vram else ""
        header = (
            f"{'target':>7s} {'eff_bpw':>8s} {'totGiB':>8s} {'gpuGiB':>8s}"
            f"{vram_hdr} {'DP%':>6s} {'PF_x':>6s} {'Dec_x':>6s} "
            f"{'wMSE':>10s} {'Gap%':>7s} {'dG/0.05':>8s}"
        )
        lines: List[str] = [
            (
                f"BPW Survey: model={self.model_id} protocol={self.protocol} tp={self.tp} "
                f"layers={self.quant_layers} experts={self.num_experts} "
                f"sens={self.sensitivity_source} floor={self.floor_bpw:.2f} "
                f"max_dp={self.max_dual_plane_frac:.2f}"
            ),
            header,
            "-" * len(header),
        ]

        for pt in self.points:
            mg = (
                f"{pt.marginal_gain_per_0p05_bpw:8.2f}"
                if pt.marginal_gain_per_0p05_bpw is not None
                else f"{'-':>8s}"
            )
            vram_col = ""
            if has_vram:
                kv_s = (
                    f"{pt.kv_headroom_gib:8.2f}"
                    if pt.kv_headroom_gib is not None
                    else f"{'-':>8s}"
                )
                fit_s = "YES" if pt.fits_vram else "NO"
                vram_col = f" {kv_s} {fit_s:>4s}"
            lines.append(
                f"{pt.target_bpw:7.3f} {pt.realized_eff_bpw:8.4f} {pt.total_linear_gib:8.2f} "
                f"{pt.per_gpu_gib:8.2f}{vram_col} {100.0 * pt.dual_plane_param_frac:6.2f} "
                f"{pt.est_prefill_flop_mult:6.3f} {pt.est_decode_bytes_ratio:6.3f} "
                f"{pt.predicted_weighted_mse:10.6f} {pt.gap_closed_vs_baseline_pct:7.2f} {mg}"
            )

        lines.append("")
        lines.append("Recommendations:")
        for key in ("best_single_plane", "best_quality_speed_knee", "best_vram_fit"):
            rec = self.recommendations.get(key)
            if rec is None:
                lines.append(f"  - {key}: none")
            else:
                lines.append(
                    f"  - {key}: target={rec['target_bpw']:.3f} eff={rec['realized_eff_bpw']:.4f} "
                    f"per_gpu={rec['per_gpu_gib']:.2f} GiB DP={100.0 * rec['dual_plane_param_frac']:.2f}% "
                    f"wMSE={rec['predicted_weighted_mse']:.6f} gap={rec['gap_closed_vs_baseline_pct']:.2f}%"
                )
        return "\n".join(lines)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{path.name}.{os.getpid()}"
    data = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    with tmp.open("w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def parse_bpw_grid(bpw_arg: Optional[str]) -> Optional[List[float]]:
    """Parse comma-separated `--bpw` values fail-closed (finite, strictly positive)."""
    if bpw_arg is None:
        return None
    raw_tokens = [tok.strip() for tok in str(bpw_arg).split(",")]
    if not raw_tokens or any(tok == "" for tok in raw_tokens):
        raise ValueError(
            f"Invalid --bpw specification {bpw_arg!r}: expected comma-separated positive floats"
        )
    vals: List[float] = []
    for tok in raw_tokens:
        try:
            v = float(tok)
        except ValueError as exc:
            raise ValueError(
                f"Invalid --bpw value {tok!r}: must be a finite positive number"
            ) from exc
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"Invalid --bpw value {v!r}: must be finite and > 0")
        vals.append(v)
    return sorted(set(vals))


def _validate_survey_inputs(
    *,
    model_spec: ModelSpec,
    floor_bpw: float,
    max_dual_plane_frac: float,
    gpu_vram_gb: Optional[float],
    vram_reserve_frac: float,
    bpw_grid: Optional[Sequence[float]],
) -> List[int]:
    if int(model_spec.tp_size) < 1:
        raise ValueError(f"model_spec.tp_size must be >= 1, got {model_spec.tp_size}")
    if int(model_spec.h_dim) <= 0 or int(model_spec.i_full) <= 0:
        raise ValueError(
            f"model_spec must declare positive h_dim and i_full, "
            f"got h_dim={model_spec.h_dim}, i_full={model_spec.i_full}"
        )
    mtp_set = set(model_spec.mtp_layers)
    main_layers = [int(l) for l in model_spec.quant_layers if int(l) not in mtp_set]
    if not main_layers:
        raise ValueError("model_spec.quant_layers has no non-MTP layers to survey")

    if not math.isfinite(floor_bpw) or floor_bpw <= 0.0:
        raise ValueError(f"floor_bpw must be finite and > 0, got {floor_bpw!r}")
    if (
        not math.isfinite(max_dual_plane_frac)
        or max_dual_plane_frac < 0.0
        or max_dual_plane_frac > 1.0
    ):
        raise ValueError(
            f"max_dual_plane_frac must be finite and in [0.0, 1.0], got {max_dual_plane_frac!r}"
        )
    if gpu_vram_gb is not None and (
        not math.isfinite(gpu_vram_gb) or gpu_vram_gb <= 0.0
    ):
        raise ValueError(
            f"gpu_vram_gb must be finite and > 0 when set, got {gpu_vram_gb!r}"
        )
    if (
        not math.isfinite(vram_reserve_frac)
        or vram_reserve_frac < 0.0
        or vram_reserve_frac >= 1.0
    ):
        raise ValueError(
            f"vram_reserve_frac must be finite and in [0.0, 1.0), got {vram_reserve_frac!r}"
        )

    if bpw_grid is not None:
        if len(bpw_grid) == 0:
            raise ValueError("bpw_grid must be non-empty when explicitly provided")
        for b in bpw_grid:
            bf = float(b)
            if not math.isfinite(bf) or bf <= 0.0:
                raise ValueError(f"Every bpw value must be finite and > 0, got {b!r}")
    return main_layers


def _compute_bpw_bounds(
    *,
    protocol: QuantProtocol,
    model_spec: ModelSpec,
    protocol_options: Mapping[str, Any],
    main_layers: Sequence[int],
    floor_bpw: float,
    max_dual_plane_frac: float,
    min_rate_loop_bpw: Optional[float] = None,
    loop_pole_layers: Sequence[int] = (),
) -> Tuple[float, float, float, List[RatePoint], List[RatePoint]]:
    """Compute exact `(min_feasible_bpw, max_primary_eff_bpw, max_feasible_bpw, primary_pts, vernier_pts)`."""
    menu = list(protocol.rate_menu(protocol_options))
    if not menu:
        raise ValueError(f"Protocol {protocol.name!r} returned an empty rate_menu()")

    _, (w13_rows, w13_cols), (w2_rows, w2_cols) = effective_shard_shapes(
        protocol, model_spec, protocol_options
    )

    def _mean_eff(rid: int, code_bpw: float) -> float:
        ov13 = float(protocol.overhead_bpw(rid, w13_rows, w13_cols, protocol_options))
        ov2 = float(protocol.overhead_bpw(rid, w2_rows, w2_cols, protocol_options))
        return code_bpw + (2.0 * ov13 + 1.0 * ov2) / 3.0

    if len(menu) == 1:
        only = menu[0]
        if float(floor_bpw) > float(only.code_bpw) + 1e-9:
            raise ValueError(
                f"floor_bpw={floor_bpw} exceeds protocol {protocol.name!r} rate code_bpw={only.code_bpw}"
            )
        eff = _mean_eff(only.rate_id, float(only.code_bpw))
        return eff, eff, eff, [only], []

    primary_pts = sorted(
        [rp for rp in menu if rp.group == "primary"], key=lambda r: r.code_bpw
    )
    vernier_pts = sorted(
        [rp for rp in menu if rp.group != "primary"], key=lambda r: r.code_bpw
    )
    if not primary_pts:
        primary_pts = sorted(menu, key=lambda r: r.code_bpw)
        vernier_pts = []

    max_primary_code = float(primary_pts[-1].code_bpw)
    if float(floor_bpw) > max_primary_code + 1e-9:
        raise ValueError(
            f"floor_bpw={floor_bpw} exceeds protocol {protocol.name!r} highest primary code_bpw={max_primary_code}"
        )

    loop_set = set(model_spec.loop_layers) | {int(l) for l in loop_pole_layers}
    min_sum = 0.0
    for lay in main_layers:
        eff_floor = float(floor_bpw)
        if min_rate_loop_bpw is not None and lay in loop_set:
            eff_floor = max(eff_floor, float(min_rate_loop_bpw))
            if eff_floor > max_primary_code + 1e-9:
                raise ValueError(
                    f"min_rate_loop_bpw={min_rate_loop_bpw} exceeds protocol {protocol.name!r} "
                    f"highest primary code_bpw={max_primary_code}"
                )
        first = next(rp for rp in primary_pts if rp.code_bpw >= eff_floor - 1e-9)
        min_sum += _mean_eff(first.rate_id, float(first.code_bpw))
    min_feasible = min_sum / float(len(main_layers))

    p_top = primary_pts[-1]
    max_primary_eff = _mean_eff(p_top.rate_id, float(p_top.code_bpw))
    if max_dual_plane_frac > 0.0 and vernier_pts:
        # Quantize achievable dual-plane param units to discrete (w13=2, w2=1) granularity.
        total_units = 3 * len(main_layers) * max(int(model_spec.num_experts), 1)
        max_dp_units = int(math.floor(max_dual_plane_frac * total_units + 1e-9))
        eff_dp_frac = max_dp_units / float(total_units)
        v_top = vernier_pts[-1]
        max_vern_eff = _mean_eff(v_top.rate_id, float(v_top.code_bpw))
        max_feasible = (
            1.0 - eff_dp_frac
        ) * max_primary_eff + eff_dp_frac * max_vern_eff
    else:
        max_feasible = max_primary_eff
    return min_feasible, max_primary_eff, max_feasible, primary_pts, vernier_pts


def _auto_grid_from_bounds(
    *,
    min_feas: float,
    max_prim_eff: float,
    max_feas: float,
    primary_pts: Sequence[RatePoint],
    vernier_pts: Sequence[RatePoint],
    max_dual_plane_frac: float,
) -> List[float]:
    if max_feas <= min_feas + 1e-6:
        return [round(min_feas + 1e-5, 5)]

    cands: List[float] = [round(min_feas + 1e-4, 4)]
    for rp in primary_pts:
        cb = float(rp.code_bpw)
        if cb > min_feas + 1e-3 and cb < max_prim_eff - 1e-3:
            cands.append(round(cb, 4))
    cands.append(round(max_prim_eff + 1e-4, 4))

    if max_dual_plane_frac > 0.0 and vernier_pts and max_feas > max_prim_eff + 1e-3:
        span = max_feas - max_prim_eff
        for frac in (0.25, 0.50, 0.75, 1.0):
            cands.append(round(max_prim_eff + frac * span, 4))

    cands.sort()
    grid: List[float] = []
    for val in cands:
        if val < min_feas - 1e-6:
            continue
        if not grid or abs(val - grid[-1]) >= 1e-3:
            grid.append(val)
    return grid


def build_auto_bpw_grid(
    *,
    protocol: QuantProtocol,
    model_spec: ModelSpec,
    protocol_options: Mapping[str, Any],
    floor_bpw: float = 2.0,
    max_dual_plane_frac: float = 0.10,
    min_rate_loop_bpw: Optional[float] = None,
    loop_pole_layers: Sequence[int] = (),
) -> List[float]:
    """Derive a clean, feasible, sorted BPW sweep strictly from `protocol.rate_menu()`."""
    main_layers = _validate_survey_inputs(
        model_spec=model_spec,
        floor_bpw=floor_bpw,
        max_dual_plane_frac=max_dual_plane_frac,
        gpu_vram_gb=None,
        vram_reserve_frac=DEFAULT_VRAM_RESERVE_FRAC,
        bpw_grid=None,
    )
    min_feas, max_prim_eff, max_feas, primary_pts, vernier_pts = _compute_bpw_bounds(
        protocol=protocol,
        model_spec=model_spec,
        protocol_options=protocol_options,
        main_layers=main_layers,
        floor_bpw=floor_bpw,
        max_dual_plane_frac=max_dual_plane_frac,
        min_rate_loop_bpw=min_rate_loop_bpw,
        loop_pole_layers=loop_pole_layers,
    )
    return _auto_grid_from_bounds(
        min_feas=min_feas,
        max_prim_eff=max_prim_eff,
        max_feas=max_feas,
        primary_pts=primary_pts,
        vernier_pts=vernier_pts,
        max_dual_plane_frac=max_dual_plane_frac,
    )


def _rec_entry(pt: SurveyPoint) -> Dict[str, Any]:
    return {
        "target_bpw": pt.target_bpw,
        "realized_eff_bpw": pt.realized_eff_bpw,
        "per_gpu_gib": pt.per_gpu_gib,
        "kv_headroom_gib": pt.kv_headroom_gib,
        "dual_plane_param_frac": pt.dual_plane_param_frac,
        "predicted_weighted_mse": pt.predicted_weighted_mse,
        "gap_closed_vs_baseline_pct": pt.gap_closed_vs_baseline_pct,
    }


def compute_pareto_recommendations(
    points: Sequence[SurveyPoint],
    *,
    gpu_vram_gb: Optional[float] = None,
) -> Dict[str, Optional[Dict[str, Any]]]:
    """Deterministic geometric Pareto knee & constraint recommendations (zero magic numbers)."""
    if not points:
        return {
            "best_single_plane": None,
            "best_quality_speed_knee": None,
            "best_vram_fit": None,
        }

    # 1) Best single-plane: highest quality (lowest wMSE, tie-break lowest eff bpw, target_bpw) with DP == 0
    sp_pts = [pt for pt in points if pt.dual_plane_param_frac == 0.0]
    best_sp = (
        min(
            sp_pts,
            key=lambda p: (p.predicted_weighted_mse, p.realized_eff_bpw, p.target_bpw),
        )
        if sp_pts
        else None
    )

    # 2) Strict Pareto frontier: ascending realized_eff_bpw, strictly decreasing wMSE
    ordered = sorted(
        points,
        key=lambda p: (p.realized_eff_bpw, p.predicted_weighted_mse, p.target_bpw),
    )
    frontier: List[SurveyPoint] = []
    for pt in ordered:
        if not frontier:
            frontier.append(pt)
            continue
        prev = frontier[-1]
        if abs(pt.realized_eff_bpw - prev.realized_eff_bpw) <= 1e-9:
            if pt.predicted_weighted_mse < prev.predicted_weighted_mse:
                frontier[-1] = pt
            continue
        if pt.predicted_weighted_mse < prev.predicted_weighted_mse - 1e-15:
            frontier.append(pt)

    # Discrete maximum perpendicular distance to chord on normalized (bpw, log(wMSE)) frontier
    if len(frontier) == 1:
        knee_pt = frontier[0]
    elif len(frontier) == 2:
        knee_pt = frontier[-1]
    else:
        xs = [p.realized_eff_bpw for p in frontier]
        ys = [math.log(max(p.predicted_weighted_mse, 1e-18)) for p in frontier]
        x_span = max(xs[-1] - xs[0], 1e-12)
        y_span = max(ys[0] - ys[-1], 1e-12)
        best_idx = -1
        best_dist = -float("inf")
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        for idx in range(1, len(frontier) - 1):
            xn = (xs[idx] - xs[0]) / x_span
            yn = (ys[idx] - ys[-1]) / y_span
            # Positive when strictly below the chord connecting (0, 1) and (1, 0)
            dist = (1.0 - xn - yn) * inv_sqrt2
            if dist > best_dist + 1e-15:
                best_dist = dist
                best_idx = idx
        knee_pt = (
            frontier[best_idx]
            if (best_idx > 0 and best_dist > _PARETO_KNEE_MIN_DIST)
            else frontier[-1]
        )

    # 3) Best VRAM fit (only when gpu_vram_gb is specified)
    best_vram: Optional[SurveyPoint] = None
    if gpu_vram_gb is not None:
        fit_pts = [pt for pt in points if pt.fits_vram is True]
        if fit_pts:
            best_vram = min(
                fit_pts,
                key=lambda p: (
                    p.predicted_weighted_mse,
                    p.realized_eff_bpw,
                    p.target_bpw,
                ),
            )

    return {
        "best_single_plane": _rec_entry(best_sp) if best_sp is not None else None,
        "best_quality_speed_knee": _rec_entry(knee_pt),
        "best_vram_fit": _rec_entry(best_vram) if best_vram is not None else None,
    }


def _evaluate_plan_metrics(
    *,
    plan: AllocationPlan,
    protocol: QuantProtocol,
    model_spec: ModelSpec,
    protocol_options: Mapping[str, Any],
    by_id: Mapping[int, RatePoint],
    main_layers: Sequence[int],
    expert_sens: Mapping[int, Sequence[float]],
    depth_result: DepthProfileResult,
) -> Tuple[float, float, float, Dict[int, int], Dict[int, int]]:
    """Return `(total_linear_gib, dual_plane_param_frac, predicted_weighted_mse, w13_hist, w2_hist)`."""
    _, (w13_rows, w13_cols), (w2_rows, w2_cols) = effective_shard_shapes(
        protocol, model_spec, protocol_options
    )
    i_full = int(model_spec.i_full)
    h_dim = int(model_spec.h_dim)
    w13_params_per_expert = float(2 * i_full * h_dim)
    w2_params_per_expert = float(i_full * h_dim)

    def _tot_bpw(role: str, rid: int) -> float:
        rp = by_id[rid]
        if role == "w13":
            ov = protocol.overhead_bpw(rid, w13_rows, w13_cols, protocol_options)
        else:
            ov = protocol.overhead_bpw(rid, w2_rows, w2_cols, protocol_options)
        return float(rp.code_bpw) + float(ov)

    total_bits = 0.0
    for lplan in plan.layers.values():
        for r in lplan.role_rates["w13"]:
            total_bits += _tot_bpw("w13", r) * w13_params_per_expert
        for r in lplan.role_rates["w2"]:
            total_bits += _tot_bpw("w2", r) * w2_params_per_expert
    total_linear_gib = total_bits / (8.0 * _BYTES_PER_GIB)

    w13_hist: Dict[int, int] = {}
    w2_hist: Dict[int, int] = {}
    dp_units = 0.0
    tot_units = 0.0
    weighted_dist_sum = 0.0
    weight_sum = 0.0
    kl_curves = depth_result.layer_kl_curves or {}

    for lay in main_layers:
        lplan = plan.layers[lay]
        sens_l = expert_sens[lay]
        kl_l = kl_curves.get(lay)
        for role, hist in (("w13", w13_hist), ("w2", w2_hist)):
            p_unit = ROLE_PARAM_UNITS[role]
            for e_idx, rid in enumerate(lplan.role_rates[role]):
                rp = by_id[rid]
                hist[rid] = hist.get(rid, 0) + 1
                tot_units += p_unit
                if rp.group != "primary":
                    dp_units += p_unit
                dist = (
                    float(kl_l[rid])
                    if (kl_l is not None and rid in kl_l)
                    else float(rp.n01_mse)
                )
                w_e = float(sens_l[e_idx]) * p_unit
                weighted_dist_sum += w_e * dist
                weight_sum += w_e

    dp_frac = dp_units / max(tot_units, 1e-12)
    if weight_sum > 0.0:
        pred_wmse = weighted_dist_sum / weight_sum
    else:
        unweighted = 0.0
        for lay in main_layers:
            lplan = plan.layers[lay]
            for role in ("w13", "w2"):
                p_unit = ROLE_PARAM_UNITS[role]
                for rid in lplan.role_rates[role]:
                    unweighted += p_unit * float(by_id[rid].n01_mse)
        pred_wmse = unweighted / max(tot_units, 1e-12)

    return (
        total_linear_gib,
        dp_frac,
        pred_wmse,
        dict(sorted(w13_hist.items())),
        dict(sorted(w2_hist.items())),
    )


def run_bpw_survey(
    *,
    protocol: QuantProtocol,
    model_spec: ModelSpec,
    protocol_options: Mapping[str, Any],
    bpw_grid: Optional[Sequence[float]] = None,
    route_counts: Optional[Mapping[int, Sequence[float]]] = None,
    sensitivity_path: Optional[Path] = None,
    depth_profile: str = "auto",
    floor_bpw: float = 2.0,
    max_dual_plane_frac: float = 0.10,
    gpu_vram_gb: Optional[float] = None,
    vram_reserve_frac: float = DEFAULT_VRAM_RESERVE_FRAC,
    base_policy: Optional[AllocatorPolicy] = None,
    depth_result: Optional[DepthProfileResult] = None,
    out_dir: Optional[Path] = None,
) -> BpwSurveyResult:
    """Run a zero-magic-number BPW sweep reusing `solve_joint_kkt_allocation()`."""
    main_layers = _validate_survey_inputs(
        model_spec=model_spec,
        floor_bpw=floor_bpw,
        max_dual_plane_frac=max_dual_plane_frac,
        gpu_vram_gb=gpu_vram_gb,
        vram_reserve_frac=vram_reserve_frac,
        bpw_grid=bpw_grid,
    )
    if sensitivity_path is not None and not Path(sensitivity_path).is_file():
        raise FileNotFoundError(f"Sensitivity JSON not found: {sensitivity_path}")

    menu = list(protocol.rate_menu(protocol_options))
    if not menu:
        raise ValueError(f"Protocol {protocol.name!r} returned an empty rate_menu()")
    by_id: Dict[int, RatePoint] = {rp.rate_id: rp for rp in menu}

    # Build AllocatorPolicy (single source of truth for layer_sens_power in LoadedSensitivityJsonProfile)
    if base_policy is not None:
        policy = replace(
            base_policy,
            depth_profile=depth_profile,
            sensitivity_path=str(sensitivity_path)
            if sensitivity_path is not None
            else base_policy.sensitivity_path,
            min_rate_bpw=float(floor_bpw),
            max_dual_plane_param_frac=float(max_dual_plane_frac),
        )
    else:
        policy = AllocatorPolicy(
            depth_profile=depth_profile,
            sensitivity_path=str(sensitivity_path)
            if sensitivity_path is not None
            else None,
            min_rate_bpw=float(floor_bpw),
            max_dual_plane_param_frac=float(max_dual_plane_frac),
        )

    if depth_result is None:
        prof = resolve_depth_profile(policy, menu)
        depth_result = prof.compute(main_layers, model_spec, policy, menu)

    n_experts = max(int(model_spec.num_experts), 1)
    rc_map: Dict[int, List[float]] = {
        lay: (
            [float(x) for x in route_counts[lay]]
            if (route_counts is not None and lay in route_counts)
            else [1.0] * n_experts
        )
        for lay in main_layers
    }
    expert_sens = compute_expert_sensitivities(
        main_layers, n_experts, rc_map, depth_result, policy
    )

    min_feas, max_prim_eff, max_feas, primary_pts, vernier_pts = _compute_bpw_bounds(
        protocol=protocol,
        model_spec=model_spec,
        protocol_options=protocol_options,
        main_layers=main_layers,
        floor_bpw=floor_bpw,
        max_dual_plane_frac=max_dual_plane_frac,
        min_rate_loop_bpw=policy.min_rate_loop_bpw,
        loop_pole_layers=policy.loop_pole_layers,
    )

    if bpw_grid is None:
        grid = _auto_grid_from_bounds(
            min_feas=min_feas,
            max_prim_eff=max_prim_eff,
            max_feas=max_feas,
            primary_pts=primary_pts,
            vernier_pts=vernier_pts,
            max_dual_plane_frac=max_dual_plane_frac,
        )
    else:
        grid = sorted({float(b) for b in bpw_grid})

    tp = max(int(model_spec.tp_size), 1)
    usable_vram_gib = (
        float(gpu_vram_gb) * (1.0 - float(vram_reserve_frac))
        if gpu_vram_gb is not None
        else None
    )

    points: List[SurveyPoint] = []
    skipped: List[Dict[str, Any]] = []
    base_bpw: Optional[float] = None
    base_mse: Optional[float] = None
    prev_bpw: Optional[float] = None
    prev_gap: Optional[float] = None

    for target_b in grid:
        try:
            plan = solve_joint_kkt_allocation(
                protocol=protocol,
                model_spec=model_spec,
                route_counts=rc_map,
                target_bpw=target_b,
                policy=policy,
                protocol_options=protocol_options,
                depth_result=depth_result,
            )
        except ValueError as exc:
            skipped.append({"target_bpw": float(target_b), "reason": str(exc)})
            continue

        # Single-rate protocols do not raise in solve_joint_kkt_allocation when target_bpw < realized.
        if plan.realized_eff_bpw > float(target_b) + 1e-6:
            skipped.append(
                {
                    "target_bpw": float(target_b),
                    "reason": (
                        f"target_bpw={target_b:.4f} is below protocol minimum feasible "
                        f"effective bpw={plan.realized_eff_bpw:.4f}"
                    ),
                }
            )
            continue

        tot_gib, dp_frac, pred_wmse, w13_hist, w2_hist = _evaluate_plan_metrics(
            plan=plan,
            protocol=protocol,
            model_spec=model_spec,
            protocol_options=protocol_options,
            by_id=by_id,
            main_layers=main_layers,
            expert_sens=expert_sens,
            depth_result=depth_result,
        )
        eff_b = float(plan.realized_eff_bpw)
        per_gpu_gib = tot_gib / float(tp)
        kv_headroom = (
            (float(gpu_vram_gb) - per_gpu_gib) if gpu_vram_gb is not None else None
        )
        fits_vram = (
            (per_gpu_gib <= usable_vram_gib) if usable_vram_gib is not None else None
        )

        if base_bpw is None or base_mse is None:
            base_bpw = max(eff_b, 1e-12)
            base_mse = pred_wmse
            marg: Optional[float] = None
        else:
            db = eff_b - float(prev_bpw)
            gap_now = (
                (100.0 * (base_mse - pred_wmse) / base_mse) if base_mse > 0.0 else 0.0
            )
            marg = ((gap_now - float(prev_gap)) * (0.05 / db)) if db > 1e-9 else 0.0

        gap_pct = (100.0 * (base_mse - pred_wmse) / base_mse) if base_mse > 0.0 else 0.0
        dec_ratio = eff_b / base_bpw
        prev_bpw = eff_b
        prev_gap = gap_pct

        points.append(
            SurveyPoint(
                target_bpw=round(float(target_b), 6),
                realized_eff_bpw=round(eff_b, 6),
                saturated=bool(plan.summary.get("saturated", False)),
                total_linear_gib=round(tot_gib, 4),
                per_gpu_gib=round(per_gpu_gib, 4),
                kv_headroom_gib=round(kv_headroom, 4)
                if kv_headroom is not None
                else None,
                fits_vram=fits_vram,
                dual_plane_param_frac=round(dp_frac, 6),
                est_prefill_flop_mult=round(
                    1.0 + DUAL_PLANE_PREFILL_SECOND_PASS_WEIGHT * dp_frac, 6
                ),
                est_decode_bytes_ratio=round(dec_ratio, 6),
                predicted_weighted_mse=round(pred_wmse, 8),
                gap_closed_vs_baseline_pct=round(gap_pct, 4),
                marginal_gain_per_0p05_bpw=round(marg, 4) if marg is not None else None,
                w13_hist=w13_hist,
                w2_hist=w2_hist,
            )
        )

    if not points:
        reasons = "; ".join(f"{x['target_bpw']}: {x['reason']}" for x in skipped[:3])
        raise ValueError(
            f"No feasible operating points in bpw_grid={grid} "
            f"(min_feasible_bpw={min_feas:.4f}, floor_bpw={floor_bpw:.4f}). Details: {reasons}"
        )

    recs = compute_pareto_recommendations(points, gpu_vram_gb=gpu_vram_gb)
    used_sens_path = (
        str(policy.sensitivity_path)
        if (depth_result.name == "loaded_json" and policy.sensitivity_path)
        else None
    )
    result = BpwSurveyResult(
        model_id=model_spec.model_id,
        protocol=protocol.name,
        tp=tp,
        num_layers=int(model_spec.num_layers),
        quant_layers=len(main_layers),
        num_experts=n_experts,
        loop_layers=tuple(int(l) for l in model_spec.loop_layers),
        mtp_layers=tuple(int(l) for l in model_spec.mtp_layers),
        sensitivity_source=depth_result.name,
        sensitivity_path=used_sens_path,
        floor_bpw=round(float(floor_bpw), 6),
        max_dual_plane_frac=round(float(max_dual_plane_frac), 6),
        gpu_vram_gb=float(gpu_vram_gb) if gpu_vram_gb is not None else None,
        vram_reserve_frac=round(float(vram_reserve_frac), 6),
        min_feasible_bpw=round(float(min_feas), 6),
        max_feasible_bpw=round(float(max_feas), 6),
        baseline={
            "target_bpw": points[0].target_bpw,
            "realized_eff_bpw": points[0].realized_eff_bpw,
            "predicted_weighted_mse": points[0].predicted_weighted_mse,
        },
        points=tuple(points),
        skipped_infeasible=tuple(skipped),
        recommendations=recs,
    )
    if out_dir is not None:
        _write_json_atomic(Path(out_dir) / "bpw_survey.json", result.to_dict())
    return result


def _is_non_routed_name(name: str) -> bool:
    parts = name.split(".")
    return any(p in _NON_ROUTED_LINEAR_PREFIXES for p in parts)


def _discover_layer_linears(
    model: nn.Module,
    quant_layers: Sequence[int],
    model_spec: ModelSpec,
) -> Tuple[Dict[int, Dict[str, nn.Linear]], nn.Module]:
    """Locate quantized MLP / routed-expert `{layer_idx: {name: nn.Linear}}` and first layer module."""
    container: Any = None
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        container = inner.layers
    elif hasattr(model, "layers"):
        container = getattr(model, "layers")
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        container = model.transformer.h
    if container is None:
        raise ValueError(
            "Unable to auto-discover layer modules on model (expected model.model.layers, "
            "model.layers, or model.transformer.h); pass layer_modules explicitly."
        )

    mlp_attr = str(model_spec.extra.get("mlp_attr") or "mlp")
    is_moe = int(model_spec.num_experts) > 1
    out: Dict[int, Dict[str, nn.Linear]] = {}

    for lay in quant_layers:
        layer_mod = container[int(lay)]
        mlp_mod = getattr(layer_mod, mlp_attr, None)
        if mlp_mod is None:
            for cand in ("mlp", "ffn", "block_sparse_moe"):
                mlp_mod = getattr(layer_mod, cand, None)
                if mlp_mod is not None:
                    mlp_attr = cand
                    break

        if mlp_mod is not None:
            if is_moe:
                experts_mod = getattr(mlp_mod, "experts", None)
                if experts_mod is not None:
                    linears = {
                        f"{mlp_attr}.experts.{name}"
                        if name
                        else f"{mlp_attr}.experts": sub
                        for name, sub in experts_mod.named_modules()
                        if isinstance(sub, nn.Linear)
                    }
                    if not linears:
                        raise ValueError(
                            f"Layer {lay} MoE `{mlp_attr}.experts` contains no nn.Linear submodules "
                            "(likely fused 3D nn.Parameter experts). Pass explicit `layer_modules` or "
                            "a precomputed `--sensitivity layer_sensitivity.json`."
                        )
                else:
                    linears = {
                        f"{mlp_attr}.{name}" if name else mlp_attr: sub
                        for name, sub in mlp_mod.named_modules()
                        if isinstance(sub, nn.Linear)
                        and name != "gate"
                        and not name.endswith(".gate")
                        and not _is_non_routed_name(name)
                    }
                    if not linears:
                        raise ValueError(
                            f"Layer {lay} MoE `{mlp_attr}` contains no routed-expert nn.Linear submodules. "
                            "Pass explicit `layer_modules` or a precomputed `--sensitivity layer_sensitivity.json`."
                        )
            else:
                linears = {
                    f"{mlp_attr}.{name}" if name else mlp_attr: sub
                    for name, sub in mlp_mod.named_modules()
                    if isinstance(sub, nn.Linear)
                }
        else:
            if is_moe:
                raise ValueError(
                    f"Layer {lay} has no `{mlp_attr}` submodule on MoE model; "
                    "pass explicit `layer_modules` or a precomputed `--sensitivity layer_sensitivity.json`."
                )
            linears = {
                name or "linear": sub
                for name, sub in layer_mod.named_modules()
                if isinstance(sub, nn.Linear) and not _is_non_routed_name(name)
            }

        if not linears:
            raise ValueError(
                f"Layer {lay} contains no quantized MLP nn.Linear submodules for Backward-Fisher"
            )
        out[int(lay)] = linears

    first_layer_mod = container[min(int(l) for l in quant_layers)]
    return out, first_layer_mod


def _load_calib_batches(
    calib_path: Path,
    *,
    batch_seqs: int = 1,
    max_seqs: Optional[int] = None,
) -> List[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """Load `(input_ids, valid_mask)` batches from a packed `.pt` calibration file."""
    if not calib_path.is_file():
        raise FileNotFoundError(f"Calibration file not found: {calib_path}")
    payload = torch.load(calib_path, map_location="cpu", weights_only=True)
    if isinstance(payload, torch.Tensor):
        input_ids = payload
        valid_mask: Optional[torch.Tensor] = None
    elif isinstance(payload, Mapping) and "input_ids" in payload:
        input_ids = payload["input_ids"]
        if "attention_mask" in payload and payload["attention_mask"] is not None:
            valid_mask = payload["attention_mask"].to(torch.bool)
        else:
            lens_t = payload.get("real_token_lengths")
            if lens_t is None:
                lens_t = payload.get("real_lens")
            if lens_t is not None:
                real_lens = lens_t.to(torch.long)
                if real_lens.ndim != 1 or int(real_lens.shape[0]) != int(
                    input_ids.shape[0]
                ):
                    raise ValueError(
                        f"Calibration length tensor shape {tuple(real_lens.shape)} does not match "
                        f"input_ids batch size {int(input_ids.shape[0])}"
                    )
                seq_len = int(input_ids.shape[1])
                valid_mask = torch.arange(seq_len).unsqueeze(0) < real_lens.unsqueeze(1)
            else:
                valid_mask = None
    else:
        raise ValueError(
            f"Unsupported calibration pack format in {calib_path}; expected Tensor or dict with 'input_ids'"
        )
    if input_ids.ndim != 2 or int(input_ids.shape[0]) == 0:
        raise ValueError(
            f"Calibration input_ids must be 2D [N_seq, T], got shape {tuple(input_ids.shape)}"
        )
    n_seq = int(input_ids.shape[0])
    if max_seqs is not None:
        if int(max_seqs) <= 0:
            raise ValueError(f"max_seqs must be > 0, got {max_seqs!r}")
        n_seq = min(n_seq, int(max_seqs))
        input_ids = input_ids[:n_seq]
        if valid_mask is not None:
            valid_mask = valid_mask[:n_seq]
    bs = max(int(batch_seqs), 1)
    batches: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
    for start in range(0, n_seq, bs):
        end = min(start + bs, n_seq)
        vm = valid_mask[start:end] if valid_mask is not None else None
        batches.append((input_ids[start:end], vm))
    return batches


def _install_frozen_grad_hooks(
    loaded_model: nn.Module,
    first_layer_mod: Optional[nn.Module],
    layers_map: Mapping[int, Mapping[str, nn.Linear]],
) -> List[Any]:
    """Ensure frozen-weight forward passes carry a live autograd graph through hooked layers."""
    handles: List[Any] = []

    get_emb = getattr(loaded_model, "get_input_embeddings", None)
    emb_mod = get_emb() if callable(get_emb) else None
    if isinstance(emb_mod, nn.Module):

        def _emb_post_hook(_mod: nn.Module, _inp: Any, output: Any) -> Any:
            if (
                isinstance(output, torch.Tensor)
                and output.is_floating_point()
                and not output.requires_grad
            ):
                return output.detach().requires_grad_(True)
            return output

        handles.append(emb_mod.register_forward_hook(_emb_post_hook))
        return handles

    def _ensure_hidden_grad(
        _mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]]:
        if args and isinstance(args[0], torch.Tensor) and args[0].is_floating_point():
            if not args[0].requires_grad:
                return (args[0].detach().requires_grad_(True),) + args[1:], kwargs
            return None
        for key in ("hidden_states", "x", "input", "inputs"):
            val = kwargs.get(key)
            if (
                isinstance(val, torch.Tensor)
                and val.is_floating_point()
                and not val.requires_grad
            ):
                new_kw = dict(kwargs)
                new_kw[key] = val.detach().requires_grad_(True)
                return args, new_kw
        for key, val in kwargs.items():
            if (
                isinstance(val, torch.Tensor)
                and val.is_floating_point()
                and not val.requires_grad
            ):
                new_kw = dict(kwargs)
                new_kw[key] = val.detach().requires_grad_(True)
                return args, new_kw
        return None

    targets: List[nn.Module] = []
    if first_layer_mod is not None:
        targets.append(first_layer_mod)
    else:
        first_idx = min(layers_map.keys())
        targets.extend(layers_map[first_idx].values())

    for tgt in targets:
        handles.append(
            tgt.register_forward_pre_hook(_ensure_hidden_grad, with_kwargs=True)
        )
    return handles


def compute_and_save_backward_fisher_sensitivity(
    *,
    model_spec: ModelSpec,
    calib_path: Path,
    out_dir: Path,
    model: Optional[nn.Module] = None,
    model_dir: Optional[Path] = None,
    layer_modules: Optional[Mapping[int, Mapping[str, nn.Linear]]] = None,
    forward_logits_fn: Optional[
        Callable[
            [Tuple[torch.Tensor, Optional[torch.Tensor]]],
            Tuple[torch.Tensor, Optional[torch.Tensor]],
        ]
    ] = None,
    trust_remote_code: bool = False,
    fisher_agg: str = "token_median",
    n_draws: int = 1,
    batch_seqs: int = 1,
    max_seqs: Optional[int] = None,
    seed: int = 20261230,
) -> Path:
    """Run 1-pass Weight-Space Backward-Fisher (`rademacher_sqrt_p`, frozen weights) and save `layer_sensitivity.json`.

    Uses `fisher_agg="token_median"` by default (or `"mean"` for legacy ablations).
    The written JSON is directly consumable by both `quantkit bpw-survey --sensitivity`
    and `quantkit quant --sensitivity` (`LoadedSensitivityJsonProfile`).
    """
    from bvt.causal_sensitivity import (
        VALID_BACKWARD_FISHER_AGGS,
        compute_backward_fisher_sensitivity,
    )

    if (
        not isinstance(fisher_agg, str)
        or fisher_agg.strip().lower() not in VALID_BACKWARD_FISHER_AGGS
    ):
        raise ValueError(
            f"Unsupported fisher_agg={fisher_agg!r} "
            f"(valid: {', '.join(repr(a) for a in VALID_BACKWARD_FISHER_AGGS)})"
        )
    fisher_agg_norm = fisher_agg.strip().lower()

    mtp_set = set(model_spec.mtp_layers)
    main_layers = [int(l) for l in model_spec.quant_layers if int(l) not in mtp_set]
    if not main_layers:
        raise ValueError(
            "model_spec.quant_layers has no non-MTP layers for Backward-Fisher"
        )

    batches = _load_calib_batches(
        Path(calib_path), batch_seqs=batch_seqs, max_seqs=max_seqs
    )

    loaded_model = model
    if loaded_model is None:
        if model_dir is None:
            raise ValueError(
                "Provide either a loaded `model` or `model_dir` to compute Backward-Fisher sensitivity"
            )
        try:
            from transformers import AutoModelForCausalLM
        except ImportError as exc:
            raise RuntimeError(
                "Computing live Backward-Fisher from --calib requires `transformers` "
                "(install `bvt[hf]`) or pass a precomputed `--sensitivity layer_sensitivity.json`."
            ) from exc
        loaded_model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            torch_dtype="auto",
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=bool(trust_remote_code),
        )
    loaded_model.eval()

    first_layer_mod: Optional[nn.Module] = None
    if layer_modules is not None:
        layers_map = {int(k): dict(v) for k, v in layer_modules.items()}
    else:
        layers_map, first_layer_mod = _discover_layer_linears(
            loaded_model, main_layers, model_spec
        )

    first_dev = next((p.device for p in loaded_model.parameters()), torch.device("cpu"))
    sig_params = inspect.signature(loaded_model.forward).parameters
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
    )
    accepts_attn_mask = has_var_kw or ("attention_mask" in sig_params)
    accepts_use_cache = has_var_kw or ("use_cache" in sig_params)

    def _default_fwd(
        batch: Tuple[torch.Tensor, Optional[torch.Tensor]],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        inp, vm = batch
        fwd_kwargs: Dict[str, Any] = {"input_ids": inp.to(first_dev)}
        if accepts_use_cache:
            fwd_kwargs["use_cache"] = False
        if vm is not None and accepts_attn_mask:
            fwd_kwargs["attention_mask"] = vm.to(first_dev, dtype=torch.long)
        out = loaded_model(**fwd_kwargs)
        logits = out.logits if hasattr(out, "logits") else out
        vm_dev = vm.to(logits.device) if vm is not None else None
        return logits, vm_dev

    fwd_fn = forward_logits_fn if forward_logits_fn is not None else _default_fwd

    stage_map: Optional[Dict[str, List[int]]] = None
    if model_spec.loop_layers:
        loop_s = set(int(l) for l in model_spec.loop_layers)
        first_loop = min(loop_s)
        last_loop = max(loop_s)
        st: Dict[str, List[int]] = {
            "prelude": [l for l in main_layers if l < first_loop],
            "loop": [l for l in main_layers if l in loop_s],
            "coda": [l for l in main_layers if l > last_loop],
        }
        stage_map = {k: v for k, v in st.items() if v}

    entry_handles = _install_frozen_grad_hooks(
        loaded_model, first_layer_mod, layers_map
    )
    try:
        res = compute_backward_fisher_sensitivity(
            layers_map,
            batches,
            fwd_fn,
            freeze_model=loaded_model,
            mode="rademacher_sqrt_p",
            agg=fisher_agg_norm,
            n_draws=int(n_draws),
            stage_map=stage_map,
            seed=int(seed),
        )
    finally:
        for h in entry_handles:
            h.remove()

    sens_path = Path(out_dir) / "layer_sensitivity.json"
    _write_json_atomic(sens_path, res.to_sensitivity_json())
    return sens_path
