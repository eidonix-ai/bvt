# SPDX-License-Identifier: Apache-2.0
"""Protocol-agnostic Unified Joint Global KKT RateAllocator & Pluggable Depth Sensitivity Profiles.

Key guarantees:
  - Evaluates exact metadata/scale overhead via `protocol.overhead_bpw(rate_id, rows, cols, options)`
    on ACTUAL TP-sharded matrix dimensions (`W2` uses `cols = I_local`, eliminating the 4x / +0.0078 bpw
    undercount on TP=4!).
  - Single unified Joint Global KKT solver handles:
      * Single-rate protocols (FP8 / MXFP4 / NVFP4) via exact degenerate bypass.
      * Multi-rate protocols with scalar `layer_weights` (LoadedSensitivityJson, WarpedInvertedHann, Uniform).
      * Multi-rate protocols with per-layer RD curves `layer_kl_curves` (EmpiricalDirectRD).
  - Locked v4.1 laws: pure `sqrt(rc)` (`route_exp = 0.50`) with `c_min = 0.0` (strictly zero floor),
    `0% R150` default floor (`min_rate_bpw = 2.0`), separate `(W13, W2)` `w2_mult`, optional Vernier
    slot cap, and explicit MTP layer policy (`pin_r250` | `match_mean` | `exclude_quant`).
"""
from __future__ import annotations

import heapq
import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from quantkit.config import AllocatorPolicy
from .protocol import QuantProtocol
from .types import AllocationPlan, LayerPlan, ModelSpec, RatePoint


@dataclass(frozen=True)
class DepthProfileResult:
    name: str
    layer_weights: Dict[int, float]
    layer_kl_curves: Optional[Dict[int, Dict[int, float]]] = None  # layer -> {rate_id: kl}
    pass_reld_weights: Dict[int, Tuple[float, ...]] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)


class DepthSensitivityProfile(ABC):
    name: str

    @abstractmethod
    def compute(
        self,
        layers: Sequence[int],
        model_spec: ModelSpec,
        policy: AllocatorPolicy,
        rate_menu: Sequence[RatePoint],
    ) -> DepthProfileResult:
        """Compute per-layer sensitivity weights (mean-normalized to 1.0) or RD curves."""


class UniformProfile(DepthSensitivityProfile):
    name = "uniform"

    def compute(
        self,
        layers: Sequence[int],
        model_spec: ModelSpec,
        policy: AllocatorPolicy,
        rate_menu: Sequence[RatePoint],
    ) -> DepthProfileResult:
        return DepthProfileResult(
            name=self.name,
            layer_weights={int(l): 1.0 for l in layers},
            provenance={"profile": self.name},
        )


class WarpedInvertedHannProfile(DepthSensitivityProfile):
    """Analytical zero-probe U-shape depth sensitivity prior (default when `--sensitivity` is omitted)."""

    name = "warped_hann"

    def compute(
        self,
        layers: Sequence[int],
        model_spec: ModelSpec,
        policy: AllocatorPolicy,
        rate_menu: Sequence[RatePoint],
    ) -> DepthProfileResult:
        if not layers:
            return DepthProfileResult(name=self.name, layer_weights={}, provenance={"profile": self.name})
        n = len(layers)
        loop_set = set(model_spec.loop_layers)
        raw: Dict[int, float] = {}
        for idx, lay in enumerate(layers):
            u_lin = (idx / float(max(n - 1, 1))) if n > 1 else 0.5
            u = u_lin ** float(policy.warped_hann_gamma)
            early_t = min(u / max(float(policy.warped_hann_early_u0), 1e-6), 1.0)
            late_t = min((1.0 - u) / max(float(policy.warped_hann_late_u1), 1e-6), 1.0)
            g = (
                1.0
                + float(policy.warped_hann_early_amp) * (math.cos(0.5 * math.pi * early_t) ** 2)
                + float(policy.warped_hann_late_amp) * (math.cos(0.5 * math.pi * late_t) ** 2)
            )
            if int(lay) in loop_set:
                g *= float(policy.warped_hann_loop_boost)
            if float(policy.cascade_amp) > 0.0 and int(policy.cascade_cutoff) > 0 and idx < int(policy.cascade_cutoff):
                g += float(policy.cascade_amp) * ((1.0 - idx / float(policy.cascade_cutoff)) ** float(policy.cascade_power))
            raw[int(lay)] = g
        mean_g = sum(raw.values()) / max(len(raw), 1)
        norm = {l: v / max(mean_g, 1e-12) for l, v in raw.items()}
        return DepthProfileResult(
            name=self.name,
            layer_weights=norm,
            provenance={
                "profile": self.name,
                "gamma": policy.warped_hann_gamma,
                "early_amp": policy.warped_hann_early_amp,
                "late_amp": policy.warped_hann_late_amp,
                "loop_boost": policy.warped_hann_loop_boost,
            },
        )


class LoadedSensitivityJsonProfile(DepthSensitivityProfile):
    """Loads precomputed `layer_sensitivity.json` (scalar weights, per-pass `reld`, or `kl_curves`)."""

    name = "loaded_json"

    def compute(
        self,
        layers: Sequence[int],
        model_spec: ModelSpec,
        policy: AllocatorPolicy,
        rate_menu: Sequence[RatePoint],
    ) -> DepthProfileResult:
        if not policy.sensitivity_path:
            raise ValueError("LoadedSensitivityJsonProfile requires allocator.sensitivity_path")
        p = Path(policy.sensitivity_path)
        data = json.loads(p.read_text(encoding="utf-8"))
        layers_d = data.get("layers") or data
        raw_w: Dict[int, float] = {}
        reld_map: Dict[int, Tuple[float, ...]] = {}
        kl_curves: Dict[int, Dict[int, float]] = {}
        loop_set = set(model_spec.loop_layers)

        is_bf = (
            (policy.depth_profile or "").strip().lower() == "backward_fisher"
            or data.get("method") == "backward_fisher_weight_space_v42"
        )
        sens_power = (
            float(policy.layer_sens_power)
            if policy.layer_sens_power is not None
            else (1.0 if is_bf else 0.50)
        )
        if not math.isfinite(sens_power) or sens_power < 0.0:
            raise ValueError(f"layer_sens_power must be finite and >= 0, got {sens_power!r}")

        for lay in layers:
            entry = layers_d.get(str(lay))
            if entry is None:
                raise KeyError(f"Layer {lay} missing from sensitivity JSON {p}")
            w_val = float(entry["weight"] if isinstance(entry, dict) else entry)
            if not math.isfinite(w_val) or w_val < 0.0:
                raise ValueError(
                    f"Layer {lay} sensitivity weight in {p} must be finite and >= 0, got {w_val!r}"
                )
            raw_w[int(lay)] = max(w_val, 1e-6) ** sens_power
            if isinstance(entry, dict):
                pp = entry.get("per_pass") or {}
                if int(lay) in loop_set and "loop_c0" in pp and "loop_c1" in pp:
                    c0 = float(pp["loop_c0"]["rel_delta"])
                    c1 = float(pp["loop_c1"]["rel_delta"])
                    if not (math.isfinite(c0) and c0 >= 0.0 and math.isfinite(c1) and c1 >= 0.0):
                        raise ValueError(
                            f"Layer {lay} per_pass rel_delta in {p} must be finite and >= 0, got ({c0!r}, {c1!r})"
                        )
                    reld_map[int(lay)] = (c0, c1)
                if "kl_by_rate_id" in entry and isinstance(entry["kl_by_rate_id"], dict):
                    kl_d: Dict[int, float] = {}
                    for k, v in entry["kl_by_rate_id"].items():
                        fv = float(v)
                        if not math.isfinite(fv) or fv < 0.0:
                            raise ValueError(
                                f"Layer {lay} kl_by_rate_id[{k!r}] in {p} must be finite and >= 0, got {fv!r}"
                            )
                        kl_d[int(k)] = fv
                    kl_curves[int(lay)] = kl_d

        mean_w = sum(raw_w.values()) / max(len(raw_w), 1)
        norm_w = {l: v / max(mean_w, 1e-12) for l, v in raw_w.items()}
        return DepthProfileResult(
            name=self.name,
            layer_weights=norm_w,
            layer_kl_curves=kl_curves if len(kl_curves) == len(layers) else None,
            pass_reld_weights=reld_map,
            provenance={"profile": self.name, "path": str(p)},
        )


def resolve_depth_profile(
    policy: AllocatorPolicy,
    rate_menu: Sequence[RatePoint],
) -> DepthSensitivityProfile:
    name = (policy.depth_profile or "auto").strip().lower()
    if name == "auto":
        if len(rate_menu) <= 1:
            return UniformProfile()
        if policy.sensitivity_path:
            return LoadedSensitivityJsonProfile()
        return WarpedInvertedHannProfile()
    if name == "uniform":
        return UniformProfile()
    if name == "warped_hann":
        return WarpedInvertedHannProfile()
    if name == "loaded_json":
        return LoadedSensitivityJsonProfile()
    if name == "backward_fisher":
        if not policy.sensitivity_path:
            raise ValueError(
                "depth_profile='backward_fisher' requires a precomputed Backward-Fisher "
                "sensitivity JSON via --sensitivity (or allocator.sensitivity_path). "
                "Run `quantkit bpw-survey --model <model> --calib <calib.pt> --out <dir>` "
                "first to generate layer_sensitivity.json, then pass "
                "--sensitivity <dir>/layer_sensitivity.json."
            )
        return LoadedSensitivityJsonProfile()
    raise ValueError(
        f"Unsupported depth_profile={policy.depth_profile!r} "
        "(valid: auto, uniform, warped_hann, loaded_json, backward_fisher)"
    )


ROLE_PARAM_UNITS: Dict[str, float] = {"w13": 2.0, "w2": 1.0}


def effective_shard_shapes(
    protocol: QuantProtocol,
    model_spec: ModelSpec,
    protocol_options: Mapping[str, Any],
) -> Tuple[int, Tuple[int, int], Tuple[int, int]]:
    """Return `(tp_eff, (w13_rows, w13_cols), (w2_rows, w2_cols))` for actual stored shards."""
    constraints = protocol.transform_constraints(protocol_options)
    tp_eff = max(int(model_spec.tp_size), 1) if constraints.requires_tp_sharding else 1
    i_local = int(model_spec.i_full) // tp_eff if model_spec.i_full > 0 else int(model_spec.i_local)
    h_dim = int(model_spec.h_dim)
    return tp_eff, (2 * i_local, h_dim), (h_dim, i_local)


def compute_expert_sensitivities(
    main_layers: Sequence[int],
    n_experts: int,
    route_counts: Mapping[int, Sequence[float]],
    depth_result: DepthProfileResult,
    policy: AllocatorPolicy,
) -> Dict[int, List[float]]:
    """Compute per-layer per-expert importance weights shared by KKT allocation and BPW survey."""
    expert_sens: Dict[int, List[float]] = {}
    for lay in main_layers:
        lw = float(depth_result.layer_weights.get(lay, 1.0))
        rc = [max(0.0, float(x)) for x in route_counts.get(lay, [1.0] * n_experts)]
        if len(rc) != n_experts:
            raise ValueError(f"Layer {lay} route_counts length {len(rc)} != num_experts {n_experts}")
        rc_mean = max(sum(rc) / max(len(rc), 1), 1e-12)
        if policy.route_exp == 0.0:
            ex_w = [lw for _ in rc]
        else:
            ex_w = [lw * (max(c / rc_mean, float(policy.c_min)) ** float(policy.route_exp)) for c in rc]
        if depth_result.layer_kl_curves is not None and lay in depth_result.layer_kl_curves:
            ex_w = [w / max(lw, 1e-12) for w in ex_w]
        expert_sens[lay] = ex_w
    return expert_sens


def _lower_convex_hull_points(
    points: Sequence[Tuple[int, float, float]],
) -> List[Tuple[int, float, float]]:
    """Return lower convex hull of `(rate_id, total_bpw, distortion)` sorted by increasing bpw."""
    ordered = sorted(points, key=lambda t: (t[1], t[2]))
    hull: List[Tuple[int, float, float]] = []
    for pt in ordered:
        if hull and pt[2] >= hull[-1][2]:
            continue
        while len(hull) >= 2:
            _, b0, d0 = hull[-2]
            _, b1, d1 = hull[-1]
            _, b2, d2 = pt
            if abs(b1 - b0) < 1e-12 or abs(b2 - b1) < 1e-12:
                break
            s_prev = (d1 - d0) / (b1 - b0)
            s_curr = (d2 - d1) / (b2 - b1)
            if s_curr <= s_prev:
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def solve_joint_kkt_allocation(
    *,
    protocol: QuantProtocol,
    model_spec: ModelSpec,
    route_counts: Mapping[int, Sequence[float]],
    target_bpw: float,
    policy: AllocatorPolicy,
    protocol_options: Mapping[str, Any],
    depth_result: Optional[DepthProfileResult] = None,
) -> AllocationPlan:
    """Unified Joint Global KKT water-filling across `(role, layer, expert)` with exact TP-shard overhead."""
    menu = list(protocol.rate_menu(protocol_options))
    if not menu:
        raise ValueError(f"Protocol {protocol.name!r} returned an empty rate_menu()")
    by_id: Dict[int, RatePoint] = {rp.rate_id: rp for rp in menu}

    mtp_set = set(model_spec.mtp_layers)
    main_layers = [int(l) for l in model_spec.quant_layers if int(l) not in mtp_set]
    mtp_layers = [int(l) for l in model_spec.quant_layers if int(l) in mtp_set]
    n_experts = max(int(model_spec.num_experts), 1)

    tp_eff, (w13_rows, w13_cols), (w2_rows, w2_cols) = effective_shard_shapes(
        protocol, model_spec, protocol_options
    )

    # Parameter weight of W13 (2 * I_full * H) vs W2 (I_full * H) -> exact 2:1 ratio
    role_param_units = ROLE_PARAM_UNITS

    def _total_bpw(role: str, rid: int) -> float:
        rp = by_id[rid]
        if role == "w13":
            ov = protocol.overhead_bpw(rid, w13_rows, w13_cols, protocol_options)
        else:
            ov = protocol.overhead_bpw(rid, w2_rows, w2_cols, protocol_options)
        return float(rp.code_bpw) + float(ov)

    # Degenerate single-rate fast path (FP8, MXFP4, NVFP4, etc.)
    if len(menu) == 1:
        only_rid = menu[0].rate_id
        if float(policy.min_rate_bpw) > float(menu[0].code_bpw) + 1e-9:
            raise ValueError(
                f"min_rate_bpw={policy.min_rate_bpw} exceeds protocol {protocol.name!r} "
                f"rate code_bpw={menu[0].code_bpw}"
            )
        layer_plans: Dict[int, LayerPlan] = {}
        active_layers = (
            list(main_layers)
            if policy.mtp_policy == "exclude_quant"
            else list(main_layers) + list(mtp_layers)
        )
        for lay in active_layers:
            layer_plans[lay] = LayerPlan(
                layer_idx=lay,
                role_rates={"w13": [only_rid] * n_experts, "w2": [only_rid] * n_experts},
            )
        realized = (2.0 * _total_bpw("w13", only_rid) + 1.0 * _total_bpw("w2", only_rid)) / 3.0
        return AllocationPlan(
            layers=layer_plans,
            target_bpw=float(target_bpw),
            realized_eff_bpw=round(realized, 6),
            summary={
                "mode": "single_rate",
                "rate_id": only_rid,
                "w13_overhead_bpw": round(protocol.overhead_bpw(only_rid, w13_rows, w13_cols, protocol_options), 6),
                "w2_overhead_bpw": round(protocol.overhead_bpw(only_rid, w2_rows, w2_cols, protocol_options), 6),
                "realized_eff_bpw": round(realized, 6),
                "dual_plane_param_frac": 0.0 if menu[0].group == "primary" else 1.0,
                "saturated": bool(realized < float(target_bpw) - 1e-6),
                "mtp_layers": mtp_layers,
                "mtp_policy": policy.mtp_policy,
            },
        )

    if depth_result is None:
        prof = resolve_depth_profile(policy, menu)
        depth_result = prof.compute(main_layers, model_spec, policy, menu)

    loop_set = set(model_spec.loop_layers) | set(policy.loop_pole_layers)
    allow_w1_vern = set(policy.allow_w1_vernier_layers)
    dp_param_cap = policy.max_dual_plane_param_frac
    if dp_param_cap is not None:
        dp_param_cap = float(dp_param_cap)
        if not math.isfinite(dp_param_cap) or dp_param_cap < 0.0 or dp_param_cap > 1.0:
            raise ValueError(
                f"max_dual_plane_param_frac must be finite and in [0.0, 1.0], got {policy.max_dual_plane_param_frac!r}"
            )

    primary_pts = sorted([rp for rp in menu if rp.group == "primary"], key=lambda r: r.code_bpw)
    vernier_pts = sorted([rp for rp in menu if rp.group != "primary"], key=lambda r: r.code_bpw)
    if not primary_pts:
        primary_pts = sorted(menu, key=lambda r: r.code_bpw)
        vernier_pts = []
    max_primary_bpw = float(primary_pts[-1].code_bpw)
    if float(policy.min_rate_bpw) > max_primary_bpw + 1e-9:
        raise ValueError(
            f"min_rate_bpw={policy.min_rate_bpw} exceeds protocol {protocol.name!r} "
            f"highest primary code_bpw={max_primary_bpw}"
        )

    def _allowed_ladder(role: str, lay: int) -> List[Tuple[int, float, float]]:
        floor_bpw = float(policy.min_rate_bpw)
        if policy.min_rate_loop_bpw is not None and lay in loop_set:
            floor_bpw = max(floor_bpw, float(policy.min_rate_loop_bpw))
            if floor_bpw > max_primary_bpw + 1e-9:
                raise ValueError(
                    f"min_rate_loop_bpw={policy.min_rate_loop_bpw} exceeds protocol {protocol.name!r} "
                    f"highest primary code_bpw={max_primary_bpw}"
                )

        cands = [rp for rp in primary_pts if rp.code_bpw >= floor_bpw - 1e-9]
        if vernier_pts:
            if dp_param_cap is not None:
                if dp_param_cap > 0.0:
                    cands = cands + vernier_pts
            elif policy.max_vernier_frac > 0.0 and (role == "w2" or lay in allow_w1_vern):
                cands = cands + vernier_pts

        kl_map = (depth_result.layer_kl_curves or {}).get(lay)
        pts: List[Tuple[int, float, float]] = []
        for rp in cands:
            tb = _total_bpw(role, rp.rate_id)
            if kl_map is not None and rp.rate_id in kl_map:
                dist = float(kl_map[rp.rate_id])
            else:
                dist = float(rp.n01_mse)
            pts.append((rp.rate_id, tb, dist))
        return _lower_convex_hull_points(pts)

    # Precompute per-(layer, role) ladders and expert importance weights
    ladders: Dict[Tuple[int, str], List[Tuple[int, float, float]]] = {}
    chosen_idx: Dict[Tuple[int, str], List[int]] = {}
    expert_sens = compute_expert_sensitivities(main_layers, n_experts, route_counts, depth_result, policy)

    cur_bit_units = 0.0
    total_param_units = 3.0 * len(main_layers) * n_experts
    budget_bit_units = float(target_bpw) * total_param_units

    for lay in main_layers:
        for role in ("w13", "w2"):
            lad = _allowed_ladder(role, lay)
            ladders[(lay, role)] = lad
            chosen_idx[(lay, role)] = [0] * n_experts
            cur_bit_units += role_param_units[role] * lad[0][1] * n_experts

    if cur_bit_units > budget_bit_units + 1e-6:
        min_feasible = cur_bit_units / total_param_units
        raise ValueError(
            f"target_bpw={target_bpw:.4f} is below minimum feasible effective bpw={min_feasible:.4f} "
            f"(including TP-shard scale overhead and min_rate_bpw={policy.min_rate_bpw})"
        )

    vernier_ids = {rp.rate_id for rp in vernier_pts}
    max_vern_slots = int(round(float(policy.max_vernier_frac) * len(main_layers) * n_experts))
    max_dp_param_units = (dp_param_cap * total_param_units) if dp_param_cap is not None else None
    vern_slots_used = 0
    dp_param_units_used = 0.0

    # Max-heap of (-marginal_gain_per_bit, role, lay, e, next_hull_idx, delta_bit_units)
    heap: List[Tuple[float, str, int, int, int, float]] = []

    def _push_next(role: str, lay: int, e: int, cur_i: int) -> None:
        lad = ladders[(lay, role)]
        if cur_i + 1 >= len(lad):
            return
        _r0, b0, d0 = lad[cur_i]
        _r1, b1, d1 = lad[cur_i + 1]
        db = role_param_units[role] * (b1 - b0)
        dd = d0 - d1
        role_mult = 1.0 if role == "w13" else float(policy.w2_mult)
        gain_per_bit = (expert_sens[lay][e] * role_mult * dd) / max(db, 1e-12)
        heapq.heappush(heap, (-gain_per_bit, role, lay, e, cur_i + 1, db))

    for lay in main_layers:
        for e in range(n_experts):
            _push_next("w13", lay, e, 0)
            _push_next("w2", lay, e, 0)

    budget_blocked = False
    while heap and cur_bit_units < budget_bit_units - 1e-9:
        _neg_g, role, lay, e, nxt_i, db = heapq.heappop(heap)
        if cur_bit_units + db > budget_bit_units + 1e-9:
            budget_blocked = True
            continue
        lad = ladders[(lay, role)]
        r_prev, r_new = lad[nxt_i - 1][0], lad[nxt_i][0]
        entering_vern = (r_new in vernier_ids) and (r_prev not in vernier_ids)
        if entering_vern:
            if max_dp_param_units is not None:
                if dp_param_units_used + role_param_units[role] > max_dp_param_units + 1e-9:
                    continue
                dp_param_units_used += role_param_units[role]
            else:
                if vern_slots_used >= max_vern_slots:
                    continue
                dp_param_units_used += role_param_units[role]
            vern_slots_used += 1
        chosen_idx[(lay, role)][e] = nxt_i
        cur_bit_units += db
        _push_next(role, lay, e, nxt_i)

    layer_plans = {}
    w13_hist: Dict[int, int] = {}
    w2_hist: Dict[int, int] = {}
    w13_code_sum = 0.0
    w2_code_sum = 0.0
    w13_tot_sum = 0.0
    w2_tot_sum = 0.0

    for lay in main_layers:
        w13_r = [ladders[(lay, "w13")][i][0] for i in chosen_idx[(lay, "w13")]]
        w2_r = [ladders[(lay, "w2")][i][0] for i in chosen_idx[(lay, "w2")]]
        for r in w13_r:
            w13_hist[r] = w13_hist.get(r, 0) + 1
            w13_code_sum += by_id[r].code_bpw
            w13_tot_sum += _total_bpw("w13", r)
        for r in w2_r:
            w2_hist[r] = w2_hist.get(r, 0) + 1
            w2_code_sum += by_id[r].code_bpw
            w2_tot_sum += _total_bpw("w2", r)
        layer_plans[lay] = LayerPlan(
            layer_idx=lay,
            role_rates={"w13": w13_r, "w2": w2_r},
            pass_reld_weights=depth_result.pass_reld_weights.get(lay),
        )

    n_slots = max(len(main_layers) * n_experts, 1)
    realized_eff_bpw = (2.0 * (w13_tot_sum / n_slots) + 1.0 * (w2_tot_sum / n_slots)) / 3.0

    # Handle MTP layers cleanly per policy.mtp_policy
    if mtp_layers and policy.mtp_policy != "exclude_quant":
        if policy.mtp_policy == "pin_r250":
            # Pick the rate closest to 2.5 bpw (exact R250=3 on BVT)
            mtp_rid = min(primary_pts, key=lambda r: abs(r.code_bpw - 2.5)).rate_id
        elif policy.mtp_policy == "match_mean":
            mtp_rid = min(primary_pts, key=lambda r: abs(r.code_bpw - realized_eff_bpw)).rate_id
        else:
            raise ValueError(f"Unsupported mtp_policy={policy.mtp_policy!r}")
        for mlay in mtp_layers:
            layer_plans[mlay] = LayerPlan(
                layer_idx=mlay,
                role_rates={"w13": [mtp_rid] * n_experts, "w2": [mtp_rid] * n_experts},
            )

    summary = {
        "depth_profile": depth_result.name,
        "target_bpw": round(float(target_bpw), 6),
        "realized_eff_bpw": round(realized_eff_bpw, 6),
        "w13_mean_code_bpw": round(w13_code_sum / n_slots, 6),
        "w2_mean_code_bpw": round(w2_code_sum / n_slots, 6),
        "w13_mean_total_bpw": round(w13_tot_sum / n_slots, 6),
        "w2_mean_total_bpw": round(w2_tot_sum / n_slots, 6),
        "w13_shard_shape": [w13_rows, w13_cols],
        "w2_shard_shape": [w2_rows, w2_cols],
        "tp_effective": tp_eff,
        "route_exp": float(policy.route_exp),
        "c_min": float(policy.c_min),
        "min_rate_bpw": float(policy.min_rate_bpw),
        "w2_mult": float(policy.w2_mult),
        "vernier_slots_used": vern_slots_used,
        "dual_plane_param_frac": round(dp_param_units_used / max(total_param_units, 1e-12), 6),
        "saturated": bool((not budget_blocked) and (not heap) and (realized_eff_bpw < float(target_bpw) - 1e-6)),
        "w13_hist": dict(sorted(w13_hist.items())),
        "w2_hist": dict(sorted(w2_hist.items())),
        "mtp_layers": mtp_layers,
        "mtp_policy": policy.mtp_policy,
    }
    return AllocationPlan(
        layers=layer_plans,
        target_bpw=float(target_bpw),
        realized_eff_bpw=round(realized_eff_bpw, 6),
        summary=summary,
    )
