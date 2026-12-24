# SPDX-License-Identifier: Apache-2.0
"""Calibration quality-control (QC) and per-layer sensitivity utilities for BVT PTQ.

Implements the standard Phase-1 -> Pre-Encode QC -> Encode contract:
  1. LayerSensitivityRecorder: Zero-overhead forward-hook telemetry that records
     per-layer residual-stream contribution (rms(dH_MoE) / rms(H_in)) during
     Phase-1 activation capture—automatically accumulating across repeated passes
     on looped/recurrent MoE blocks—and writes `layer_sensitivity.json`.
  2. load_layer_sensitivity(): Auto-discovers `<calib_dir>/layer_sensitivity.json`
     (or loads an explicit JSON/CSV file) and fails closed unless
     `allow_flat=True` is explicitly passed.
  3. audit_routing_health(): Audits MoE expert hit balance (p99/p10, Gini,
     under-sampled expert count) before multi-GPU encoding.
  4. build_allocation_qc() / write_allocation_qc(): Computes per-layer sensitivity
     vs. assigned bitrate alignment (Spearman/Pearson r), flags under-allocated
     high-sensitivity layers, and persists `allocation_qc.json`.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

SCHEMA_VERSION = "bvt_layer_sensitivity_v1"
ALLOCATION_QC_SCHEMA = "bvt_allocation_qc_v1"


@dataclass
class _LayerAccum:
    h_in_sq_sum: float = 0.0
    dh_sq_sum: float = 0.0
    n_elems: int = 0
    n_tokens: int = 0
    n_passes: int = 0
    per_pass: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def add(self, h_in_sq: float, dh_sq: float, n_elems: int, n_tokens: int, pass_key: str) -> None:
        self.h_in_sq_sum += h_in_sq
        self.dh_sq_sum += dh_sq
        self.n_elems += n_elems
        self.n_tokens += n_tokens
        self.n_passes += 1
        p = self.per_pass.setdefault(
            pass_key,
            {"h_in_sq_sum": 0.0, "dh_sq_sum": 0.0, "n_elems": 0.0, "n_tokens": 0.0, "calls": 0.0},
        )
        p["h_in_sq_sum"] += h_in_sq
        p["dh_sq_sum"] += dh_sq
        p["n_elems"] += float(n_elems)
        p["n_tokens"] += float(n_tokens)
        p["calls"] += 1.0


class LayerSensitivityRecorder:
    """Zero-overhead per-layer residual-stream sensitivity recorder for Phase-1 capture.

    For each MoE layer, accumulates `rms(dh_moe)` and `rms(h_in)` in FP64 across all
    calibration tokens and passes. For looped architectures where a physical layer
    executes multiple passes per forward (e.g. Cycle 0 and Cycle 1), calling
    `record(...)` on each pass (or attaching one forward hook) automatically sums
    the per-pass relative residual deltas `sum_p rms(dh_p) / rms(h_in_p)` so repeated
    execution is reflected directly without hardcoded multipliers.
    """

    def __init__(self) -> None:
        self._layers: Dict[int, _LayerAccum] = {}
        self._handles: List[Any] = []
        self._pass_counters: Dict[int, int] = {}

    def reset_forward_pass_counters(self) -> None:
        """Reset per-forward pass counters (call once per batch on looped models)."""
        self._pass_counters.clear()

    @torch.no_grad()
    def record(
        self,
        layer_idx: int,
        h_in: torch.Tensor,
        dh_moe: torch.Tensor,
        *,
        pass_id: Optional[Union[int, str]] = None,
    ) -> None:
        """Record one forward invocation for `layer_idx`."""
        li = int(layer_idx)
        if pass_id is None:
            idx = self._pass_counters.get(li, 0)
            self._pass_counters[li] = idx + 1
            pass_key = f"pass_{idx}"
        else:
            pass_key = str(pass_id)

        x = h_in.detach()
        d = dh_moe.detach()
        if x.ndim >= 2:
            n_tokens = int(x.numel() // max(int(x.shape[-1]), 1))
        else:
            n_tokens = 1
        n_elems = int(d.numel())
        h_in_sq = float(x.to(torch.float32).pow(2).sum(dtype=torch.float64).item())
        dh_sq = float(d.to(torch.float32).pow(2).sum(dtype=torch.float64).item())

        acc = self._layers.setdefault(li, _LayerAccum())
        acc.add(h_in_sq=h_in_sq, dh_sq=dh_sq, n_elems=n_elems, n_tokens=n_tokens, pass_key=pass_key)

    def attach_module(
        self,
        layer_idx: int,
        module: torch.nn.Module,
        *,
        output_is_delta: bool = True,
    ) -> Any:
        """Attach a forward hook to an MoE FFN module to record residual sensitivity."""

        def _hook(_mod: torch.nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
            if not inputs:
                return
            h_in = inputs[0]
            h_out = output[0] if isinstance(output, (tuple, list)) else output
            if not isinstance(h_in, torch.Tensor) or not isinstance(h_out, torch.Tensor):
                return
            dh = h_out if output_is_delta else (h_out - h_in)
            self.record(layer_idx, h_in, dh)

        handle = module.register_forward_hook(_hook)
        self._handles.append(handle)
        return handle

    def remove_hooks(self) -> None:
        """Remove all attached forward hooks."""
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def to_dict(
        self,
        *,
        model_name: str = "",
        calib_tokens: int = 0,
        method: str = "residual_rel_delta",
        notes: str = "",
    ) -> Dict[str, Any]:
        """Build the canonical `layer_sensitivity.json` payload."""
        raw_scores: Dict[int, float] = {}
        layer_entries: Dict[str, Dict[str, Any]] = {}

        for li in sorted(self._layers.keys()):
            acc = self._layers[li]
            denom = max(acc.n_elems, 1)
            h_in_rms = math.sqrt(acc.h_in_sq_sum / denom)
            dh_rms = math.sqrt(acc.dh_sq_sum / denom)
            rel_delta_agg = dh_rms / max(h_in_rms, 1e-12)

            per_pass_summary: Dict[str, Dict[str, float]] = {}
            rel_delta_sum = 0.0
            for pk, pv in sorted(acc.per_pass.items()):
                pe = max(pv["n_elems"], 1.0)
                p_hin = math.sqrt(pv["h_in_sq_sum"] / pe)
                p_dh = math.sqrt(pv["dh_sq_sum"] / pe)
                p_rel = p_dh / max(p_hin, 1e-12)
                rel_delta_sum += p_rel
                per_pass_summary[pk] = {
                    "h_in_rms": round(p_hin, 6),
                    "dh_rms": round(p_dh, 6),
                    "rel_delta": round(p_rel, 6),
                    "n_tokens": int(pv["n_tokens"]),
                    "calls": int(pv["calls"]),
                }

            # Sum per-pass rel_delta so looped passes accumulate naturally.
            score = rel_delta_sum if per_pass_summary else rel_delta_agg
            raw_scores[li] = max(score, 1e-12)
            layer_entries[str(li)] = {
                "layer": li,
                "h_in_rms": round(h_in_rms, 6),
                "dh_rms": round(dh_rms, 6),
                "rel_delta": round(rel_delta_agg, 6),
                "rel_delta_pass_sum": round(score, 6),
                "distinct_passes": len(per_pass_summary),
                "n_calls": acc.n_passes,
                "n_tokens": acc.n_tokens,
                "per_pass": per_pass_summary,
            }

        mean_score = float(np.mean(list(raw_scores.values()))) if raw_scores else 1.0
        mean_score = max(mean_score, 1e-12)
        for li, entry in ((int(k), v) for k, v in layer_entries.items()):
            entry["weight"] = round(raw_scores[li] / mean_score, 6)

        return {
            "schema": SCHEMA_VERSION,
            "method": method,
            "model_name": model_name,
            "calib_tokens": int(calib_tokens),
            "num_layers": len(layer_entries),
            "mean_raw_score": round(mean_score, 6),
            "notes": notes,
            "layers": layer_entries,
        }

    def save(
        self,
        path: Union[str, Path],
        *,
        model_name: str = "",
        calib_tokens: int = 0,
        method: str = "residual_rel_delta",
        notes: str = "",
    ) -> Dict[str, Any]:
        """Serialize `layer_sensitivity.json` to disk and return the payload."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict(
            model_name=model_name,
            calib_tokens=calib_tokens,
            method=method,
            notes=notes,
        )
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload


def write_kl_probe_sensitivity(
    path: Union[str, Path],
    layer_dkl_dmse: Mapping[int, float],
    *,
    model_name: str = "",
    calib_tokens: int = 0,
    notes: str = "",
) -> Dict[str, Any]:
    """Write a `layer_sensitivity.json` payload from a direct `dKL / dMSE_l` probe."""
    clean = {int(k): max(float(v), 1e-12) for k, v in layer_dkl_dmse.items()}
    mean_v = max(float(np.mean(list(clean.values()))) if clean else 1.0, 1e-12)
    layers_dict = {
        str(li): {
            "layer": li,
            "dkl_dmse": round(val, 8),
            "weight": round(val / mean_v, 6),
        }
        for li, val in sorted(clean.items())
    }
    payload = {
        "schema": SCHEMA_VERSION,
        "method": "kl_probe",
        "model_name": model_name,
        "calib_tokens": int(calib_tokens),
        "num_layers": len(layers_dict),
        "mean_raw_score": round(mean_v, 8),
        "notes": notes,
        "layers": layers_dict,
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_layer_sensitivity(
    path: Optional[Union[str, Path]] = None,
    *,
    calib_dir: Optional[Union[str, Path]] = None,
    layers: Optional[Sequence[int]] = None,
    power: float = 1.0,
    csv_col: str = "dkl_deps_onpolicy_all",
    allow_flat: bool = False,
) -> Tuple[Dict[int, float], Dict[str, Any]]:
    """Load per-layer sensitivity weights (JSON or legacy CSV), fail-closed by default.

    Resolution order:
      1. Explicit `path` (`.json` or `.csv`).
      2. Auto-discovered `<calib_dir>/layer_sensitivity.json`.
      3. If neither exists:
         - Raises `FileNotFoundError` when `allow_flat=False` (fail-closed guard).
         - Returns flat `1.0` weights when `allow_flat=True`.
    """
    resolved: Optional[Path] = None
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Layer sensitivity file not found: {p}")
        resolved = p
    elif calib_dir is not None:
        cand = Path(calib_dir) / "layer_sensitivity.json"
        if cand.is_file():
            resolved = cand

    if resolved is None:
        if not allow_flat:
            hint = f" (checked {Path(calib_dir) / 'layer_sensitivity.json'})" if calib_dir else ""
            raise FileNotFoundError(
                "No layer sensitivity profile found"
                f"{hint}. Emit `layer_sensitivity.json` during Phase-1 capture via "
                "`LayerSensitivityRecorder`, pass `--layer-sensitivity <path>`, or pass "
                "`--allow-flat-layer-weights` to explicitly opt into flat per-layer weights."
            )
        flat = {int(li): 1.0 for li in (layers or ())}
        return flat, {
            "source": "flat_override",
            "method": "flat",
            "path": None,
            "power": float(power),
        }

    raw_weights: Dict[int, float] = {}
    method = "unknown"
    if resolved.suffix.lower() == ".json":
        data = json.loads(resolved.read_text(encoding="utf-8"))
        method = str(data.get("method", "json"))
        layer_map = data.get("layers", data)
        if not isinstance(layer_map, dict):
            raise ValueError(f"Invalid layer sensitivity JSON structure in {resolved}")
        for k, v in layer_map.items():
            try:
                li = int(k)
            except (TypeError, ValueError):
                continue
            if isinstance(v, dict):
                w = float(v.get("weight", v.get("rel_delta_pass_sum", v.get("dkl_dmse", 1.0))))
            else:
                w = float(v)
            raw_weights[li] = max(w, 1e-6)
    else:
        method = f"csv:{csv_col}"
        with resolved.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                li = int(row["layer"])
                w = float(row.get(csv_col, row.get("weight", 1.0)))
                raw_weights[li] = max(w, 1e-6)

    if not raw_weights:
        raise ValueError(f"Layer sensitivity file {resolved} contained zero layer entries.")

    if layers is not None:
        missing = [int(li) for li in layers if int(li) not in raw_weights]
        if missing:
            raise ValueError(
                f"Layer sensitivity file {resolved} is missing {len(missing)} target layer(s): "
                f"{missing[:8]}{'...' if len(missing) > 8 else ''}"
            )
        raw_weights = {int(li): raw_weights[int(li)] for li in layers}

    powered = {li: float(w) ** float(power) for li, w in raw_weights.items()}
    mean_p = max(float(np.mean(list(powered.values()))), 1e-12)
    normalized = {li: val / mean_p for li, val in powered.items()}
    return normalized, {
        "source": "file",
        "method": method,
        "path": str(resolved),
        "power": float(power),
        "num_layers": len(normalized),
    }


def _gini_coefficient(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return 0.0
    x = np.maximum(x, 0.0)
    total = float(x.sum())
    if total <= 0.0:
        return 0.0
    xs = np.sort(x)
    n = xs.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * xs)) / (n * total) - (n + 1.0) / n)


def audit_routing_health(
    route_counts: Union[np.ndarray, torch.Tensor],
    *,
    max_p99_p10: float = 22.0,
    max_gini: float = 0.42,
    min_hits_threshold: int = 100,
) -> Dict[str, Any]:
    """Audit sparse-MoE calibration routing balance before encoding.

    Flags skewed or starved calibration packs (e.g. row-count sampling distortion)
    where p99/p10 exceeds `max_p99_p10` or Gini exceeds `max_gini`.
    """
    arr = route_counts.detach().cpu().numpy() if isinstance(route_counts, torch.Tensor) else np.asarray(route_counts)
    arr = arr.astype(np.float64)
    flat = arr.reshape(-1)

    p10 = float(np.percentile(flat, 10)) if flat.size else 0.0
    median = float(np.percentile(flat, 50)) if flat.size else 0.0
    p99 = float(np.percentile(flat, 99)) if flat.size else 0.0
    p99_over_p10 = float(p99 / p10) if p10 > 0.0 else float("inf")
    gini = _gini_coefficient(flat)
    zeros = int(np.sum(flat <= 0.0))
    lt_thresh = int(np.sum(flat < float(min_hits_threshold)))

    warnings: List[str] = []
    if p99_over_p10 > max_p99_p10:
        warnings.append(
            f"High MoE routing skew: p99/p10={p99_over_p10:.2f}x > {max_p99_p10:.1f}x "
            "(check token-budgeted sampling & raw_text packing)."
        )
    if gini > max_gini:
        warnings.append(
            f"High MoE routing Gini: {gini:.4f} > {max_gini:.2f} "
            "(calibration mix may be starving broad-domain experts)."
        )
    if zeros > 0:
        warnings.append(f"{zeros} / {flat.size} expert slots received 0 calibration hits.")

    return {
        "shape": list(arr.shape),
        "total_experts": int(flat.size),
        "active_experts": int(flat.size - zeros),
        "zeros": zeros,
        "lt_threshold": lt_thresh,
        "min_hits_threshold": int(min_hits_threshold),
        "min": float(np.min(flat)) if flat.size else 0.0,
        "p10": round(p10, 2),
        "median": round(median, 2),
        "p99": round(p99, 2),
        "max": float(np.max(flat)) if flat.size else 0.0,
        "p99_over_p10": round(p99_over_p10, 3) if math.isfinite(p99_over_p10) else None,
        "gini": round(gini, 6),
        "thresholds": {"max_p99_p10": max_p99_p10, "max_gini": max_gini},
        "passed": len(warnings) == 0,
        "warnings": warnings,
    }


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    sorted_x = x[order]
    i = 0
    while i < x.size:
        j = i + 1
        while j < x.size and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _safe_corr(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if a.size < 2:
        return None
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-12 or sb < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def build_allocation_qc(
    *,
    layer_ids: Sequence[int],
    layer_sensitivity: Mapping[int, float],
    layer_bpws: Mapping[int, float],
    target_bpw: float,
    route_counts: Optional[Union[np.ndarray, torch.Tensor]] = None,
    sensitivity_meta: Optional[Mapping[str, Any]] = None,
    under_alloc_margin: float = 0.15,
    min_spearman: float = 0.50,
) -> Dict[str, Any]:
    """Build pre-encode QC report aligning per-layer sensitivity with assigned bitrates."""
    ids = [int(li) for li in layer_ids]
    sens_arr = np.array([float(layer_sensitivity.get(li, 1.0)) for li in ids], dtype=np.float64)
    bpw_arr = np.array([float(layer_bpws[li]) for li in ids], dtype=np.float64)

    pearson_r = _safe_corr(sens_arr, bpw_arr)
    spearman_r = _safe_corr(_average_ranks(sens_arr), _average_ranks(bpw_arr))
    sens_median = float(np.median(sens_arr)) if sens_arr.size else 1.0

    rows: List[Dict[str, Any]] = []
    flagged_layers: List[int] = []
    for li, s, b in zip(ids, sens_arr, bpw_arr):
        under_alloc = bool(s > sens_median and b < (float(target_bpw) - float(under_alloc_margin)))
        if under_alloc:
            flagged_layers.append(li)
        rows.append(
            {
                "layer": li,
                "sensitivity": round(float(s), 6),
                "assigned_bpw": round(float(b), 4),
                "delta_vs_target": round(float(b - target_bpw), 4),
                "under_allocated_flag": under_alloc,
            }
        )

    warnings: List[str] = []
    sens_source = (sensitivity_meta or {}).get("source", "unknown")
    if sens_source == "flat_override":
        warnings.append("Running with flat per-layer weights (--allow-flat-layer-weights).")
    elif spearman_r is not None and spearman_r < min_spearman:
        warnings.append(
            f"Low sensitivity-to-bitrate alignment: Spearman r={spearman_r:.3f} < {min_spearman:.2f}."
        )
    if flagged_layers:
        warnings.append(
            f"{len(flagged_layers)} high-sensitivity layer(s) sit >{under_alloc_margin:.2f} bpw "
            f"below target ({target_bpw:.2f}): {flagged_layers[:10]}"
        )

    routing_health = audit_routing_health(route_counts) if route_counts is not None else None
    if routing_health is not None:
        warnings.extend(routing_health["warnings"])

    min_row = min(rows, key=lambda r: r["assigned_bpw"]) if rows else None
    max_row = max(rows, key=lambda r: r["assigned_bpw"]) if rows else None

    return {
        "schema": ALLOCATION_QC_SCHEMA,
        "target_bpw": round(float(target_bpw), 4),
        "mean_assigned_bpw": round(float(np.mean(bpw_arr)), 4) if bpw_arr.size else 0.0,
        "num_layers": len(rows),
        "sensitivity_meta": dict(sensitivity_meta or {}),
        "pearson_r": round(pearson_r, 4) if pearson_r is not None else None,
        "spearman_r": round(spearman_r, 4) if spearman_r is not None else None,
        "min_bpw_layer": min_row,
        "max_bpw_layer": max_row,
        "under_allocated_layers": flagged_layers,
        "routing_health": routing_health,
        "passed": len(warnings) == 0,
        "warnings": warnings,
        "per_layer": rows,
    }


def format_allocation_qc(qc: Mapping[str, Any]) -> str:
    """Format a compact console summary for pre-encode QC logging."""
    lines = [
        f"[ALLOC QC] layers={qc['num_layers']} | target={qc['target_bpw']:.4f} "
        f"| mean={qc['mean_assigned_bpw']:.4f} | spearman_r={qc['spearman_r']} "
        f"| pearson_r={qc['pearson_r']} | passed={qc['passed']}"
    ]
    rh = qc.get("routing_health")
    if isinstance(rh, Mapping):
        lines.append(
            f"[ROUTING QC] p99/p10={rh['p99_over_p10']}x | gini={rh['gini']:.4f} "
            f"| zeros={rh['zeros']} | lt_{rh['min_hits_threshold']}={rh['lt_threshold']} "
            f"| passed={rh['passed']}"
        )
    for w in qc.get("warnings", ()):
        lines.append(f"[QC WARN] {w}")
    return "\n".join(lines)


def write_allocation_qc(path: Union[str, Path], qc: Mapping[str, Any]) -> Path:
    """Persist `allocation_qc.json` to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    return out
