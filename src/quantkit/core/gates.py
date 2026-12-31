# SPDX-License-Identifier: Apache-2.0
"""Fail-Closed Verification Gates (Gates 0, 1, 2, 3) for QuantKit.

Every gate raises `GateFailureError` on invariant breach so corrupted shards, silent ABI drift,
shadowed safetensors keys, or bad transforms can NEVER slip into a finished checkpoint.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import torch
from safetensors import safe_open

from .protocol import QuantProtocol
from .transforms import gated_activation_forward
from .types import EncodedMatrix, LayerContext, LayerPlan, ModelSpec, RatePoint


class GateFailureError(RuntimeError):
    """Fail-closed verification gate failure."""

    def __init__(self, gate: str, message: str):
        self.gate = gate
        super().__init__(f"[{gate} FAILED] {message}")


@torch.no_grad()
def verify_gate0_matrix(
    protocol: QuantProtocol,
    ctx: Any,
    encoded: EncodedMatrix,
    *,
    layer_ctx: Optional[LayerContext] = None,
    options: Mapping[str, Any],
    transform_atol: float = 0.0,
    model_rel_tol: float = 1e-6,
    tag: str = "",
) -> Dict[str, float]:
    """Gate 0: Bit-exact unpack oracle check (`0.0e+00` in transform/dequant domain, `< 1e-6` model space)."""
    w_hat_h_oracle, w_hat_oracle = protocol.unpack_matrix_oracle(
        ctx, encoded, layer_ctx=layer_ctx, options=options
    )
    ref_h = encoded.w_hat_transform.to(device=w_hat_h_oracle.device, dtype=torch.float32)
    ref_m = encoded.w_hat.to(device=w_hat_oracle.device, dtype=torch.float32)

    if not torch.isfinite(w_hat_h_oracle).all() or not torch.isfinite(w_hat_oracle).all():
        raise GateFailureError("GATE-0", f"{tag}: non-finite values in unpacked oracle tensors")

    max_abs_h = float((w_hat_h_oracle - ref_h).abs().max().item())
    if max_abs_h > float(transform_atol):
        raise GateFailureError(
            "GATE-0",
            f"{tag}: transform-domain unpack mismatch max_abs={max_abs_h:.6e} > {transform_atol:.1e} "
            f"(rate_id={encoded.rate_id})",
        )

    rel_l2_m = float(
        (
            (w_hat_oracle - ref_m).pow(2).sum().sqrt()
            / ref_m.pow(2).sum().sqrt().clamp_min(1e-12)
        ).item()
    )
    if rel_l2_m > float(model_rel_tol):
        raise GateFailureError(
            "GATE-0",
            f"{tag}: model-space unpack mismatch rel_l2={rel_l2_m:.6e} > {model_rel_tol:.1e} "
            f"(rate_id={encoded.rate_id})",
        )
    return {"transform_max_abs": max_abs_h, "model_rel_l2": rel_l2_m}


@torch.no_grad()
def verify_gate1_swiglu_perm(
    x_probe: torch.Tensor,
    w_gate_orig: torch.Tensor,
    w_up_orig: torch.Tensor,
    w_down_orig: torch.Tensor,
    w_gate_perm: torch.Tensor,
    w_up_perm: torch.Tensor,
    w_down_perm: torch.Tensor,
    *,
    perm_tp: torch.Tensor,
    block_size: int,
    activation: str = "silu",
    swiglu_limit: Optional[float] = None,
    rel_l2_tol: float = 1e-5,
) -> float:
    """Gate 1: Verify Within-TP Free SwiGLU Perm is an exact bijection & `< 1e-5` algebraic identity."""
    tp_ranks, i_local = int(perm_tp.shape[0]), int(perm_tp.shape[1])
    if i_local % int(block_size) != 0:
        raise GateFailureError("GATE-1", f"I_local={i_local} not divisible by block_size={block_size}")
    expected = torch.arange(i_local, device=perm_tp.device, dtype=perm_tp.dtype)
    for r in range(tp_ranks):
        if not torch.equal(torch.sort(perm_tp[r]).values, expected):
            raise GateFailureError("GATE-1", f"TP rank {r} permutation is not a valid bijection of 0..{i_local - 1}")

    x = x_probe.float()
    y_orig = (
        gated_activation_forward(
            x @ w_gate_orig.float().t(),
            x @ w_up_orig.float().t(),
            activation=activation,
            swiglu_limit=swiglu_limit,
        )
        @ w_down_orig.float().t()
    )
    y_perm = (
        gated_activation_forward(
            x @ w_gate_perm.float().t(),
            x @ w_up_perm.float().t(),
            activation=activation,
            swiglu_limit=swiglu_limit,
        )
        @ w_down_perm.float().t()
    )
    rel_l2 = float(
        ((y_perm - y_orig).pow(2).sum().sqrt() / y_orig.pow(2).sum().sqrt().clamp_min(1e-12)).item()
    )
    if not math.isfinite(rel_l2) or rel_l2 >= float(rel_l2_tol):
        raise GateFailureError(
            "GATE-1",
            f"SwiGLU permutation algebraic identity failed: rel_l2={rel_l2:.6e} >= {rel_l2_tol:.1e}",
        )
    return rel_l2


def verify_gate2_layer(
    *,
    layer_idx: int,
    metrics: Mapping[str, float],
    layer_plan: LayerPlan,
    rate_menu: Sequence[RatePoint],
    protocol: QuantProtocol,
    layer_ctx: Optional[LayerContext] = None,
    options: Mapping[str, Any],
    nse_envelope_mult: float = 1.6,
    max_clipped_beta_frac: float = 0.25,
) -> None:
    """Gate 2: Rate-weighted NSE envelope, finite HNSE, non-tautological `clipped_beta_frac`, & protocol telemetry."""
    mse_by_id = {rp.rate_id: float(rp.n01_mse) for rp in rate_menu}

    for key in ("mean_w1_nse", "mean_w2_nse", "mean_w1_hnse", "mean_w2_hnse", "beta_std", "clipped_beta_frac"):
        if key in metrics:
            v = float(metrics[key])
            if not math.isfinite(v):
                raise GateFailureError("GATE-2", f"L{layer_idx:02d}: non-finite metric {key}={v}")

    if "w13" in layer_plan.role_rates and "mean_w1_nse" in metrics:
        exp_w1 = sum(mse_by_id[int(r)] for r in layer_plan.role_rates["w13"]) / max(
            len(layer_plan.role_rates["w13"]), 1
        )
        max_w1 = max(exp_w1 * float(nse_envelope_mult), 1e-4)
        got_w1 = float(metrics["mean_w1_nse"])
        if not (0.0 < got_w1 <= max_w1):
            raise GateFailureError(
                "GATE-2",
                f"L{layer_idx:02d}: mean_w1_nse={got_w1:.6f} outside (0, {max_w1:.6f}] "
                f"(rate-weighted expected={exp_w1:.6f} * {nse_envelope_mult})",
            )

    if "w2" in layer_plan.role_rates and "mean_w2_nse" in metrics:
        exp_w2 = sum(mse_by_id[int(r)] for r in layer_plan.role_rates["w2"]) / max(
            len(layer_plan.role_rates["w2"]), 1
        )
        max_w2 = max(exp_w2 * float(nse_envelope_mult), 1e-4)
        got_w2 = float(metrics["mean_w2_nse"])
        if not (0.0 < got_w2 <= max_w2):
            raise GateFailureError(
                "GATE-2",
                f"L{layer_idx:02d}: mean_w2_nse={got_w2:.6f} outside (0, {max_w2:.6f}] "
                f"(rate-weighted expected={exp_w2:.6f} * {nse_envelope_mult})",
            )

    clipped_frac = float(metrics.get("clipped_beta_frac", 0.0))
    if clipped_frac >= float(max_clipped_beta_frac):
        raise GateFailureError(
            "GATE-2",
            f"L{layer_idx:02d}: clipped_beta_frac={clipped_frac:.4f} >= {max_clipped_beta_frac:.2f} "
            "(excessive beta_fold clip saturation)",
        )

    # Delegate protocol-specific diagnostics (e.g. direct_closed_frac on single-plane SM120 mode_halo=1)
    protocol.validate_layer_diagnostics(metrics, layer_ctx=layer_ctx, options=options)


def _read_safetensors_header(path: Path) -> Dict[str, Any]:
    with path.open("rb") as f:
        hdr_len = int.from_bytes(f.read(8), "little")
        return json.loads(f.read(hdr_len).decode("utf-8"))


def verify_gate3_export(
    *,
    out_dir: Path,
    encoded_layers: Sequence[int],
    model_spec: ModelSpec,
    is_replaced_key_fn: Callable[[str, set[int], ModelSpec], bool],
    protocol: QuantProtocol,
    shard_meta_pairs: Sequence[tuple[Path, Path]],
    options: Mapping[str, Any],
) -> Dict[str, Any]:
    """Gate 3: Fail-closed ABI SHA, RATE_SBITS, zero-shadowed-keys, and exact safetensors header check."""
    out_dir = Path(out_dir)
    idx_path = out_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise GateFailureError("GATE-3", f"Missing {idx_path}")

    index_data = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = index_data.get("weight_map") or {}
    if not weight_map:
        raise GateFailureError("GATE-3", "Empty weight_map in model.safetensors.index.json")

    enc_set = set(int(l) for l in encoded_layers)
    shadowed = [k for k in weight_map if is_replaced_key_fn(k, enc_set, model_spec)]
    if shadowed:
        raise GateFailureError(
            "GATE-3",
            f"Shadowed base expert/scale keys still present in index ({len(shadowed)}): {shadowed[:8]}",
        )

    # Bijection between indexed files and on-disk .safetensors files
    indexed_files = set(weight_map.values())
    disk_files = {p.name for p in out_dir.glob("*.safetensors")}
    missing_files = indexed_files - disk_files
    orphan_files = disk_files - indexed_files
    if missing_files:
        raise GateFailureError("GATE-3", f"Indexed safetensors missing on disk: {sorted(missing_files)[:5]}")
    if orphan_files:
        raise GateFailureError("GATE-3", f"Unindexed orphan safetensors on disk: {sorted(orphan_files)[:5]}")

    # Verify every key exists in its shard header and total_size equals exact byte sum
    headers: Dict[str, Dict[str, Any]] = {
        fname: _read_safetensors_header(out_dir / fname) for fname in sorted(indexed_files)
    }
    computed_bytes = 0
    for k, fname in weight_map.items():
        hdr = headers[fname]
        if k not in hdr:
            raise GateFailureError("GATE-3", f"Key {k!r} missing from shard header {fname}")
        lo, hi = hdr[k]["data_offsets"]
        computed_bytes += int(hi - lo)

    declared_bytes = int((index_data.get("metadata") or {}).get("total_size", -1))
    if declared_bytes != computed_bytes:
        raise GateFailureError(
            "GATE-3",
            f"total_size mismatch in model.safetensors.index.json: declared={declared_bytes} != computed={computed_bytes}",
        )

    # Protocol-specific ABI validation on every quantized shard
    for st_path, meta_path in shard_meta_pairs:
        protocol.validate_shard_abi(st_path, meta_path, options)

    cfg_path = out_dir / "config.json"
    if not cfg_path.is_file():
        raise GateFailureError("GATE-3", f"Missing {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    qcfg = cfg.get("quantization_config") or {}
    expected_qm = protocol.runtime_compatibility(options).hf_quant_method
    if qcfg.get("quant_method") != expected_qm:
        raise GateFailureError(
            "GATE-3",
            f"config.json quant_method={qcfg.get('quant_method')!r} != expected {expected_qm!r}",
        )

    return {
        "indexed_tensors": len(weight_map),
        "indexed_files": len(indexed_files),
        "total_bytes": computed_bytes,
        "validated_shards": len(shard_meta_pairs),
    }
