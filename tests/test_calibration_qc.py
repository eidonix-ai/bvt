# SPDX-License-Identifier: Apache-2.0
"""Unit tests for BVT calibration QC and per-layer sensitivity contracts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.trellis_residual.calibration_qc import (
    ALLOCATION_QC_SCHEMA,
    SCHEMA_VERSION,
    LayerSensitivityRecorder,
    audit_routing_health,
    build_allocation_qc,
    format_allocation_qc,
    load_layer_sensitivity,
    write_allocation_qc,
    write_kl_probe_sensitivity,
)


class _DummyMoEBlock(torch.nn.Module):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


def test_recorder_hooks_and_looped_pass_accumulation(tmp_path: Path) -> None:
    torch.manual_seed(0)
    b0 = _DummyMoEBlock(0.10)  # quiet layer, 1 pass
    b1 = _DummyMoEBlock(0.25)  # looped layer, 2 passes -> 0.50 total rel_delta
    b2 = _DummyMoEBlock(0.40)  # strong layer, 1 pass

    rec = LayerSensitivityRecorder()
    rec.attach_module(0, b0, output_is_delta=True)
    rec.attach_module(1, b1, output_is_delta=True)
    rec.attach_module(2, b2, output_is_delta=True)

    for _ in range(3):
        rec.reset_forward_pass_counters()
        x = torch.randn(16, 64)
        _ = b0(x)
        _ = b1(x)  # Cycle 0
        _ = b1(x)  # Cycle 1
        _ = b2(x)

    rec.remove_hooks()
    out_path = tmp_path / "layer_sensitivity.json"
    payload = rec.save(out_path, model_name="dummy-moe", calib_tokens=48)
    assert payload["schema"] == SCHEMA_VERSION
    assert payload["num_layers"] == 3
    assert payload["layers"]["1"]["distinct_passes"] == 2
    # Layer 1 (2 * 0.25 = 0.50) > Layer 2 (0.40) > Layer 0 (0.10)
    assert payload["layers"]["1"]["weight"] > payload["layers"]["2"]["weight"] > payload["layers"]["0"]["weight"]

    # Auto-discovery via calib_dir
    weights, meta = load_layer_sensitivity(calib_dir=tmp_path, layers=[0, 1, 2], power=1.0)
    assert meta["source"] == "file"
    assert abs(np.mean(list(weights.values())) - 1.0) < 1e-5
    assert weights[1] > weights[2] > weights[0]


def test_fail_closed_when_sensitivity_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="--allow-flat-layer-weights"):
        load_layer_sensitivity(calib_dir=tmp_path, layers=[0, 1, 2], allow_flat=False)

    weights, meta = load_layer_sensitivity(calib_dir=tmp_path, layers=[0, 1, 2], allow_flat=True)
    assert meta["source"] == "flat_override"
    assert weights == {0: 1.0, 1: 1.0, 2: 1.0}


def test_kl_probe_json_and_legacy_csv(tmp_path: Path) -> None:
    kl_path = tmp_path / "kl_sens.json"
    write_kl_probe_sensitivity(kl_path, {0: 0.2, 1: 0.8, 2: 0.5}, model_name="dummy")
    w_json, meta = load_layer_sensitivity(kl_path, layers=[0, 1, 2], power=0.5)
    assert meta["method"] == "kl_probe"
    assert w_json[1] > w_json[2] > w_json[0]

    csv_path = tmp_path / "legacy.csv"
    csv_path.write_text("layer,dkl_deps_onpolicy_all\n0,0.1\n1,0.9\n2,0.5\n", encoding="utf-8")
    w_csv, meta_csv = load_layer_sensitivity(csv_path, layers=[0, 1, 2], csv_col="dkl_deps_onpolicy_all")
    assert meta_csv["method"] == "csv:dkl_deps_onpolicy_all"
    assert w_csv[1] > w_csv[2] > w_csv[0]


def test_routing_health_audit_balanced_vs_skewed() -> None:
    rng = np.random.default_rng(42)
    balanced = rng.integers(800, 1600, size=(8, 64))
    ok = audit_routing_health(balanced)
    assert ok["passed"] is True
    assert ok["gini"] < 0.20
    assert ok["p99_over_p10"] < 3.0

    skewed = np.full((8, 64), 50.0)
    skewed[:, :4] = 50000.0
    skewed[0, -1] = 0.0
    bad = audit_routing_health(skewed)
    assert bad["passed"] is False
    assert bad["zeros"] == 1
    assert len(bad["warnings"]) >= 2


def test_allocation_qc_alignment_and_flagging(tmp_path: Path) -> None:
    sens = {0: 0.6, 1: 0.9, 2: 1.1, 3: 1.4}
    aligned_bpw = {0: 2.30, 1: 2.40, 2: 2.45, 3: 2.55}
    qc_ok = build_allocation_qc(
        layer_ids=[0, 1, 2, 3],
        layer_sensitivity=sens,
        layer_bpws=aligned_bpw,
        target_bpw=2.42,
        sensitivity_meta={"source": "file", "method": "residual_rel_delta"},
    )
    assert qc_ok["schema"] == ALLOCATION_QC_SCHEMA
    assert qc_ok["passed"] is True
    assert qc_ok["spearman_r"] == pytest.approx(1.0)
    assert qc_ok["under_allocated_layers"] == []

    # High-sensitivity layer 3 starved below target - 0.15
    bad_bpw = {0: 2.55, 1: 2.45, 2: 2.40, 3: 2.10}
    qc_bad = build_allocation_qc(
        layer_ids=[0, 1, 2, 3],
        layer_sensitivity=sens,
        layer_bpws=bad_bpw,
        target_bpw=2.42,
        sensitivity_meta={"source": "file", "method": "residual_rel_delta"},
    )
    assert qc_bad["passed"] is False
    assert 3 in qc_bad["under_allocated_layers"]
    assert "[QC WARN]" in format_allocation_qc(qc_bad)

    out_json = write_allocation_qc(tmp_path / "allocation_qc.json", qc_ok)
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["passed"] is True
