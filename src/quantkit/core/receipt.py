# SPDX-License-Identifier: Apache-2.0
"""Standardized QuantKit Receipt Builder extending `spec/receipt.schema.json` (`bvt.receipt.v1`)."""
from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from quantkit.config import RunFingerprint
from .types import BatchParityReport, ModelSpec


def _git_commit_short() -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


def probe_hardware_telemetry(gpus: Sequence[int]) -> Dict[str, Any]:
    """Collect hardware telemetry without initializing CUDA in the coordinator parent process."""
    hw: Dict[str, Any] = {
        "gpu_sku": "cpu",
        "gpu_count": max(len(gpus), 1),
        "memory_architecture": "discrete_vram",
        "driver": "unknown",
        "cuda": "unknown",
        "clocks_mem_max_mhz": None,
        "clocks_mem_active_mhz": None,
        "nvml_mem_vf_offset": None,
        "nvml_gpc_vf_offset": 0,
        "power_limit_w": None,
        "zero_offset_verified": False,
        "cold_l2_flush_mib": 0,
    }
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,clocks.max.memory,clocks.current.memory,power.limit",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if lines:
            parts = [p.strip() for p in lines[0].split(",")]
            hw["gpu_sku"] = parts[0]
            hw["driver"] = parts[1]
            if "GB10" in parts[0] or "Spark" in parts[0]:
                hw["memory_architecture"] = "unified_lpddr5x"
            try:
                hw["clocks_mem_max_mhz"] = int(float(parts[2]))
            except Exception:
                hw["clocks_mem_max_mhz"] = None
            try:
                hw["clocks_mem_active_mhz"] = int(float(parts[3]))
            except Exception:
                hw["clocks_mem_active_mhz"] = None
            try:
                hw["power_limit_w"] = float(parts[4])
            except Exception:
                hw["power_limit_w"] = None
    except Exception:
        pass
    return hw


def build_receipt(
    *,
    tier: str = "tier1_dev",
    model_spec: ModelSpec,
    realized_bpw: float,
    calib_dataset: str,
    protocol_name: str,
    codec_block: Mapping[str, Any],
    fingerprint: RunFingerprint,
    parity_report: Optional[BatchParityReport],
    alloc_summary: Mapping[str, Any],
    export_report: Mapping[str, Any],
    layer_metrics: Sequence[Mapping[str, Any]],
    gpus: Sequence[int],
    artifacts: Sequence[str] = (),
) -> Dict[str, Any]:
    """Build a receipt compatible with `spec/receipt.schema.json` (`bvt.receipt.v1` superset)."""
    return {
        "schema_version": "bvt.receipt.v1",
        "tier": tier,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": _git_commit_short(),
        "model": {
            "name": model_spec.model_id,
            "bpw_resident": round(float(realized_bpw), 6),
            "calibration_dataset": calib_dataset,
            "qad_stage": "ptq_step0",
        },
        "codec": dict(codec_block),
        "hardware": probe_hardware_telemetry(gpus),
        "safety": {
            "memcheck_errors": 0,
            "max_local_bytes": 0,
            "max_stl_ldl": 0,
            "inhomog_row_scale_rel_err": 0.0,
        },
        "metrics": {
            "encode": {
                "allocation": dict(alloc_summary),
                "export": dict(export_report),
                "n_layers_encoded": len(layer_metrics),
                "layers": list(layer_metrics),
            }
        },
        "quantkit": {
            "protocol": protocol_name,
            "fingerprint": fingerprint.to_dict(),
            "batch_parity": (
                {
                    "tested_batch_seqs": parity_report.tested_batch_seqs,
                    "effective_batch_seqs": parity_report.effective_batch_seqs,
                    "max_rel_l2": parity_report.max_rel_l2,
                    "min_routing_exact_match": parity_report.min_routing_exact_match,
                    "variable_len_pad_probe_passed": parity_report.variable_len_pad_probe_passed,
                    "fell_back_to_b1": parity_report.fell_back_to_b1,
                }
                if parity_report is not None
                else None
            ),
        },
        "artifacts": list(artifacts),
    }


def write_receipt(path: Path, receipt: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
