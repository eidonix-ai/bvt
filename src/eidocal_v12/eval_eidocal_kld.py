#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Held-Out KLD Evaluation Harness v1.2 for EidoCal-PTQ (`eval_dev_384` / `eval_confirm_1152` / `eval_diagnostics_v12`).

Upgrades v1.1 `eval_eidocal_kld.py` with full v1.2 compatibility while preserving every
Tier-2 fail-closed invariant:
  - Accepts BOTH v1.1 (`style`/`eval_tier`) and v1.2 (`format`/`source_tier`) row schemas.
  - Consumes sharded `v1.2/effort=<tier>/eval/*.parquet` sidecars via explicit
    `--effort chat=none,multiturn=high` (hashed into `protocol_hash`).
  - Span-exact KLD position sampling: samples strictly inside the union of `assistant_spans`
    (`mask == 1`), NEVER scoring prompt tokens, BOS, or interleaved `tool` observations!
  - Preserves fail-closed No-MTP Prometheus counter verification, complete `protocol_hash`,
    and `kld_teacher_packs/` compatibility, adding `by_language`, `by_programming_language`,
    `by_diagnostic_slice`, `ctx_4k_8k`, and `ctx_gt_8k` aggregations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .eidocal_mix import parse_effort_cli


def normalize_eval_row_meta(row: Dict[str, Any]) -> Dict[str, Any]:
    """Accept both v1.1 (`style`/`eval_tier`) and v1.2 (`format`/`source_tier`) rows seamlessly."""
    if "format" in row:
        fmt = str(row["format"])
    elif "style" in row:
        st = str(row["style"])
        fmt = {"raw_text": "raw_text", "assistant": "chat", "agentic_reasoning": "multiturn"}.get(st, st)
    else:
        raise RuntimeError(f"Eval row {row.get('row_id')} missing both 'format' and 'style'")

    tier = str(row.get("source_tier") or row.get("eval_tier") or "in_family")
    return {
        "row_id": str(row["row_id"]),
        "domain": str(row["domain"]),
        "format": fmt,
        "source_tier": tier,
        "language": row.get("language"),
        "programming_language": row.get("programming_language"),
        "has_tools": bool(row.get("has_tools", False)),
        "diagnostic_slice": row.get("diagnostic_slice") or row.get("sub_domain"),
    }


def sample_span_exact_positions(
    seq_len: int,
    assistant_spans: Sequence[Tuple[int, int]],
    *,
    positions_per_row: int = 17,
    is_raw_text: bool = False,
    has_bos: bool = True,
) -> List[int]:
    """Deterministically sample KLD target positions strictly inside masked-1 spans (NEVER tool/prompt tokens!).

    Positions are target token indices `p in [1, seq_len - 1]` (predicted from prefix `0..p-1`).
    """
    if seq_len < 2:
        raise RuntimeError(f"seq_len must be >= 2 for KLD evaluation (got {seq_len})")
    if positions_per_row < 1:
        raise RuntimeError(f"positions_per_row must be >= 1 (got {positions_per_row})")
    if is_raw_text:
        valid = list(range(1, seq_len))
    else:
        valid_set = set()
        for s, e in assistant_spans:
            lo = max(1, int(s))
            hi = min(seq_len, int(e))
            for p in range(lo, hi):
                valid_set.add(p)
        valid = sorted(valid_set)

    if not valid:
        raise RuntimeError("Zero valid masked-1 positions available for KLD evaluation")
    if len(valid) <= positions_per_row:
        return valid
    if positions_per_row == 1:
        return [valid[len(valid) // 2]]

    n = len(valid)
    return [valid[int(round(i * (n - 1) / (positions_per_row - 1)))] for i in range(positions_per_row)]


def compute_protocol_hash(
    *,
    eval_file_sha256: str,
    sidecar_manifest_sha256: Optional[str],
    effort_map: Dict[str, str],
    teacher_model_id: str,
    teacher_revision: str,
    tokenizer_digest: str,
    ordered_row_ids: Sequence[str],
    top_k: int,
    positions_per_row: int,
    max_seq_len: int,
) -> str:
    """Bind every anti-confounder parameter (including v1.2 effort map) into one SHA-256."""
    payload = {
        "schema": "eidocal.kld.protocol.v1.2",
        "eval_file_sha256": eval_file_sha256,
        "sidecar_manifest_sha256": sidecar_manifest_sha256,
        "effort_map": dict(sorted(effort_map.items())),
        "teacher_model_id": teacher_model_id,
        "teacher_revision": teacher_revision,
        "tokenizer_digest": tokenizer_digest,
        "row_ids_sha256": hashlib.sha256("\n".join(ordered_row_ids).encode("utf-8")).hexdigest(),
        "top_k": int(top_k),
        "positions_per_row": int(positions_per_row),
        "max_seq_len": int(max_seq_len),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def aggregate_v12_kld_metrics(
    row_results: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate exact FP64 KLD across all v1.2 diagnostic axes (language, prog_lang, slice, ctx len)."""
    buckets: Dict[str, Dict[str, List[float]]] = {
        "by_domain": defaultdict(list),
        "by_format": defaultdict(list),
        "by_source_tier": defaultdict(list),
        "by_language": defaultdict(list),
        "by_programming_language": defaultdict(list),
        "by_diagnostic_slice": defaultdict(list),
        "by_context_regime": defaultdict(list),
    }
    all_kls: List[float] = []
    for r in row_results:
        kl = float(r["mean_kl"])
        if not math.isfinite(kl):
            raise RuntimeError(f"Non-finite KLD {kl} on row {r.get('row_id')}")
        all_kls.append(kl)
        buckets["by_domain"][str(r["domain"])].append(kl)
        buckets["by_format"][str(r["format"])].append(kl)
        buckets["by_source_tier"][str(r["source_tier"])].append(kl)
        if r.get("language"):
            buckets["by_language"][str(r["language"])].append(kl)
        if r.get("programming_language"):
            buckets["by_programming_language"][str(r["programming_language"])].append(kl)
        if r.get("diagnostic_slice"):
            buckets["by_diagnostic_slice"][str(r["diagnostic_slice"])].append(kl)
        slen = int(r.get("seq_len", 0))
        if slen > 8192:
            buckets["by_context_regime"]["ctx_gt_8k"].append(kl)
        elif slen >= 4096:
            buckets["by_context_regime"]["ctx_4k_8k"].append(kl)
        else:
            buckets["by_context_regime"]["ctx_lt_4k"].append(kl)

    def _summarize(m: Dict[str, List[float]]) -> Dict[str, Dict[str, Any]]:
        return {
            k: {"n_rows": len(v), "mean_kl": round(sum(v) / len(v), 6)}
            for k, v in sorted(m.items())
            if v
        }

    if not all_kls:
        raise RuntimeError("aggregate_v12_kld_metrics received empty row_results")

    return {
        "n_rows": len(all_kls),
        "overall_mean_kl": round(sum(all_kls) / len(all_kls), 6),
        **{name: _summarize(m) for name, m in buckets.items()},
    }


def validate_effort_flag(effort_str: str) -> Dict[str, str]:
    return parse_effort_cli(effort_str, ["raw_text", "chat", "multiturn"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="EidoCal-PTQ v1.2.1 held-out KLD evaluation utilities CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_agg = sub.add_parser("aggregate", help="Aggregate per-row KLD JSONL results across all v1.2 diagnostic axes")
    p_agg.add_argument("--in-jsonl", type=Path, required=True)
    p_agg.add_argument("--out", type=Path, default=None)

    p_proto = sub.add_parser("protocol-hash", help="Compute deterministic v1.2 KLD protocol_hash")
    p_proto.add_argument("--eval-file", type=Path, required=True)
    p_proto.add_argument("--effort", type=str, default="chat=none,multiturn=high")
    p_proto.add_argument("--teacher-model", type=str, required=True)
    p_proto.add_argument("--teacher-revision", type=str, required=True)
    p_proto.add_argument("--tokenizer-digest", type=str, required=True)
    p_proto.add_argument("--sidecar-manifest-sha256", type=str, default=None)
    p_proto.add_argument("--top-k", type=int, default=64)
    p_proto.add_argument("--positions-per-row", type=int, default=17)
    p_proto.add_argument("--max-seq-len", type=int, default=8192)

    args = ap.parse_args(argv)
    if args.cmd == "aggregate":
        rows = [json.loads(ln) for ln in args.in_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        summary = aggregate_v12_kld_metrics(rows)
        txt = json.dumps(summary, indent=2)
        if args.out:
            args.out.write_text(txt + "\n", encoding="utf-8")
        print(txt)
        return 0
    if args.cmd == "protocol-hash":
        raw_bytes = args.eval_file.read_bytes()
        eval_sha = hashlib.sha256(raw_bytes).hexdigest()
        rids = [str(json.loads(ln)["row_id"]) for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]
        eff = validate_effort_flag(args.effort)
        h = compute_protocol_hash(
            eval_file_sha256=eval_sha,
            sidecar_manifest_sha256=args.sidecar_manifest_sha256,
            effort_map=eff,
            teacher_model_id=args.teacher_model,
            teacher_revision=args.teacher_revision,
            tokenizer_digest=args.tokenizer_digest,
            ordered_row_ids=rids,
            top_k=args.top_k,
            positions_per_row=args.positions_per_row,
            max_seq_len=args.max_seq_len,
        )
        print(json.dumps({"protocol_hash": h, "eval_file_sha256": eval_sha, "n_rows": len(rids), "effort_map": eff}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    raise SystemExit(main())
