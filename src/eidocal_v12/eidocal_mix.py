#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sidecar-Aware Token-Budgeted Calibration & QAD/QAT/SFT Mixer (`eidocal-mix`) for EidoCal-PTQ v1.2.0.

Key design guarantees:
  - Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`).
  - Default recipe (when `--recipe` is omitted) hits the measured MoE convex optimum:
    54.90% raw_text / 20.22% non-thinking (effort=none) / 24.88% reasoning+multiturn (effort=high).
  - Clean axis separation: `code` and `structured_tools` are never conflated with human English;
    top-level `languages:` applies cleanly per natural-language domain (`language_scope: per_domain`).
  - Zero nanny blocks: prints transparent target vs. realized tables (both `non_pad_tokens` and
    `loss_tokens`) + warnings, never blocking feasible single-domain or skewed user recipes.
  - Sidecar pre-join on `(row_id, row_sha256)` against orthogonal `v1.2/effort=<tier>/pool/*.parquet`
    budgets directly on realized on-policy teacher token lengths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from .schema import (
    BUDGET_BASES,
    DOMAIN_SUPPORTED_FORMATS,
    DOMAINS,
    EFFORT_TIERS,
    FORMATS,
    HUMAN_LANGUAGES,
    NATURAL_LANGUAGE_DOMAINS,
    PROGRAMMING_LANGUAGES,
    SCHEMA_VERSION,
    parse_token_count,
    validate_known_keys,
)

FLOAT_TOL = 1e-6


def default_ptq_recipe() -> Dict[str, Any]:
    """Built-in §3.1 default MoE PTQ recipe (54.90% raw / 20.22% effort=none / 24.88% effort=high)."""
    return {
        "schema": SCHEMA_VERSION,
        "name": "ptq_default_en80_multi20",
        "tokens": "4M",
        "budget_basis": "non_pad_tokens",
        "seq_len": 8192,
        "pack_raw_text": True,
        "pack_group_by": ["domain", "language", "programming_language"],
        "drop_last_partial_block": False,
        "seed": 20261230,
        "on_shortfall": "error",
        "allow_single_row_above_budget": True,
        "cell_overshoot_tolerance": 1.25,
        "trace_effort": {"chat": "none", "multiturn": "high"},
        "language_scope": "per_domain",
        "languages": {"english": 80},
        "domains": {
            "code": {
                "pct": 22,
                "format": {
                    "raw_text": {
                        "pct": 55,
                        "programming_languages": {
                            "python": 14, "rust": 14, "java": 14, "cpp": 14, "go": 13, "typescript": 13,
                        },
                    },
                    "chat": {
                        "pct": 20,
                        "programming_languages": {
                            "python": 18, "rust": 17, "java": 17, "cpp": 16, "go": 16, "typescript": 16,
                        },
                    },
                    "multiturn": {
                        "pct": 25,
                        "programming_languages": {
                            "python": 18, "rust": 17, "java": 17, "cpp": 16, "go": 16, "typescript": 16,
                        },
                    },
                },
            },
            "structured_tools": {"pct": 13, "format": {"raw_text": 25, "chat": 20, "multiturn": 55}},
            "general_prose": {"pct": 13, "format": {"raw_text": 100}},
            "tech_docs": {"pct": 12, "format": {"raw_text": 75, "chat": 25}},
            "science": {
                "pct": 11,
                "format": {
                    "raw_text": 55,
                    "chat": {"pct": 45, "effort": {"none": 56, "high": 44}},
                },
            },
            "grounded_chat": {"pct": 11, "format": {"chat": 50, "multiturn": 50}},
            "math": {
                "pct": 10,
                "format": {
                    "raw_text": 35,
                    "chat": {"pct": 65, "effort": {"none": 30, "high": 70}},
                },
            },
            "legal": {"pct": 8, "format": {"raw_text": 100}},
        },
    }


def resolve_pct_map(
    spec: Optional[Dict[str, float]],
    canonical_keys: Sequence[str],
    context: str,
    *,
    unconstrained_when_none: bool = False,
) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
    """Resolve `sum <= 100` map with 1e-6 float tolerance, `k: 0` exclusion, and uniform implicit remainder.

    Returns (normalized_fractions_dict_or_None, expansion_banner_or_None).
    """
    if spec is None:
        if unconstrained_when_none:
            return None, None
        n = len(canonical_keys)
        return ({k: 1.0 / n for k in canonical_keys}, None)

    if isinstance(spec, str):
        if spec.strip().lower() == "uniform":
            n = len(canonical_keys)
            return ({k: 1.0 / n for k in canonical_keys}, None)
        raise ValueError(f"Invalid string value {spec!r} for {context} (expected mapping or 'uniform')")

    if not isinstance(spec, dict):
        raise ValueError(f"Expected mapping for {context}, got {type(spec).__name__}")

    validate_known_keys(spec.keys(), canonical_keys, context)

    for k, v in spec.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v < 0:
            raise ValueError(f"Weight for {context}.{k} must be a finite number >= 0, got {v!r}")

    total = float(sum(float(v) for v in spec.values()))
    if total > 100.0 + FLOAT_TOL:
        raise ValueError(f"Weights in {context} sum to {total:.6f} > 100.0")

    out: Dict[str, float] = {}
    banner: Optional[str] = None
    rem = max(0.0, 100.0 - total)

    if abs(total - 100.0) <= FLOAT_TOL:
        scale = 100.0 / total if total > 0 else 1.0
        for k, v in spec.items():
            if float(v) > 0:
                out[k] = (float(v) * scale) / 100.0
        return out, None

    unspecified = [k for k in canonical_keys if k not in spec]
    if rem > FLOAT_TOL and not unspecified:
        raise ValueError(f"Weights in {context} sum to {total:.6f} < 100.0 with no unspecified keys left for remainder")

    for k, v in spec.items():
        if float(v) > 0:
            out[k] = float(v) / 100.0
    if rem > FLOAT_TOL:
        share = (rem / len(unspecified)) / 100.0
        for u in unspecified:
            out[u] = share
        preview = ", ".join(f"{u}={share*100:.2f}%" for u in unspecified[:6])
        if len(unspecified) > 6:
            preview += f", ... ({len(unspecified)} total)"
        banner = f"[IMPLICIT REMAINDER] {context}: {rem:.2f}% auto-distributed across {preview}"
    return out, banner


@dataclass
class LeafSpec:
    domain: str
    fmt: str
    effort: Optional[str]  # None for raw_text; effort tier for chat/multiturn
    frac: float            # Fraction of total token budget (sums to 1.0 across all leaves)
    languages: Optional[Dict[str, float]] = None
    programming_languages: Optional[Dict[str, float]] = None


@dataclass
class ResolvedRecipe:
    name: str
    tokens: int
    budget_basis: str
    seq_len: int
    pack_raw_text: bool
    pack_group_by: Tuple[str, ...]
    drop_last_partial_block: bool
    seed: int
    on_shortfall: str
    language_scope: str
    allow_single_row_above_budget: bool
    cell_overshoot_tolerance: float
    leaves: List[LeafSpec]
    banners: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def regime_summary(self) -> Dict[str, float]:
        """Exact aggregate share across raw_text / non-thinking (effort=none) / thinking+multiturn."""
        raw = sum(lf.frac for lf in self.leaves if lf.fmt == "raw_text")
        nothink = sum(lf.frac for lf in self.leaves if lf.fmt != "raw_text" and lf.effort == "none")
        think = sum(lf.frac for lf in self.leaves if lf.fmt != "raw_text" and lf.effort != "none")
        return {
            "raw_text": round(raw * 100.0, 4),
            "non_thinking": round(nothink * 100.0, 4),
            "reasoning_or_multiturn": round(think * 100.0, 4),
        }


def parse_effort_cli(raw: str, active_formats: Sequence[str]) -> Dict[str, str]:
    """Parse `--effort chat=none,multiturn=high` (rejects ambiguous bare `--effort high` across mixed formats)."""
    s = raw.strip()
    if "=" not in s:
        if s not in EFFORT_TIERS:
            raise ValueError(f"Unknown effort tier {s!r}; expected one of {EFFORT_TIERS}")
        non_raw = [f for f in active_formats if f != "raw_text"]
        if len(set(non_raw)) > 1:
            raise ValueError(
                f"Ambiguous bare --effort {s!r} with both chat and multiturn active! "
                f"Specify explicitly, e.g. --effort chat=none,multiturn={s} or --effort all={s}"
            )
        return {f: s for f in non_raw}

    out: Dict[str, str] = {}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid effort entry {part!r}; expected format=tier")
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        if v not in EFFORT_TIERS:
            raise ValueError(f"Invalid effort tier {v!r} for {k!r}; valid: {EFFORT_TIERS}")
        if k == "all":
            out["chat"] = v
            out["multiturn"] = v
        elif k in ("chat", "multiturn"):
            out[k] = v
        else:
            raise ValueError(f"Invalid format {k!r} in --effort (expected chat, multiturn, or all)")
    return out


def resolve_recipe(
    raw: Dict[str, Any],
    *,
    cli_tokens: Optional[str] = None,
    cli_effort: Optional[str] = None,
    cli_budget_basis: Optional[str] = None,
    cli_on_shortfall: Optional[str] = None,
) -> ResolvedRecipe:
    """Resolve and validate a `eidocal.mix.v2` YAML/JSON dict into exact fractional leaves."""
    if raw.get("schema", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema {raw.get('schema')!r}; expected {SCHEMA_VERSION!r}")

    name = str(raw.get("name", "custom_mix"))
    tokens = parse_token_count(cli_tokens if cli_tokens is not None else raw.get("tokens", "4M"))
    budget_basis = str(cli_budget_basis or raw.get("budget_basis", "non_pad_tokens"))
    if budget_basis not in BUDGET_BASES:
        raise ValueError(f"Invalid budget_basis {budget_basis!r}; valid: {BUDGET_BASES}")

    seq_len = int(raw.get("seq_len", 8192))
    if seq_len < 64:
        raise ValueError(f"seq_len must be >= 64, got {seq_len}")
    pack_raw_text = bool(raw.get("pack_raw_text", True))
    pgb = raw.get("pack_group_by", ["domain", "language", "programming_language"])
    pack_group_by = tuple(pgb) if pgb else ()
    drop_last = bool(raw.get("drop_last_partial_block", False))
    seed = int(raw.get("seed", 20261230))
    on_shortfall = str(cli_on_shortfall or raw.get("on_shortfall", "error"))
    if on_shortfall not in ("error", "stream_upstream", "cap_and_redistribute", "repeat_up_to_2x"):
        raise ValueError(f"Invalid on_shortfall {on_shortfall!r}")

    language_scope = str(raw.get("language_scope", "per_domain"))
    if language_scope not in ("per_domain", "global"):
        raise ValueError(f"Invalid language_scope {language_scope!r}; expected 'per_domain' or 'global'")

    allow_single = bool(raw.get("allow_single_row_above_budget", True))
    overshoot_tol = float(raw.get("cell_overshoot_tolerance", 1.25))

    banners: List[str] = []
    warnings: List[str] = []

    # Top-level languages: None (omitted) -> unconstrained!
    top_langs, lang_banner = resolve_pct_map(
        raw.get("languages"), HUMAN_LANGUAGES, "languages", unconstrained_when_none=True
    )
    if lang_banner:
        banners.append(lang_banner)

    # Top-level default_format
    default_fmt_raw = raw.get("default_format")
    default_fmt: Optional[Dict[str, float]] = None
    if default_fmt_raw is not None:
        default_fmt, b = resolve_pct_map(default_fmt_raw, FORMATS, "default_format")
        if b:
            banners.append(b)

    # Default trace_effort
    trace_effort: Dict[str, str] = {"chat": "none", "multiturn": "high"}
    if isinstance(raw.get("trace_effort"), dict):
        for fk, ev in raw["trace_effort"].items():
            if fk not in ("chat", "multiturn") or ev not in EFFORT_TIERS:
                raise ValueError(f"Invalid trace_effort entry {fk!r}: {ev!r}")
            trace_effort[fk] = ev

    # Domains
    dom_raw = raw.get("domains")
    if not isinstance(dom_raw, dict) or not dom_raw:
        raise ValueError("Recipe must include a non-empty `domains:` mapping")
    validate_known_keys(dom_raw.keys(), DOMAINS, "domains")

    dom_pct_in: Dict[str, float] = {}
    for d, dv in dom_raw.items():
        if isinstance(dv, (int, float)) and not isinstance(dv, bool):
            dom_pct_in[d] = float(dv)
        elif isinstance(dv, dict):
            if "pct" not in dv:
                raise ValueError(f"domains.{d} block must specify `pct:`")
            dom_pct_in[d] = float(dv["pct"])
        else:
            raise ValueError(f"Invalid domains.{d} value: {dv!r}")

    dom_fracs, dom_banner = resolve_pct_map(dom_pct_in, DOMAINS, "domains")
    assert dom_fracs is not None
    if dom_banner:
        banners.append(dom_banner)

    # Collect active formats first to validate CLI `--effort`
    active_formats_seen: List[str] = []
    leaves: List[LeafSpec] = []

    for d, d_frac in dom_fracs.items():
        d_cfg = dom_raw.get(d, {})
        if not isinstance(d_cfg, dict):
            d_cfg = {}
        supported_fmts = DOMAIN_SUPPORTED_FORMATS[d]

        # Domain-level language override (if present) or clean per_domain rule
        if "languages" in d_cfg:
            d_langs, b = resolve_pct_map(d_cfg["languages"], HUMAN_LANGUAGES, f"domains.{d}.languages", unconstrained_when_none=True)
            if b:
                banners.append(b)
        elif d in NATURAL_LANGUAGE_DOMAINS:
            d_langs = top_langs
        else:
            # code & structured_tools stay human-language unconstrained unless explicitly specified!
            d_langs = None

        # Domain-level programming_languages override (optional)
        d_plangs: Optional[Dict[str, float]] = None
        if "programming_languages" in d_cfg:
            d_plangs, b = resolve_pct_map(
                d_cfg["programming_languages"], PROGRAMMING_LANGUAGES, f"domains.{d}.programming_languages", unconstrained_when_none=True
            )
            if b:
                banners.append(b)

        # Format resolution for this domain
        fmt_cfg = d_cfg.get("format")
        fmt_pct_in: Dict[str, float] = {}
        fmt_subcfg: Dict[str, Dict[str, Any]] = {}
        if fmt_cfg is None:
            if default_fmt is not None:
                sub = {f: default_fmt[f] for f in supported_fmts if f in default_fmt}
                s_tot = sum(sub.values())
                if s_tot <= 0:
                    fmt_fracs = {f: 1.0 / len(supported_fmts) for f in supported_fmts}
                else:
                    fmt_fracs = {f: v / s_tot for f, v in sub.items()}
            else:
                fmt_fracs = {f: 1.0 / len(supported_fmts) for f in supported_fmts}
        else:
            if not isinstance(fmt_cfg, dict):
                raise ValueError(f"domains.{d}.format must be a mapping")
            validate_known_keys(fmt_cfg.keys(), supported_fmts, f"domains.{d}.format")
            for fk, fv in fmt_cfg.items():
                if isinstance(fv, (int, float)) and not isinstance(fv, bool):
                    fmt_pct_in[fk] = float(fv)
                elif isinstance(fv, dict):
                    if "pct" not in fv:
                        raise ValueError(f"domains.{d}.format.{fk} must specify `pct:`")
                    fmt_pct_in[fk] = float(fv["pct"])
                    fmt_subcfg[fk] = fv
                else:
                    raise ValueError(f"Invalid domains.{d}.format.{fk}: {fv!r}")
            fmt_fracs_opt, fb = resolve_pct_map(fmt_pct_in, supported_fmts, f"domains.{d}.format")
            assert fmt_fracs_opt is not None
            fmt_fracs = fmt_fracs_opt
            if fb:
                banners.append(fb)

        for fk, f_frac in fmt_fracs.items():
            active_formats_seen.append(fk)
            sub = fmt_subcfg.get(fk, {})

            # Strict subtree shadowing for languages & programming_languages
            if "languages" in sub:
                leaf_langs, b = resolve_pct_map(
                    sub["languages"], HUMAN_LANGUAGES, f"domains.{d}.format.{fk}.languages", unconstrained_when_none=True
                )
                if b:
                    banners.append(b)
            else:
                leaf_langs = d_langs

            if "programming_languages" in sub:
                leaf_plangs, b = resolve_pct_map(
                    sub["programming_languages"],
                    PROGRAMMING_LANGUAGES,
                    f"domains.{d}.format.{fk}.programming_languages",
                    unconstrained_when_none=True,
                )
                if b:
                    banners.append(b)
            else:
                leaf_plangs = d_plangs

            # Effort splitting (e.g. math.chat -> {none: 30, high: 70})
            if fk == "raw_text":
                leaves.append(LeafSpec(d, fk, None, d_frac * f_frac, leaf_langs, leaf_plangs))
            else:
                eff_cfg = sub.get("effort")
                if eff_cfg is None:
                    leaves.append(LeafSpec(d, fk, trace_effort[fk], d_frac * f_frac, leaf_langs, leaf_plangs))
                elif isinstance(eff_cfg, str):
                    if eff_cfg not in EFFORT_TIERS:
                        raise ValueError(f"Invalid effort {eff_cfg!r} in domains.{d}.format.{fk}")
                    leaves.append(LeafSpec(d, fk, eff_cfg, d_frac * f_frac, leaf_langs, leaf_plangs))
                elif isinstance(eff_cfg, dict):
                    eff_fracs, eb = resolve_pct_map(eff_cfg, EFFORT_TIERS, f"domains.{d}.format.{fk}.effort")
                    assert eff_fracs is not None
                    if eb:
                        banners.append(eb)
                    for ev, e_frac in eff_fracs.items():
                        leaves.append(LeafSpec(d, fk, ev, d_frac * f_frac * e_frac, leaf_langs, leaf_plangs))
                else:
                    raise ValueError(f"Invalid effort config in domains.{d}.format.{fk}: {eff_cfg!r}")

    # Apply CLI `--effort` override if provided (validating bare --effort ambiguity!)
    if cli_effort:
        cli_eff_map = parse_effort_cli(cli_effort, active_formats_seen)
        # Re-map leaves without explicit per-domain effort split
        for lf in leaves:
            if lf.fmt in cli_eff_map:
                # Only override default format effort when single effort leaf exists for (domain, fmt)
                same = [x for x in leaves if x.domain == lf.domain and x.fmt == lf.fmt]
                if len(same) == 1:
                    lf.effort = cli_eff_map[lf.fmt]

    return ResolvedRecipe(
        name=name,
        tokens=tokens,
        budget_basis=budget_basis,
        seq_len=seq_len,
        pack_raw_text=pack_raw_text,
        pack_group_by=pack_group_by,
        drop_last_partial_block=drop_last,
        seed=seed,
        on_shortfall=on_shortfall,
        language_scope=language_scope,
        allow_single_row_above_budget=allow_single,
        cell_overshoot_tolerance=overshoot_tol,
        leaves=leaves,
        banners=banners,
        warnings=warnings,
    )


def _row_sort_key(seed: int, salt: str, row_id: str) -> str:
    return hashlib.sha256(f"{seed}:{salt}:{row_id}".encode("utf-8")).hexdigest()


def _row_token_counts(
    row: Dict[str, Any],
    trace: Optional[Dict[str, Any]],
) -> Tuple[int, int]:
    """Return unclamped (non_pad_tokens, loss_tokens) so sidecar > seq_len filtering is never bypassed."""
    if trace is not None:
        np_tok = int(trace.get("non_pad_tokens") or len(trace.get("input_ids", [])))
        spans = trace.get("assistant_spans") or []
        loss_tok = sum(max(0, int(e) - int(s)) for s, e in spans)
        return np_tok, loss_tok
    est = int(row["est_tokens"])
    if row["format"] == "raw_text":
        return est, max(0, est - 1)
    msgs = row.get("messages") or []
    if isinstance(msgs, str):
        msgs = json.loads(msgs)
    total_chars = 0
    asst_chars = 0
    for m in msgs:
        if not isinstance(m, dict):
            continue
        c_len = len(str(m.get("content") or ""))
        rc_len = len(str(m.get("reasoning_content") or ""))
        tc_raw = m.get("tool_calls")
        tc_len = len(tc_raw if isinstance(tc_raw, str) else json.dumps(tc_raw, ensure_ascii=False)) if tc_raw else 0
        m_len = c_len + rc_len + tc_len
        total_chars += m_len
        if m.get("role") == "assistant":
            asst_chars += m_len
    frac = (asst_chars / total_chars) if total_chars > 0 else 0.5
    return est, max(1, int(round(est * frac)))


def _select_stratified_rows(
    candidates: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], int, int]],
    target_budget: int,
    *,
    budget_basis: str,
    seed: int,
    sort_salt: str,
    seq_len: int,
    allow_single_row_above_budget: bool,
    overshoot_tolerance: float,
    on_shortfall: str,
) -> Tuple[List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], int, int]], int, int, Optional[str]]:
    """Select rows strictly by token budget with Priority-1 sub_domain -> Priority-2 length_bucket stratification."""
    if not candidates:
        return [], 0, 0, f"empty cell (requested {target_budget:,} tokens, 0 eligible rows)"

    eligible = []
    for item in candidates:
        row, tr, np_tok, loss_tok = item
        if row["format"] != "raw_text" and np_tok > seq_len:
            continue
        eligible.append(item)
    if not eligible:
        return [], 0, 0, f"all {len(candidates)} candidate rows exceed seq_len={seq_len}"

    def _cost(item: Tuple[Dict[str, Any], Optional[Dict[str, Any]], int, int]) -> int:
        if budget_basis == "loss_tokens":
            return item[3]
        if budget_basis == "padded_slots":
            return seq_len if item[0]["format"] != "raw_text" else item[2]
        return item[2]

    by_sub: Dict[str, Dict[str, List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], int, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for it in eligible:
        by_sub[str(it[0]["sub_domain"])][str(it[0]["length_bucket"])].append(it)
    for sd in by_sub:
        for lb in by_sub[sd]:
            by_sub[sd][lb].sort(key=lambda x: _row_sort_key(seed, sort_salt, str(x[0]["row_id"])))

    # Interleave deterministically across sub_domains (Priority 1) -> length_buckets (Priority 2)
    ordered: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], int, int]] = []
    sub_names = sorted(by_sub.keys())
    sub_iters: Dict[str, List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], int, int]]] = {}
    for sd in sub_names:
        lbs = sorted(by_sub[sd].keys())
        lb_idx = {lb: 0 for lb in lbs}
        flat: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], int, int]] = []
        while True:
            progressed = False
            for lb in lbs:
                if lb_idx[lb] < len(by_sub[sd][lb]):
                    flat.append(by_sub[sd][lb][lb_idx[lb]])
                    lb_idx[lb] += 1
                    progressed = True
            if not progressed:
                break
        sub_iters[sd] = flat

    sd_idx = {sd: 0 for sd in sub_names}
    while True:
        progressed = False
        for sd in sub_names:
            if sd_idx[sd] < len(sub_iters[sd]):
                ordered.append(sub_iters[sd][sd_idx[sd]])
                sd_idx[sd] += 1
                progressed = True
        if not progressed:
            break

    max_budget = int(round(target_budget * overshoot_tolerance))
    selected: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], int, int]] = []
    acc = 0
    acc_np = 0
    acc_loss = 0
    epochs = 2 if on_shortfall == "repeat_up_to_2x" else 1

    for _ep in range(epochs):
        for it in ordered:
            c = _cost(it)
            if c <= 0:
                continue
            if acc + c <= max_budget:
                selected.append(it)
                acc += c
                acc_np += it[2]
                acc_loss += it[3]
                if acc >= target_budget:
                    return selected, acc_np, acc_loss, None

    if not selected and allow_single_row_above_budget:
        shortest = min(ordered, key=_cost)
        if shortest[0]["format"] == "raw_text" or shortest[2] <= seq_len:
            c = _cost(shortest)
            warn = f"small-cell overshoot: accepted 1 shortest row ({c:,} tok > target {target_budget:,} tok)"
            return [shortest], shortest[2], shortest[3], warn

    if acc < target_budget:
        return selected, acc_np, acc_loss, f"shortfall: realized {acc:,} / {target_budget:,} tokens"
    return selected, acc_np, acc_loss, None


def run_mix(
    pool_rows: Sequence[Dict[str, Any]],
    recipe_dict: Dict[str, Any],
    *,
    sidecar_by_effort: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    trace_policy: str = "require",
    cli_tokens: Optional[str] = None,
    cli_effort: Optional[str] = None,
    cli_budget_basis: Optional[str] = None,
    cli_on_shortfall: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute exact token-budgeted mixing over `pool_rows` (+ optional sidecar traces) in memory."""
    rec = resolve_recipe(
        recipe_dict,
        cli_tokens=cli_tokens,
        cli_effort=cli_effort,
        cli_budget_basis=cli_budget_basis,
        cli_on_shortfall=cli_on_shortfall,
    )
    has_sidecar = sidecar_by_effort is not None
    warnings = list(rec.warnings)
    shortfalls: List[str] = []
    missing_trace_ids: List[Tuple[str, str]] = []  # (effort, row_id)

    # Index pool rows by (domain, fmt)
    by_df: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in pool_rows:
        by_df[(str(r["domain"]), str(r["format"]))].append(r)

    selected_all: List[Dict[str, Any]] = []
    cell_reports: List[Dict[str, Any]] = []
    # Prevent duplicate row_id selection across effort-split leaves sharing (domain, fmt)!
    used_row_ids_by_df: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    # Track surplus cells for optional `cap_and_redistribute` 2nd-pass token top-up
    surplus_cells: List[Tuple[str, LeafSpec, List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], int, int]]]] = []
    total_shortfall_tokens = 0

    for lf in rec.leaves:
        leaf_budget = max(1, int(round(rec.tokens * lf.frac)))
        rows_df = by_df.get((lf.domain, lf.fmt), [])
        already_used = used_row_ids_by_df[(lf.domain, lf.fmt)]

        # Pre-join sidecar traces for chat/multiturn (never raw_text)
        joined: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], int, int]] = []
        eff_map = (sidecar_by_effort or {}).get(lf.effort or "", {}) if (has_sidecar and lf.fmt != "raw_text") else {}
        for r in rows_df:
            rid = str(r["row_id"])
            if rec.on_shortfall != "repeat_up_to_2x" and rid in already_used:
                continue
            tr: Optional[Dict[str, Any]] = None
            if has_sidecar and lf.fmt != "raw_text" and trace_policy != "reference_only":
                cand_tr = eff_map.get(rid)
                if cand_tr is not None:
                    if cand_tr.get("row_sha256") and cand_tr["row_sha256"] != r["sha256"]:
                        raise RuntimeError(
                            f"Sidecar row_sha256 mismatch on {rid}: "
                            f"pantry={r['sha256']} vs sidecar={cand_tr['row_sha256']}"
                        )
                    tr = cand_tr
                elif trace_policy == "require":
                    missing_trace_ids.append((lf.effort or "none", rid))
                    continue
            np_tok, loss_tok = _row_token_counts(r, tr)
            joined.append((r, tr, np_tok, loss_tok))

        # Sub-partition leaf by programming_languages (if set) and/or languages (per_domain intersection)
        sub_cells: List[Tuple[str, Optional[str], Optional[str], int, List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], int, int]]]] = []

        if lf.programming_languages:
            avail_pl = {str(x[0]["programming_language"]) for x in joined if x[0].get("programming_language")}
            active_pl = {k: v for k, v in lf.programming_languages.items() if k in avail_pl}
            missing_pl = [k for k in lf.programming_languages if k not in avail_pl]
            if missing_pl:
                warnings.append(
                    f"{lf.domain}.{lf.fmt}: absent programming_languages {missing_pl[:8]} "
                    f"({len(missing_pl)} total); renormalizing over {len(active_pl)} available"
                )
            tot_pl = sum(active_pl.values())
            if tot_pl <= 0:
                shortfalls.append(f"{lf.domain}.{lf.fmt}: 0 available rows for requested programming_languages")
                continue
            for pl, w in sorted(active_pl.items()):
                c_bud = max(1, int(round(leaf_budget * (w / tot_pl))))
                c_rows = [x for x in joined if x[0].get("programming_language") == pl]
                sub_cells.append((f"{lf.domain}.{lf.fmt}[{pl}]", pl, None, c_bud, c_rows))
        elif lf.languages:
            avail_hl = {str(x[0]["language"]) for x in joined if x[0].get("language") is not None}
            active_hl = {k: v for k, v in lf.languages.items() if k in avail_hl}
            missing_hl = [k for k in lf.languages if k not in avail_hl]
            if missing_hl:
                warnings.append(
                    f"{lf.domain}.{lf.fmt}: absent languages {missing_hl[:8]} ({len(missing_hl)} total); "
                    f"renormalizing over {len(active_hl)} available"
                )
            tot_hl = sum(active_hl.values())
            if tot_hl <= 0:
                shortfalls.append(f"{lf.domain}.{lf.fmt}: 0 available rows for requested languages")
                continue
            for hl, w in sorted(active_hl.items()):
                c_bud = max(1, int(round(leaf_budget * (w / tot_hl))))
                c_rows = [x for x in joined if x[0].get("language") == hl]
                sub_cells.append((f"{lf.domain}.{lf.fmt}[{hl}]", None, hl, c_bud, c_rows))
        else:
            sub_cells.append((f"{lf.domain}.{lf.fmt}", None, None, leaf_budget, joined))

        for label, pl, hl, c_bud, c_rows in sub_cells:
            salt = f"{lf.domain}:{lf.fmt}:{lf.effort}:{pl}:{hl}"
            picked, np_sum, loss_sum, note = _select_stratified_rows(
                c_rows,
                c_bud,
                budget_basis=rec.budget_basis,
                seed=rec.seed,
                sort_salt=salt,
                seq_len=rec.seq_len,
                allow_single_row_above_budget=rec.allow_single_row_above_budget,
                overshoot_tolerance=rec.cell_overshoot_tolerance,
                on_shortfall=rec.on_shortfall,
            )
            picked_ids = {str(x[0]["row_id"]) for x in picked}
            used_row_ids_by_df[(lf.domain, lf.fmt)].update(picked_ids)
            if note:
                if "shortfall" in note or "empty" in note or "exceed" in note:
                    shortfalls.append(f"{label}: {note}")
                    realized_c = loss_sum if rec.budget_basis == "loss_tokens" else np_sum
                    total_shortfall_tokens += max(0, c_bud - realized_c)
                else:
                    warnings.append(f"{label}: {note}")
            else:
                rem_rows = [x for x in c_rows if str(x[0]["row_id"]) not in picked_ids]
                if rem_rows:
                    surplus_cells.append((label, lf, rem_rows))
            for r, tr, np_t, l_t in picked:
                selected_all.append({
                    "row": r,
                    "trace": tr,
                    "target_effort": lf.effort,
                    "non_pad_tokens": np_t,
                    "loss_tokens": l_t,
                    "on_policy": tr is not None,
                })
            cell_reports.append({
                "cell": label,
                "domain": lf.domain,
                "format": lf.fmt,
                "effort": lf.effort,
                "programming_language": pl,
                "language": hl,
                "target_tokens": c_bud,
                "realized_non_pad_tokens": np_sum,
                "realized_loss_tokens": loss_sum,
                "rows": len(picked),
            })

    # Real 2nd-pass proportional redistribution when on_shortfall == "cap_and_redistribute"
    if total_shortfall_tokens > 0 and rec.on_shortfall == "cap_and_redistribute" and surplus_cells:
        per_cell_extra = max(1, total_shortfall_tokens // len(surplus_cells))
        rem_to_fill = total_shortfall_tokens
        for label, lf, rem_rows in surplus_cells:
            if rem_to_fill <= 0:
                break
            already = used_row_ids_by_df[(lf.domain, lf.fmt)]
            avail = [x for x in rem_rows if str(x[0]["row_id"]) not in already]
            if not avail:
                continue
            ask = min(per_cell_extra, rem_to_fill)
            extra_picked, ex_np, ex_loss, _ = _select_stratified_rows(
                avail,
                ask,
                budget_basis=rec.budget_basis,
                seed=rec.seed + 1,
                sort_salt=f"redist:{label}:{lf.effort}",
                seq_len=rec.seq_len,
                allow_single_row_above_budget=False,
                overshoot_tolerance=rec.cell_overshoot_tolerance,
                on_shortfall="cap_and_redistribute",
            )
            for r, tr, np_t, l_t in extra_picked:
                used_row_ids_by_df[(lf.domain, lf.fmt)].add(str(r["row_id"]))
                selected_all.append({
                    "row": r,
                    "trace": tr,
                    "target_effort": lf.effort,
                    "non_pad_tokens": np_t,
                    "loss_tokens": l_t,
                    "on_policy": tr is not None,
                })
            rem_to_fill -= ex_loss if rec.budget_basis == "loss_tokens" else ex_np

    if shortfalls and rec.on_shortfall == "error":
        hint = ""
        if missing_trace_ids:
            hint = f"\nMissing sidecar traces ({len(missing_trace_ids)} rows). Run `eidocal-opd --fill-missing`."
        raise RuntimeError("Mix shortfall (on_shortfall=error):\n  - " + "\n  - ".join(shortfalls) + hint)

    tot_np = sum(x["non_pad_tokens"] for x in selected_all)
    tot_loss = sum(x["loss_tokens"] for x in selected_all)
    receipt = {
        "schema": SCHEMA_VERSION,
        "name": rec.name,
        "budget_basis": rec.budget_basis,
        "target_tokens": rec.tokens,
        "realized_non_pad_tokens": tot_np,
        "realized_loss_tokens": tot_loss,
        "n_rows": len(selected_all),
        "regime_target_pct": rec.regime_summary(),
        "banners": rec.banners,
        "warnings": warnings,
        "shortfalls": shortfalls,
        "cells": cell_reports,
    }
    return {"selected": selected_all, "receipt": receipt}


def _load_yaml_or_json(path: Path) -> Dict[str, Any]:
    txt = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(txt)
    try:
        import yaml  # type: ignore
        return yaml.safe_load(txt)
    except ImportError as e:
        raise RuntimeError("PyYAML is required to load .yaml recipes (`pip install pyyaml`)") from e


def _load_pool_parquet(pantry_dir: Path) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq  # type: ignore

    rows: List[Dict[str, Any]] = []
    for pf in sorted((pantry_dir / "pool").rglob("*.parquet")):
        tbl = pq.read_table(pf)
        for rec in tbl.to_pylist():
            if isinstance(rec.get("messages"), str):
                try:
                    rec["messages"] = json.loads(rec["messages"])
                except Exception:
                    pass
            rows.append(rec)
    return rows


def _load_sidecar_dir(sidecar_dir: Path) -> Dict[str, Dict[str, Dict[str, Any]]]:
    import pyarrow.parquet as pq  # type: ignore

    out: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for pf in sorted(sidecar_dir.rglob("*.parquet")):
        eff = "none"
        for part in pf.parts:
            if part.startswith("effort="):
                eff = part.split("=", 1)[1]
                break
        tbl = pq.read_table(pf)
        for rec in tbl.to_pylist():
            rid = str(rec.get("row_id") or "")
            if rid:
                out[eff][rid] = rec
    for jf in sorted(sidecar_dir.rglob("*.jsonl")):
        eff = "none"
        for part in jf.parts:
            if part.startswith("effort="):
                eff = part.split("=", 1)[1]
                break
        with jf.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rid = str(rec.get("row_id") or "")
                if rid:
                    out[eff][rid] = rec
    return dict(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="EidoCal-PTQ v1.2.0 sidecar-aware token-budgeted mixer")
    ap.add_argument("--recipe", type=Path, default=None, help="YAML/JSON recipe (omitted -> built-in PTQ 55/20/25 default)")
    ap.add_argument("--pantry", type=Path, default=None, help="Local EidoCal-PTQ v1.2.0 pantry directory (contains pool/**/*.parquet)")
    ap.add_argument("--out", type=Path, default=None, help="Output JSONL path for materialized calibration/QAD slice")
    ap.add_argument("--receipt-out", type=Path, default=None, help="Optional JSON receipt output path (default: <out>.receipt.json)")
    ap.add_argument("--sidecar-dir", type=Path, default=None, help="Optional on-policy trace sidecar root (effort=<tier>/pool/*.parquet)")
    ap.add_argument("--trace-policy", choices=["require", "prefer", "reference_only"], default="prefer")
    ap.add_argument("--tokens", type=str, default=None, help="Override token budget (e.g. 1M, 4M, 256M)")
    ap.add_argument("--effort", type=str, default=None, help="Override effort (e.g. chat=none,multiturn=high)")
    ap.add_argument("--budget-basis", type=str, default=None, choices=BUDGET_BASES)
    ap.add_argument("--on-shortfall", type=str, default=None)
    ap.add_argument("--dry-run", action="store_true", help="Print resolved mix plan and exit")
    args = ap.parse_args(argv)

    raw = _load_yaml_or_json(args.recipe) if args.recipe else default_ptq_recipe()
    rec = resolve_recipe(
        raw,
        cli_tokens=args.tokens,
        cli_effort=args.effort,
        cli_budget_basis=args.budget_basis,
        cli_on_shortfall=args.on_shortfall,
    )
    print(f"=== EidoCal-PTQ v1.2.0 Recipe Plan: {rec.name} ({rec.tokens:,} {rec.budget_basis}) ===")
    for b in rec.banners:
        print(f"  {b}")
    print(f"  Regime split (%): {rec.regime_summary()}")
    for lf in rec.leaves:
        print(f"  {lf.domain:18s} | {lf.fmt:9s} | effort={str(lf.effort):6s} | {lf.frac*100:6.2f}% ({int(round(rec.tokens*lf.frac)):>9,d} tok)")

    if args.dry_run or args.pantry is None:
        return 0

    pool_rows = _load_pool_parquet(args.pantry)
    sidecar = _load_sidecar_dir(args.sidecar_dir) if args.sidecar_dir is not None else None
    res = run_mix(
        pool_rows,
        raw,
        sidecar_by_effort=sidecar,
        trace_policy=args.trace_policy,
        cli_tokens=args.tokens,
        cli_effort=args.effort,
        cli_budget_basis=args.budget_basis,
        cli_on_shortfall=args.on_shortfall,
    )
    receipt = res["receipt"]
    print(
        f"=== Realized Mix: {receipt['n_rows']:,} rows | "
        f"non_pad_tokens={receipt['realized_non_pad_tokens']:,} | "
        f"loss_tokens={receipt['realized_loss_tokens']:,} ==="
    )
    for w in receipt.get("warnings") or []:
        print(f"  [WARN] {w}")
    for s in receipt.get("shortfalls") or []:
        print(f"  [SHORTFALL] {s}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for item in res["selected"]:
                out_row = dict(item["row"])
                out_row["target_effort"] = item["target_effort"]
                out_row["on_policy"] = item["on_policy"]
                if item["trace"] is not None:
                    out_row["on_policy_trace"] = item["trace"]
                f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
        rec_p = args.receipt_out or args.out.with_suffix(args.out.suffix + ".receipt.json")
        rec_p.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {args.out} ({receipt['n_rows']:,} rows) + {rec_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
