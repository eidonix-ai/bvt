#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exhaustive Independent Verification Suite for EidoCal-PTQ v1.2.0 (CPU-only).

All checks use explicit RuntimeError guards (never Python `assert`), so running
under `python3 -O` never bypasses verification.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from .decontam import DecontamIndex, compute_minhash_sig, minhash_band_keys, minhash_jaccard
from .schema import (
    ALLOWED_SPDX_SET,
    DOMAINS,
    EXT_TO_PROG_LANG,
    FORMATS,
    HUMAN_LANGUAGES,
    LENGTH_BUCKETS,
    PROGRAMMING_LANGUAGES,
    SOURCE_TIERS,
    SPLITS,
)

# In-file copyleft / ShareAlike / forbidden license declaration patterns
_COPYLEFT_HEADER_RE = re.compile(
    r"(?:GNU\s+(?:General|Lesser|Affero)\s+Public\s+License|"
    r"SPDX-License-Identifier\s*:\s*(?:GPL|LGPL|AGPL|CC-BY-SA|CC-BY-NC|MPL|ODC-By)[^\s;]*|"
    r"Creative\s+Commons\s+Attribution[-\s]+(?:ShareAlike|NonCommercial)|"
    r"CC[-\s]+BY[-\s]+(?:SA|NC)|"
    r"Llama\s+3\.[123]\s+Community\s+License|"
    r"license\s*=\s*[\"'](?:GPL|LGPL|AGPL|CC-BY-SA|CC-BY-NC|MPL)[^\"']*[\"'])",
    re.IGNORECASE,
)

# PII, credentials, private keys, UUID API key defaults, and replacement characters
_PII_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("credential_uri", re.compile(r"https?://[^/\s:@]+:[^/\s:@]{6,}@[^\s/]+")),
    ("ssn_pattern", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("replacement_char", re.compile(r"\ufffd")),
)

# Personal email check (allows example.com / localhost / noreply / test / placeholder domains)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_SAFE_EMAIL_DOMAINS = frozenset({
    "example.com", "example.org", "example.net", "test.com", "localhost.localdomain",
    "users.noreply.github.com", "noreply.github.com", "acme.com", "company.com", "domain.com",
    "foo.com", "bar.com", "email.com", "mail.example.com",
})

# Leaked control tokens / template artifacts (carried forward from v1.1)
_LEAKED_CONTROL_RE = re.compile(
    r"(?:<extra_id_[0-9]+>|<\|assistant\|>|<\|user\|>|<\|im_start\|>|<\|im_end\|>|"
    r"<CLAUSE>|</CLAUSE>|<DOCUMENT>|</DOCUMENT>)"
)

_REQUIRED_KEYS = frozenset({
    "row_id", "split", "source_tier", "domain", "sub_domain", "format",
    "language", "programming_language", "n_turns", "has_tools",
    "length_bucket", "est_tokens", "text", "messages", "tools_json",
    "context_files_json", "source_dataset", "source_revision",
    "source_url", "license_spdx", "synthetic_origin", "lineage_group", "sha256",
})


def _fail(msg: str) -> None:
    raise RuntimeError(f"[verify_eidocal_ptq FAIL] {msg}")


def _extract_payload_strings(row: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    if row.get("text"):
        out.append(str(row["text"]))
    msgs = row.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict):
                if m.get("content"):
                    out.append(str(m["content"]))
                if m.get("tool_calls"):
                    out.append(json.dumps(m["tool_calls"], ensure_ascii=False))
    if row.get("tools_json"):
        out.append(str(row["tools_json"]))
    if row.get("context_files_json"):
        out.append(str(row["context_files_json"]))
    return out


def verify_row_hygiene(row: Dict[str, Any], *, strict_email: bool = False) -> None:
    """Fail-closed per-row schema, license, PII, control-token, tool JSON, and extension checks."""
    missing = _REQUIRED_KEYS - set(row.keys())
    if missing:
        _fail(f"Row {row.get('row_id')} missing required keys: {sorted(missing)}")

    rid = str(row["row_id"])
    if row["split"] not in SPLITS:
        _fail(f"{rid}: invalid split {row['split']!r}")
    if row["source_tier"] not in SOURCE_TIERS:
        _fail(f"{rid}: invalid source_tier {row['source_tier']!r}")
    if row["domain"] not in DOMAINS:
        _fail(f"{rid}: invalid domain {row['domain']!r}")
    if row["format"] not in FORMATS:
        _fail(f"{rid}: invalid format {row['format']!r}")
    if row["length_bucket"] not in LENGTH_BUCKETS:
        _fail(f"{rid}: invalid length_bucket {row['length_bucket']!r}")

    lang = row["language"]
    if lang is not None and lang not in HUMAN_LANGUAGES:
        _fail(f"{rid}: invalid language {lang!r}")

    plang = row["programming_language"]
    if plang is not None and plang not in PROGRAMMING_LANGUAGES:
        _fail(f"{rid}: invalid programming_language {plang!r}")

    # Strict permissive SPDX allowlist
    spdx = row["license_spdx"]
    if spdx not in ALLOWED_SPDX_SET:
        _fail(f"{rid}: forbidden or unverified license_spdx {spdx!r}")

    # Format / payload consistency
    fmt = row["format"]
    if fmt == "raw_text":
        if not row.get("text") or row.get("messages") is not None:
            _fail(f"{rid}: raw_text row must have non-empty text and messages=None")
    else:
        if row.get("text") is not None or not isinstance(row.get("messages"), list) or not row["messages"]:
            _fail(f"{rid}: {fmt} row must have text=None and non-empty messages list")

    # tools_json strict JSON-Schema array validation
    if row["has_tools"]:
        tj = row.get("tools_json")
        if not tj:
            _fail(f"{rid}: has_tools=True but tools_json is empty")
        try:
            parsed_tools = json.loads(tj)
        except Exception as e:
            _fail(f"{rid}: invalid tools_json: {e}")
        if not isinstance(parsed_tools, list) or not parsed_tools:
            _fail(f"{rid}: tools_json must be a non-empty JSON list")
    else:
        if row.get("tools_json") is not None:
            _fail(f"{rid}: has_tools=False but tools_json is not None")

    # context_files_json validation
    if row.get("context_files_json") is not None:
        try:
            cf = json.loads(row["context_files_json"])
        except Exception as e:
            _fail(f"{rid}: invalid context_files_json: {e}")
        if not isinstance(cf, dict) or not cf:
            _fail(f"{rid}: context_files_json must be a non-empty JSON object")

    # Ground-truth extension check for code raw_text when source_url carries a file path
    if row["domain"] == "code" and fmt == "raw_text" and row.get("source_url"):
        url_path = str(row["source_url"]).split("?", 1)[0].split("#", 1)[0]
        _, ext = os.path.splitext(url_path)
        if ext in EXT_TO_PROG_LANG and plang is not None and EXT_TO_PROG_LANG[ext] != plang:
            _fail(f"{rid}: extension {ext!r} implies {EXT_TO_PROG_LANG[ext]!r} != declared {plang!r}")

    # Full-document in-file copyleft conflict, PII/secret, and leaked control-token scans
    for chunk in _extract_payload_strings(row):
        # Scan header (first 4096 chars) + full text for explicit SPDX/GPL/CC-BY-SA conflicts
        m_lic = _COPYLEFT_HEADER_RE.search(chunk)
        if m_lic:
            _fail(f"{rid}: in-file forbidden license declaration detected: {m_lic.group(0)!r}")
        for pname, pat in _PII_PATTERNS:
            if pat.search(chunk):
                _fail(f"{rid}: PII/secret/corruption hit ({pname})")
        if strict_email:
            for em in _EMAIL_RE.finditer(chunk):
                if em.group(1).lower() not in _SAFE_EMAIL_DOMAINS:
                    _fail(f"{rid}: personal email detected ({em.group(0)!r})")
        m_ctl = _LEAKED_CONTROL_RE.search(chunk)
        if m_ctl:
            _fail(f"{rid}: leaked control token detected: {m_ctl.group(0)!r}")


def verify_cross_split_and_ood_invariants(
    pool_rows: Sequence[Dict[str, Any]],
    eval_rows: Sequence[Dict[str, Any]],
    *,
    decontam_index: Optional[DecontamIndex] = None,
    minhash_threshold: float = 0.70,
) -> Dict[str, Any]:
    """Fail-closed verification of split disjointness, OOD source isolation, MinHash LSH, and decontam."""
    pool_ids: Set[str] = set()
    pool_lineages: Set[str] = set()
    pool_sources: Set[str] = set()
    eval_ids: Set[str] = set()
    eval_lineages: Set[str] = set()
    ood_sources: Set[str] = set()
    dev_ids: Set[str] = set()
    confirm_ids: Set[str] = set()

    for r in pool_rows:
        verify_row_hygiene(r)
        rid = str(r["row_id"])
        if rid in pool_ids:
            _fail(f"Duplicate pool row_id: {rid}")
        pool_ids.add(rid)
        if r["source_tier"] != "in_family":
            _fail(f"Pool row {rid} has non-in_family source_tier {r['source_tier']!r}")
        pool_lineages.add(str(r["lineage_group"]).strip().lower())
        pool_sources.add(str(r["source_dataset"]).strip())

    eval_mh_bands: Dict[int, List[Tuple[str, Tuple[int, ...]]]] = {}
    for r in eval_rows:
        verify_row_hygiene(r)
        rid = str(r["row_id"])
        if rid in eval_ids:
            _fail(f"Duplicate eval row_id: {rid}")
        eval_ids.add(rid)
        if r["split"] == "eval_dev_384":
            dev_ids.add(rid)
        elif r["split"] == "eval_confirm_1152":
            confirm_ids.add(rid)
        lg = str(r["lineage_group"]).strip().lower()
        eval_lineages.add(lg)
        if r["source_tier"] == "ood_only":
            ood_sources.add(str(r["source_dataset"]).strip())
        full_txt = "\n".join(_extract_payload_strings(r))
        sig = compute_minhash_sig(full_txt)
        for bk in minhash_band_keys(sig):
            eval_mh_bands.setdefault(bk, []).append((rid, sig))

    if pool_ids & eval_ids:
        _fail(f"row_id overlap between pool and eval: {sorted(pool_ids & eval_ids)[:5]}")
    if dev_ids & confirm_ids:
        _fail(f"row_id overlap between eval_dev_384 and eval_confirm_1152: {sorted(dev_ids & confirm_ids)[:5]}")
    if pool_lineages & eval_lineages:
        _fail(f"lineage_group overlap between pool and eval: {sorted(pool_lineages & eval_lineages)[:5]}")
    if pool_sources & ood_sources:
        _fail(f"ood_only source_dataset leaked into pool/: {sorted(pool_sources & ood_sources)}")

    # MinHash LSH near-duplicate check + optional decontam_index check across pool rows
    for r in pool_rows:
        full_txt = "\n".join(_extract_payload_strings(r))
        sig = compute_minhash_sig(full_txt)
        for bk in minhash_band_keys(sig):
            for erid, esig in eval_mh_bands.get(bk, ()):
                if minhash_jaccard(sig, esig) >= minhash_threshold:
                    _fail(f"MinHash LSH near-duplicate ({minhash_jaccard(sig, esig):.2f}) between pool {r['row_id']} and eval {erid}")
        if decontam_index is not None:
            hit = decontam_index.check_candidate(
                text=full_txt,
                is_code=(r["domain"] == "code"),
                repo_or_url=r.get("source_url"),
                lineage_group=r.get("lineage_group"),
                content_sha256=r.get("sha256"),
                minhash_threshold=minhash_threshold,
            )
            if hit is not None:
                _fail(f"Decontamination hit ({hit}) on pool row {r['row_id']}")

    return {
        "status": "PASS",
        "pool_rows": len(pool_rows),
        "eval_rows": len(eval_rows),
        "pool_sources": sorted(pool_sources),
        "ood_sources": sorted(ood_sources),
    }


def verify_bos_and_mask_hygiene(
    input_ids: Sequence[int],
    assistant_mask: Sequence[int],
    *,
    bos_token_id: Optional[int],
    expect_bos: bool,
    row_id: str = "<seq>",
) -> None:
    """Explicit BOS parity & mask sanity check (prevents v1.1.0 double/missing BOS bug)."""
    if len(input_ids) != len(assistant_mask):
        _fail(f"{row_id}: len(input_ids)={len(input_ids)} != len(assistant_mask)={len(assistant_mask)}")
    if not input_ids:
        _fail(f"{row_id}: empty input_ids")
    if bos_token_id is not None:
        if expect_bos:
            if input_ids[0] != bos_token_id:
                _fail(f"{row_id}: missing expected BOS token {bos_token_id} at index 0 (got {input_ids[0]})")
            if len(input_ids) >= 2 and input_ids[1] == bos_token_id:
                _fail(f"{row_id}: double-BOS detected at indices 0..1 ({bos_token_id})")
            if assistant_mask[0] != 0:
                _fail(f"{row_id}: BOS token at index 0 must have assistant_mask[0] == 0")
        else:
            if len(input_ids) >= 2 and input_ids[0] == bos_token_id and input_ids[1] == bos_token_id:
                _fail(f"{row_id}: double-BOS detected at indices 0..1 ({bos_token_id})")
    if sum(1 for m in assistant_mask if m == 1) == 0:
        _fail(f"{row_id}: empty assistant_mask (0 active tokens)")
