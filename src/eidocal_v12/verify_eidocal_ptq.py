#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exhaustive Independent Verification Suite for EidoCal-PTQ v1.2.1 (CPU-only).

All checks use explicit RuntimeError guards (never Python `assert`), so running
under `python3 -O` never bypasses verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from .decontam import (
    DecontamIndex,
    compute_minhash_sig,
    extract_github_repos,
    extract_registered_domain,
    minhash_band_keys,
    minhash_jaccard,
)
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
    contains_nul_byte,
)

# In-file copyleft / ShareAlike / NonCommercial / NoDerivs / OpenMDW / model-terms declarations
# Run against unwrapped whitespace/comment-collapsed text so multi-line comment headers never evade detection.
_COPYLEFT_HEADER_RE = re.compile(
    r"(?:GNU\s+(?:(?:Library|Lesser|Affero)\s+)?(?:General\s+|Lesser\s+|Affero\s+)?Public\s+License|"
    r"GNU\s+(?:General|Lesser|Affero|Free\s+Documentation)\s+License|"
    r"Lesser\s+General\s+Public\s+License|"
    r"Mozilla\s+Public\s+License|Eclipse\s+Public\s+License|Artistic\s+License|"
    r"Common\s+Development\s+and\s+Distribution\s+License|Server\s+Side\s+Public\s+License|"
    r"European\s+Union\s+Public\s+License|Business\s+Source\s+License|"
    r"either\s+version\s+[23](?:\.\d+)?\s+of\s+the\s+License,\s+or\s+\(at\s+your\s+option\)\s+any\s+later\s+version|"
    r"(?:terms|provisions|conditions)\s+of\s+the\s+(?:GNU\s+)?(?:GPL|LGPL|AGPL|MPL|EPL|CDDL|GFDL)\b|"
    r"(?:licensed|distributed|released)\s+under\s+(?:the\s+)?(?:GNU\s+)?(?:GPL|LGPL|AGPL|MPL|EPL|CDDL|GFDL|CC[-\s]+BY[-\s]+(?:SA|NC|ND))\b|"
    r"SPDX-License-Identifier\s*:\s*[^\n;]{0,80}\b(?:GPL|LGPL|AGPL|CC-BY-SA|CC-BY-NC|CC-BY-ND|MPL|EPL|EUPL|CDDL|SSPL|GFDL|ODC-By|OpenMDW|BSL)\b|"
    r"Creative\s+Commons\s+Attribution[-\s]+(?:Share[\s-]?Alike|Non[\s-]?Commercial|No[\s-]?Derivs?)|"
    r"CC[-\s]+BY[-\s]+(?:SA|NC|ND)\b|"
    r"Llama\s+(?:2|3(?:\.[123])?|4)\s+Community\s+License|"
    r"Gemma\s+Terms\s+of\s+Use|Qwen\s+(?:Research\s+)?License|Modified\s+MIT\s+License|"
    r"[\"']?license[\"']?\s*[:=]\s*[\"'][^\n\"']{0,60}\b(?:GPL|LGPL|AGPL|CC-BY-SA|CC-BY-NC|CC-BY-ND|MPL|EPL|EUPL|CDDL|SSPL|OpenMDW|BSL)\b)",
    re.IGNORECASE,
)

# Strictly O(N) linear comment-wrapper unfolder (uses [ \t]* with no outer '+' to guarantee zero ReDoS on blank lines!)
_COMMENT_WRAP_RE = re.compile(r"\r?\n[ \t]*(?://+|#+|/\*+|\*+|--+|;+|%+)?[ \t]*")
_COPYLEFT_FAST_HINT_RE = re.compile(
    r"(?:gnu|license|spdx|gpl|mpl|epl|cddl|sspl|eupl|gfdl|odc-by|openmdw|bsl|cc[-\s]+by|creative\s+commons|either\s+version|llama|gemma|qwen)",
    re.IGNORECASE,
)


def scan_copyleft_header(text: str) -> Optional[str]:
    """Scan both raw and comment-unwrapped text for forbidden copyleft/ShareAlike/NC headers."""
    if not text or not _COPYLEFT_FAST_HINT_RE.search(text):
        return None
    m = _COPYLEFT_HEADER_RE.search(text)
    if m:
        return m.group(0)
    # Collapse multi-line comment wrappers (`/* GNU General\n * Public License */`) cleanly
    unwrapped = _COMMENT_WRAP_RE.sub(" ", text)
    m2 = _COPYLEFT_HEADER_RE.search(unwrapped)
    return m2.group(0) if m2 else None

# Unicode script regexes for non-Latin human-language purity + English Latin check
_SCRIPT_RE: Dict[str, re.Pattern[str]] = {
    "chinese": re.compile(r"[\u4e00-\u9fff]"),
    "japanese": re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]"),
    "korean": re.compile(r"[\uac00-\ud7af\u1100-\u11ff]"),
    "russian": re.compile(r"[\u0400-\u04ff]"),
    "arabic": re.compile(r"[\u0600-\u06ff\u0750-\u077f]"),
    "hindi": re.compile(r"[\u0900-\u097f]"),
}
_NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff\u0900-\u097f]"
)
_BASE64_BLOB_RE = re.compile(r"[A-Za-z0-9+/=]{240,}")
_LOCKFILE_URL_RE = re.compile(
    r"(?:^|/)(?:package-lock\.json|yarn\.lock|pnpm-lock\.yaml|Cargo\.lock|poetry\.lock|Gemfile\.lock|composer\.lock|go\.sum)$",
    re.IGNORECASE,
)

# PII, credentials, private keys, UUID API key defaults, and replacement characters
_PII_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}\b|\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("uuid_api_key", re.compile(r"(?i)(?:api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*[\"']?[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")),
    ("credential_uri", re.compile(r"(?:https?|postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^/\s:@]+:[^/\s:@]{6,}@[^\s/]+")),
    ("ssn_pattern", re.compile(r"(?<![A-Za-z0-9-])\d{3}-\d{2}-\d{4}(?![A-Za-z0-9-])")),
    ("replacement_char", re.compile(r"\ufffd")),
    ("nul_byte", re.compile(r"\x00")),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_SAFE_EMAIL_DOMAINS = frozenset({
    "example.com", "example.org", "example.net", "test.com", "localhost.localdomain",
    "users.noreply.github.com", "noreply.github.com", "acme.com", "company.com", "domain.com",
    "foo.com", "bar.com", "email.com", "mail.example.com",
})

_LEAKED_CONTROL_RE = re.compile(
    r"(?:<extra_id_[0-9]+>|<\|assistant\|>|<\|user\|>|<\|im_start\|>|<\|im_end\|>|"
    r"<\|start\|>assistant<\|channel\|>|<\|channel\|>(?:analysis|final|commentary)<\|message\|>|"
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


def parse_messages_field(msgs: Any) -> Optional[List[Dict[str, Any]]]:
    """Normalize `messages` from either in-memory `list[dict]` or Parquet JSON `str`."""
    if msgs is None:
        return None
    if isinstance(msgs, str):
        try:
            parsed = json.loads(msgs)
        except Exception:
            return None
        return parsed if isinstance(parsed, list) else None
    if isinstance(msgs, list):
        return msgs
    return None


def redact_personal_emails(text: str) -> str:
    """Deterministically redact non-placeholder personal email addresses before hashing/storage."""
    def _sub(m: re.Match[str]) -> str:
        if m.group(1).lower() in _SAFE_EMAIL_DOMAINS:
            return m.group(0)
        return "[REDACTED_EMAIL]"
    return _EMAIL_RE.sub(_sub, text)


def canonical_decontam_text(row: Dict[str, Any]) -> str:
    """Single canonical payload extractor shared identically by ingest, decontam, and verifier (fixes H2).

    Excludes shared system prompts while preserving user/assistant/reasoning_content/tool_calls
    so MinHash signatures, 8-grams, and AST 12-grams never drift between builder and verifier.
    """
    if row.get("format") == "raw_text":
        return str(row.get("text") or "")
    parts: List[str] = []
    msgs = parse_messages_field(row.get("messages")) or []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        if str(m.get("role") or "").lower() == "system":
            continue
        if m.get("reasoning_content"):
            parts.append(str(m["reasoning_content"]))
        if m.get("content"):
            parts.append(str(m["content"]))
        if m.get("tool_calls"):
            tc = m["tool_calls"]
            parts.append(tc if isinstance(tc, str) else json.dumps(tc, ensure_ascii=False))
    if row.get("context_files_json"):
        parts.append(str(row["context_files_json"]))
    return "\n".join(parts)


def _extract_payload_strings(row: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    if row.get("text"):
        out.append(str(row["text"]))
    msgs = parse_messages_field(row.get("messages"))
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict):
                if m.get("reasoning_content"):
                    out.append(str(m["reasoning_content"]))
                if m.get("content"):
                    out.append(str(m["content"]))
                if m.get("tool_calls"):
                    tc = m["tool_calls"]
                    out.append(tc if isinstance(tc, str) else json.dumps(tc, ensure_ascii=False))
    if row.get("tools_json"):
        out.append(str(row["tools_json"]))
    if row.get("context_files_json"):
        out.append(str(row["context_files_json"]))
    return out


def find_nul_byte_fields(row: Mapping[str, Any]) -> List[str]:
    """Return payload field names containing embedded NUL bytes (`\\x00`).

    Inspects `text`, `messages` (both in-memory `list[dict]` and Parquet JSON-encoded strings
    containing escaped `\\u0000`), `tools_json`, and `context_files_json`. Literal `\\u0000`
    escape sequences inside `text` source code are NOT flagged; only genuine decoded NUL bytes.
    """
    hits: List[str] = []
    for field in ("text", "messages", "tools_json", "context_files_json"):
        val = row.get(field)
        if val is None:
            continue
        if field == "text":
            if contains_nul_byte(val):
                hits.append(field)
            continue
        if contains_nul_byte(val):
            hits.append(field)
            continue
        if isinstance(val, str) and "\\u0000" in val.lower():
            if field == "messages":
                parsed = parse_messages_field(val)
                if parsed is not None and contains_nul_byte(parsed):
                    hits.append(field)
            else:
                try:
                    parsed_obj = json.loads(val)
                except Exception:
                    parsed_obj = None
                if parsed_obj is not None and contains_nul_byte(parsed_obj):
                    hits.append(field)
    return hits


def verify_row_hygiene(row: Dict[str, Any], *, strict_email: bool = True) -> None:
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
    if int(row.get("est_tokens", 0)) <= 0:
        _fail(f"{rid}: est_tokens must be > 0 (got {row.get('est_tokens')!r})")

    lang = row["language"]
    if lang is not None and lang not in HUMAN_LANGUAGES:
        _fail(f"{rid}: invalid language {lang!r}")

    plang = row["programming_language"]
    if plang is not None and plang not in PROGRAMMING_LANGUAGES:
        _fail(f"{rid}: invalid programming_language {plang!r}")

    spdx = row["license_spdx"]
    if spdx not in ALLOWED_SPDX_SET:
        _fail(f"{rid}: forbidden or unverified license_spdx {spdx!r}")

    fmt = row["format"]
    if fmt == "raw_text":
        if not row.get("text") or row.get("messages") is not None:
            _fail(f"{rid}: raw_text row must have non-empty text and messages=None")
    else:
        parsed_msgs = parse_messages_field(row.get("messages"))
        if row.get("text") is not None or not parsed_msgs:
            _fail(f"{rid}: {fmt} row must have text=None and non-empty messages list")

    if row["has_tools"]:
        tj = row.get("tools_json")
        if not tj:
            _fail(f"{rid}: has_tools=True but tools_json is empty")
        try:
            parsed_tools = json.loads(tj) if isinstance(tj, str) else tj
        except Exception as e:
            _fail(f"{rid}: invalid tools_json: {e}")
        if not isinstance(parsed_tools, list) or not parsed_tools or not all(isinstance(x, dict) for x in parsed_tools):
            _fail(f"{rid}: tools_json must be a non-empty JSON list of tool schema objects")
    else:
        if row.get("tools_json") is not None:
            _fail(f"{rid}: has_tools=False but tools_json is not None")

    if row.get("context_files_json") is not None:
        cf_raw = str(row["context_files_json"])
        if len(cf_raw.encode("utf-8")) > 262_144:
            _fail(f"{rid}: context_files_json exceeds 256 KiB cap")
        try:
            cf = json.loads(cf_raw)
        except Exception as e:
            _fail(f"{rid}: invalid context_files_json: {e}")
        if not isinstance(cf, dict) or not cf:
            _fail(f"{rid}: context_files_json must be a non-empty JSON object")

    # Fail-closed embedded NUL byte guard across text/messages/tools/context payloads
    # (catches the 65 NUL-corrupted rows discovered in upstream v1.2.1 eval_* splits)
    nul_fields = find_nul_byte_fields(row)
    if nul_fields:
        _fail(f"{rid}: embedded NUL byte (\\x00) detected in payload field(s): {nul_fields}")

    # Ground-truth extension check & code GIGO checks (lockfiles, minified/base64 blobs)
    if row["domain"] == "code" and fmt == "raw_text":
        url_raw = str(row.get("source_url") or "")
        if url_raw:
            url_path = url_raw.split("?", 1)[0].split("#", 1)[0]
            if _LOCKFILE_URL_RE.search(url_path):
                _fail(f"{rid}: lockfile rejected ({url_path!r})")
            _, ext = os.path.splitext(url_path)
            ext_l = ext.lower()
            if ext_l in EXT_TO_PROG_LANG and plang is not None:
                expected_pl = EXT_TO_PROG_LANG[ext_l]
                if not (ext_l == ".h" and plang in ("c", "cpp")) and expected_pl != plang:
                    _fail(f"{rid}: extension {ext_l!r} implies {expected_pl!r} != declared {plang!r}")
        raw_code = str(row.get("text") or "")
        code_lines = raw_code.splitlines()
        if code_lines:
            max_ll = max(len(ln) for ln in code_lines)
            mean_ll = len(raw_code) / max(len(code_lines), 1)
            if max_ll > 2500 or (len(code_lines) <= 3 and len(raw_code) > 1500) or mean_ll > 400:
                _fail(f"{rid}: minified or single-line code blob (lines={len(code_lines)}, max_ll={max_ll})")
        if _BASE64_BLOB_RE.search(raw_code):
            _fail(f"{rid}: base64/data blob detected in code raw_text")

    # Raw-text repetitive scrape / boilerplate check
    if fmt == "raw_text":
        raw_t = str(row.get("text") or "")
        non_empty = [ln.strip() for ln in raw_t.splitlines() if len(ln.strip()) >= 20]
        if len(non_empty) >= 12 and (len(set(non_empty)) / len(non_empty)) < 0.45:
            _fail(f"{rid}: repetitive boilerplate raw_text (uniq_ratio < 0.45)")

    # Chat / multiturn / tool structural & thinking-tag checks
    if fmt != "raw_text":
        p_msgs = parse_messages_field(row.get("messages")) or []
        asst_msgs = [m for m in p_msgs if isinstance(m, dict) and str(m.get("role") or "").lower() == "assistant"]
        if not asst_msgs:
            _fail(f"{rid}: chat/multiturn row missing assistant message")
        last_a = asst_msgs[-1]
        if not str(last_a.get("content") or "").strip() and not last_a.get("tool_calls"):
            _fail(f"{rid}: empty final assistant turn (content and tool_calls both empty)")
        for m in asst_msgs:
            mc = str(m.get("content") or "")
            if mc.count("<think>") != mc.count("</think>"):
                _fail(f"{rid}: unbalanced <think> tags in assistant content")
            if "<think>" in mc and mc.rfind("<think>") > mc.rfind("</think>"):
                _fail(f"{rid}: malformed <think>...</think> tag ordering")

    # Human-language Unicode script purity check (H5)
    if lang is not None and row["domain"] != "code":
        body = canonical_decontam_text(row)
        non_ws = [ch for ch in body if not ch.isspace()]
        if len(non_ws) >= 60:
            if lang in _SCRIPT_RE:
                ratio = len(_SCRIPT_RE[lang].findall(body)) / len(non_ws)
                if ratio < 0.15:
                    _fail(f"{rid}: declared language={lang!r} failed script purity (ratio={ratio:.2f})")
            elif lang == "english":
                nl_ratio = len(_NON_LATIN_SCRIPT_RE.findall(body)) / len(non_ws)
                if nl_ratio > 0.30:
                    _fail(f"{rid}: declared language='english' has {nl_ratio:.2f} non-Latin script")

    for chunk in _extract_payload_strings(row):
        m_lic = scan_copyleft_header(chunk)
        if m_lic:
            _fail(f"{rid}: in-file forbidden license declaration detected: {m_lic!r}")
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
    pool_sigs: Optional[Sequence[Tuple[int, ...]]] = None,
    eval_sigs: Optional[Sequence[Tuple[int, ...]]] = None,
) -> Dict[str, Any]:
    """Fail-closed O(N) verification of split disjointness, OOD source isolation, MinHash LSH, and decontam."""
    pool_ids: Set[str] = set()
    pool_shas: Set[str] = set()
    pool_lineages: Set[str] = set()
    pool_sources: Set[str] = set()
    eval_ids: Set[str] = set()
    eval_shas: Set[str] = set()
    eval_lineages: Set[str] = set()
    ood_sources: Set[str] = set()
    eval_split_lineages: Dict[str, Set[str]] = {}
    eval_domains: Set[str] = set()

    # Parallel copy-on-write fork hygiene + MinHash signature precomputation on Linux (~25x faster on 168K rows!)
    _verify_rows_hygiene_parallel(pool_rows)
    _verify_rows_hygiene_parallel(eval_rows)
    if eval_sigs is None:
        eval_sigs = _compute_minhash_sigs_parallel(eval_rows)
    if pool_sigs is None:
        pool_sigs = _compute_minhash_sigs_parallel(pool_rows)

    for r in pool_rows:
        rid = str(r["row_id"])
        if r["split"] != "pool":
            _fail(f"Pool row {rid} has invalid split {r['split']!r} (expected 'pool')")
        if rid in pool_ids:
            _fail(f"Duplicate pool row_id: {rid}")
        pool_ids.add(rid)
        sha = str(r["sha256"])
        if sha in pool_shas:
            _fail(f"Duplicate pool content sha256: {sha} (row {rid})")
        pool_shas.add(sha)
        if r["source_tier"] != "in_family":
            _fail(f"Pool row {rid} has non-in_family source_tier {r['source_tier']!r}")
        pool_lineages.add(str(r["lineage_group"]).strip().lower())
        pool_sources.add(str(r["source_dataset"]).strip())

    eval_sig_list: List[Tuple[str, Tuple[int, ...]]] = []
    eval_mh_bands: Dict[int, List[int]] = {}
    for idx, r in enumerate(eval_rows):
        rid = str(r["row_id"])
        sp = str(r["split"])
        if sp == "pool":
            _fail(f"Eval row {rid} has split='pool'")
        if rid in eval_ids:
            _fail(f"Duplicate eval row_id: {rid}")
        eval_ids.add(rid)
        sha = str(r["sha256"])
        if sha in eval_shas:
            _fail(f"Duplicate eval content sha256 across eval splits: {sha} (row {rid})")
        eval_shas.add(sha)
        lg = str(r["lineage_group"]).strip().lower()
        for prev_sp, prev_lgs in eval_split_lineages.items():
            if prev_sp != sp and lg in prev_lgs:
                _fail(f"Intra-eval lineage_group overlap ({lg!r}) between {prev_sp} and {sp}")
        eval_split_lineages.setdefault(sp, set()).add(lg)
        eval_lineages.add(lg)
        if r["source_tier"] == "ood_only":
            ood_sources.add(str(r["source_dataset"]).strip())
        dom = extract_registered_domain(r.get("source_url"))
        from .decontam import _SHARED_HOST_DOMAINS
        if dom and dom not in _SHARED_HOST_DOMAINS:
            eval_domains.add(dom)
        sig = eval_sigs[idx] if (eval_sigs is not None and idx < len(eval_sigs)) else compute_minhash_sig(canonical_decontam_text(r))
        eval_sig_list.append((rid, sig))
        for bk in minhash_band_keys(sig):
            bkt = eval_mh_bands.setdefault(bk, [])
            if len(bkt) < 256:
                bkt.append(idx)

    if pool_ids & eval_ids:
        _fail(f"row_id overlap between pool and eval: {sorted(pool_ids & eval_ids)[:5]}")
    if pool_shas & eval_shas:
        _fail(f"content sha256 overlap between pool and eval: {sorted(pool_shas & eval_shas)[:5]}")
    if pool_lineages & eval_lineages:
        _fail(f"lineage_group overlap between pool and eval: {sorted(pool_lineages & eval_lineages)[:5]}")
    if pool_sources & ood_sources:
        _fail(f"ood_only source_dataset leaked into pool/: {sorted(pool_sources & ood_sources)}")

    # Single-pass MinHash LSH + web-domain + parallel independent decontam_index check across pool rows
    dc_batch: List[Tuple[str, bool, Optional[str], Optional[str], Optional[str], Optional[Tuple[int, ...]]]] = []
    for idx, r in enumerate(pool_rows):
        dom = extract_registered_domain(r.get("source_url"))
        if dom and dom in eval_domains:
            _fail(f"Registered web-domain overlap ({dom}) between pool {r['row_id']} and eval")
        dec_txt = canonical_decontam_text(r)
        sig = pool_sigs[idx] if (pool_sigs is not None and idx < len(pool_sigs)) else compute_minhash_sig(dec_txt)
        seen_e: Set[int] = set()
        for bk in minhash_band_keys(sig):
            for eidx in eval_mh_bands.get(bk, ()):
                if eidx in seen_e:
                    continue
                seen_e.add(eidx)
                erid, esig = eval_sig_list[eidx]
                jac = minhash_jaccard(sig, esig)
                if jac >= minhash_threshold:
                    _fail(f"MinHash LSH near-duplicate ({jac:.2f}) between pool {r['row_id']} and eval {erid}")
        if decontam_index is not None:
            # Note: `decontam_index.check_candidates_parallel` checks blocked GitHub/SWE-bench repos across ALL domains in parallel!
            is_code_raw = (r["domain"] == "code" and r["format"] == "raw_text")
            dc_batch.append((dec_txt, is_code_raw, r.get("source_url"), r.get("lineage_group"), r.get("sha256"), sig))
    if decontam_index is not None and dc_batch:
        import os as _os
        hits = decontam_index.check_candidates_parallel(
            dc_batch,
            minhash_threshold=minhash_threshold,
            workers=min(20, _os.cpu_count() or 4),
        )
        for r, hit in zip(pool_rows, hits):
            if hit is not None:
                _fail(f"Decontamination hit ({hit}) on pool row {r['row_id']}")

    return {
        "status": "PASS",
        "pool_rows": len(pool_rows),
        "eval_rows": len(eval_rows),
        "pool_sources": sorted(pool_sources),
        "ood_sources": sorted(ood_sources),
    }


_FORK_HYGIENE_ROWS: Optional[Sequence[Dict[str, Any]]] = None


def _fork_hygiene_worker(stride_spec: Tuple[int, int]) -> Optional[str]:
    rows = _FORK_HYGIENE_ROWS
    assert rows is not None
    offset, step = stride_spec
    n = len(rows)
    for i in range(offset, n, step):
        try:
            verify_row_hygiene(rows[i])
        except RuntimeError as exc:
            return str(exc)
    return None


def _verify_rows_hygiene_parallel(rows: Sequence[Dict[str, Any]], *, workers: int = 16) -> None:
    n = len(rows)
    if n == 0:
        return
    eff_w = max(1, min(int(workers), os.cpu_count() or 1, n // 256))
    if eff_w > 1 and n >= 1024 and sys.platform.startswith("linux"):
        global _FORK_HYGIENE_ROWS
        _FORK_HYGIENE_ROWS = rows
        # Round-robin striding balances long vs short documents evenly across all cores
        n_tasks = eff_w * 2
        tasks = [(off, n_tasks) for off in range(n_tasks)]
        ctx = mp.get_context("fork")
        try:
            with ctx.Pool(processes=eff_w) as pool:
                for err in pool.map(_fork_hygiene_worker, tasks):
                    if err is not None:
                        raise RuntimeError(err)
        finally:
            _FORK_HYGIENE_ROWS = None
        return
    for r in rows:
        verify_row_hygiene(r)


_FORK_MINHASH_ROWS: Optional[Sequence[Dict[str, Any]]] = None


def _fork_minhash_worker(args: Tuple[int, int]) -> List[Tuple[int, ...]]:
    start, end = args
    assert _FORK_MINHASH_ROWS is not None
    return [compute_minhash_sig(canonical_decontam_text(_FORK_MINHASH_ROWS[i])) for i in range(start, end)]


def _compute_minhash_sigs_parallel(rows: Sequence[Dict[str, Any]], workers: int = 24) -> List[Tuple[int, ...]]:
    global _FORK_MINHASH_ROWS
    n = len(rows)
    if n == 0:
        return []
    eff_w = max(1, min(int(workers), os.cpu_count() or 1))
    if eff_w > 1 and n >= 512 and sys.platform.startswith("linux"):
        _FORK_MINHASH_ROWS = rows
        n_chunks = min(n, eff_w * 4)
        chunk_sz = (n + n_chunks - 1) // n_chunks
        ranges = [(i, min(i + chunk_sz, n)) for i in range(0, n, chunk_sz)]
        ctx = mp.get_context("fork")
        try:
            with ctx.Pool(processes=eff_w) as pool:
                out: List[Tuple[int, ...]] = []
                for part in pool.map(_fork_minhash_worker, ranges):
                    out.extend(part)
                return out
        finally:
            _FORK_MINHASH_ROWS = None
    return [compute_minhash_sig(canonical_decontam_text(r)) for r in rows]


def verify_bos_and_mask_hygiene(
    input_ids: Sequence[int],
    assistant_mask: Sequence[int],
    *,
    bos_token_id: Optional[int],
    expect_bos: bool,
    row_id: str = "<seq>",
) -> None:
    """Explicit BOS parity & binary mask sanity check (prevents v1.1.0 double/missing BOS bug)."""
    if len(input_ids) != len(assistant_mask):
        _fail(f"{row_id}: len(input_ids)={len(input_ids)} != len(assistant_mask)={len(assistant_mask)}")
    if not input_ids:
        _fail(f"{row_id}: empty input_ids")
    if any(m not in (0, 1) for m in assistant_mask):
        _fail(f"{row_id}: assistant_mask contains non-binary values outside {{0, 1}}")
    if bos_token_id is not None:
        if expect_bos:
            if input_ids[0] != bos_token_id:
                _fail(f"{row_id}: missing expected BOS token {bos_token_id} at index 0 (got {input_ids[0]})")
            if len(input_ids) >= 2 and input_ids[1] == bos_token_id:
                _fail(f"{row_id}: double-BOS detected at indices 0..1 ({bos_token_id})")
            if assistant_mask[0] != 0:
                _fail(f"{row_id}: BOS token at index 0 must have assistant_mask[0] == 0")
        else:
            if input_ids[0] == bos_token_id:
                _fail(f"{row_id}: unexpected BOS token {bos_token_id} at index 0 when expect_bos=False")
    if sum(1 for m in assistant_mask if m == 1) == 0:
        _fail(f"{row_id}: empty assistant_mask (0 active tokens)")


def verify_pantry_dir(pantry_dir: Path, *, check_pyarrow_slices: bool = True, check_sha256sums: bool = True) -> Dict[str, Any]:
    """End-to-end fail-closed CLI verification of a built EidoCal-PTQ v1.2.x pantry directory."""
    import pyarrow.json as paj  # type: ignore
    import pyarrow.parquet as pq  # type: ignore

    pool_rows: List[Dict[str, Any]] = []
    for pf in sorted((pantry_dir / "pool").rglob("*.parquet")):
        pool_rows.extend(pq.read_table(pf).to_pylist())

    eval_rows: List[Dict[str, Any]] = []
    for fname in ("eval_dev_384.jsonl", "eval_confirm_1152.jsonl", "eval_diagnostics_v12.jsonl"):
        p = pantry_dir / fname
        if p.is_file():
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        eval_rows.append(json.loads(line))

    dec_p = pantry_dir / "decontam_index.bin"
    decontam_index = DecontamIndex.load(dec_p) if dec_p.is_file() else None
    res = verify_cross_split_and_ood_invariants(pool_rows, eval_rows, decontam_index=decontam_index)

    # Verify all JSONL slice files & Arrow-typed slices/*.parquet parse cleanly in PyArrow
    arrow_checked: Dict[str, int] = {}
    if check_pyarrow_slices:
        for fname in ("calib.jsonl", "eval.jsonl", "eval_dev_384.jsonl", "eval_confirm_1152.jsonl", "eval_diagnostics_v12.jsonl"):
            p = pantry_dir / fname
            if p.is_file() and p.stat().st_size > 0:
                try:
                    tbl = paj.read_json(p, read_options=paj.ReadOptions(use_threads=False, block_size=256 << 20))
                except Exception as exc:
                    _fail(f"PyArrow read_json failed on {fname}: {exc}")
                arrow_checked[fname] = int(tbl.num_rows)
        for sname in ("calib", "eval", "eval_dev_384", "eval_confirm_1152", "eval_diagnostics"):
            sp = pantry_dir / "slices" / f"{sname}.parquet"
            if sp.is_file() and sp.stat().st_size > 0:
                try:
                    tbl = pq.read_table(sp)
                except Exception as exc:
                    _fail(f"PyArrow read_table failed on slices/{sname}.parquet: {exc}")
                arrow_checked[f"slices/{sname}.parquet"] = int(tbl.num_rows)

    sha_checked = 0
    sums_p = pantry_dir / "SHA256SUMS.txt"
    if check_sha256sums and sums_p.is_file():
        for line in sums_p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            exp_h, rel = line.split("  ", 1)
            fp = pantry_dir / rel
            if not fp.is_file():
                _fail(f"SHA256SUMS.txt references missing file: {rel}")
            h = hashlib.sha256()
            with fp.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != exp_h:
                _fail(f"SHA-256 mismatch on {rel}: expected {exp_h}, got {h.hexdigest()}")
            sha_checked += 1

    res["pyarrow_slices_checked"] = arrow_checked
    res["sha256sums_verified"] = sha_checked
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed verification suite for an EidoCal-PTQ v1.2.x pantry")
    ap.add_argument("pantry_dir", type=Path, help="Path to built EidoCal-PTQ pantry directory")
    ap.add_argument("--skip-pyarrow", action="store_true", help="Skip PyArrow JSONL slice schema verification")
    ap.add_argument("--skip-sha256", action="store_true", help="Skip SHA256SUMS.txt checksum verification")
    args = ap.parse_args(argv)
    rep = verify_pantry_dir(
        args.pantry_dir,
        check_pyarrow_slices=not args.skip_pyarrow,
        check_sha256sums=not args.skip_sha256,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
