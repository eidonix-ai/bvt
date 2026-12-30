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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from .decontam import (
    DecontamIndex,
    compute_minhash_sig,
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
)

# In-file copyleft / ShareAlike / NonCommercial / NoDerivs / OpenMDW / model-terms declarations
_COPYLEFT_HEADER_RE = re.compile(
    r"(?:GNU\s+(?:General|Lesser|Affero|Free\s+Documentation)\s+License|"
    r"SPDX-License-Identifier\s*:\s*[^\n;]{0,80}\b(?:GPL|LGPL|AGPL|CC-BY-SA|CC-BY-NC|CC-BY-ND|MPL|EPL|EUPL|CDDL|SSPL|GFDL|ODC-By|OpenMDW)\b|"
    r"Creative\s+Commons\s+Attribution[-\s]+(?:Share[\s-]?Alike|Non[\s-]?Commercial|No[\s-]?Derivs?)|"
    r"CC[-\s]+BY[-\s]+(?:SA|NC|ND)\b|"
    r"Llama\s+3\.[123]\s+Community\s+License|"
    r"[\"']?license[\"']?\s*[:=]\s*[\"'][^\n\"']{0,60}\b(?:GPL|LGPL|AGPL|CC-BY-SA|CC-BY-NC|CC-BY-ND|MPL|EPL|EUPL|CDDL|SSPL|OpenMDW)\b)",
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
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_SAFE_EMAIL_DOMAINS = frozenset({
    "example.com", "example.org", "example.net", "test.com", "localhost.localdomain",
    "users.noreply.github.com", "noreply.github.com", "acme.com", "company.com", "domain.com",
    "foo.com", "bar.com", "email.com", "mail.example.com",
})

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


def _extract_payload_strings(row: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    if row.get("text"):
        out.append(str(row["text"]))
    msgs = parse_messages_field(row.get("messages"))
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict):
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

    # Ground-truth extension check for code raw_text (allowing .h for both c and cpp)
    if row["domain"] == "code" and fmt == "raw_text" and row.get("source_url"):
        url_path = str(row["source_url"]).split("?", 1)[0].split("#", 1)[0]
        _, ext = os.path.splitext(url_path)
        ext_l = ext.lower()
        if ext_l in EXT_TO_PROG_LANG and plang is not None:
            expected_pl = EXT_TO_PROG_LANG[ext_l]
            if not (ext_l == ".h" and plang in ("c", "cpp")) and expected_pl != plang:
                _fail(f"{rid}: extension {ext_l!r} implies {expected_pl!r} != declared {plang!r}")

    for chunk in _extract_payload_strings(row):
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

    for r in pool_rows:
        verify_row_hygiene(r)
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
        verify_row_hygiene(r)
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
        if dom and dom not in ("github.com", "arxiv.org", "huggingface.co", "python.org"):
            eval_domains.add(dom)
        sig = eval_sigs[idx] if (eval_sigs is not None and idx < len(eval_sigs)) else compute_minhash_sig("\n".join(_extract_payload_strings(r)))
        eval_sig_list.append((rid, sig))
        for bk in minhash_band_keys(sig):
            bkt = eval_mh_bands.setdefault(bk, [])
            if len(bkt) < 64:
                bkt.append(idx)

    if pool_ids & eval_ids:
        _fail(f"row_id overlap between pool and eval: {sorted(pool_ids & eval_ids)[:5]}")
    if pool_shas & eval_shas:
        _fail(f"content sha256 overlap between pool and eval: {sorted(pool_shas & eval_shas)[:5]}")
    if pool_lineages & eval_lineages:
        _fail(f"lineage_group overlap between pool and eval: {sorted(pool_lineages & eval_lineages)[:5]}")
    if pool_sources & ood_sources:
        _fail(f"ood_only source_dataset leaked into pool/: {sorted(pool_sources & ood_sources)}")

    # Single-pass MinHash LSH + web-domain + decontam_index check across pool rows (reusing precomputed_sig!)
    for idx, r in enumerate(pool_rows):
        dom = extract_registered_domain(r.get("source_url"))
        if dom and dom in eval_domains:
            _fail(f"Registered web-domain overlap ({dom}) between pool {r['row_id']} and eval")
        full_txt = "\n".join(_extract_payload_strings(r))
        sig = pool_sigs[idx] if (pool_sigs is not None and idx < len(pool_sigs)) else compute_minhash_sig(full_txt)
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
            if r["format"] == "raw_text":
                dec_txt = full_txt
            else:
                p_msgs = parse_messages_field(r.get("messages")) or []
                non_sys = [str(m.get("content") or "") for m in p_msgs if isinstance(m, dict) and m.get("role") not in ("system", "tool")]
                dec_txt = "\n".join(non_sys) if non_sys else full_txt
            is_code_raw = (r["domain"] == "code" and r["format"] == "raw_text")
            hit = decontam_index.check_candidate(
                text=dec_txt,
                is_code=is_code_raw,
                repo_or_url=r.get("source_url"),
                lineage_group=r.get("lineage_group"),
                content_sha256=r.get("sha256"),
                minhash_threshold=minhash_threshold,
                precomputed_sig=sig,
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
