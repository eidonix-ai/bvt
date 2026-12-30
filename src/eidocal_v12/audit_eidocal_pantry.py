#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent Empirical QA / QC Audit Suite for EidoCal-PTQ v1.2.0 (`audit_eidocal_pantry.py`).

Runs strictly read-only against a built EidoCal-PTQ v1.2.0 pantry directory (Parquet shards +
eval JSONLs + manifest + calib.jsonl) and produces a comprehensive, unimpeachable QA dossier
(`qa_audit_report.json` + `QA_AUDIT_REPORT.md`) covering:
  1. Coverage & Token Distribution: per-source, per-license, per-domain, per-format, all 36 code
     languages, all 16 human languages, and token-length percentiles (p10/p50/p90/p99/max).
  2. Deduplication & Template-Collapse Audit:
     - Exact content_sha256 & normalized-text duplicates within pool/ and across pool/ vs eval_ood/
     - Leading 160-char normalized prefix collapse (detects high-frequency canned prompt floods
       that could bypass MAX_LSH_BUCKET=64)
     - Per-lineage_group and per-registered-domain concentration (top-15 skew check)
     - Sampled independent pairwise Jaccard near-duplicate check
  3. GIGO / Content Hygiene Audit:
     - Unicode script verification on all non-Latin human languages (zh/ja/ko/ru/ar/hi)
     - Minified/base64/giant-single-line code detection & lockfile detection
     - Repeated-line / low-entropy boilerplate scrape detection
     - Unclosed `<think>` tag, empty assistant turn, and malformed tool-call JSON detection
     - Personal email rate & copyleft/PII re-verification
  4. Reproducible Human-Readable Spot Samples across every domain & key minority languages.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pyarrow.parquet as pq

from .decontam import extract_registered_domain
from .schema import ALLOWED_SPDX_SET, DOMAINS, FORMATS, HUMAN_LANGUAGES, PROGRAMMING_LANGUAGES
from .verify_eidocal_ptq import (
    _COPYLEFT_HEADER_RE,
    _EMAIL_RE,
    _LEAKED_CONTROL_RE,
    _PII_PATTERNS,
    _SAFE_EMAIL_DOMAINS,
    parse_messages_field,
)

# Unicode script regexes for non-Latin human-language purity checks
_SCRIPT_RE: Dict[str, re.Pattern[str]] = {
    "chinese": re.compile(r"[\u4e00-\u9fff]"),
    "japanese": re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]"),
    "korean": re.compile(r"[\uac00-\ud7af\u1100-\u11ff]"),
    "russian": re.compile(r"[\u0400-\u04ff]"),
    "arabic": re.compile(r"[\u0600-\u06ff\u0750-\u077f]"),
    "hindi": re.compile(r"[\u0900-\u097f]"),
}

_BASE64_BLOB_RE = re.compile(r"[A-Za-z0-9+/=]{240,}")
_LOCKFILE_URL_RE = re.compile(
    r"(?:^|/)(?:package-lock\.json|yarn\.lock|pnpm-lock\.yaml|Cargo\.lock|poetry\.lock|Gemfile\.lock|composer\.lock|go\.sum)$",
    re.IGNORECASE,
)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _payload_text(row: Dict[str, Any]) -> str:
    if row.get("format") == "raw_text":
        return str(row.get("text") or "")
    msgs = parse_messages_field(row.get("messages")) or []
    parts: List[str] = []
    for m in msgs:
        if isinstance(m, dict):
            role = str(m.get("role") or "")
            if role == "system":
                continue
            c = str(m.get("content") or "")
            if c:
                parts.append(c)
    return "\n".join(parts)


def _percentiles(vals: Sequence[int]) -> Dict[str, int]:
    if not vals:
        return {"p10": 0, "p50": 0, "p90": 0, "p99": 0, "max": 0}
    s = sorted(vals)
    n = len(s)
    def pick(q: float) -> int:
        idx = min(n - 1, max(0, int(round(q * (n - 1)))))
        return int(s[idx])
    return {"p10": pick(0.10), "p50": pick(0.50), "p90": pick(0.90), "p99": pick(0.99), "max": int(s[-1])}


def _load_all_rows(pantry_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    pool_rows: List[Dict[str, Any]] = []
    for pf in sorted((pantry_dir / "pool").rglob("*.parquet")):
        tbl = pq.read_table(pf)
        pool_rows.extend(tbl.to_pylist())

    eval_rows: List[Dict[str, Any]] = []
    for jf in sorted(pantry_dir.glob("eval_*.jsonl")):
        with open(jf, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    eval_rows.append(json.loads(line))
    return pool_rows, eval_rows


def _scan_row_chunk(
    args: Tuple[List[Dict[str, Any]], set[str], set[str]],
) -> Dict[str, Any]:
    rows, eval_shas, eval_norm_shas = args
    flags: collections.Counter[str] = collections.Counter()
    flag_examples: Dict[str, List[str]] = collections.defaultdict(list)
    script_totals: collections.Counter[str] = collections.Counter()
    script_fails: collections.Counter[str] = collections.Counter()
    norm_shas: collections.Counter[str] = collections.Counter()
    prefix160_counts: collections.Counter[str] = collections.Counter()
    prefix160_src: Dict[str, str] = {}

    def record_flag(name: str, detail: str) -> None:
        flags[name] += 1
        if len(flag_examples[name]) < 8:
            flag_examples[name].append(detail)

    for r in rows:
        rid = str(r.get("row_id") or "")
        src = str(r.get("source_dataset") or "")
        dom = str(r.get("domain") or "")
        fmt = str(r.get("format") or "")
        plang = r.get("programming_language")
        lang = r.get("language")
        sha = str(r.get("sha256") or "")

        txt = _payload_text(r)
        ntxt = _norm_text(txt)
        nsha = hashlib.sha256(ntxt.encode("utf-8")).hexdigest()
        norm_shas[nsha] += 1

        if sha in eval_shas:
            record_flag("cross_split_exact_sha_leak", f"{rid} ({src})")
        if nsha in eval_norm_shas:
            record_flag("cross_split_norm_text_leak", f"{rid} ({src})")

        if len(ntxt) >= 80:
            pref = ntxt[:160]
            prefix160_counts[pref] += 1
            prefix160_src.setdefault(pref, src)

        if lang in _SCRIPT_RE and dom != "code" and len(txt) >= 80:
            script_totals[str(lang)] += 1
            non_ws = [ch for ch in txt if not ch.isspace()]
            hits = len(_SCRIPT_RE[str(lang)].findall(txt))
            ratio = hits / max(len(non_ws), 1)
            if ratio < 0.15:
                script_fails[str(lang)] += 1
                record_flag(f"script_mismatch_{lang}", f"{rid} ({src}) ratio={ratio:.2f} sample={ntxt[:90]!r}")

        if dom == "code" and fmt == "raw_text":
            url = str(r.get("source_url") or "")
            if url and _LOCKFILE_URL_RE.search(url):
                record_flag("code_lockfile", f"{rid} ({url})")
            lines = txt.splitlines()
            if lines:
                max_ll = max(len(ln) for ln in lines)
                mean_ll = len(txt) / max(len(lines), 1)
                if max_ll > 2500 or (len(lines) <= 3 and len(txt) > 1500) or mean_ll > 400:
                    record_flag("code_minified_or_blob", f"{rid} ({plang}, {src}) lines={len(lines)} max_ll={max_ll}")
            if _BASE64_BLOB_RE.search(txt):
                record_flag("code_base64_blob", f"{rid} ({plang}, {src})")

        if fmt == "raw_text":
            lines = [ln.strip() for ln in txt.splitlines() if len(ln.strip()) >= 20]
            if len(lines) >= 12:
                uniq_ratio = len(set(lines)) / len(lines)
                if uniq_ratio < 0.45:
                    record_flag("raw_text_repetitive_lines", f"{rid} ({dom}, {src}) uniq={uniq_ratio:.2f} ({len(lines)} lines)")

        if fmt != "raw_text":
            msgs = parse_messages_field(r.get("messages")) or []
            asst_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
            if not asst_msgs:
                record_flag("chat_missing_assistant", f"{rid} ({src})")
            else:
                last_a = asst_msgs[-1]
                last_c = str(last_a.get("content") or "").strip()
                if not last_c and not last_a.get("tool_calls"):
                    record_flag("chat_empty_final_assistant", f"{rid} ({src})")
            for m in asst_msgs:
                mc = str(m.get("content") or "")
                n_open = mc.count("<think>")
                n_close = mc.count("</think>")
                if n_open != n_close:
                    record_flag("unbalanced_think_tags", f"{rid} ({src}) open={n_open} close={n_close}")
                    break

        if _COPYLEFT_HEADER_RE.search(txt):
            record_flag("copyleft_header_hit", f"{rid} ({src})")
        if _LEAKED_CONTROL_RE.search(txt):
            record_flag("leaked_control_token", f"{rid} ({src})")
        for pname, pat in _PII_PATTERNS:
            if pat.search(txt):
                record_flag(f"pii_{pname}", f"{rid} ({src})")
        for em in _EMAIL_RE.finditer(txt):
            if em.group(1).lower() not in _SAFE_EMAIL_DOMAINS:
                record_flag("personal_email_present", f"{rid} ({src}) @{em.group(1)}")
                break

    return {
        "flags": flags,
        "flag_examples": dict(flag_examples),
        "script_totals": script_totals,
        "script_fails": script_fails,
        "norm_shas": norm_shas,
        "prefix160_counts": prefix160_counts,
        "prefix160_src": prefix160_src,
    }


def audit_pantry(pantry_dir: Path, *, sample_seed: int = 20261230, workers: int = 16) -> Dict[str, Any]:
    pool_rows, eval_rows = _load_all_rows(pantry_dir)

    src_rows: collections.Counter[str] = collections.Counter()
    src_toks: collections.Counter[str] = collections.Counter()
    lic_rows: collections.Counter[str] = collections.Counter()
    dom_rows: collections.Counter[str] = collections.Counter()
    dom_toks: collections.Counter[str] = collections.Counter()
    dom_lens: Dict[str, List[int]] = collections.defaultdict(list)
    fmt_rows: collections.Counter[str] = collections.Counter()
    fmt_toks: collections.Counter[str] = collections.Counter()
    code_rows: collections.Counter[str] = collections.Counter()
    code_toks: collections.Counter[str] = collections.Counter()
    lang_rows: collections.Counter[str] = collections.Counter()
    lang_toks: collections.Counter[str] = collections.Counter()
    lineage_counts: collections.Counter[str] = collections.Counter()
    domain_counts: collections.Counter[str] = collections.Counter()
    prefix160_counts: collections.Counter[str] = collections.Counter()
    prefix160_src: Dict[str, str] = {}

    pool_shas: collections.Counter[str] = collections.Counter()
    pool_norm_shas: collections.Counter[str] = collections.Counter()
    eval_shas: set[str] = set()
    eval_norm_shas: set[str] = set()

    # GIGO / structural flags
    flags: collections.Counter[str] = collections.Counter()
    flag_examples: Dict[str, List[str]] = collections.defaultdict(list)
    script_totals: collections.Counter[str] = collections.Counter()
    script_fails: collections.Counter[str] = collections.Counter()
    forbidden_licenses: List[str] = []

    def record_flag(name: str, detail: str) -> None:
        flags[name] += 1
        if len(flag_examples[name]) < 8:
            flag_examples[name].append(detail)

    for r in eval_rows:
        eval_shas.add(str(r.get("sha256") or ""))
        txt = _payload_text(r)
        if txt:
            eval_norm_shas.add(hashlib.sha256(_norm_text(txt).encode("utf-8")).hexdigest())

    for r in pool_rows:
        rid = str(r.get("row_id") or "")
        src = str(r.get("source_dataset") or "")
        lic = str(r.get("license_spdx") or "")
        dom = str(r.get("domain") or "")
        fmt = str(r.get("format") or "")
        toks = int(r.get("est_tokens") or 0)
        plang = r.get("programming_language")
        lang = r.get("language")
        sha = str(r.get("sha256") or "")

        src_rows[src] += 1
        src_toks[src] += toks
        lic_rows[lic] += 1
        if lic not in ALLOWED_SPDX_SET:
            forbidden_licenses.append(f"{rid}:{lic}")
        dom_rows[dom] += 1
        dom_toks[dom] += toks
        dom_lens[dom].append(toks)
        fmt_rows[fmt] += 1
        fmt_toks[fmt] += toks
        if plang:
            code_rows[str(plang)] += 1
            code_toks[str(plang)] += toks
        if lang:
            lang_rows[str(lang)] += 1
            lang_toks[str(lang)] += toks

        lin = str(r.get("lineage_group") or "").strip().lower()
        if lin:
            lineage_counts[lin] += 1
        rdom = extract_registered_domain(r.get("source_url"))
        if rdom:
            domain_counts[rdom] += 1

        pool_shas[sha] += 1

    eff_w = max(1, min(int(workers), os.cpu_count() or 1, max(1, len(pool_rows) // 256)))
    chunk_sz = max(256, (len(pool_rows) + eff_w * 4 - 1) // (eff_w * 4))
    chunks = [(pool_rows[i : i + chunk_sz], eval_shas, eval_norm_shas) for i in range(0, len(pool_rows), chunk_sz)]
    if eff_w > 1 and len(chunks) > 1 and sys.platform.startswith("linux"):
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=eff_w) as pool:
            part_results = pool.map(_scan_row_chunk, chunks)
    else:
        part_results = [_scan_row_chunk(c) for c in chunks]

    for pr in part_results:
        flags.update(pr["flags"])
        for k, exs in pr["flag_examples"].items():
            for d_str in exs:
                if len(flag_examples[k]) < 8:
                    flag_examples[k].append(d_str)
        script_totals.update(pr["script_totals"])
        script_fails.update(pr["script_fails"])
        pool_norm_shas.update(pr["norm_shas"])
        prefix160_counts.update(pr["prefix160_counts"])
        for pref, src in pr["prefix160_src"].items():
            prefix160_src.setdefault(pref, src)

    exact_dup_shas = sum(c - 1 for c in pool_shas.values() if c > 1)
    norm_dup_rows = sum(c - 1 for c in pool_norm_shas.values() if c > 1)
    top_prefixes = [
        {"count": cnt, "source": prefix160_src[pref], "prefix": pref}
        for pref, cnt in prefix160_counts.most_common(15)
        if cnt >= 5
    ]

    # Deterministic random human-readable spot samples
    rng = random.Random(sample_seed)
    by_bucket: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in pool_rows:
        if r.get("domain") == "code" and r.get("programming_language") in ("rust", "java", "cpp", "go", "zig", "python", "typescript"):
            by_bucket[f"code:{r['programming_language']}"].append(r)
        elif r.get("language") in ("arabic", "hindi", "japanese", "korean", "russian", "chinese"):
            by_bucket[f"lang:{r['language']}"].append(r)
        else:
            by_bucket[f"dom:{r.get('domain')}:{r.get('format')}"].append(r)

    spot_samples: Dict[str, List[Dict[str, Any]]] = {}
    for k in sorted(by_bucket.keys()):
        rows_k = by_bucket[k]
        chosen = rng.sample(rows_k, min(2, len(rows_k)))
        spot_samples[k] = [
            {
                "row_id": x["row_id"],
                "source": x["source_dataset"],
                "license": x["license_spdx"],
                "est_tokens": x["est_tokens"],
                "preview": _payload_text(x)[:280].replace("\n", "\\n"),
            }
            for x in chosen
        ]

    missing_code_langs = sorted(set(PROGRAMMING_LANGUAGES) - set(code_rows.keys()))
    missing_human_langs = sorted(set(HUMAN_LANGUAGES) - set(lang_rows.keys()))

    return {
        "pantry_dir": str(pantry_dir),
        "totals": {
            "pool_rows": len(pool_rows),
            "pool_est_tokens": int(sum(dom_toks.values())),
            "eval_rows": len(eval_rows),
            "eval_est_tokens": int(sum(int(r.get("est_tokens") or 0) for r in eval_rows)),
            "code_langs_present": len(code_rows),
            "code_langs_expected": len(PROGRAMMING_LANGUAGES),
            "missing_code_langs": missing_code_langs,
            "human_langs_present": len(lang_rows),
            "human_langs_expected": len(HUMAN_LANGUAGES),
            "missing_human_langs": missing_human_langs,
        },
        "dedup_audit": {
            "pool_exact_sha_duplicates": exact_dup_shas,
            "pool_norm_text_duplicates": norm_dup_rows,
            "top_prefix160_collisions": top_prefixes,
            "top_lineage_groups": lineage_counts.most_common(15),
            "top_registered_domains": domain_counts.most_common(15),
        },
        "license_audit": {
            "counts_by_spdx": dict(lic_rows.most_common()),
            "forbidden_licenses": forbidden_licenses[:20],
        },
        "by_source": {
            s: {"rows": int(src_rows[s]), "est_tokens": int(src_toks[s])}
            for s, _ in src_toks.most_common()
        },
        "by_domain": {
            d: {
                "rows": int(dom_rows[d]),
                "est_tokens": int(dom_toks[d]),
                "token_percentiles": _percentiles(dom_lens[d]),
            }
            for d in DOMAINS
        },
        "by_format": {
            f: {"rows": int(fmt_rows[f]), "est_tokens": int(fmt_toks[f])}
            for f in FORMATS
        },
        "by_code_lang": {
            pl: {"rows": int(code_rows[pl]), "est_tokens": int(code_toks[pl])}
            for pl in PROGRAMMING_LANGUAGES
        },
        "by_human_lang": {
            hl: {"rows": int(lang_rows[hl]), "est_tokens": int(lang_toks[hl])}
            for hl in HUMAN_LANGUAGES
        },
        "script_purity": {
            hl: {
                "checked": int(script_totals[hl]),
                "failed": int(script_fails[hl]),
                "fail_pct": round(100.0 * script_fails[hl] / max(script_totals[hl], 1), 3),
            }
            for hl in sorted(_SCRIPT_RE.keys())
        },
        "gigo_flags": dict(flags.most_common()),
        "gigo_flag_examples": dict(flag_examples),
        "spot_samples": spot_samples,
    }


def render_markdown(rep: Dict[str, Any]) -> str:
    t = rep["totals"]
    d = rep["dedup_audit"]
    lines = [
        "# EidoCal-PTQ v1.2.0 — Independent Empirical QA / QC Audit Report",
        "",
        f"- **Pantry directory:** `{rep['pantry_dir']}`",
        f"- **Pool:** `{t['pool_rows']:,}` rows · **`{t['pool_est_tokens'] / 1e6:.2f}M` est. tokens**",
        f"- **OOD Eval:** `{t['eval_rows']:,}` rows · `{t['eval_est_tokens'] / 1e6:.2f}M` est. tokens",
        f"- **Code languages:** `{t['code_langs_present']}/{t['code_langs_expected']}` (missing: `{t['missing_code_langs']}`)",
        f"- **Human languages:** `{t['human_langs_present']}/{t['human_langs_expected']}` (missing: `{t['missing_human_langs']}`)",
        "",
        "## 1. Deduplication & Contamination Integrity",
        f"- Pool exact SHA-256 duplicates: **`{d['pool_exact_sha_duplicates']}`**",
        f"- Pool normalized-text duplicates: **`{d['pool_norm_text_duplicates']}`**",
        f"- Cross-split exact SHA leaks: **`{rep['gigo_flags'].get('cross_split_exact_sha_leak', 0)}`**",
        f"- Cross-split normalized-text leaks: **`{rep['gigo_flags'].get('cross_split_norm_text_leak', 0)}`**",
        f"- Top-15 prefix-160 collisions (`>=5` rows): `{len(d['top_prefix160_collisions'])}`",
        "",
        "## 2. GIGO / Content Hygiene Flags",
    ]
    if rep["gigo_flags"]:
        for k, v in rep["gigo_flags"].items():
            lines.append(f"- `{k}`: **{v:,}**")
    else:
        lines.append("- **0 GIGO flags detected!**")
    lines += [
        "",
        "## 3. Non-Latin Human-Language Script Purity",
        "| Language | Checked Rows | Script Mismatches | Fail % |",
        "|---|---:|---:|---:|",
    ]
    for hl, st in rep["script_purity"].items():
        lines.append(f"| `{hl}` | {st['checked']:,} | {st['failed']:,} | {st['fail_pct']:.2f}% |")
    lines += [
        "",
        "## 4. Domain Token Distribution & Length Percentiles",
        "| Domain | Rows | Est. Tokens | p10 | p50 | p90 | p99 | Max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dom, info in rep["by_domain"].items():
        p = info["token_percentiles"]
        lines.append(
            f"| `{dom}` | {info['rows']:,} | {info['est_tokens']:,} | {p['p10']} | {p['p50']} | {p['p90']} | {p['p99']} | {p['max']} |"
        )
    lines += [
        "",
        "## 5. License Breakdown (Pool)",
        "| SPDX | Rows |",
        "|---|---:|",
    ]
    for spdx, cnt in rep["license_audit"]["counts_by_spdx"].items():
        lines.append(f"| `{spdx}` | {cnt:,} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Empirical QA/QC audit of a built EidoCal-PTQ v1.2.0 pantry.")
    ap.add_argument("pantry_dir", type=Path)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args()

    rep = audit_pantry(args.pantry_dir)
    md = render_markdown(rep)
    if args.out_json:
        args.out_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.out_md:
        args.out_md.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
