#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live Multi-Source HF Pantry Builder (`ingest_hf_pantry.py`) for EidoCal-PTQ v1.2.0.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), running on local NVMe.
Streams verified ungated strictly-permissive upstreams directly from Hugging Face:
  1. Builds hash-only `decontam_index.bin` from public evaluation benchmarks + SWE-bench repo blocklist
  2. Streams all 8 disjoint `ood_only` eval splits -> verifies hygiene -> registers into `decontam_index.bin`
  3. Streams all 8 multi-source `in_family` domains (all 16 human languages via PleIAs/common_corpus
     Public-Domain/CC0 + Math-Enrich-Multilingual Apache-2.0 + aya_collection + HelpSteer3 +
     multi_eurlex + all 36 code languages via commitpackft + stackv2_edu_filtered + Nemotron-SFT-SWE-v3 +
     Terminal-Corpus + SWE-rebench-V2 + HelpSteer3 polyglot code + Toucan-1.5M Qwen3/OSS +
     Nemotron-Post-Training-v1/tool_calling + STEM + prose + docs + legal)
  4. Runs per-row fail-closed `verify_row_hygiene`, 4-channel `decontam_index.check_candidate`, and
     cross-source 128-perm MinHash LSH dedup (`J >= 0.70`)
  5. Writes selective Parquet shards (`pool/code/<prog_lang>.parquet` + `pool/<domain>/<lang>.parquet`),
     `eval_*.jsonl`, `decontam_index.bin`, drop-in `calib.jsonl`, `manifest.json`, `CREDITS_AND_LICENSES.md`,
     `NOTICE`, `LICENSE`, and `SHA256SUMS.txt`.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import time
import urllib.parse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

try:
    from datasets import load_dataset  # type: ignore
    from huggingface_hub import HfApi, hf_hub_download, hf_hub_url, try_to_load_from_cache  # type: ignore
    from huggingface_hub.utils import build_hf_headers  # type: ignore
    import requests  # type: ignore
except ImportError:  # pragma: no cover - optional for pure-Python unit tests of PantryAccumulator
    load_dataset = None  # type: ignore
    HfApi = Any  # type: ignore
    hf_hub_download = hf_hub_url = try_to_load_from_cache = build_hf_headers = requests = None  # type: ignore

from .build_eidocal_ptq_v12 import (
    IN_FAMILY_SOURCES,
    MATH_ENRICH_CONFIG_BY_LANG,
    OOD_ONLY_SOURCES,
    assert_roster_disjointness,
    estimate_cl100k_tokens,
    normalize_spdx,
    write_pantry_bundle,
)
from .decontam import (
    DecontamIndex,
    _SHARED_HOST_DOMAINS,
    compute_minhash_sig,
    extract_github_repos,
    extract_registered_domain,
    minhash_band_keys,
    minhash_jaccard,
)
from .schema import (
    ALLOWED_SPDX_SET,
    EXT_TO_PROG_LANG,
    HUMAN_LANGUAGES,
    PROGRAMMING_LANGUAGES,
    compute_content_sha256,
    count_logical_turns,
    length_bucket_from_tokens,
    make_row_id,
)
from .thinking_adapter import normalize_assistant_message_thinking
from .verify_eidocal_ptq import (
    _extract_payload_strings,
    canonical_decontam_text,
    redact_personal_emails,
    verify_row_hygiene,
)

# Safety cap against pathological multi-MB blobs (~64K+ tokens); NEVER blindly slice docs at 16K!
_MAX_DOC_CHARS = 262_144

# CommitPackFT directory name -> canonical v1.2 programming_language slug (all 36 langs!)
COMMITPACK_DIR_MAP: Dict[str, str] = {
    "python": "python",
    "rust": "rust",
    "java": "java",
    "c++": "cpp",
    "c": "c",
    "go": "go",
    "typescript": "typescript",
    "javascript": "javascript",
    "zig": "zig",
    "cuda": "cuda",
    "kotlin": "kotlin",
    "swift": "swift",
    "c-sharp": "csharp",
    "shell": "shell",
    "sql": "sql",
    "ruby": "ruby",
    "php": "php",
    "scala": "scala",
    "elixir": "elixir",
    "haskell": "haskell",
    "ocaml": "ocaml",
    "lua": "lua",
    "r": "r",
    "julia": "julia",
    "dart": "dart",
    "perl": "perl",
    "assembly": "assembly",
    "glsl": "glsl",
    "html": "html",
    "css": "css",
    "dockerfile": "dockerfile",
    "hcl": "hcl",
    "nix": "nix",
    "cmake": "cmake",
    "makefile": "makefile",
    "systemverilog": "verilog",
}

# ISO 639-1/3 -> canonical 16 human language names
ISO_TO_LANG: Dict[str, str] = {
    "en": "english", "eng": "english", "english": "english",
    "zh": "chinese", "zho": "chinese", "cmn": "chinese", "chinese": "chinese",
    "ja": "japanese", "jpn": "japanese", "japanese": "japanese",
    "ko": "korean", "kor": "korean", "korean": "korean",
    "es": "spanish", "spa": "spanish", "spanish": "spanish",
    "de": "german", "deu": "german", "german": "german",
    "fr": "french", "fra": "french", "french": "french",
    "ru": "russian", "rus": "russian", "russian": "russian",
    "ar": "arabic", "ara": "arabic", "arb": "arabic", "arabic": "arabic",
    "pt": "portuguese", "por": "portuguese", "portuguese": "portuguese",
    "it": "italian", "ita": "italian", "italian": "italian",
    "hi": "hindi", "hin": "hindi", "hindi": "hindi",
    "vi": "vietnamese", "vie": "vietnamese", "vietnamese": "vietnamese",
    "pl": "polish", "pol": "polish", "polish": "polish",
    "tr": "turkish", "tur": "turkish", "turkish": "turkish",
    "nl": "dutch", "nld": "dutch", "dutch": "dutch",
}


_FORBIDDEN_GEN_RE = re.compile(r"(?:claude|anthropic|gpt-?3|gpt-?4|llama-?3|kimi-?k2|qwen2\.5)", re.IGNORECASE)


def _is_forbidden_generator(raw: Optional[str]) -> bool:
    return bool(raw and _FORBIDDEN_GEN_RE.search(str(raw)))


def _reg_domain(url: Optional[str]) -> str:
    return extract_registered_domain(url)


def _repo_sha(api: HfApi, repo: str, cache: Dict[str, str]) -> str:
    if repo not in cache:
        try:
            cache[repo] = str(api.dataset_info(repo).sha or "HEAD")
        except Exception:
            cache[repo] = "HEAD"
    return cache[repo]


def _make_row(
    *,
    split: str,
    source_tier: str,
    domain: str,
    sub_domain: str,
    fmt: str,
    language: Optional[str],
    programming_language: Optional[str],
    text: Optional[str],
    messages: Optional[List[Dict[str, Any]]],
    tools_json: Optional[str],
    context_files_json: Optional[str],
    source_dataset: str,
    source_revision: str,
    source_url: Optional[str],
    license_spdx: str,
    synthetic_origin: Optional[str],
    lineage_group: str,
) -> Optional[Dict[str, Any]]:
    spdx = normalize_spdx(license_spdx)
    if spdx is None or spdx not in ALLOWED_SPDX_SET:
        return None
    if fmt == "raw_text":
        min_len = 120 if programming_language in ("zig", "verilog") else 160
        if not text or len(text.strip()) < min_len or len(text) > _MAX_DOC_CHARS:
            return None
        text = redact_personal_emails(text)
        est = estimate_cl100k_tokens(text)
        n_turns = 0
    else:
        if not messages or len(messages) < 2:
            return None
        norm_msgs: List[Dict[str, Any]] = []
        tot_chars = 0
        tok_parts: List[str] = []
        for m in messages:
            try:
                m2 = normalize_assistant_message_thinking(m)
            except ValueError:
                return None
            if m2.get("content"):
                m2["content"] = redact_personal_emails(str(m2["content"]))
            if m2.get("reasoning_content"):
                m2["reasoning_content"] = redact_personal_emails(str(m2["reasoning_content"]))
            c_s = str(m2.get("content") or "")
            rc_s = str(m2.get("reasoning_content") or "")
            tc_s = ""
            if m2.get("tool_calls"):
                tc_raw = m2["tool_calls"]
                tc_s = tc_raw if isinstance(tc_raw, str) else json.dumps(tc_raw, ensure_ascii=False)
            tot_chars += len(c_s) + len(rc_s) + len(tc_s)
            if tot_chars > _MAX_DOC_CHARS:
                return None
            if c_s:
                tok_parts.append(c_s)
            if rc_s:
                tok_parts.append(rc_s)
            if tc_s:
                tok_parts.append(tc_s)
            norm_msgs.append(m2)
        messages = norm_msgs
        joined_txt = "\n".join(tok_parts)
        if len(joined_txt.strip()) < 60:
            return None
        if tools_json:
            tok_parts.append(str(tools_json))
        if context_files_json:
            tok_parts.append(str(context_files_json))
        est = estimate_cl100k_tokens("\n".join(tok_parts))
        n_turns = count_logical_turns(messages)

    sha = compute_content_sha256(fmt=fmt, text=text, messages=messages, tools_json=tools_json)
    row = {
        "row_id": make_row_id(domain, fmt, source_dataset, sha),
        "v11_row_id": None,
        "split": split,
        "source_tier": source_tier,
        "domain": domain,
        "sub_domain": sub_domain,
        "format": fmt,
        "language": language,
        "programming_language": programming_language,
        "n_turns": n_turns,
        "has_tools": tools_json is not None,
        "length_bucket": length_bucket_from_tokens(est),
        "est_tokens": est,
        "text": text if fmt == "raw_text" else None,
        "messages": messages if fmt != "raw_text" else None,
        "tools_json": tools_json,
        "context_files_json": context_files_json,
        "source_dataset": source_dataset,
        "source_revision": source_revision,
        "source_url": source_url,
        "license_spdx": spdx,
        "synthetic_origin": synthetic_origin,
        "lineage_group": lineage_group or f"{source_dataset}:{sha[:12]}",
        "sha256": sha,
    }
    try:
        verify_row_hygiene(row, strict_email=True)
    except RuntimeError:
        return None
    return row


def _precompute_sig_chunk(payloads: Sequence[str]) -> List[Tuple[int, ...]]:
    """Top-level picklable worker: compute 20x6 MinHash signatures for a batch of canonical payloads."""
    return [compute_minhash_sig(p) for p in payloads]


def compute_sigs_parallel(rows: Sequence[Dict[str, Any]], *, workers: int = 12) -> List[Tuple[int, ...]]:
    """Compute canonical MinHash signatures across `workers` CPU processes in deterministic order."""
    if not rows:
        return []
    payloads = [canonical_decontam_text(r) for r in rows]
    eff_w = max(1, min(int(workers), os.cpu_count() or 1, len(payloads)))
    if eff_w <= 1 or len(payloads) < 128:
        return _precompute_sig_chunk(payloads)
    chunk_sz = max(64, (len(payloads) + eff_w * 4 - 1) // (eff_w * 4))
    chunks = [payloads[i : i + chunk_sz] for i in range(0, len(payloads), chunk_sz)]
    out: List[Tuple[int, ...]] = []
    with ProcessPoolExecutor(max_workers=eff_w) as ex:
        for res in ex.map(_precompute_sig_chunk, chunks):
            out.extend(res)
    return out


def _prefix160_key_for_row(row: Dict[str, Any], norm_text: str) -> Optional[str]:
    """Compute the template-head dedup key for `prefix160_cap`.

    For `raw_text` documents, uses the normalized document head `norm_text[:160]` to block
    boilerplate floods. For `chat` / `multiturn` agent corpora, shared harness/system/user
    preambles (e.g. Nemotron-Terminal-Corpus) legitimately repeat across thousands of distinct
    tasks, so we key on the first non-empty assistant response content instead (falling back
    to the normalized tail `norm_text[-160:]`). Exact/normalized SHA, 8-gram, AST-12-gram, and
    20x6 MinHash dedup still run on the full canonical payload.
    """
    if row.get("format") == "raw_text":
        return norm_text[:160] if len(norm_text) >= 80 else None
    msgs = row.get("messages")
    if isinstance(msgs, str):
        try:
            msgs = json.loads(msgs)
        except Exception:
            msgs = None
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "assistant":
                cand = re.sub(r"\s+", " ", str(m.get("content") or "")).strip().lower()
                if len(cand) >= 40:
                    return cand[:160]
    return norm_text[-160:] if len(norm_text) >= 80 else None


class PantryAccumulator:
    """Streams candidate rows through hygiene, unified decontam, template/lineage caps, and 20x6 LSH dedup."""

    MAX_LSH_BUCKET = 256
    MAX_PREFIX160_PER_SOURCE = 6
    MAX_LINEAGE_PER_SOURCE = 24

    def __init__(self, decontam: DecontamIndex, *, is_eval: bool = False) -> None:
        self.decontam = decontam
        self.is_eval = is_eval
        self.rows: List[Dict[str, Any]] = []
        self.sigs: List[Tuple[int, ...]] = []
        self.seen_ids: Set[str] = set()
        self.seen_shas: Set[str] = set()
        self.seen_norm_shas: Set[str] = set()
        self.prefix160_counts: Counter[Tuple[str, str]] = Counter()
        self.lineage_counts: Counter[Tuple[str, str]] = Counter()
        self.mh_bands: Dict[int, List[int]] = defaultdict(list)
        self.dropped: Counter[str] = Counter()

    def try_add(
        self,
        row: Optional[Dict[str, Any]],
        *,
        precomputed_sig: Optional[Tuple[int, ...]] = None,
    ) -> bool:
        if row is None:
            self.dropped["hygiene_or_license"] += 1
            return False
        rid = str(row["row_id"])
        if rid in self.seen_ids:
            self.dropped["dup_row_id"] += 1
            return False
        sha = str(row["sha256"])
        if sha in self.seen_shas:
            self.dropped["dup_sha256"] += 1
            return False

        # Single canonical payload shared identically with verifier & decontam_index (H2)
        dec_payload = canonical_decontam_text(row)
        norm_text = re.sub(r"\s+", " ", dec_payload).strip().lower()
        norm_sha = hashlib.sha256(norm_text.encode("utf-8")).hexdigest()
        if norm_sha in self.seen_norm_shas:
            self.dropped["dup_norm_text"] += 1
            return False

        src = str(row["source_dataset"])
        # Cap high-frequency template heads & single-site/repo floods without clipping shared agent harnesses
        p160 = _prefix160_key_for_row(row, norm_text)
        if p160 is not None:
            pk = (src, p160)
            if self.prefix160_counts[pk] >= self.MAX_PREFIX160_PER_SOURCE:
                self.dropped["prefix160_cap"] += 1
                return False
        lin = str(row.get("lineage_group") or "").strip().lower()
        if lin and lin not in _SHARED_HOST_DOMAINS:
            lk = (src, lin)
            if self.lineage_counts[lk] >= self.MAX_LINEAGE_PER_SOURCE:
                self.dropped["lineage_cap"] += 1
                return False

        # Enforce SWE-bench repo blocklist even when upstream schema omits `repo` (C4)
        if row["domain"] == "code" and not self.is_eval:
            for slug in extract_github_repos(dec_payload):
                if self.decontam.check_candidate(text="", repo_or_url=slug) is not None:
                    self.dropped[f"decontam:blocked_repo_in_text:{slug}"] += 1
                    return False

        sig = precomputed_sig if precomputed_sig is not None else compute_minhash_sig(dec_payload)
        is_code_raw = (row["domain"] == "code" and row["format"] == "raw_text" and row.get("sub_domain") != "peps_ood")
        hit = self.decontam.check_candidate(
            text=dec_payload,
            is_code=is_code_raw,
            repo_or_url=row.get("source_url"),
            lineage_group=row.get("lineage_group"),
            content_sha256=sha,
            precomputed_sig=sig,
        )
        if hit is not None:
            self.dropped[f"decontam:{hit}"] += 1
            return False

        # 20x6 LSH scan (93.4% recall at J>=0.70)
        bks = minhash_band_keys(sig)
        seen_idx: Set[int] = set()
        for bk in bks:
            for prev_i in self.mh_bands.get(bk, ()):
                if prev_i in seen_idx:
                    continue
                seen_idx.add(prev_i)
                if minhash_jaccard(sig, self.sigs[prev_i]) >= 0.70:
                    self.dropped["minhash_near_dup"] += 1
                    return False

        row_idx = len(self.rows)
        self.seen_ids.add(rid)
        self.seen_shas.add(sha)
        self.seen_norm_shas.add(norm_sha)
        if p160 is not None:
            self.prefix160_counts[(src, p160)] += 1
        if lin and lin not in _SHARED_HOST_DOMAINS:
            self.lineage_counts[(src, lin)] += 1
        self.rows.append(row)
        self.sigs.append(sig)
        for bk in bks:
            bkt = self.mh_bands[bk]
            if len(bkt) < self.MAX_LSH_BUCKET:
                bkt.append(row_idx)
        return True

    def register_all_into_decontam(self) -> None:
        """Register all accepted eval rows into `decontam` AFTER [2/4] using unified canonical text."""
        for row, sig in zip(self.rows, self.sigs):
            dec_payload = canonical_decontam_text(row)
            is_code_raw = (row["domain"] == "code" and row["format"] == "raw_text" and row.get("sub_domain") != "peps_ood")
            self.decontam.add_eval_row(
                text=dec_payload,
                lineage_group=str(row["lineage_group"]),
                content_sha256=str(row["sha256"]),
                is_code=is_code_raw,
                source_url=row.get("source_url"),
                precomputed_sig=sig,
            )

    def clear_lsh_index(self) -> None:
        self.mh_bands.clear()
        self.seen_ids.clear()
        self.seen_shas.clear()
        self.seen_norm_shas.clear()
        self.prefix160_counts.clear()
        self.lineage_counts.clear()


def seed_benchmark_decontam(decontam: DecontamIndex) -> Dict[str, int]:
    """Populate hash-only `decontam_index.bin` from public ungated benchmark suites on HF (fail-closed on core suites)."""
    counts: Dict[str, int] = {}
    suites = [
        # (repo, cfg, split, col, is_code, required)
        ("HuggingFaceH4/MATH-500", None, "test", "problem", False, True),
        ("openai/openai_humaneval", None, "test", "prompt", True, True),
        ("google-research-datasets/mbpp", "sanitized", "test", "prompt", True, True),
        ("TIGER-Lab/MMLU-Pro", None, "test", "question", False, True),
        ("google/IFEval", None, "train", "prompt", False, True),
        ("Salesforce/wikitext", "wikitext-2-raw-v1", "test", "text", False, True),
        ("Maxwell-Jia/AIME_2024", None, "train", "Problem", False, True),
        ("opencompass/AIME2025", "AIME2025-I", "test", "question", False, False),
        ("opencompass/AIME2025", "AIME2025-II", "test", "question", False, False),
        ("openai/gsm8k", "main", "test", "question", False, True),
        ("allenai/ai2_arc", "ARC-Challenge", "test", "question", False, False),
        ("Rowan/hellaswag", None, "validation", "ctx", False, False),
        ("allenai/winogrande", "winogrande_xl", "validation", "sentence", False, False),
        ("google/boolq", None, "validation", "question", False, False),
        ("truthfulqa/truthful_qa", "generation", "validation", "question", False, False),
        ("evalplus/humanevalplus", None, "test", "prompt", True, False),
        ("evalplus/mbppplus", None, "test", "prompt", True, False),
    ]
    def _fetch_suite(spec: Tuple[str, Optional[str], str, str, bool, bool]) -> Tuple[str, bool, bool, List[str], Optional[str]]:
        repo, cfg, sp, col, is_code, required = spec
        key = f"{repo}:{cfg or sp}"
        texts: List[str] = []
        try:
            ds = load_dataset(repo, cfg, split=sp, streaming=True)
            for r in ds:
                val = r.get(col)
                if val and len(str(val).strip()) >= 20:
                    texts.append(str(val))
                    if len(texts) >= 15000:
                        break
            if required and not texts:
                return key, is_code, required, [], f"Required benchmark {key} yielded 0 rows"
            return key, is_code, required, texts, None
        except Exception as e:
            return key, is_code, required, [], str(e)

    fetched: Dict[str, Tuple[bool, bool, List[str], Optional[str]]] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for key, is_code, required, texts, err in ex.map(_fetch_suite, suites):
            fetched[key] = (is_code, required, texts, err)
    for repo, cfg, sp, col, is_code, required in suites:
        key = f"{repo}:{cfg or sp}"
        is_code_f, req_f, texts, err = fetched[key]
        if err is not None:
            if req_f:
                raise RuntimeError(f"Fail-closed benchmark decontam error on required suite {key}: {err}")
            counts[key] = -1
            print(f"  [decontam-warn] {repo}: {err.splitlines()[0][:90]}", flush=True)
            continue
        for t in texts:
            decontam.add_benchmark_text(t, is_code=is_code_f)
        counts[key] = len(texts)
    return counts


def _stream_gz_jsonl(repo: str, filename: str, max_lines: int = 20000) -> Iterator[Dict[str, Any]]:
    """True HTTP-streaming .json.gz JSONL reader (reads only up to max_lines without downloading 300MB+ shards!).

    Checks local HF cache first; if already cached, reads from disk. Otherwise streams over HTTP
    with `gzip.GzipFile(fileobj=resp.raw)` and closes the socket immediately once `max_lines`
    are yielded (or the caller breaks early).
    """
    cached = try_to_load_from_cache(repo_id=repo, filename=filename, repo_type="dataset")
    if isinstance(cached, str) and os.path.isfile(cached):
        with gzip.open(cached, "rt", encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except Exception:
                    continue
        return

    url = hf_hub_url(repo_id=repo, filename=filename, repo_type="dataset")
    headers = build_hf_headers()
    with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = False
        with gzip.GzipFile(fileobj=resp.raw) as gz:
            text_stream = io.TextIOWrapper(gz, encoding="utf-8", errors="ignore")
            try:
                for i, line in enumerate(text_stream):
                    if i >= max_lines:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except Exception:
                        continue
            finally:
                try:
                    text_stream.detach()
                except Exception:
                    pass


def _stream_plain_jsonl(repo: str, filename: str, max_lines: int = 10000) -> Iterator[Dict[str, Any]]:
    cached = try_to_load_from_cache(repo_id=repo, filename=filename, repo_type="dataset")
    if isinstance(cached, str) and os.path.isfile(cached):
        with open(cached, "r", encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except Exception:
                    continue
        return

    url = hf_hub_url(repo_id=repo, filename=filename, repo_type="dataset")
    headers = build_hf_headers()
    with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        for i, raw in enumerate(resp.iter_lines(decode_unicode=True)):
            if i >= max_lines:
                break
            if not raw:
                continue
            line = raw.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def _norm_messages_list(raw_msgs: Any) -> Optional[List[Dict[str, Any]]]:
    if isinstance(raw_msgs, str):
        try:
            raw_msgs = json.loads(raw_msgs)
        except Exception:
            return None
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
        return None
    out: List[Dict[str, Any]] = []
    role_map = {"human": "user", "gpt": "assistant", "bot": "assistant", "model": "assistant", "observation": "tool"}
    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or m.get("from") or "").lower().strip()
        role = role_map.get(role, role)
        if role not in ("system", "user", "assistant", "tool"):
            continue
        content = m.get("content") if "content" in m else m.get("value")
        entry: Dict[str, Any] = {"role": role, "content": "" if content is None else str(content)}
        # Preserve structured thinking traces (fixes C4 on Nemotron-SFT-SWE-v3!)
        rc = m.get("reasoning_content")
        if rc is not None and str(rc).strip():
            entry["reasoning_content"] = str(rc).strip()
        if m.get("tool_calls"):
            entry["tool_calls"] = m["tool_calls"]
        if m.get("tool_call_id"):
            entry["tool_call_id"] = str(m["tool_call_id"])
        out.append(entry)
    if len(out) < 2:
        return None
    # Reject blank user prompts!
    if not any(m["role"] == "user" and len(m["content"].strip()) >= 10 for m in out):
        return None
    return out


def build_live_v12_pantry(out_dir: Path, *, scale: str = "standard") -> Dict[str, Any]:
    """Build verified multi-source EidoCal-PTQ v1.2.0 pantry on local NVMe.

    `scale="standard"` builds ~35K-50K high-signal rows (~80M-140M tokens) across all 8 domains,
    16 human languages, and 36 programming languages + full disjoint `ood_only` eval splits.
    `scale="smoke"` builds ~3K rows (~6M tokens) for rapid end-to-end validation.
    """
    t0 = time.perf_counter()
    assert_roster_disjointness()
    api = HfApi()
    shas: Dict[str, str] = {}
    mult = {"smoke": 0.12, "standard": 1.0, "large": 7.0}[scale]

    print(f"=== [1/4] Seeding hash-only decontam_index.bin ({scale}) ===", flush=True)
    decontam = DecontamIndex()
    bench_counts = seed_benchmark_decontam(decontam)
    print(f"  Benchmark hashes seeded: {bench_counts}", flush=True)

    # ------------------------------------------------------------------
    # [2/4] Strictly Disjoint OOD-Only Eval Splits FIRST (registered into decontam!)
    # ------------------------------------------------------------------
    print("=== [2/4] Streaming strictly disjoint OOD-Only eval upstreams ===", flush=True)
    eval_acc = PantryAccumulator(decontam, is_eval=True)

    def _split_assign(idx: int) -> str:
        # 25% eval_dev_384, 50% eval_confirm_1152, 25% eval_diagnostics
        r = idx % 4
        return "eval_dev_384" if r == 0 else ("eval_diagnostics" if r == 3 else "eval_confirm_1152")

    # 2a. grounded_chat OOD: OpenAssistant/oasst2 (human-only filter!)
    n_goal = max(40, int(400 * mult))
    try:
        sha = _repo_sha(api, "OpenAssistant/oasst2", shas)
        ds = load_dataset("OpenAssistant/oasst2", split="train", streaming=True)
        by_id: Dict[str, Dict[str, Any]] = {}
        children: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for i, r in enumerate(ds):
            if i >= 25000:
                break
            if r.get("deleted") or not r.get("review_result") or r.get("synthetic") or r.get("model_name"):
                continue
            by_id[str(r["message_id"])] = r
            if r.get("parent_id"):
                children[str(r["parent_id"])].append(r)
        added = 0
        for mid, root in by_id.items():
            if added >= n_goal:
                break
            if root.get("parent_id") is not None or root.get("role") != "prompter":
                continue
            lang = ISO_TO_LANG.get(str(root.get("lang") or "").lower())
            if not lang:
                continue
            msgs = [{"role": "user", "content": str(root["text"])}]
            cur = mid
            while cur in children and len(msgs) < 8:
                cands = [c for c in children[cur] if c.get("rank") in (0, None)]
                if not cands:
                    break
                nxt = cands[0]
                role = "assistant" if nxt.get("role") == "assistant" else "user"
                msgs.append({"role": role, "content": str(nxt["text"])})
                cur = str(nxt["message_id"])
            if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
                continue
            fmt = "multiturn" if count_logical_turns(msgs) >= 4 else "chat"
            row = _make_row(
                split=_split_assign(added), source_tier="ood_only", domain="grounded_chat", sub_domain="oasst2_human",
                fmt=fmt, language=lang, programming_language=None, text=None, messages=msgs,
                tools_json=None, context_files_json=None, source_dataset="OpenAssistant/oasst2",
                source_revision=sha, source_url=None, license_spdx="Apache-2.0",
                synthetic_origin="human", lineage_group=f"oasst2:{mid}",
            )
            if eval_acc.try_add(row):
                added += 1
        print(f"  [OOD] oasst2: +{added}", flush=True)
    except Exception as e:
        print(f"  [OOD WARN] oasst2: {e}", flush=True)

    # 2b. structured_tools OOD: HuggingFaceTB/smoltalk2 (smolagents_toolcalling_traces_think ONLY)
    n_goal = max(30, int(250 * mult))
    try:
        sha = _repo_sha(api, "HuggingFaceTB/smoltalk2", shas)
        ds = load_dataset("HuggingFaceTB/smoltalk2", "SFT", split="smolagents_toolcalling_traces_think", streaming=True)
        added = 0
        for i, r in enumerate(ds):
            if added >= n_goal or i >= n_goal * 10:
                break
            msgs = _norm_messages_list(r.get("messages"))
            if not msgs:
                continue
            # Extract xml_tools from chat_template_kwargs so OOD structured_tools has real tools_json (fixes H6!)
            tj = None
            ctk = r.get("chat_template_kwargs")
            if isinstance(ctk, str):
                try:
                    ctk = json.loads(ctk)
                except Exception:
                    ctk = None
            if isinstance(ctk, dict) and ctk.get("xml_tools"):
                raw_xt = ctk["xml_tools"]
                parsed_tools: List[Dict[str, Any]] = []
                items = raw_xt if isinstance(raw_xt, list) else [raw_xt]
                for item in items:
                    if isinstance(item, dict):
                        parsed_tools.append(item)
                    elif isinstance(item, str):
                        for ln in item.splitlines():
                            ln = ln.strip()
                            if not ln:
                                continue
                            try:
                                obj = json.loads(ln)
                                if isinstance(obj, dict):
                                    parsed_tools.append(obj)
                            except Exception:
                                pass
                if parsed_tools:
                    tj = json.dumps(parsed_tools, ensure_ascii=False)
            fmt = "multiturn" if count_logical_turns(msgs) >= 4 else "chat"
            row = _make_row(
                split=_split_assign(added), source_tier="ood_only", domain="structured_tools", sub_domain="smolagents_ood",
                fmt=fmt, language="english", programming_language=None, text=None, messages=msgs,
                tools_json=tj, context_files_json=None, source_dataset="HuggingFaceTB/smoltalk2",
                source_revision=sha, source_url=None, license_spdx="Apache-2.0",
                synthetic_origin="deepseek", lineage_group=f"smoltalk2:tool:{i}",
            )
            if eval_acc.try_add(row):
                added += 1
        print(f"  [OOD] smoltalk2/smolagents: +{added}", flush=True)
    except Exception as e:
        print(f"  [OOD WARN] smoltalk2: {e}", flush=True)

    # 2c. math OOD: open-r1/OpenR1-Math-220k (correctness_math_verify == True)
    n_goal = max(30, int(250 * mult))
    try:
        sha = _repo_sha(api, "open-r1/OpenR1-Math-220k", shas)
        ds = load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True)
        added = 0
        for i, r in enumerate(ds):
            if added >= n_goal or i >= n_goal * 15:
                break
            # Exclude amc_aime benchmark overlap and select verified DeepSeek-R1 generation (fixes C3!)
            if str(r.get("source") or "").lower() in ("amc_aime", "aime"):
                continue
            cmv = r.get("correctness_math_verify")
            gens = r.get("generations") or []
            sol = ""
            if isinstance(cmv, list) and isinstance(gens, list):
                for ok, g_txt in zip(cmv, gens):
                    if bool(ok) and g_txt and len(str(g_txt)) >= 60:
                        sol = str(g_txt)
                        break
            elif bool(cmv) and isinstance(gens, list) and gens:
                sol = str(gens[0])
            prob = str(r.get("problem") or "")
            if len(prob) < 30 or len(sol) < 60:
                continue
            msgs = [{"role": "user", "content": prob}, {"role": "assistant", "content": sol}]
            row = _make_row(
                split=_split_assign(added), source_tier="ood_only", domain="math", sub_domain="openr1_math_ood",
                fmt="chat", language="english", programming_language=None, text=None, messages=msgs,
                tools_json=None, context_files_json=None, source_dataset="open-r1/OpenR1-Math-220k",
                source_revision=sha, source_url=None, license_spdx="Apache-2.0",
                synthetic_origin="deepseek", lineage_group=f"openr1math:{r.get('uuid') or i}",
            )
            if eval_acc.try_add(row):
                added += 1
        print(f"  [OOD] OpenR1-Math-220k: +{added}", flush=True)
    except Exception as e:
        print(f"  [OOD WARN] OpenR1-Math-220k: {e}", flush=True)

    # 2d. science OOD: common-pile/pubmed_filtered + qiaojin/PubMedQA
    n_goal = max(30, int(220 * mult))
    try:
        sha = _repo_sha(api, "common-pile/pubmed_filtered", shas)
        ds = load_dataset("common-pile/pubmed_filtered", split="train", streaming=True)
        added = 0
        for i, r in enumerate(ds):
            if added >= n_goal or i >= n_goal * 12:
                break
            meta = r.get("metadata") or {}
            lic = normalize_spdx(meta.get("license"))
            if not lic:
                continue
            txt = str(r.get("text") or "")
            row = _make_row(
                split=_split_assign(added), source_tier="ood_only", domain="science", sub_domain="pubmed_ood",
                fmt="raw_text", language="english", programming_language=None, text=txt, messages=None,
                tools_json=None, context_files_json=None, source_dataset="common-pile/pubmed_filtered",
                source_revision=sha, source_url=meta.get("url"), license_spdx=lic,
                synthetic_origin="human", lineage_group=f"pubmed:{r.get('id') or i}",
            )
            if eval_acc.try_add(row):
                added += 1
        print(f"  [OOD] pubmed_filtered: +{added}", flush=True)
    except Exception as e:
        print(f"  [OOD WARN] pubmed_filtered: {e}", flush=True)

    # 2e. tech_docs OOD: common-pile/libretexts_filtered (stream via Python gzip to bypass PyArrow JSON size limit!)
    n_goal = max(30, int(200 * mult))
    try:
        sha = _repo_sha(api, "common-pile/libretexts_filtered", shas)
        lt_files = [f for f in api.list_repo_files("common-pile/libretexts_filtered", repo_type="dataset") if f.endswith(".json.gz")][:3]
        added = 0
        for fn in lt_files:
            for i, r in enumerate(_stream_gz_jsonl("common-pile/libretexts_filtered", fn, max_lines=n_goal * 10)):
                if added >= n_goal:
                    break
                meta = r.get("metadata") or {}
                lic = normalize_spdx(meta.get("license"))
                if not lic:
                    continue
                txt = str(r.get("text") or "")
                row = _make_row(
                    split=_split_assign(added), source_tier="ood_only", domain="tech_docs", sub_domain="libretexts_ood",
                    fmt="raw_text", language="english", programming_language=None, text=txt, messages=None,
                    tools_json=None, context_files_json=None, source_dataset="common-pile/libretexts_filtered",
                    source_revision=sha, source_url=meta.get("url"), license_spdx=lic,
                    synthetic_origin="human", lineage_group=f"libretexts:{r.get('id') or fn}:{i}",
                )
                if eval_acc.try_add(row):
                    added += 1
        print(f"  [OOD] libretexts_filtered: +{added}", flush=True)
    except Exception as e:
        print(f"  [OOD WARN] libretexts_filtered: {e}", flush=True)

    # 2f. legal OOD: common-pile/usgpo_filtered (streamed via Python gzip to handle large docs!)
    n_goal = max(25, int(180 * mult))
    try:
        sha = _repo_sha(api, "common-pile/usgpo_filtered", shas)
        files = [f for f in api.list_repo_files("common-pile/usgpo_filtered", repo_type="dataset") if f.endswith(".json.gz")][:2]
        added = 0
        for fn in files:
            for i, r in enumerate(_stream_gz_jsonl("common-pile/usgpo_filtered", fn, max_lines=3000)):
                if added >= n_goal:
                    break
                meta = r.get("metadata") or {}
                # Exclude CFR collection from OOD usgpo_filtered to guarantee zero overlap with pool eCFR (fixes H1!)
                coll = str(r.get("collection") or meta.get("collection") or "").upper()
                if coll == "CFR" or str(r.get("id") or "").upper().startswith("CFR-"):
                    continue
                lic = normalize_spdx(meta.get("license"))
                if not lic:
                    continue
                txt = str(r.get("text") or "")
                row = _make_row(
                    split=_split_assign(added), source_tier="ood_only", domain="legal", sub_domain="usgpo_ood",
                    fmt="raw_text", language="english", programming_language=None, text=txt, messages=None,
                    tools_json=None, context_files_json=None, source_dataset="common-pile/usgpo_filtered",
                    source_revision=sha, source_url=meta.get("url"), license_spdx=lic,
                    synthetic_origin="human", lineage_group=f"usgpo:{r.get('id') or i}",
                )
                if eval_acc.try_add(row):
                    added += 1
        print(f"  [OOD] usgpo_filtered: +{added}", flush=True)
    except Exception as e:
        print(f"  [OOD WARN] usgpo_filtered: {e}", flush=True)

    # 2g. general_prose OOD: common-pile/project_gutenberg_filtered (via Python gzip)
    n_goal = max(25, int(180 * mult))
    try:
        sha = _repo_sha(api, "common-pile/project_gutenberg_filtered", shas)
        files = [f for f in api.list_repo_files("common-pile/project_gutenberg_filtered", repo_type="dataset") if f.endswith(".json.gz")][:2]
        added = 0
        for fn in files:
            for i, r in enumerate(_stream_gz_jsonl("common-pile/project_gutenberg_filtered", fn, max_lines=2000)):
                if added >= n_goal:
                    break
                meta = r.get("metadata") or {}
                lic = normalize_spdx(meta.get("license"))
                if not lic:
                    continue
                txt = str(r.get("text") or "")
                # Skip Project Gutenberg header cleanly on a paragraph boundary; keep complete book (no blind 16K/24K slice!)
                if len(txt) > 800:
                    cut = txt.find("\n\n", 400)
                    if 0 < cut < 2000:
                        txt = txt[cut + 2 :]
                row = _make_row(
                    split=_split_assign(added), source_tier="ood_only", domain="general_prose", sub_domain="gutenberg_ood",
                    fmt="raw_text", language="english", programming_language=None, text=txt, messages=None,
                    tools_json=None, context_files_json=None, source_dataset="common-pile/project_gutenberg_filtered",
                    source_revision=sha, source_url=None, license_spdx=lic,
                    synthetic_origin="human", lineage_group=f"gutenberg:{r.get('id') or i}",
                )
                if eval_acc.try_add(row):
                    added += 1
        print(f"  [OOD] project_gutenberg_filtered: +{added}", flush=True)
    except Exception as e:
        print(f"  [OOD WARN] project_gutenberg_filtered: {e}", flush=True)

    # 2h. code OOD: common-pile/python_enhancement_proposals_filtered + codeparrot/github-code-clean
    n_goal = max(25, int(120 * mult))
    try:
        sha = _repo_sha(api, "common-pile/python_enhancement_proposals_filtered", shas)
        ds = load_dataset("common-pile/python_enhancement_proposals_filtered", split="train", streaming=True)
        added = 0
        for i, r in enumerate(ds):
            if added >= n_goal or i >= n_goal * 10:
                break
            meta = r.get("metadata") or {}
            lic = normalize_spdx(meta.get("license"))
            if not lic:
                continue
            txt = str(r.get("text") or "")
            row = _make_row(
                split=_split_assign(added), source_tier="ood_only", domain="code", sub_domain="peps_ood",
                fmt="raw_text", language=None, programming_language="python", text=txt, messages=None,
                tools_json=None, context_files_json=None,
                source_dataset="common-pile/python_enhancement_proposals_filtered",
                source_revision=sha, source_url=meta.get("url"), license_spdx=lic,
                synthetic_origin="human", lineage_group=f"peps:{r.get('id') or i}",
            )
            if eval_acc.try_add(row):
                added += 1
        print(f"  [OOD] peps_filtered: +{added}", flush=True)
    except Exception as e:
        print(f"  [OOD WARN] peps_filtered: {e}", flush=True)

    eval_acc.register_all_into_decontam()
    print(f"  Total OOD eval rows collected: {len(eval_acc.rows)} (registered in decontam_index)", flush=True)

    # ------------------------------------------------------------------
    # [3/4] Multi-Source In-Family Pantry (`pool/`)
    # ------------------------------------------------------------------
    print("=== [3/4] Streaming multi-source In-Family Pantry (`pool/`) ===", flush=True)
    pool_acc = PantryAccumulator(decontam, is_eval=False)

    # 3a. CODE raw_text & chat across ALL 36 programming languages via bigcode/commitpackft (direct JSONL!)
    cp_sha = _repo_sha(api, "bigcode/commitpackft", shas)
    cp_files = set(api.list_repo_files("bigcode/commitpackft", repo_type="dataset"))
    core6 = {"python", "rust", "java", "cpp", "go", "typescript"}
    cp_total = 0
    for cp_dir, plang in COMMITPACK_DIR_MAP.items():
        fn = f"data/{cp_dir}/data.jsonl"
        if fn not in cp_files:
            continue
        target_raw = max(25, int((300 if plang in core6 else (200 if plang == "zig" else 110)) * mult))
        target_chat = max(15, int((180 if plang in core6 else 35) * mult))
        got_raw = got_chat = 0
        try:
            for i, r in enumerate(_stream_plain_jsonl("bigcode/commitpackft", fn, max_lines=(target_raw + target_chat) * 8)):
                if got_raw >= target_raw and got_chat >= target_chat:
                    break
                lic = normalize_spdx(r.get("license"))
                if not lic:
                    continue
                old_c, new_c, subj = str(r.get("old_contents") or ""), str(r.get("new_contents") or ""), str(r.get("subject") or r.get("message") or "")
                repo_slug = str(r.get("repos") or f"commitpack/{plang}_{i}").split(",")[0].strip()
                min_raw_len = 120 if plang in ("zig", "verilog") else 200
                if got_raw < target_raw and len(new_c) >= min_raw_len:
                    row = _make_row(
                        split="pool", source_tier="in_family", domain="code", sub_domain="commitpackft_code",
                        fmt="raw_text", language=None, programming_language=plang, text=new_c, messages=None,
                        tools_json=None, context_files_json=None, source_dataset="bigcode/commitpackft",
                        source_revision=cp_sha, source_url=f"https://github.com/{repo_slug}/{r.get('new_file','')}",
                        license_spdx=lic, synthetic_origin="human", lineage_group=repo_slug,
                    )
                    if pool_acc.try_add(row):
                        got_raw += 1
                        cp_total += 1
                elif got_chat < target_chat and len(old_c) >= 120 and len(new_c) >= 120 and len(subj) >= 12:
                    msgs = [
                        {"role": "user", "content": f"Update this {plang} code to: {subj}\n\n```{plang}\n{old_c}\n```"},
                        {"role": "assistant", "content": f"```{plang}\n{new_c}\n```"},
                    ]
                    row = _make_row(
                        split="pool", source_tier="in_family", domain="code", sub_domain="commitpackft_edit_chat",
                        fmt="chat", language="english", programming_language=plang, text=None, messages=msgs,
                        tools_json=None, context_files_json=None, source_dataset="bigcode/commitpackft",
                        source_revision=cp_sha, source_url=f"https://github.com/{repo_slug}/{r.get('new_file','')}",
                        license_spdx=lic, synthetic_origin="human", lineage_group=repo_slug,
                    )
                    if pool_acc.try_add(row):
                        got_chat += 1
                        cp_total += 1
        except Exception as e:
            print(f"  [POOL WARN] commitpackft/{cp_dir}: {e}", flush=True)
    print(f"  [POOL] commitpackft (36 langs): +{cp_total}", flush=True)

    # 3a2. STRUCTURED_TOOLS raw_text schemas (json/yaml/toml/graphql/protobuf) from commitpackft (clean permissive!)
    schema_cp_dirs = ("json", "yaml", "toml", "graphql", "protocol-buffer")
    got_cp_schemas = 0
    for sdir in schema_cp_dirs:
        fn = f"data/{sdir}/data.jsonl"
        if fn not in cp_files:
            continue
        lim = max(25, int(240 * mult))
        got = 0
        try:
            for i, r in enumerate(_stream_plain_jsonl("bigcode/commitpackft", fn, max_lines=lim * 8)):
                if got >= lim:
                    break
                lic = normalize_spdx(r.get("license"))
                if not lic:
                    continue
                txt = str(r.get("new_contents") or "")
                if not (250 <= len(txt) <= 16000):
                    continue
                repo_slug = str(r.get("repos") or f"commitpack/{sdir}_{i}").split(",")[0].strip()
                row = _make_row(
                    split="pool", source_tier="in_family", domain="structured_tools", sub_domain=f"schema_{sdir}",
                    fmt="raw_text", language=None, programming_language=None, text=txt, messages=None,
                    tools_json=None, context_files_json=None, source_dataset="bigcode/commitpackft",
                    source_revision=cp_sha, source_url=f"https://github.com/{repo_slug}/{r.get('new_file','')}",
                    license_spdx=lic, synthetic_origin="human", lineage_group=repo_slug,
                )
                if pool_acc.try_add(row):
                    got += 1
                    got_cp_schemas += 1
        except Exception as e:
            print(f"  [POOL WARN] commitpackft/schema/{sdir}: {e}", flush=True)
    print(f"  [POOL] commitpackft schemas (structured_tools raw_text): +{got_cp_schemas}", flush=True)

    # 3b. CODE long raw_text (extension-stratified across strided shards!) + structured_tools schemas via stackv2_edu_filtered
    try:
        sha = _repo_sha(api, "common-pile/stackv2_edu_filtered", shas)
        sv2_files = sorted(f for f in api.list_repo_files("common-pile/stackv2_edu_filtered", repo_type="dataset") if f.endswith(".json.gz"))
        # On `large` scale stream ALL 95 language shards (or 48 strided on standard) via streaming HTTP / gz!
        chosen_shards = sv2_files if scale == "large" else sv2_files[::2][:48]
        per_lang_cap = max(20, int(220 * mult))
        per_lang_got: Counter[str] = Counter()
        got_docs = 0
        got_schemas = 0
        max_docs = max(30, int(400 * mult))
        max_schemas = max(30, int(300 * mult))
        schema_exts = {".json", ".yaml", ".yml", ".toml", ".graphql", ".proto"}
        for sfn in chosen_shards:
            for i, r in enumerate(_stream_gz_jsonl("common-pile/stackv2_edu_filtered", sfn, max_lines=int(1200 * mult))):
                meta = r.get("metadata") or {}
                det = meta.get("detected_licenses") or []
                if isinstance(det, str):
                    try:
                        parsed = ast.literal_eval(det)
                        det = parsed if isinstance(parsed, list) else [det]
                    except Exception:
                        det = [det]
                if meta.get("license"):
                    det = list(det) + [meta["license"]]
                norm_lics = [normalize_spdx(x) for x in det]
                if not norm_lics or any(x is None for x in norm_lics):
                    continue
                lic = norm_lics[0]
                ext = str(meta.get("extension") or "").lower().strip()
                if ext and not ext.startswith("."):
                    ext = "." + ext
                txt = str(r.get("text") or "")
                repo = str(meta.get("repo_name") or meta.get("directory_id") or f"stackv2:{sfn}:{i}")
                fname = str(meta.get("filename") or f"file{ext}")
                if ext in EXT_TO_PROG_LANG:
                    pl = EXT_TO_PROG_LANG[ext]
                    if per_lang_got[pl] < per_lang_cap and len(txt) >= 1200:
                        row = _make_row(
                            split="pool", source_tier="in_family", domain="code", sub_domain="stackv2_long_code",
                            fmt="raw_text", language=None, programming_language=pl, text=txt, messages=None,
                            tools_json=None, context_files_json=None, source_dataset="common-pile/stackv2_edu_filtered",
                            source_revision=sha, source_url=f"https://github.com/{repo}/{fname}",
                            license_spdx=lic, synthetic_origin="human", lineage_group=repo,
                        )
                        if pool_acc.try_add(row):
                            per_lang_got[pl] += 1
                elif ext in (".md", ".rst") and got_docs < max_docs and len(txt) >= 800:
                    row = _make_row(
                        split="pool", source_tier="in_family", domain="tech_docs", sub_domain="stackv2_markdown_docs",
                        fmt="raw_text", language="english", programming_language=None, text=txt, messages=None,
                        tools_json=None, context_files_json=None, source_dataset="common-pile/stackv2_edu_filtered",
                        source_revision=sha, source_url=f"https://github.com/{repo}/{fname}",
                        license_spdx=lic, synthetic_origin="human", lineage_group=repo,
                    )
                    if pool_acc.try_add(row):
                        got_docs += 1
                elif ext in schema_exts and got_schemas < max_schemas and 300 <= len(txt) <= 16000:
                    row = _make_row(
                        split="pool", source_tier="in_family", domain="structured_tools", sub_domain="schema_config",
                        fmt="raw_text", language=None, programming_language=None, text=txt, messages=None,
                        tools_json=None, context_files_json=None, source_dataset="common-pile/stackv2_edu_filtered",
                        source_revision=sha, source_url=f"https://github.com/{repo}/{fname}",
                        license_spdx=lic, synthetic_origin="human", lineage_group=repo,
                    )
                    if pool_acc.try_add(row):
                        got_schemas += 1
        print(f"  [POOL] stackv2_edu_filtered ({len(chosen_shards)} shards): code={dict(per_lang_got.most_common(12))} docs={got_docs} schemas={got_schemas}", flush=True)
    except Exception as e:
        print(f"  [POOL WARN] stackv2_edu_filtered: {e}", flush=True)

    # 3c. CODE multiturn SWE & Terminal: Nemotron-SFT-SWE-v3, Nemotron-Terminal-Corpus, nebius/SWE-rebench-V2
    for repo, cfg, sub_dom, syn, n_lim in [
        ("nvidia/Nemotron-SFT-SWE-v3", None, "nemotron_swe_v3", "nemotron", max(30, int(400 * mult))),
        ("nvidia/Nemotron-Terminal-Corpus", "skill_based_mixed", "terminal_ops", "deepseek", max(30, int(450 * mult))),
    ]:
        try:
            sha = _repo_sha(api, repo, shas)
            ds = load_dataset(repo, cfg, split="train", streaming=True)
            added = 0
            for i, r in enumerate(ds):
                if added >= n_lim or i >= n_lim * 8:
                    break
                if _is_forbidden_generator(r.get("model") or r.get("generator")):
                    continue
                raw_lic = r.get("license")
                # Require verified per-row license on multi-license repos (no silent fallback!)
                lic = normalize_spdx(raw_lic) if raw_lic else ("CC-BY-4.0" if "Terminal-Corpus" in repo else None)
                if not lic:
                    continue
                raw_m = r.get("messages") or r.get("conversations")
                msgs = _norm_messages_list(raw_m)
                if not msgs:
                    continue
                # Keep complete natural multi-turn trajectories intact (no blind 8K/28K mid-turn slicing!)
                if msgs[-1]["role"] != "assistant":
                    continue
                fmt = "multiturn" if count_logical_turns(msgs) >= 4 else "chat"
                blob = " ".join(str(m.get("content") or "")[:500] for m in msgs[:3]).lower()
                pl = "shell" if "terminal" in sub_dom else "python"
                for cand_pl, toks in [
                    ("rust", ("cargo ", ".rs", "rustc")),
                    ("java", ("maven", "gradle", ".java")),
                    ("go", ("go test", ".go", "golang")),
                    ("typescript", (".tsx", ".ts", "tsconfig")),
                    ("cpp", (".cpp", ".cc", ".hpp", "c++", "std::", "cmake", "g++")),
                ]:
                    if any(t in blob for t in toks):
                        pl = cand_pl
                        break
                repo_hint = r.get("repo") or r.get("repository")
                src_url = f"https://github.com/{repo_hint}" if repo_hint else None
                lg = str(repo_hint) if repo_hint else f"{sub_dom}:{r.get('uuid') or r.get('run_id') or i}"
                row = _make_row(
                    split="pool", source_tier="in_family", domain="code", sub_domain=sub_dom,
                    fmt=fmt, language="english", programming_language=pl, text=None, messages=msgs,
                    tools_json=None, context_files_json=None, source_dataset=repo,
                    source_revision=sha, source_url=src_url, license_spdx=lic,
                    synthetic_origin=str(r.get("model") or r.get("generator") or syn), lineage_group=lg,
                )
                if pool_acc.try_add(row):
                    added += 1
            print(f"  [POOL] {repo}: +{added}", flush=True)
        except Exception as e:
            print(f"  [POOL WARN] {repo}: {e}", flush=True)

    # nebius/SWE-rebench-V2 (polyglot Rust/Go/Java/TS/JS/C++/Py/Kotlin/PHP/Ruby real GitHub SWE issue/patch pairs!)
    try:
        sha = _repo_sha(api, "nebius/SWE-rebench-V2", shas)
        ds = load_dataset("nebius/SWE-rebench-V2", split="train", streaming=True)
        per_pl: Counter[str] = Counter()
        cap_pl = max(15, int(180 * mult))
        lang_norm = {
            "python": "python", "py": "python", "rust": "rust", "rs": "rust",
            "java": "java", "go": "go", "golang": "go",
            "typescript": "typescript", "ts": "typescript",
            "javascript": "javascript", "js": "javascript",
            "c++": "cpp", "cpp": "cpp", "c": "c",
            "c#": "csharp", "csharp": "csharp", "kotlin": "kotlin",
            "php": "php", "ruby": "ruby", "swift": "swift",
            "scala": "scala", "elixir": "elixir", "shell": "shell",
        }
        for i, r in enumerate(ds):
            if i >= int(60000 * mult):
                break
            lic = normalize_spdx(r.get("license"))
            pl = lang_norm.get(str(r.get("language") or "").lower().strip())
            if not lic or not pl or per_pl[pl] >= cap_pl:
                continue
            repo_slug = str(r.get("repo") or f"swerebench/{i}")
            prob = str(r.get("problem_statement") or "")
            patch = str(r.get("patch") or "")
            if len(prob) < 80 or len(patch) < 40:
                continue
            msgs = [
                {"role": "user", "content": f"Repository: `{repo_slug}` ({pl})\n\nIssue:\n{prob}"},
                {"role": "assistant", "content": f"Proposed fix patch:\n```diff\n{patch}\n```"},
            ]
            # 2-turn issue -> patch is `chat` (never fake `multiturn`, and NEVER put solution patch into context_files_json!)
            row = _make_row(
                split="pool", source_tier="in_family", domain="code", sub_domain="swe_rebench_v2_polyglot",
                fmt="chat", language="english", programming_language=pl, text=None, messages=msgs,
                tools_json=None, context_files_json=None,
                source_dataset="nebius/SWE-rebench-V2", source_revision=sha,
                source_url=f"https://github.com/{repo_slug}", license_spdx=lic,
                synthetic_origin="human", lineage_group=repo_slug,
            )
            if pool_acc.try_add(row):
                per_pl[pl] += 1
        print(f"  [POOL] nebius/SWE-rebench-V2: {dict(per_pl)}", flush=True)
    except Exception as e:
        print(f"  [POOL WARN] SWE-rebench-V2: {e}", flush=True)

    # 3d. STRUCTURED_TOOLS: Agent-Ark/Toucan-1.5M (Qwen3 + OSS ONLY!) + Nemotron-Post-Training-v1/tool_calling
    for cfg in ("Qwen3", "OSS"):
        n_lim = max(30, int(350 * mult))
        try:
            sha = _repo_sha(api, "Agent-Ark/Toucan-1.5M", shas)
            ds = load_dataset("Agent-Ark/Toucan-1.5M", cfg, split="train", streaming=True)
            added = 0
            for i, r in enumerate(ds):
                if added >= n_lim or i >= n_lim * 8:
                    break
                msgs = _norm_messages_list(r.get("messages"))
                if not msgs:
                    continue
                at = r.get("available_tools")
                if isinstance(at, str):
                    try:
                        at = json.loads(at)
                    except Exception:
                        at = None
                tj = json.dumps(at, ensure_ascii=False) if isinstance(at, list) and at else None
                fmt = "multiturn" if count_logical_turns(msgs) >= 4 else "chat"
                row = _make_row(
                    split="pool", source_tier="in_family", domain="structured_tools", sub_domain=f"toucan_{cfg.lower()}",
                    fmt=fmt, language="english", programming_language=None, text=None, messages=msgs,
                    tools_json=tj, context_files_json=None, source_dataset="Agent-Ark/Toucan-1.5M",
                    source_revision=sha, source_url=None, license_spdx="Apache-2.0",
                    synthetic_origin="qwen3" if cfg == "Qwen3" else "gpt_oss",
                    lineage_group=f"toucan:{cfg}:{r.get('uuid') or i}",
                )
                if pool_acc.try_add(row):
                    added += 1
            print(f"  [POOL] Toucan-1.5M/{cfg}: +{added}", flush=True)
        except Exception as e:
            print(f"  [POOL WARN] Toucan-1.5M/{cfg}: {e}", flush=True)

    try:
        sha = _repo_sha(api, "nvidia/Nemotron-Post-Training-Dataset-v1", shas)
        ds = load_dataset("nvidia/Nemotron-Post-Training-Dataset-v1", split="tool_calling", streaming=True)
        n_lim = max(30, int(350 * mult))
        added = 0
        for i, r in enumerate(ds):
            if added >= n_lim or i >= n_lim * 8:
                break
            if _is_forbidden_generator(r.get("generator")):
                continue
            lic = normalize_spdx(r.get("license"))
            if not lic:
                continue
            msgs = _norm_messages_list(r.get("messages"))
            if not msgs:
                continue
            meta_tc = r.get("metadata")
            if isinstance(meta_tc, str):
                try:
                    meta_tc = json.loads(meta_tc)
                except Exception:
                    meta_tc = {}
            raw_tools = meta_tc.get("tools") if isinstance(meta_tc, dict) else None
            if isinstance(raw_tools, str):
                try:
                    raw_tools = json.loads(raw_tools)
                except Exception:
                    raw_tools = None
            tj = json.dumps(raw_tools, ensure_ascii=False) if isinstance(raw_tools, list) and raw_tools and all(isinstance(x, dict) for x in raw_tools) else None
            fmt = "multiturn" if count_logical_turns(msgs) >= 4 else "chat"
            row = _make_row(
                split="pool", source_tier="in_family", domain="structured_tools", sub_domain="nemotron_tool_calling",
                fmt=fmt, language="english", programming_language=None, text=None, messages=msgs,
                tools_json=tj, context_files_json=None, source_dataset="nvidia/Nemotron-Post-Training-Dataset-v1",
                source_revision=sha, source_url=None, license_spdx=lic,
                synthetic_origin=str(r.get("generator") or "qwen3"), lineage_group=f"nemo_tc:{r.get('uuid') or i}",
            )
            if pool_acc.try_add(row):
                added += 1
        print(f"  [POOL] Nemotron-Post-Training-v1/tool_calling: +{added}", flush=True)
    except Exception as e:
        print(f"  [POOL WARN] Nemotron-Post-Training-v1/tool_calling: {e}", flush=True)

    # 3e. GENERAL_PROSE (clean-room permissive ONLY: PleIAs/common_corpus PD/CC0 multilingual +
    # common-pile pressbooks/doab/news + cosmopedia; dropped HPLT2 & dclm-edu!)
    try:
        import pyarrow.parquet as pq  # type: ignore

        sha = _repo_sha(api, "PleIAs/common_corpus", shas)
        cc_lang_map = dict(ISO_TO_LANG)
        cc_lang_map.update({
            "modern korean": "korean",
            "portugueuse": "portuguese",
        })
        cc_per_lang: Counter[str] = Counter()
        cc_cap_en = max(40, int(600 * mult))
        cc_cap_other = max(20, int(180 * mult))
        n_cc_shards = 1 if scale == "smoke" else (4 if scale == "standard" else 10)
        cc_excluded_cols = ("wikipedia", "wikidata", "stackexchange", "gutenberg", "pubmed", "usgpo", "libretexts", "caselaw")
        shard_fns = [f"common_corpus_1/subset_100_{s_idx}.parquet" for s_idx in range(1, n_cc_shards + 1)]
        target_cc_langs = tuple(sorted(set(cc_lang_map.values())))

        def _dl_cc(fn: str) -> Tuple[str, Optional[str]]:
            try:
                return fn, hf_hub_download("PleIAs/common_corpus", fn, repo_type="dataset")
            except Exception as exc:
                print(f"  [POOL WARN] common_corpus shard {fn}: {exc}", flush=True)
                return fn, None

        with ThreadPoolExecutor(max_workers=min(6, len(shard_fns))) as ex:
            cc_paths = list(ex.map(_dl_cc, shard_fns))

        for s_idx, (shard_fn, local_pq) in enumerate(cc_paths, start=1):
            if not local_pq:
                continue
            if all(cc_per_lang[l] >= (cc_cap_en if l == "english" else cc_cap_other) for l in target_cc_langs):
                break
            pf = pq.ParquetFile(local_pq)
            row_offset = 0
            for batch in pf.iter_batches(
                batch_size=2048,
                columns=["identifier", "collection", "license", "language", "language_type", "text"],
            ):
                if all(cc_per_lang[l] >= (cc_cap_en if l == "english" else cc_cap_other) for l in target_cc_langs):
                    break
                cols_d = batch.to_pydict()
                n_b = len(cols_d["text"])
                for j in range(n_b):
                    if cols_d["language_type"][j] != "Written":
                        continue
                    raw_lic = str(cols_d["license"][j] or "").strip()
                    if raw_lic not in ("Public Domain", "CC0"):
                        continue
                    col_l = str(cols_d["collection"][j] or "").lower()
                    if any(ex_c in col_l for ex_c in cc_excluded_cols):
                        continue
                    raw_lang = str(cols_d["language"][j] or "").strip().lower()
                    lang = cc_lang_map.get(raw_lang)
                    if not lang:
                        continue
                    cap = cc_cap_en if lang == "english" else cc_cap_other
                    if cc_per_lang[lang] >= cap:
                        continue
                    txt = str(cols_d["text"][j] or "")
                    if len(txt) < 500:
                        continue
                    spdx = "Public-Domain" if raw_lic == "Public Domain" else "CC0-1.0"
                    ident = str(cols_d["identifier"][j] or f"cc:{s_idx}:{row_offset + j}")
                    src_url = ident if ident.startswith(("http://", "https://")) else None
                    row = _make_row(
                        split="pool", source_tier="in_family", domain="general_prose",
                        sub_domain=f"common_corpus_{re.sub(r'[^a-z0-9]+', '_', col_l).strip('_')[:32] or 'written'}",
                        fmt="raw_text", language=lang, programming_language=None, text=txt, messages=None,
                        tools_json=None, context_files_json=None, source_dataset="PleIAs/common_corpus",
                        source_revision=sha, source_url=src_url, license_spdx=spdx,
                        synthetic_origin="human", lineage_group=f"common_corpus:{hashlib.sha256(ident.encode('utf-8')).hexdigest()[:16]}",
                    )
                    if pool_acc.try_add(row):
                        cc_per_lang[lang] += 1
                row_offset += n_b
        print(f"  [POOL] PleIAs/common_corpus (PD/CC0 multilingual): {dict(cc_per_lang)}", flush=True)
    except Exception as e:
        print(f"  [POOL WARN] PleIAs/common_corpus: {e}", flush=True)

    for repo, cfg, sub_dom, def_lic, syn, n_mult_base in [
        ("common-pile/news_filtered", None, "common_pile_news", None, "human", 450),
        ("common-pile/pressbooks_filtered", None, "common_pile_pressbooks", None, "human", 400),
        ("common-pile/doab_filtered", None, "common_pile_doab_books", None, "human", 600),
        ("HuggingFaceTB/cosmopedia", "web_samples_v2", "cosmopedia_web", "Apache-2.0", "mixtral", 450),
    ]:
        n_lim = max(30, int(n_mult_base * mult))
        try:
            sha = _repo_sha(api, repo, shas)
            if repo in ("common-pile/pressbooks_filtered", "common-pile/doab_filtered"):
                gz_files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".json.gz"))[:6]
                row_iter: Iterable[Dict[str, Any]] = (
                    rec for fn in gz_files for rec in _stream_gz_jsonl(repo, fn, max_lines=n_lim * 5)
                )
            else:
                row_iter = load_dataset(repo, cfg, split="train", streaming=True)
            added = 0
            lang_hist: Counter[str] = Counter()
            for i, r in enumerate(row_iter):
                if added >= n_lim or i >= n_lim * 15:
                    break
                raw_meta = r.get("metadata")
                if isinstance(raw_meta, str):
                    try:
                        meta = json.loads(raw_meta)
                    except Exception:
                        meta = {}
                elif isinstance(raw_meta, dict):
                    meta = raw_meta
                else:
                    meta = {}
                lic = normalize_spdx(meta.get("license") or def_lic)
                if not lic:
                    continue
                txt = str(r.get("text") or "")
                if len(txt) < 500:
                    continue
                raw_lang = str(meta.get("language") or meta.get("lang") or r.get("language") or "en").lower().strip()
                lang = ISO_TO_LANG.get(raw_lang[:3], ISO_TO_LANG.get(raw_lang[:2], "english"))
                url = meta.get("url") or r.get("url")
                row = _make_row(
                    split="pool", source_tier="in_family", domain="general_prose", sub_domain=sub_dom,
                    fmt="raw_text", language=lang, programming_language=None, text=txt, messages=None,
                    tools_json=None, context_files_json=None, source_dataset=repo,
                    source_revision=sha, source_url=url, license_spdx=lic,
                    synthetic_origin=syn, lineage_group=_reg_domain(url) or f"{sub_dom}:{r.get('id') or i}",
                )
                if pool_acc.try_add(row):
                    added += 1
                    lang_hist[lang] += 1
            print(f"  [POOL] {repo}: +{added} langs={dict(lang_hist.most_common(8))}", flush=True)
        except Exception as e:
            print(f"  [POOL WARN] {repo}: {e}", flush=True)

    # 3f. MATH: OVHaiLLM/Math-Enrich-Multilingual (15/16 langs, judge_overall_keep==True!) + OpenMathReasoning + OpenThoughts3 + arXiv
    me_sha = _repo_sha(api, "OVHaiLLM/Math-Enrich-Multilingual", shas)
    me_counts: Dict[str, int] = {}
    for lang, cfg in MATH_ENRICH_CONFIG_BY_LANG.items():
        n_lim = max(15, int((200 if lang == "english" else 80) * mult))
        added = 0
        try:
            ds = load_dataset("OVHaiLLM/Math-Enrich-Multilingual", cfg, split="train", streaming=True)
            for i, r in enumerate(ds):
                if added >= n_lim or i >= n_lim * 8:
                    break
                if not r.get("judge_overall_keep"):
                    continue
                prob, sol = str(r.get("rewritten_problem") or ""), str(r.get("rewritten_solution") or "")
                if len(prob) < 30 or len(sol) < 40:
                    continue
                fmt = "raw_text" if (added % 3 == 0) else "chat"
                row = _make_row(
                    split="pool", source_tier="in_family", domain="math", sub_domain="z3_multilingual_math",
                    fmt=fmt, language=lang, programming_language=None,
                    text=f"{prob}\n\n{sol}" if fmt == "raw_text" else None,
                    messages=[{"role": "user", "content": prob}, {"role": "assistant", "content": sol}] if fmt == "chat" else None,
                    tools_json=None, context_files_json=None, source_dataset="OVHaiLLM/Math-Enrich-Multilingual",
                    source_revision=me_sha, source_url=None, license_spdx="Apache-2.0",
                    synthetic_origin="gemma4", lineage_group=f"mathenrich:{lang}:{r.get('id') or i}",
                )
                if pool_acc.try_add(row):
                    added += 1
        except Exception as e:
            print(f"  [POOL WARN] Math-Enrich/{cfg}: {str(e).splitlines()[0][:80]}", flush=True)
        me_counts[lang] = added
    print(f"  [POOL] Math-Enrich-Multilingual (15/16 langs): {me_counts}", flush=True)

    # OpenMathReasoning (cot) + OpenThoughts3 (math & science) + OpenScienceReasoning-2 + Nemotron-Science-v1 + arxiv_papers_filtered
    try:
        sha = _repo_sha(api, "nvidia/OpenMathReasoning", shas)
        ds = load_dataset("nvidia/OpenMathReasoning", split="cot", streaming=True)
        n_lim = max(30, int(350 * mult))
        added = 0
        for i, r in enumerate(ds):
            if added >= n_lim or i >= n_lim * 8:
                break
            prob, sol = str(r.get("problem") or ""), str(r.get("generated_solution") or "")
            if len(prob) < 30 or len(sol) < 80:
                continue
            row = _make_row(
                split="pool", source_tier="in_family", domain="math", sub_domain="open_math_reasoning",
                fmt="chat", language="english", programming_language=None, text=None,
                messages=[{"role": "user", "content": prob}, {"role": "assistant", "content": sol}],
                tools_json=None, context_files_json=None, source_dataset="nvidia/OpenMathReasoning",
                source_revision=sha, source_url=None, license_spdx="CC-BY-4.0",
                synthetic_origin=str(r.get("generation_model") or "deepseek"), lineage_group=f"omr:{i}",
            )
            if pool_acc.try_add(row):
                added += 1
        print(f"  [POOL] OpenMathReasoning: +{added}", flush=True)
    except Exception as e:
        print(f"  [POOL WARN] OpenMathReasoning: {e}", flush=True)

    try:
        sha = _repo_sha(api, "nvidia/OpenScienceReasoning-2", shas)
        ds = load_dataset("nvidia/OpenScienceReasoning-2", split="train", streaming=True)
        n_lim = max(30, int(350 * mult))
        added = 0
        for i, r in enumerate(ds):
            if added >= n_lim or i >= n_lim * 8:
                break
            inp_s, out_s = str(r.get("input") or ""), str(r.get("output") or "")
            if len(inp_s) < 30 or len(out_s) < 80:
                continue
            row = _make_row(
                split="pool", source_tier="in_family", domain="science", sub_domain="open_science_reasoning2",
                fmt="chat", language="english", programming_language=None, text=None,
                messages=[{"role": "user", "content": inp_s}, {"role": "assistant", "content": out_s}],
                tools_json=None, context_files_json=None, source_dataset="nvidia/OpenScienceReasoning-2",
                source_revision=sha, source_url=None, license_spdx="CC-BY-4.0",
                synthetic_origin="deepseek", lineage_group=f"osr2:{i}",
            )
            if pool_acc.try_add(row):
                added += 1
        print(f"  [POOL] OpenScienceReasoning-2: +{added}", flush=True)
    except Exception as e:
        print(f"  [POOL WARN] OpenScienceReasoning-2: {e}", flush=True)

    try:
        sha = _repo_sha(api, "common-pile/arxiv_papers_filtered", shas)
        ds = load_dataset("common-pile/arxiv_papers_filtered", split="train", streaming=True)
        got_m = got_s = 0
        lim_m, lim_s = max(25, int(200 * mult)), max(30, int(300 * mult))
        for i, r in enumerate(ds):
            if got_m >= lim_m and got_s >= lim_s:
                break
            if i >= (lim_m + lim_s) * 15:
                break
            meta = r.get("metadata") or {}
            lic = normalize_spdx(meta.get("license"))
            if not lic:
                continue
            txt = str(r.get("text") or "")
            if len(txt) < 800:
                continue
            is_math = "theorem" in txt[:2000].lower() or "lemma" in txt[:2000].lower()
            if is_math and got_m < lim_m:
                dom, sub = "math", "arxiv_math"
            elif got_s < lim_s:
                dom, sub = "science", "arxiv_science"
            else:
                continue
            row = _make_row(
                split="pool", source_tier="in_family", domain=dom, sub_domain=sub,
                fmt="raw_text", language="english", programming_language=None, text=txt, messages=None,
                tools_json=None, context_files_json=None, source_dataset="common-pile/arxiv_papers_filtered",
                source_revision=sha, source_url=meta.get("url"), license_spdx=lic,
                synthetic_origin="human", lineage_group=f"arxiv:{r.get('id') or i}",
            )
            if pool_acc.try_add(row):
                if dom == "math":
                    got_m += 1
                else:
                    got_s += 1
        print(f"  [POOL] arxiv_papers_filtered: math={got_m} science={got_s}", flush=True)
    except Exception as e:
        print(f"  [POOL WARN] arxiv_papers_filtered: {e}", flush=True)

    # 3g. LEGAL: Nemotron-Pretraining-Legal-v1 (clean configs) + caselaw_access_project_filtered
    for cfg_name in ("Nemotron-Pretraining-Legal-eCFR", "Nemotron-Pretraining-Legal-California-Code-Of-Regulations"):
        n_lim = max(20, int(180 * mult))
        try:
            sha = _repo_sha(api, "nvidia/Nemotron-Pretraining-Legal-v1", shas)
            ds = load_dataset("nvidia/Nemotron-Pretraining-Legal-v1", cfg_name, split="train", streaming=True)
            added = 0
            for i, r in enumerate(ds):
                if added >= n_lim or i >= n_lim * 8:
                    break
                lic = normalize_spdx(r.get("license"))
                if not lic:
                    continue
                txt = str(r.get("text") or "")
                if len(txt) < 500:
                    continue
                row = _make_row(
                    split="pool", source_tier="in_family", domain="legal", sub_domain=cfg_name.lower(),
                    fmt="raw_text", language="english", programming_language=None, text=txt, messages=None,
                    tools_json=None, context_files_json=None, source_dataset="nvidia/Nemotron-Pretraining-Legal-v1",
                    source_revision=sha, source_url=None, license_spdx=lic,
                    synthetic_origin="human", lineage_group=f"nemolegal:{cfg_name}:{r.get('uuid') or i}",
                )
                if pool_acc.try_add(row):
                    added += 1
            print(f"  [POOL] {cfg_name}: +{added}", flush=True)
        except Exception as e:
            print(f"  [POOL WARN] {cfg_name}: {e}", flush=True)

    try:
        sha = _repo_sha(api, "common-pile/caselaw_access_project_filtered", shas)
        ds = load_dataset("common-pile/caselaw_access_project_filtered", split="train", streaming=True)
        n_lim = max(25, int(200 * mult))
        added = 0
        for i, r in enumerate(ds):
            if added >= n_lim or i >= n_lim * 10:
                break
            meta = r.get("metadata") or {}
            lic = normalize_spdx(meta.get("license"))
            if not lic:
                continue
            txt = str(r.get("text") or "")
            if len(txt) < 500:
                continue
            row = _make_row(
                split="pool", source_tier="in_family", domain="legal", sub_domain="us_caselaw",
                fmt="raw_text", language="english", programming_language=None, text=txt, messages=None,
                tools_json=None, context_files_json=None, source_dataset="common-pile/caselaw_access_project_filtered",
                source_revision=sha, source_url=meta.get("url"), license_spdx=lic,
                synthetic_origin="human", lineage_group=f"caselaw:{r.get('id') or i}",
            )
            if pool_acc.try_add(row):
                added += 1
        print(f"  [POOL] caselaw_access_project_filtered: +{added}", flush=True)
    except Exception as e:
        print(f"  [POOL WARN] caselaw: {e}", flush=True)

    # 3h. TECH_DOCS chat + GROUNDED_CHAT (aya_collection 16 langs + HelpSteer2 + github_archive_filtered)
    try:
        sha = _repo_sha(api, "CohereLabs/aya_collection", shas)
        ds = load_dataset("CohereLabs/aya_collection", "aya_dataset", split="train", streaming=True)
        aya_per_lang: Counter[str] = Counter()
        cap_aya = max(15, int(120 * mult))
        for i, r in enumerate(ds):
            if i >= int(120000 * mult):
                break
            lang = ISO_TO_LANG.get(str(r.get("language") or "").lower().strip())
            if not lang or aya_per_lang[lang] >= cap_aya:
                continue
            inp_s, tgt_s = str(r.get("inputs") or ""), str(r.get("targets") or "")
            if len(inp_s) < 20 or len(tgt_s) < 30:
                continue
            row = _make_row(
                split="pool", source_tier="in_family", domain="grounded_chat", sub_domain="aya_human_chat",
                fmt="chat", language=lang, programming_language=None, text=None,
                messages=[{"role": "user", "content": inp_s}, {"role": "assistant", "content": tgt_s}],
                tools_json=None, context_files_json=None, source_dataset="CohereLabs/aya_collection",
                source_revision=sha, source_url=None, license_spdx="Apache-2.0",
                synthetic_origin="human", lineage_group=f"aya:{lang}:{r.get('id') or i}",
            )
            if pool_acc.try_add(row):
                aya_per_lang[lang] += 1
        print(f"  [POOL] aya_collection: {dict(aya_per_lang)}", flush=True)
    except Exception as e:
        print(f"  [POOL WARN] aya_collection: {e}", flush=True)

    try:
        sha = _repo_sha(api, "nvidia/HelpSteer2", shas)
        ds = load_dataset("nvidia/HelpSteer2", split="train", streaming=True)
        n_lim = max(40, int(1200 * mult))
        added = 0
        for i, r in enumerate(ds):
            if added >= n_lim or i >= n_lim * 10:
                break
            # Quality filter HelpSteer2 (it is an RLHF preference dataset containing low-quality negative responses!)
            if (r.get("helpfulness") or 0) < 3 or (r.get("correctness") or 0) < 3:
                continue
            p_s, r_s = str(r.get("prompt") or ""), str(r.get("response") or "")
            if len(p_s) < 20 or len(r_s) < 40:
                continue
            is_doc = any(k in p_s.lower() for k in ("api", "documentation", "linux", "docker", "http", "sql", "compiler", "server", "database", "network", "protocol", "kubernetes", "git", "kernel", "posix"))
            dom = "tech_docs" if is_doc else "grounded_chat"
            p_hash = hashlib.sha256(p_s.strip().lower().encode("utf-8")).hexdigest()[:16]
            row = _make_row(
                split="pool", source_tier="in_family", domain=dom, sub_domain="helpsteer2_chat",
                fmt="chat", language="english", programming_language=None, text=None,
                messages=[{"role": "user", "content": p_s}, {"role": "assistant", "content": r_s}],
                tools_json=None, context_files_json=None, source_dataset="nvidia/HelpSteer2",
                source_revision=sha, source_url=None, license_spdx="CC-BY-4.0",
                synthetic_origin="synthetic_nvidia", lineage_group=f"helpsteer2:{p_hash}",
            )
            if pool_acc.try_add(row):
                added += 1
        print(f"  [POOL] HelpSteer2: +{added}", flush=True)
    except Exception as e:
        print(f"  [POOL WARN] HelpSteer2: {e}", flush=True)

    # nvidia/HelpSteer3 (CC-BY-4.0, human-preferred authentic multi-turn across grounded_chat, multilingual, polyglot code, stem!)
    try:
        sha = _repo_sha(api, "nvidia/HelpSteer3", shas)
        ds = load_dataset("nvidia/HelpSteer3", "preference", split="train", streaming=True)
        hs3_caps = {
            "grounded_chat:multiturn:english": max(40, int(650 * mult)),
            "grounded_chat:chat:english": max(25, int(250 * mult)),
            "grounded_chat:multiturn:multi": max(40, int(600 * mult)),
            "grounded_chat:chat:multi": max(25, int(250 * mult)),
            "code:multiturn": max(60, int(1200 * mult)),
            "science:chat": max(20, int(200 * mult)),
        }
        hs3_got: Counter[str] = Counter()
        hs3_code_pl: Counter[str] = Counter()
        hs3_multi_lang: Counter[str] = Counter()
        hs3_pl_cap = max(12, int(120 * mult))
        hs3_ml_cap = max(10, int(80 * mult))
        hs3_pl_map = {
            "python": "python", "rust": "rust", "java": "java", "c++": "cpp", "c": "c",
            "go": "go", "typescript": "typescript", "javascript_html_css": "javascript",
            "javascript": "javascript", "c#": "csharp", "sql": "sql", "php": "php",
            "bash": "shell", "shell": "shell", "powershell": "shell", "kotlin": "kotlin",
            "swift": "swift", "ruby": "ruby", "scala": "scala", "r": "r", "lua": "lua",
        }
        for i, r in enumerate(ds):
            if all(hs3_got[k] >= v for k, v in hs3_caps.items()):
                break
            pref = r.get("overall_preference")
            if pref is None or pref == 0:
                continue
            win_resp = str(r.get("response1") or "") if pref < 0 else str(r.get("response2") or "")
            if len(win_resp.strip()) < 40:
                continue
            ctx = r.get("context") or []
            if not isinstance(ctx, list) or not ctx:
                continue
            raw_msgs = list(ctx) + [{"role": "assistant", "content": win_resp}]
            msgs = _norm_messages_list(raw_msgs)
            if not msgs or msgs[-1]["role"] != "assistant":
                continue
            n_t = count_logical_turns(msgs)
            fmt = "multiturn" if n_t >= 4 else "chat"
            hs_dom = str(r.get("domain") or "").lower().strip()
            hs_lang = str(r.get("language") or "").lower().strip()

            dom = ""
            lang_out: Optional[str] = None
            pl_out: Optional[str] = None
            cap_key = ""
            if hs_dom == "general":
                dom, lang_out = "grounded_chat", "english"
                cap_key = f"grounded_chat:{fmt}:english"
            elif hs_dom == "multilingual":
                mapped_l = ISO_TO_LANG.get(hs_lang)
                if not mapped_l or hs3_multi_lang[mapped_l] >= hs3_ml_cap:
                    continue
                dom, lang_out = "grounded_chat", mapped_l
                cap_key = f"grounded_chat:{fmt}:multi"
            elif hs_dom == "code" and fmt == "multiturn":
                mapped_pl = hs3_pl_map.get(hs_lang)
                if not mapped_pl or hs3_code_pl[mapped_pl] >= hs3_pl_cap:
                    continue
                dom, lang_out, pl_out = "code", "english", mapped_pl
                cap_key = "code:multiturn"
            elif hs_dom == "stem":
                dom, lang_out, fmt = "science", "english", "chat"
                cap_key = "science:chat"
            else:
                continue

            if hs3_got[cap_key] >= hs3_caps[cap_key]:
                continue
            p_hash = hashlib.sha256(str(msgs[0].get("content") or "").strip().lower().encode("utf-8")).hexdigest()[:16]
            row = _make_row(
                split="pool", source_tier="in_family", domain=dom, sub_domain=f"helpsteer3_{hs_dom}",
                fmt=fmt, language=lang_out, programming_language=pl_out, text=None, messages=msgs,
                tools_json=None, context_files_json=None, source_dataset="nvidia/HelpSteer3",
                source_revision=sha, source_url=None, license_spdx="CC-BY-4.0",
                synthetic_origin="synthetic_nvidia", lineage_group=f"helpsteer3:{p_hash}",
            )
            if pool_acc.try_add(row):
                hs3_got[cap_key] += 1
                if pl_out:
                    hs3_code_pl[pl_out] += 1
                if hs_dom == "multilingual" and lang_out:
                    hs3_multi_lang[lang_out] += 1
        print(f"  [POOL] HelpSteer3: buckets={dict(hs3_got)} code_pl={dict(hs3_code_pl.most_common(10))} multi_lang={dict(hs3_multi_lang.most_common(10))}", flush=True)
    except Exception as e:
        print(f"  [POOL WARN] HelpSteer3: {e}", flush=True)

    # github_archive_filtered -> authentic tech_docs raw_text (never fabricate fake multiturn by splitting prose on \n\n!)
    try:
        sha = _repo_sha(api, "common-pile/github_archive_filtered", shas)
        ds = load_dataset("common-pile/github_archive_filtered", split="train", streaming=True)
        got_td = 0
        lim_td = max(40, int(600 * mult))
        for i, r in enumerate(ds):
            if got_td >= lim_td or i >= lim_td * 12:
                break
            meta = r.get("metadata") or {}
            lic = normalize_spdx(meta.get("license"))
            if not lic:
                continue
            txt = str(r.get("text") or "")
            repo = str(meta.get("repo") or f"gharchive:{i}")
            if len(txt) < 500:
                continue
            row = _make_row(
                split="pool", source_tier="in_family", domain="tech_docs", sub_domain="github_tech_discussions",
                fmt="raw_text", language="english", programming_language=None, text=txt, messages=None,
                tools_json=None, context_files_json=None, source_dataset="common-pile/github_archive_filtered",
                source_revision=sha, source_url=meta.get("url"), license_spdx=lic,
                synthetic_origin="human", lineage_group=repo,
            )
            if pool_acc.try_add(row):
                got_td += 1
        print(f"  [POOL] github_archive_filtered: tech_docs={got_td}", flush=True)
    except Exception as e:
        print(f"  [POOL WARN] github_archive_filtered: {e}", flush=True)

    # coastalcph/multi_eurlex -> multilingual EU legal (en/de/fr/es/it/pt/pl/nl, CC-BY-4.0!)
    try:
        sha = _repo_sha(api, "coastalcph/multi_eurlex", shas)
        tar_p = hf_hub_download("coastalcph/multi_eurlex", "data/multi_eurlex.tar.gz", repo_type="dataset")
        eu_iso_map = {"en": "english", "de": "german", "fr": "french", "es": "spanish", "it": "italian", "pt": "portuguese", "pl": "polish", "nl": "dutch"}
        eu_counts: Counter[str] = Counter()
        cap_eu = max(25, int(180 * mult))
        with tarfile.open(tar_p, "r|gz") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".jsonl"):
                    continue
                if all(eu_counts[l] >= cap_eu for l in eu_iso_map.values()):
                    break
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                for line_idx, raw_line in enumerate(fobj):
                    if all(eu_counts[l] >= cap_eu for l in eu_iso_map.values()):
                        break
                    if line_idx >= cap_eu * 25:
                        break
                    try:
                        doc = json.loads(raw_line.decode("utf-8", errors="ignore"))
                    except Exception:
                        continue
                    celex = str(doc.get("celex_id") or f"{Path(member.name).stem}_{line_idx}")
                    text_map = doc.get("text") if isinstance(doc.get("text"), dict) else {}
                    for iso, lang in eu_iso_map.items():
                        if eu_counts[lang] >= cap_eu:
                            continue
                        t_val = str(text_map.get(iso) or "")
                        if len(t_val) < 500:
                            continue
                        row = _make_row(
                            split="pool", source_tier="in_family", domain="legal", sub_domain="eu_eurlex",
                            fmt="raw_text", language=lang, programming_language=None, text=t_val, messages=None,
                            tools_json=None, context_files_json=None, source_dataset="coastalcph/multi_eurlex",
                            source_revision=sha, source_url=None, license_spdx="CC-BY-4.0",
                            synthetic_origin="human", lineage_group=f"eurlex:{celex}:{iso}",
                        )
                        if pool_acc.try_add(row):
                            eu_counts[lang] += 1
                if all(eu_counts[l] >= cap_eu for l in eu_iso_map.values()):
                    break
        print(f"  [POOL] coastalcph/multi_eurlex (8 EU langs): {dict(eu_counts)}", flush=True)
    except Exception as e:
        print(f"  [POOL WARN] multi_eurlex: {e}", flush=True)

    # ------------------------------------------------------------------
    # [4/4] Independent Verification, Selective Parquet Partitioning & Packaging
    # ------------------------------------------------------------------
    print(f"=== [4/4] Verifying & packaging {len(pool_acc.rows)} pool + {len(eval_acc.rows)} eval rows ===", flush=True)
    pool_acc.clear_lsh_index()
    eval_acc.clear_lsh_index()
    manifest = write_pantry_bundle(
        out_dir,
        pool_acc.rows,
        eval_acc.rows,
        decontam,
        default_calib_tokens="4M" if scale in ("standard", "large") else "500K",
        on_shortfall="cap_and_redistribute",
        extra_manifest={
            "scale": scale,
            "build_s": round(time.perf_counter() - t0, 1),
            "pool_dropped_counts": dict(pool_acc.dropped),
            "eval_dropped_counts": dict(eval_acc.dropped),
        },
        pool_sigs=pool_acc.sigs,
        eval_sigs=eval_acc.sigs,
    )
    print(
        f"=== COMPLETE in {manifest['build_s']}s: pool={manifest['pool_rows']} rows "
        f"({manifest['pool_est_tokens']:,} tok), eval={manifest['eval_rows']} rows, "
        f"shards={len(manifest['shards'])} -> {out_dir} ===",
        flush=True,
    )
    return manifest


def _load_existing_pantry_bundle(src_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load all existing verified pool Parquet + eval JSONL rows from a completed pantry directory."""
    import pyarrow.parquet as pq  # type: ignore

    eval_rows: List[Dict[str, Any]] = []
    for ef in sorted(src_dir.glob("eval_*.jsonl")):
        with ef.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    eval_rows.append(json.loads(line))
    pool_rows: List[Dict[str, Any]] = []
    for pf in sorted((src_dir / "pool").rglob("*.parquet")):
        tbl = pq.read_table(pf)
        for rec in tbl.to_pylist():
            if isinstance(rec.get("messages"), str):
                try:
                    rec["messages"] = json.loads(rec["messages"])
                except Exception:
                    pass
            pool_rows.append(rec)
    return pool_rows, eval_rows


def _stream_nemotron_terminal_candidates(api: HfApi, shas: Dict[str, str], mult: float) -> List[Dict[str, Any]]:
    """Freshly stream `nvidia/Nemotron-Terminal-Corpus` (skill_based_mixed) with fixed harness-safe handling."""
    repo = "nvidia/Nemotron-Terminal-Corpus"
    sha = _repo_sha(api, repo, shas)
    n_lim = max(30, int(450 * mult))
    ds = load_dataset(repo, "skill_based_mixed", split="train", streaming=True)
    out: List[Dict[str, Any]] = []
    for i, r in enumerate(ds):
        if len(out) >= int(n_lim * 1.4) or i >= n_lim * 8:
            break
        if _is_forbidden_generator(r.get("model") or r.get("generator")):
            continue
        raw_lic = r.get("license")
        lic = normalize_spdx(raw_lic) if raw_lic else "CC-BY-4.0"
        if not lic:
            continue
        raw_m = r.get("messages") or r.get("conversations")
        msgs = _norm_messages_list(raw_m)
        if not msgs or msgs[-1]["role"] != "assistant":
            continue
        fmt = "multiturn" if count_logical_turns(msgs) >= 4 else "chat"
        blob = " ".join(str(m.get("content") or "")[:500] for m in msgs[:3]).lower()
        pl = "shell"
        for cand_pl, toks in [
            ("rust", ("cargo ", ".rs", "rustc")),
            ("java", ("maven", "gradle", ".java")),
            ("go", ("go test", ".go", "golang")),
            ("typescript", (".tsx", ".ts", "tsconfig")),
            ("cpp", (".cpp", ".cc", ".hpp", "c++", "std::", "cmake", "g++")),
        ]:
            if any(t in blob for t in toks):
                pl = cand_pl
                break
        repo_hint = r.get("repo") or r.get("repository")
        src_url = f"https://github.com/{repo_hint}" if repo_hint else None
        lg = str(repo_hint) if repo_hint else f"terminal_ops:{r.get('uuid') or r.get('run_id') or i}"
        row = _make_row(
            split="pool", source_tier="in_family", domain="code", sub_domain="terminal_ops",
            fmt=fmt, language="english", programming_language=pl, text=None, messages=msgs,
            tools_json=None, context_files_json=None, source_dataset=repo,
            source_revision=sha, source_url=src_url, license_spdx=lic,
            synthetic_origin=str(r.get("model") or r.get("generator") or "deepseek"), lineage_group=lg,
        )
        if row is not None:
            out.append(row)
    return out


def patch_v12_pantry_sources(
    src_dir: Path,
    out_dir: Path,
    *,
    scale: str = "large",
    refresh: Sequence[str] = ("nvidia/Nemotron-Terminal-Corpus",),
    workers: int = 12,
) -> Dict[str, Any]:
    """Resume/patch a completed pantry without reprocessing healthy upstreams, using parallel MinHash across CPU cores."""
    t0 = time.perf_counter()
    assert_roster_disjointness()
    mult = {"smoke": 0.12, "standard": 1.0, "large": 7.0}[scale]
    refresh_set = {s.strip() for s in refresh if s.strip()}

    print(f"=== [PATCH 1/4] Loading existing verified rows from {src_dir} (workers={workers}) ===", flush=True)
    pool_existing, eval_existing = _load_existing_pantry_bundle(src_dir)
    kept_pool = [r for r in pool_existing if str(r.get("source_dataset")) not in refresh_set]
    print(f"  Loaded eval={len(eval_existing)}, kept_pool={len(kept_pool)} (dropped {len(pool_existing) - len(kept_pool)} for refresh={sorted(refresh_set)})", flush=True)

    decontam = DecontamIndex()
    print("=== [PATCH 2/4] Seeding benchmark decontam_index in parallel (8 threads) ===", flush=True)
    bench_counts = seed_benchmark_decontam(decontam)
    print(f"  Benchmark hashes seeded: {bench_counts}", flush=True)

    print(f"=== [PATCH 3/4] Parallel MinHash ({workers} workers) + fresh ingestion for {sorted(refresh_set)} ===", flush=True)
    eval_sigs = compute_sigs_parallel(eval_existing, workers=workers)
    eval_acc = PantryAccumulator(decontam, is_eval=True)
    for row, sig in zip(eval_existing, eval_sigs):
        eval_acc.try_add(row, precomputed_sig=sig)
    eval_acc.register_all_into_decontam()
    print(f"  Re-verified eval rows: {len(eval_acc.rows)} (registered into decontam_index)", flush=True)

    fresh_rows: List[Dict[str, Any]] = []
    api = HfApi()
    shas: Dict[str, str] = {}
    if "nvidia/Nemotron-Terminal-Corpus" in refresh_set:
        t_rows = _stream_nemotron_terminal_candidates(api, shas, mult)
        print(f"  Freshly streamed nvidia/Nemotron-Terminal-Corpus candidates: {len(t_rows)}", flush=True)
        fresh_rows.extend(t_rows)

    all_pool_cands = kept_pool + fresh_rows
    pool_sigs = compute_sigs_parallel(all_pool_cands, workers=workers)
    pool_acc = PantryAccumulator(decontam, is_eval=False)
    n_term_lim = max(30, int(450 * mult))
    n_term_added = 0
    for row, sig in zip(all_pool_cands, pool_sigs):
        if str(row.get("source_dataset")) == "nvidia/Nemotron-Terminal-Corpus":
            if n_term_added >= n_term_lim:
                continue
            if pool_acc.try_add(row, precomputed_sig=sig):
                n_term_added += 1
        else:
            pool_acc.try_add(row, precomputed_sig=sig)
    print(f"  Final verified pool={len(pool_acc.rows)} (Nemotron-Terminal-Corpus=+{n_term_added}), dropped={dict(pool_acc.dropped)}", flush=True)

    print(f"=== [PATCH 4/4] Packaging clean pantry -> {out_dir} ===", flush=True)
    pool_acc.clear_lsh_index()
    eval_acc.clear_lsh_index()
    manifest = write_pantry_bundle(
        out_dir,
        pool_acc.rows,
        eval_acc.rows,
        decontam,
        default_calib_tokens="4M" if scale in ("standard", "large") else "500K",
        on_shortfall="cap_and_redistribute",
        extra_manifest={
            "scale": scale,
            "build_s": round(time.perf_counter() - t0, 1),
            "patched_from": str(src_dir),
            "refreshed_sources": sorted(refresh_set),
            "pool_dropped_counts": dict(pool_acc.dropped),
            "eval_dropped_counts": dict(eval_acc.dropped),
        },
        pool_sigs=pool_acc.sigs,
        eval_sigs=eval_acc.sigs,
    )
    print(
        f"=== PATCH COMPLETE in {manifest['build_s']}s: pool={manifest['pool_rows']} rows "
        f"({manifest['pool_est_tokens']:,} tok), eval={manifest['eval_rows']} rows, "
        f"shards={len(manifest['shards'])} -> {out_dir} ===",
        flush=True,
    )
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Live HF multi-source pantry builder for EidoCal-PTQ v1.2.0")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--scale", choices=["smoke", "standard", "large"], default="standard")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--patch-from-dir", type=Path, default=None, help="Reuse verified rows from an existing pantry dir and only refresh broken sources")
    ap.add_argument("--refresh", default="nvidia/Nemotron-Terminal-Corpus", help="Comma-separated source_dataset names to refresh when --patch-from-dir is set")
    args = ap.parse_args(argv)
    if args.patch_from_dir is not None:
        refresh_list = [x.strip() for x in args.refresh.split(",") if x.strip()]
        patch_v12_pantry_sources(args.patch_from_dir, args.out_dir, scale=args.scale, refresh=refresh_list, workers=args.workers)
    else:
        build_live_v12_pantry(args.out_dir, scale=args.scale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
