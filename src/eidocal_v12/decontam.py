# SPDX-License-Identifier: Apache-2.0
"""Hash-only multi-channel decontamination index (`decontam_index.bin`) for EidoCal-PTQ v1.2.0.

Zero raw benchmark strings are stored in `decontam_index.bin` — only 64-bit hashes,
repository hashes, and 128-permutation MinHash signatures. Covers:
  1. Spaced scripts: NFKC + lowercase + LaTeX macro norm -> 8-gram word 64-bit hashes
  2. Non-spaced / CJK scripts (zh, ja, ko): NFKC + punct/space strip -> 16-char n-gram hashes
  3. Code: identifier/whitespace-normalized 12-gram token hashes + SWE-bench/Multi-SWE-bench repo blocklist
  4. Near-duplicate guard: 128-perm MinHash LSH (Jaccard >= 0.70) + lineage_group & web-domain hashes
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import unicodedata
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

# Default SWE-bench Verified/Lite/Multilingual + Multi-SWE-bench + PR-Review-Bench repo blocklist
DEFAULT_BLOCKED_REPOS: Tuple[str, ...] = (
    # SWE-bench core 12 Python repos
    "astropy/astropy",
    "django/django",
    "matplotlib/matplotlib",
    "mwaskom/seaborn",
    "pallets/flask",
    "psf/requests",
    "pydata/xarray",
    "pylint-dev/pylint",
    "pytest-dev/pytest",
    "scikit-learn/scikit-learn",
    "sphinx-doc/sphinx",
    "sympy/sympy",
    # Major Multi-SWE-bench / SWE-bench Multilingual repos
    "clap-rs/clap",
    "tokio-rs/tokio",
    "serde-rs/serde",
    "burntsushi/ripgrep",
    "sharkdp/bat",
    "sharkdp/fd",
    "nushell/nushell",
    "caddyserver/caddy",
    "cli/cli",
    "gin-gonic/gin",
    "gohugoio/hugo",
    "prometheus/prometheus",
    "hashicorp/terraform",
    "facebook/react",
    "vuejs/core",
    "microsoft/typescript",
    "babel/babel",
    "axios/axios",
    "prettier/prettier",
    "eslint/eslint",
    "spring-projects/spring-boot",
    "google/gson",
    "google/guava",
    "apache/commons-lang",
    "apache/dubbo",
    "fasterxml/jackson-databind",
    "nlohmann/json",
    "fmtlib/fmt",
    "catchorg/catch2",
    "redis/redis",
    "jq-org/jq",
    "jqlang/jq",
)

# Boilerplate 8-gram allowlist (standard license / legal / typing phrases that should not false-positive)
DEFAULT_BOILERPLATE_PHRASES: Tuple[str, ...] = (
    "permission is hereby granted free of charge to any",
    "the software is provided as is without warranty of",
    "licensed under the apache license version 2 0 the",
    "redistribution and use in source and binary forms with",
    "you may obtain a copy of the license at",
    "unless required by applicable law or agreed to in",
)

_LATEX_REPLACEMENTS: Tuple[Tuple[str, str], ...] = (
    (r"\dfrac", r"\frac"),
    (r"\tfrac", r"\frac"),
    (r"\left", ""),
    (r"\right", ""),
    (r"\,", " "),
    (r"\;", " "),
    (r"\!", ""),
)

_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_RANGE_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_PUNCT_WS_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_CODE_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|==|!=|<=|>=|->|=>|::|&&|\|\||[^\s]")
_CODE_KEYWORDS = frozenset({
    "def", "class", "return", "if", "elif", "else", "for", "while", "try", "except", "finally",
    "import", "from", "as", "with", "yield", "async", "await", "lambda", "pass", "break", "continue",
    "fn", "let", "mut", "pub", "struct", "enum", "impl", "trait", "match", "use", "mod", "crate",
    "func", "package", "var", "const", "type", "interface", "chan", "go", "defer", "select",
    "public", "private", "protected", "static", "void", "int", "float", "double", "bool", "char",
    "string", "new", "this", "super", "extends", "implements", "throws", "throw", "catch", "switch",
    "case", "default", "function", "export", "true", "false", "null", "none", "self", "struct",
    "template", "typename", "namespace", "auto", "virtual", "override", "constexpr", "sizeof",
})

_MINHASH_PERMS = 128
_MINHASH_BANDS = 16  # 16 bands x 8 rows -> high recall around Jaccard >= 0.70
_MINHASH_ROWS = 8
_MERSENNE_P = (1 << 61) - 1


def _u64(data: bytes) -> int:
    return struct.unpack("<Q", hashlib.blake2b(data, digest_size=8).digest())[0]


def normalize_spaced_words(text: str) -> List[str]:
    s = unicodedata.normalize("NFKC", text)
    for old, new in _LATEX_REPLACEMENTS:
        s = s.replace(old, new)
    return _WORD_RE.findall(s.lower())


def spaced_8gram_hashes(text: str) -> Set[int]:
    words = normalize_spaced_words(text)
    if len(words) < 8:
        return set()
    return {_u64(" ".join(words[i : i + 8]).encode("utf-8")) for i in range(len(words) - 7)}


def cjk_16char_hashes(text: str) -> Set[int]:
    if not _CJK_RANGE_RE.search(text):
        return set()
    norm = _PUNCT_WS_RE.sub("", unicodedata.normalize("NFKC", text).lower())
    if len(norm) < 16:
        return set()
    return {_u64(norm[i : i + 16].encode("utf-8")) for i in range(len(norm) - 15)}


def code_ast_12gram_hashes(code_text: str) -> Set[int]:
    """Identifier-stripped 12-gram token hashes (catches renamed/re-indented code)."""
    raw_toks = _CODE_TOKEN_RE.findall(code_text)
    if len(raw_toks) < 12:
        return set()
    norm_toks: List[str] = []
    for t in raw_toks:
        tl = t.lower()
        if t[0].isalpha() or t[0] == "_":
            norm_toks.append(tl if tl in _CODE_KEYWORDS else "ID")
        elif t[0].isdigit():
            norm_toks.append("NUM")
        else:
            norm_toks.append(t)
    return {_u64(" ".join(norm_toks[i : i + 12]).encode("utf-8")) for i in range(len(norm_toks) - 11)}


def _minhash_coeffs() -> Tuple[Tuple[int, int], ...]:
    coeffs = []
    for i in range(_MINHASH_PERMS):
        h = hashlib.sha256(f"eidocal_v12_minhash_{i}".encode("utf-8")).digest()
        a = (struct.unpack("<Q", h[:8])[0] % (_MERSENNE_P - 1)) + 1
        b = struct.unpack("<Q", h[8:16])[0] % _MERSENNE_P
        coeffs.append((a, b))
    return tuple(coeffs)


_COEFFS = _minhash_coeffs()


def compute_minhash_sig(text: str) -> Tuple[int, ...]:
    """128-perm MinHash over 5-word / 8-char shingles (handles both spaced & CJK scripts)."""
    words = normalize_spaced_words(text)
    if len(words) >= 5:
        shingles = {_u64(" ".join(words[i : i + 5]).encode("utf-8")) % _MERSENNE_P for i in range(len(words) - 4)}
    else:
        norm = _PUNCT_WS_RE.sub("", unicodedata.normalize("NFKC", text).lower())
        if len(norm) < 8:
            shingles = {_u64(norm.encode("utf-8")) % _MERSENNE_P}
        else:
            shingles = {_u64(norm[i : i + 8].encode("utf-8")) % _MERSENNE_P for i in range(len(norm) - 7)}
    sig = []
    for a, b in _COEFFS:
        mv = _MERSENNE_P
        for x in shingles:
            v = (a * x + b) % _MERSENNE_P
            if v < mv:
                mv = v
        sig.append(mv)
    return tuple(sig)


def minhash_jaccard(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    return sum(1 for x, y in zip(sig_a, sig_b) if x == y) / float(len(sig_a))


def minhash_band_keys(sig: Sequence[int]) -> List[int]:
    keys = []
    for b in range(_MINHASH_BANDS):
        sl = sig[b * _MINHASH_ROWS : (b + 1) * _MINHASH_ROWS]
        keys.append(_u64(struct.pack(f"<I{_MINHASH_ROWS}Q", b, *sl)))
    return keys


def normalize_repo_slug(repo_or_url: str) -> str:
    s = repo_or_url.strip().lower()
    s = re.sub(r"^https?://(www\.)?github\.com/", "", s)
    s = s.removesuffix(".git").strip("/")
    parts = s.split("/")
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return s


@dataclass
class DecontamIndex:
    """Hash-only multi-channel decontamination index (serializable to `decontam_index.bin`)."""

    version: str = "eidocal.decontam.v1.2"
    spaced_8grams: Set[int] = field(default_factory=set)
    cjk_16chars: Set[int] = field(default_factory=set)
    code_12grams: Set[int] = field(default_factory=set)
    blocked_repo_hashes: Set[int] = field(default_factory=set)
    eval_lineage_hashes: Set[int] = field(default_factory=set)
    eval_content_hashes: Set[int] = field(default_factory=set)
    boilerplate_8grams: Set[int] = field(default_factory=set)
    eval_minhash_bands: Dict[int, List[Tuple[int, ...]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.boilerplate_8grams:
            for p in DEFAULT_BOILERPLATE_PHRASES:
                self.boilerplate_8grams.update(spaced_8gram_hashes(p))
        if not self.blocked_repo_hashes:
            for r in DEFAULT_BLOCKED_REPOS:
                self.blocked_repo_hashes.add(_u64(normalize_repo_slug(r).encode("utf-8")))

    def add_benchmark_text(self, text: str, *, is_code: bool = False) -> None:
        self.spaced_8grams.update(spaced_8gram_hashes(text) - self.boilerplate_8grams)
        self.cjk_16chars.update(cjk_16char_hashes(text))
        if is_code:
            self.code_12grams.update(code_ast_12gram_hashes(text))

    def add_blocked_repo(self, repo_or_url: str) -> None:
        self.blocked_repo_hashes.add(_u64(normalize_repo_slug(repo_or_url).encode("utf-8")))

    def add_eval_row(
        self,
        *,
        text: str,
        lineage_group: str,
        content_sha256: str,
        is_code: bool = False,
    ) -> None:
        """Register an eval split row so `stream_upstream` & `pool/` can never leak held-out eval."""
        self.eval_lineage_hashes.add(_u64(lineage_group.strip().lower().encode("utf-8")))
        self.eval_content_hashes.add(_u64(content_sha256.strip().lower().encode("utf-8")))
        self.add_benchmark_text(text, is_code=is_code)
        sig = compute_minhash_sig(text)
        for bk in minhash_band_keys(sig):
            self.eval_minhash_bands.setdefault(bk, []).append(sig)

    def check_candidate(
        self,
        *,
        text: str,
        is_code: bool = False,
        repo_or_url: Optional[str] = None,
        lineage_group: Optional[str] = None,
        content_sha256: Optional[str] = None,
        minhash_threshold: float = 0.70,
    ) -> Optional[str]:
        """Return contamination reason string if contaminated, or None if clean."""
        if content_sha256 and _u64(content_sha256.strip().lower().encode("utf-8")) in self.eval_content_hashes:
            return "exact_eval_content_hash"
        if lineage_group and _u64(lineage_group.strip().lower().encode("utf-8")) in self.eval_lineage_hashes:
            return "eval_lineage_overlap"
        if repo_or_url:
            rh = _u64(normalize_repo_slug(repo_or_url).encode("utf-8"))
            if rh in self.blocked_repo_hashes:
                return f"blocked_eval_repo:{normalize_repo_slug(repo_or_url)}"
        if lineage_group and "/" in lineage_group:
            if _u64(normalize_repo_slug(lineage_group).encode("utf-8")) in self.blocked_repo_hashes:
                return f"blocked_eval_repo:{normalize_repo_slug(lineage_group)}"

        s8 = spaced_8gram_hashes(text) - self.boilerplate_8grams
        if s8 & self.spaced_8grams:
            return "spaced_8gram_hit"
        c16 = cjk_16char_hashes(text)
        if c16 & self.cjk_16chars:
            return "cjk_16char_hit"
        if is_code:
            k12 = code_ast_12gram_hashes(text)
            if k12 & self.code_12grams:
                return "code_ast_12gram_hit"
        if self.eval_minhash_bands:
            sig = compute_minhash_sig(text)
            for bk in minhash_band_keys(sig):
                for esig in self.eval_minhash_bands.get(bk, ()):
                    if minhash_jaccard(sig, esig) >= minhash_threshold:
                        return "eval_minhash_lsh_hit"
        return None

    def save(self, path: Path) -> str:
        """Serialize strictly as compressed hash-only binary (`decontam_index.bin`) and return SHA-256."""
        payload = {
            "version": self.version,
            "spaced_8grams": sorted(self.spaced_8grams),
            "cjk_16chars": sorted(self.cjk_16chars),
            "code_12grams": sorted(self.code_12grams),
            "blocked_repo_hashes": sorted(self.blocked_repo_hashes),
            "eval_lineage_hashes": sorted(self.eval_lineage_hashes),
            "eval_content_hashes": sorted(self.eval_content_hashes),
            "boilerplate_8grams": sorted(self.boilerplate_8grams),
            "eval_minhash_bands": {str(k): [list(s) for s in v] for k, v in self.eval_minhash_bands.items()},
        }
        raw = zlib.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), level=6)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def load(cls, path: Path) -> "DecontamIndex":
        raw = zlib.decompress(path.read_bytes())
        d = json.loads(raw.decode("utf-8"))
        return cls(
            version=d["version"],
            spaced_8grams=set(d["spaced_8grams"]),
            cjk_16chars=set(d["cjk_16chars"]),
            code_12grams=set(d["code_12grams"]),
            blocked_repo_hashes=set(d["blocked_repo_hashes"]),
            eval_lineage_hashes=set(d["eval_lineage_hashes"]),
            eval_content_hashes=set(d["eval_content_hashes"]),
            boilerplate_8grams=set(d["boilerplate_8grams"]),
            eval_minhash_bands={int(k): [tuple(s) for s in v] for k, v in d["eval_minhash_bands"].items()},
        )
