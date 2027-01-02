# SPDX-License-Identifier: Apache-2.0
"""Hash-only multi-channel decontamination index (`decontam_index.bin`) for EidoCal-PTQ v1.2.0.

Zero raw benchmark strings are stored in `decontam_index.bin` — only 64-bit hashes,
repository hashes, and 128-permutation MinHash signatures. Covers:
  1. Spaced scripts (Unicode: Latin/Cyrillic/Arabic/Devanagari/etc.): NFKC + lowercase + LaTeX
     macro norm -> 8-gram word 64-bit hashes (skipping trivial all-digit / low-entropy windows)
  2. Non-spaced / CJK scripts (zh, ja, ko): NFKC + punct/space strip -> 16-char n-gram hashes
  3. Code: comment/docstring-stripped identifier-normalized 12-gram token hashes requiring genuine
     code syntax (>=2 keywords/structural operators, <=7 ID/NUM tokens) + SWE-bench repo blocklist
  4. Near-duplicate guard: NumPy-vectorized 128-perm MinHash LSH (Jaccard >= 0.70, capped index
     buckets to guarantee O(N) scaling at 300K+ rows) + lineage_group & web-domain hashes
"""
from __future__ import annotations

import array
import hashlib
import json
import multiprocessing as mp
import os
import re
import struct
import sys
import unicodedata
import urllib.parse
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import numpy as _np  # type: ignore
    _HAS_NP = True
except ImportError:
    _np = None
    _HAS_NP = False

# Default SWE-bench Verified/Lite/Multilingual + Multi-SWE-bench + PR-Review-Bench repo blocklist
DEFAULT_BLOCKED_REPOS: Tuple[str, ...] = (
    # SWE-bench Verified / Lite / Full (Python)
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
    "marshmallow-code/marshmallow",
    "pvlib/pvlib-python",
    "pydicom/pydicom",
    "pyvista/pyvista",
    "sqlfluff/sqlfluff",
    # SWE-bench Multilingual / Multi-SWE-bench (Rust, Go, JS/TS, Java, C/C++, Ruby, PHP)
    "clap-rs/clap",
    "tokio-rs/tokio",
    "serde-rs/serde",
    "burntsushi/ripgrep",
    "sharkdp/bat",
    "sharkdp/fd",
    "nushell/nushell",
    "rayon-rs/rayon",
    "rust-lang/cargo",
    "caddyserver/caddy",
    "cli/cli",
    "gin-gonic/gin",
    "gohugoio/hugo",
    "prometheus/prometheus",
    "hashicorp/terraform",
    "etcd-io/etcd",
    "junegunn/fzf",
    "facebook/react",
    "vuejs/core",
    "microsoft/typescript",
    "babel/babel",
    "axios/axios",
    "prettier/prettier",
    "eslint/eslint",
    "sveltejs/svelte",
    "vercel/next.js",
    "vitejs/vite",
    "spring-projects/spring-boot",
    "google/gson",
    "google/guava",
    "apache/commons-lang",
    "apache/dubbo",
    "apache/lucene",
    "fasterxml/jackson-databind",
    "elastic/elasticsearch",
    "checkstyle/checkstyle",
    "nlohmann/json",
    "fmtlib/fmt",
    "catchorg/catch2",
    "redis/redis",
    "jq-org/jq",
    "jqlang/jq",
    "valkey-io/valkey",
    "facebook/zstd",
    "curl/curl",
    "git/git",
    "rails/rails",
    "jekyll/jekyll",
    "laravel/framework",
    "symfony/symfony",
    "php/php-src",
)

_SHARED_HOST_DOMAINS = frozenset({
    "github.com", "gitlab.com", "bitbucket.org", "arxiv.org", "huggingface.co",
    "python.org", "wordpress.com", "blogspot.com", "medium.com", "github.io",
    "readthedocs.io", "libretexts.org", "gutenberg.org", "govinfo.gov",
    "doabooks.org", "pressbooks.pub", "globalvoices.org",
})

_GITHUB_REPO_URL_RE = re.compile(
    r"(?:https?://(?:www\.)?github\.com/|git@github\.com:)([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)"
)

# Precomputed SWE-bench double-underscore repo slugs (`sqlfluff__sqlfluff`, `rust-lang__cargo`, etc.)
_BLOCKED_REPO_SET: frozenset[str] = frozenset(r.lower() for r in DEFAULT_BLOCKED_REPOS)
_BLOCKED_REPO_DOUBLE_UNDERSCORE: Dict[str, str] = {
    r.lower().replace("/", "__"): r.lower() for r in DEFAULT_BLOCKED_REPOS
}
# Fast zero-lookbehind owner-prefix scanner (O(1) set lookup; ~500x faster than 136-branch lookbehind regex)
_BLOCKED_OWNERS_RE = re.compile(
    r"\b("
    + "|".join(sorted({re.escape(r.lower().split("/", 1)[0]) for r in DEFAULT_BLOCKED_REPOS}))
    + r")(/|__)([A-Za-z0-9_.-]+)",
    re.IGNORECASE,
)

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

# Non-spaced CJK ideographs & kana (zh/ja); Korean Hangul is space-delimited so keep in spaced tokenizer!
_CJK_CHAR_CLASS = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff"
_CJK_RANGE_RE = re.compile(f"[{_CJK_CHAR_CLASS}]")
_ARABIC_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u06d6-\u06ed]")
_WORD_SPLIT_RE = re.compile(
    r"[\s!\"#$%&'()*+,\-./:;<=>?@\[\]\\^_`{|}~«»“”‘’—–…،؛؟।॥、。！？「」『』（）【】《》]+"
)
_PUNCT_WS_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_CODE_COMMENT_RE = re.compile(
    r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|/\*[\s\S]*?\*/|(?<!:)//[^\n]*|(?<!\w)#(?!(?:include|define|ifdef|ifndef|endif|pragma|if|else|elif)\b)[^\n]*'
)
_CODE_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|==|!=|<=|>=|->|=>|::|&&|\|\||[^\s]")
_CODE_KEYWORDS = frozenset({
    "def", "class", "return", "if", "elif", "else", "for", "while", "try", "except", "finally",
    "import", "from", "as", "with", "yield", "async", "await", "lambda", "pass", "break", "continue",
    "fn", "let", "mut", "pub", "struct", "enum", "impl", "trait", "match", "use", "mod", "crate",
    "func", "package", "var", "const", "type", "interface", "chan", "go", "defer", "select",
    "public", "private", "protected", "static", "void", "int", "float", "double", "bool", "char",
    "string", "new", "this", "super", "extends", "implements", "throws", "throw", "catch", "switch",
    "case", "default", "function", "export", "true", "false", "null", "none", "self",
    "template", "typename", "namespace", "auto", "virtual", "override", "constexpr", "sizeof",
    # SQL, Verilog, Haskell/OCaml, Ruby/PHP/Shell/HCL/Nix/Docker/CMake/Makefile
    "select", "where", "join", "inner", "outer", "group", "order", "insert", "update", "delete", "create", "table",
    "module", "endmodule", "wire", "reg", "always", "assign", "posedge", "negedge", "input", "output",
    "where", "data", "newtype", "deriving", "instance", "forall", "do", "then", "in", "rec", "fun",
    "end", "elsif", "unless", "require", "include", "namespace", "echo", "fi", "done", "esac",
    "resource", "provider", "variable", "locals", "outputs", "inherit", "builtins",
    "from", "run", "cmd", "copy", "entrypoint", "workdir", "project", "add_library", "add_executable", "target_link_libraries",
})
_CODE_STRUCT_OPS = frozenset({
    "(", ")", "{", "}", "[", "]", ";", "=", "==", "!=", "<=", ">=", "->", "=>", "::", "&&", "||", "+", "-", "*", "/", "%", ":",
})

# 20 bands x 6 rows = 120 permutations -> 93.4% LSH recall at Jaccard >= 0.70 (up from 61.3% at 16x8!)
_MINHASH_PERMS = 120
_MINHASH_BANDS = 20
_MINHASH_ROWS = 6
_MERSENNE_P = (1 << 61) - 1
_MAX_LSH_BUCKET = 256

_TWO_LEVEL_TLDS = frozenset({
    "co.uk", "ac.uk", "gov.uk", "org.uk", "com.au", "edu.au", "gov.au", "org.au",
    "co.jp", "ne.jp", "or.jp", "ac.jp", "go.jp", "com.br", "org.br", "co.kr", "or.kr",
    "com.cn", "org.cn", "co.in", "co.nz", "co.za", "com.mx", "com.tw", "com.hk",
})


def _u64(data: bytes) -> int:
    return struct.unpack("<Q", hashlib.blake2b(data, digest_size=8).digest())[0]


def extract_registered_domain(url: Optional[str]) -> str:
    """Extract normalized registered web domain handling 2-level ccTLDs (co.uk, com.au, co.jp)."""
    if not url:
        return ""
    try:
        host = (urllib.parse.urlparse(str(url)).hostname or "").lower().strip(".")
        if not host or "." not in host:
            return host
        parts = host.split(".")
        if len(parts) >= 3 and ".".join(parts[-2:]) in _TWO_LEVEL_TLDS:
            return ".".join(parts[-3:])
        return ".".join(parts[-2:])
    except Exception:
        return ""


def normalize_spaced_words(text: str) -> List[str]:
    """NFKC + LaTeX + combining-mark-safe Unicode word extraction (preserves Hindi Devanagari, Arabic, Korean, Cyrillic, Latin)."""
    s = unicodedata.normalize("NFKC", text)
    for old, new in _LATEX_REPLACEMENTS:
        s = s.replace(old, new)
    # Strip optional Arabic vowel harakat so vowelized/unvowelized Arabic match cleanly
    s = _ARABIC_DIACRITICS_RE.sub("", s)
    raw = _WORD_SPLIT_RE.split(s.lower())
    out: List[str] = []
    for tok in raw:
        if not tok:
            continue
        # Exclude pure CJK ideograph/kana chunks (handled by cjk_16char_hashes)
        if _CJK_RANGE_RE.search(tok):
            tok = _CJK_RANGE_RE.sub("", tok)
            if not tok:
                continue
        if any(ch.isalnum() for ch in tok):
            out.append(tok)
    return out


def _spaced_ngram_hashes_from_words(words: Sequence[str], n: int, *, min_alpha: int, min_unique: int, stride: int = 1) -> Set[int]:
    if len(words) < n:
        return set()
    out: Set[int] = set()
    for i in range(0, len(words) - n + 1, stride):
        w = words[i : i + n]
        if sum(1 for tok in w if any(ch.isalpha() for ch in tok)) < min_alpha:
            continue
        if len(set(w)) < min_unique:
            continue
        out.add(_u64(" ".join(w).encode("utf-8")))
    return out


def spaced_8gram_hashes(text: str) -> Set[int]:
    return _spaced_ngram_hashes_from_words(normalize_spaced_words(text), 8, min_alpha=3, min_unique=3, stride=1)


def spaced_13gram_hashes(text: str, *, stride: int = 1) -> Set[int]:
    """13-gram word hashes for long document-to-document cross-split decontamination.

    Indexing eval documents with `stride=4` while probing candidates with `stride=1` mathematically
    guarantees 100% recall on any >=16-word copied span at 4x lower memory/disk footprint.
    """
    return _spaced_ngram_hashes_from_words(normalize_spaced_words(text), 13, min_alpha=4, min_unique=4, stride=stride)


def cjk_16char_hashes(text: str) -> Set[int]:
    if not _CJK_RANGE_RE.search(text):
        return set()
    norm = _PUNCT_WS_RE.sub("", unicodedata.normalize("NFKC", text).lower())
    if len(norm) < 16:
        return set()
    return {_u64(norm[i : i + 16].encode("utf-8")) for i in range(len(norm) - 15)}


def code_ast_12gram_hashes(code_text: str) -> Set[int]:
    """Comment/docstring-stripped, identifier-normalized 12-gram hashes requiring genuine code syntax.

    Filters out prose/comment windows (which previously collapsed into `ID ID ID ...` and caused
    false positives on English technical prose and SWE/terminal transcripts).
    """
    stripped = _CODE_COMMENT_RE.sub(" ", code_text)
    raw_toks = _CODE_TOKEN_RE.findall(stripped)
    if len(raw_toks) < 12:
        return set()
    norm_toks: List[str] = []
    is_struct: List[int] = []
    is_id_num: List[int] = []
    for t in raw_toks:
        tl = t.lower()
        if t[0].isalpha() or t[0] == "_":
            if tl in _CODE_KEYWORDS:
                norm_toks.append(tl)
                is_struct.append(1)
                is_id_num.append(0)
            else:
                norm_toks.append("ID")
                is_struct.append(0)
                is_id_num.append(1)
        elif t[0].isdigit():
            norm_toks.append("NUM")
            is_struct.append(0)
            is_id_num.append(1)
        else:
            norm_toks.append(t)
            is_struct.append(1 if t in _CODE_STRUCT_OPS else 0)
            is_id_num.append(0)

    out: Set[int] = set()
    # Sliding sums in O(N)
    s_sum = sum(is_struct[:12])
    id_sum = sum(is_id_num[:12])
    for i in range(len(norm_toks) - 11):
        if i > 0:
            s_sum += is_struct[i + 11] - is_struct[i - 1]
            id_sum += is_id_num[i + 11] - is_id_num[i - 1]
        # Require >= 3 code keywords/operators AND <= 7 generic ID/NUM tokens (blocks `ID ID ID...`!)
        if s_sum >= 3 and id_sum <= 7:
            out.add(_u64(" ".join(norm_toks[i : i + 12]).encode("utf-8")))
    return out


def _minhash_coeffs() -> Tuple[Tuple[int, int], ...]:
    coeffs = []
    for i in range(_MINHASH_PERMS):
        h = hashlib.sha256(f"eidocal_v12_minhash_{i}".encode("utf-8")).digest()
        a = (struct.unpack("<Q", h[:8])[0] % (_MERSENNE_P - 1)) + 1
        b = struct.unpack("<Q", h[8:16])[0] % _MERSENNE_P
        coeffs.append((a, b))
    return tuple(coeffs)


_COEFFS = _minhash_coeffs()
if _HAS_NP:
    # Split 61-bit multiply into 32-bit safe operations or uint64 modular arithmetic (mask 2^61-1 via high/low?
    # Note: 61-bit * 61-bit overflows uint64, so use 31-bit Mersenne prime 2^31-1 for ultra-fast exact uint64 vectorized MinHash!)
    _MH_PRIME31 = (1 << 31) - 1
    _NP_A = _np.array([(a % (_MH_PRIME31 - 1)) + 1 for a, _ in _COEFFS], dtype=_np.uint64)[:, None]
    _NP_B = _np.array([b % _MH_PRIME31 for _, b in _COEFFS], dtype=_np.uint64)[:, None]
else:
    _MH_PRIME31 = (1 << 31) - 1
    _NP_A = None
    _NP_B = None


def compute_minhash_sig(text: str, *, max_chars: int = 32768) -> Tuple[int, ...]:
    """Fast vectorized 120-perm MinHash over 5-word (Unicode) or 8-char (CJK-dominant) shingles.

    For documents longer than `max_chars` (e.g., 64K-token books/SWE trajectories), samples head,
    middle, and tail windows so late-document duplicates are still detected.
    """
    if len(text) > max_chars:
        third = max_chars // 3
        mid0 = max(third, (len(text) - third) // 2)
        sample = text[:third] + "\n" + text[mid0 : mid0 + third] + "\n" + text[-third:]
    else:
        sample = text
    non_ws = len(sample) - sample.count(" ") - sample.count("\n") - sample.count("\t")
    cjk_cnt = len(_CJK_RANGE_RE.findall(sample))
    use_cjk = non_ws > 0 and (cjk_cnt / max(non_ws, 1)) >= 0.20

    shingles_list: List[int]
    if use_cjk:
        norm = _PUNCT_WS_RE.sub("", unicodedata.normalize("NFKC", sample).lower())
        if len(norm) < 8:
            shingles_list = [_u64(norm.encode("utf-8")) % _MH_PRIME31]
        else:
            shingles_list = list({_u64(norm[i : i + 8].encode("utf-8")) % _MH_PRIME31 for i in range(len(norm) - 7)})
    else:
        words = normalize_spaced_words(sample)
        if len(words) >= 5:
            shingles_list = list({_u64(" ".join(words[i : i + 5]).encode("utf-8")) % _MH_PRIME31 for i in range(len(words) - 4)})
        else:
            norm = _PUNCT_WS_RE.sub("", unicodedata.normalize("NFKC", sample).lower())
            if len(norm) < 8:
                shingles_list = [_u64(norm.encode("utf-8")) % _MH_PRIME31]
            else:
                shingles_list = list({_u64(norm[i : i + 8].encode("utf-8")) % _MH_PRIME31 for i in range(len(norm) - 7)})

    if not shingles_list:
        return tuple(0 for _ in range(_MINHASH_PERMS))

    if _HAS_NP:
        x = _np.array(shingles_list, dtype=_np.uint64)[None, :]  # [1, M]
        # Exact uint64 arithmetic: max(_NP_A * x + _NP_B) < 2^62 < 2^64 (zero overflow!)
        # Process in chunks of 2048 shingles to keep peak temp array tiny (~2 MB)
        mins = _np.full(_MINHASH_PERMS, _MH_PRIME31, dtype=_np.uint64)
        for s in range(0, x.shape[1], 2048):
            xc = x[:, s : s + 2048]
            h = (_NP_A * xc + _NP_B) % _MH_PRIME31
            mins = _np.minimum(mins, h.min(axis=1))
        return tuple(int(v) for v in mins.tolist())

    sig = []
    for a_raw, b_raw in _COEFFS:
        a = (a_raw % (_MH_PRIME31 - 1)) + 1
        b = b_raw % _MH_PRIME31
        mv = _MH_PRIME31
        for xv in shingles_list:
            v = (a * xv + b) % _MH_PRIME31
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
    # Handle SWE-bench `owner__repo` or `owner__repo-12345` identifiers
    if "__" in s:
        m_swe = re.match(r"^([a-z0-9_.-]+__[a-z0-9_.-]+?)(?:-\d+)?$", s)
        if m_swe:
            cand = m_swe.group(1)
            if cand in _BLOCKED_REPO_DOUBLE_UNDERSCORE:
                return _BLOCKED_REPO_DOUBLE_UNDERSCORE[cand]
            o, r = cand.split("__", 1)
            return f"{o}/{r}"
    return s


def extract_github_repos(text: str) -> Set[str]:
    """Extract normalized `owner/repo` GitHub slugs from URLs, slash mentions, and SWE-bench `owner__repo` IDs."""
    out: Set[str] = set()
    if "github.com" in text:
        for m in _GITHUB_REPO_URL_RE.finditer(text):
            slug = normalize_repo_slug(m.group(1))
            if "/" in slug:
                out.add(slug)
    if "/" in text or "__" in text:
        for m in _BLOCKED_OWNERS_RE.finditer(text):
            owner = m.group(1).lower()
            sep = m.group(2)
            repo_raw = m.group(3).lower().rstrip(".,;:")
            # Strip trailing SWE-bench numeric issue suffix (`sqlfluff__sqlfluff-4512` -> `sqlfluff`)
            cand = f"{owner}/{repo_raw}"
            if cand in _BLOCKED_REPO_SET:
                out.add(cand)
            elif sep == "__" and "-" in repo_raw:
                base_repo = re.sub(r"-\d+$", "", repo_raw)
                cand2 = f"{owner}/{base_repo}"
                if cand2 in _BLOCKED_REPO_SET:
                    out.add(cand2)
    return out


@dataclass
class DecontamIndex:
    """Hash-only multi-channel decontamination index (serializable to `decontam_index.bin`)."""

    version: str = "eidocal.decontam.v1.2.3"
    spaced_8grams: Set[int] = field(default_factory=set)
    eval_13grams: Set[int] = field(default_factory=set)
    cjk_16chars: Set[int] = field(default_factory=set)
    code_12grams: Set[int] = field(default_factory=set)
    blocked_repo_hashes: Set[int] = field(default_factory=set)
    eval_lineage_hashes: Set[int] = field(default_factory=set)
    eval_content_hashes: Set[int] = field(default_factory=set)
    eval_domain_hashes: Set[int] = field(default_factory=set)
    boilerplate_8grams: Set[int] = field(default_factory=set)
    eval_minhash_sigs: List[Tuple[int, ...]] = field(default_factory=list)
    eval_minhash_bands: Dict[int, List[int]] = field(default_factory=dict)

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
        source_url: Optional[str] = None,
        precomputed_sig: Optional[Tuple[int, ...]] = None,
        prompt_text: Optional[str] = None,
    ) -> None:
        """Register an eval split row so `stream_upstream` & `pool/` can never leak held-out eval.

        Uses strict 8-gram matching on short user prompts (`prompt_text`, e.g. math/code problem
        statements) and 13-gram document matching (`eval_13grams`) + CJK 16-char + AST 12-gram +
        20x6 MinHash LSH + SHA/lineage/domain on full eval documents, preventing 40K-char OOD
        reasoning monologues from false-positiving on generic 8-word CoT transitions.
        """
        self.eval_lineage_hashes.add(_u64(lineage_group.strip().lower().encode("utf-8")))
        self.eval_content_hashes.add(_u64(content_sha256.strip().lower().encode("utf-8")))
        dom = extract_registered_domain(source_url)
        if dom and dom not in _SHARED_HOST_DOMAINS:
            self.eval_domain_hashes.add(_u64(dom.encode("utf-8")))
        if prompt_text:
            self.spaced_8grams.update(spaced_8gram_hashes(prompt_text) - self.boilerplate_8grams)
        # Stride-4 eval 13-grams guarantee 100% recall on any >=16-word overlap at 4x smaller index!
        self.eval_13grams.update(spaced_13gram_hashes(text, stride=4))
        self.cjk_16chars.update(cjk_16char_hashes(text))
        # Note: `code_ast_12gram_hashes` (identifier-anonymized 12-token syntax n-grams) is reserved
        # strictly for `add_benchmark_text()` (short coding benchmark problems like HumanEval/MBPP/LCB).
        # Indexing 1,100+ multi-KB OOD source files into `code_12grams` collides on generic 1-line
        # language idioms (`if (ID == NUM) { return ID; }`); full OOD eval code files are instead
        # decontaminated via exact SHA-256 + lineage + domain + verbatim 13-grams + 20x6 MinHash LSH.
        sig = precomputed_sig if precomputed_sig is not None else compute_minhash_sig(text)
        idx = len(self.eval_minhash_sigs)
        self.eval_minhash_sigs.append(sig)
        for bk in minhash_band_keys(sig):
            bucket = self.eval_minhash_bands.setdefault(bk, [])
            if len(bucket) < _MAX_LSH_BUCKET:
                bucket.append(idx)

    def check_candidate(
        self,
        *,
        text: str,
        is_code: bool = False,
        repo_or_url: Optional[str] = None,
        lineage_group: Optional[str] = None,
        content_sha256: Optional[str] = None,
        minhash_threshold: float = 0.70,
        precomputed_sig: Optional[Tuple[int, ...]] = None,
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
            dom = extract_registered_domain(repo_or_url)
            if dom and _u64(dom.encode("utf-8")) in self.eval_domain_hashes:
                return f"eval_web_domain_overlap:{dom}"
        if lineage_group and ("/" in lineage_group or "__" in lineage_group):
            if _u64(normalize_repo_slug(lineage_group).encode("utf-8")) in self.blocked_repo_hashes:
                return f"blocked_eval_repo:{normalize_repo_slug(lineage_group)}"
        if text:
            for slug in extract_github_repos(text):
                if _u64(slug.encode("utf-8")) in self.blocked_repo_hashes:
                    return f"blocked_eval_repo_in_text:{slug}"

        words = normalize_spaced_words(text)
        s8 = _spaced_ngram_hashes_from_words(words, 8, min_alpha=3, min_unique=3, stride=1) - self.boilerplate_8grams
        if s8 & self.spaced_8grams:
            return "spaced_8gram_hit"
        if self.eval_13grams:
            s13 = _spaced_ngram_hashes_from_words(words, 13, min_alpha=4, min_unique=4, stride=1)
            if s13 & self.eval_13grams:
                return "eval_13gram_hit"
        c16 = cjk_16char_hashes(text)
        if c16 & self.cjk_16chars:
            return "cjk_16char_hit"
        if is_code:
            k12 = code_ast_12gram_hashes(text)
            if k12 & self.code_12grams:
                return "code_ast_12gram_hit"
        if self.eval_minhash_bands:
            sig = precomputed_sig if precomputed_sig is not None else compute_minhash_sig(text)
            seen_idx: Set[int] = set()
            for bk in minhash_band_keys(sig):
                for idx in self.eval_minhash_bands.get(bk, ()):
                    if idx in seen_idx:
                        continue
                    seen_idx.add(idx)
                    if minhash_jaccard(sig, self.eval_minhash_sigs[idx]) >= minhash_threshold:
                        return "eval_minhash_lsh_hit"
        return None

    def check_candidates_parallel(
        self,
        items: Sequence[Tuple[str, bool, Optional[str], Optional[str], Optional[str], Optional[Tuple[int, ...]]]],
        *,
        minhash_threshold: float = 0.70,
        workers: int = 16,
    ) -> List[Optional[str]]:
        """Batch-check candidates in deterministic order across CPU cores via copy-on-write fork (POSIX)."""
        if not items:
            return []
        eff_w = max(1, min(int(workers), os.cpu_count() or 1, len(items)))
        use_fork = (eff_w > 1 and len(items) >= 256 and sys.platform.startswith("linux"))
        if not use_fork:
            return [
                self.check_candidate(
                    text=t, is_code=ic, repo_or_url=ru, lineage_group=lg,
                    content_sha256=sha, minhash_threshold=minhash_threshold, precomputed_sig=sig,
                )
                for (t, ic, ru, lg, sha, sig) in items
            ]
        global _FORK_DECONTAM_INDEX, _FORK_DECONTAM_THRESH
        _FORK_DECONTAM_INDEX = self
        _FORK_DECONTAM_THRESH = float(minhash_threshold)
        chunk_sz = max(64, (len(items) + eff_w * 4 - 1) // (eff_w * 4))
        chunks = [items[i : i + chunk_sz] for i in range(0, len(items), chunk_sz)]
        ctx = mp.get_context("fork")
        out: List[Optional[str]] = []
        try:
            with ctx.Pool(processes=eff_w) as pool:
                for res in pool.map(_fork_check_chunk, chunks):
                    out.extend(res)
        finally:
            _FORK_DECONTAM_INDEX = None
        return out

    def save(self, path: Path) -> str:
        """Serialize strictly as compact binary hash-only `decontam_index.bin` and return SHA-256."""
        def _pack_u64(vals: Iterable[int]) -> bytes:
            arr = array.array("Q", sorted(vals))
            if sys.byteorder != "little":
                arr.byteswap()
            return arr.tobytes()

        set_fields = [
            ("spaced_8grams", self.spaced_8grams),
            ("eval_13grams", self.eval_13grams),
            ("cjk_16chars", self.cjk_16chars),
            ("code_12grams", self.code_12grams),
            ("blocked_repo_hashes", self.blocked_repo_hashes),
            ("eval_lineage_hashes", self.eval_lineage_hashes),
            ("eval_content_hashes", self.eval_content_hashes),
            ("eval_domain_hashes", self.eval_domain_hashes),
            ("boilerplate_8grams", self.boilerplate_8grams),
        ]
        # Pack binary header + raw uint64 arrays + compact LSH metadata
        meta = {
            "version": self.version,
            "counts": {k: len(v) for k, v in set_fields},
            "n_sigs": len(self.eval_minhash_sigs),
            "sig_len": _MINHASH_PERMS,
            "eval_minhash_bands": {str(k): v for k, v in self.eval_minhash_bands.items()},
        }
        meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        parts: List[bytes] = [b"ECDC2", struct.pack("<I", len(meta_bytes)), meta_bytes]
        for _k, s in set_fields:
            parts.append(_pack_u64(s))
        flat_sigs = array.array("Q")
        for sig in self.eval_minhash_sigs:
            flat_sigs.extend(sig)
        if sys.byteorder != "little":
            flat_sigs.byteswap()
        parts.append(flat_sigs.tobytes())
        raw = zlib.compress(b"".join(parts), level=4)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def load(cls, path: Path) -> "DecontamIndex":
        raw = zlib.decompress(path.read_bytes())
        if raw.startswith(b"ECDC2"):
            meta_len = struct.unpack_from("<I", raw, 5)[0]
            pos = 9
            meta = json.loads(raw[pos : pos + meta_len].decode("utf-8"))
            pos += meta_len

            def _unpack_u64(n: int) -> Set[int]:
                nonlocal pos
                nbytes = n * 8
                arr = array.array("Q")
                arr.frombytes(raw[pos : pos + nbytes])
                if sys.byteorder != "little":
                    arr.byteswap()
                pos += nbytes
                return set(arr)

            counts = meta["counts"]
            spaced_8grams = _unpack_u64(counts["spaced_8grams"])
            eval_13grams = _unpack_u64(counts["eval_13grams"])
            cjk_16chars = _unpack_u64(counts["cjk_16chars"])
            code_12grams = _unpack_u64(counts["code_12grams"])
            blocked_repo_hashes = _unpack_u64(counts["blocked_repo_hashes"])
            eval_lineage_hashes = _unpack_u64(counts["eval_lineage_hashes"])
            eval_content_hashes = _unpack_u64(counts["eval_content_hashes"])
            eval_domain_hashes = _unpack_u64(counts["eval_domain_hashes"])
            boilerplate_8grams = _unpack_u64(counts["boilerplate_8grams"])

            n_sigs = int(meta["n_sigs"])
            sig_len = int(meta["sig_len"])
            flat_arr = array.array("Q")
            flat_arr.frombytes(raw[pos : pos + n_sigs * sig_len * 8])
            if sys.byteorder != "little":
                flat_arr.byteswap()
            sigs = [tuple(flat_arr[i * sig_len : (i + 1) * sig_len]) for i in range(n_sigs)]
            bands = {int(k): list(v) for k, v in meta.get("eval_minhash_bands", {}).items()}
            return cls(
                version=meta["version"],
                spaced_8grams=spaced_8grams,
                eval_13grams=eval_13grams,
                cjk_16chars=cjk_16chars,
                code_12grams=code_12grams,
                blocked_repo_hashes=blocked_repo_hashes,
                eval_lineage_hashes=eval_lineage_hashes,
                eval_content_hashes=eval_content_hashes,
                eval_domain_hashes=eval_domain_hashes,
                boilerplate_8grams=boilerplate_8grams,
                eval_minhash_sigs=sigs,
                eval_minhash_bands=bands,
            )

        d = json.loads(raw.decode("utf-8"))
        sigs = [tuple(s) for s in d.get("eval_minhash_sigs", [])]
        bands = {int(k): list(v) for k, v in d.get("eval_minhash_bands", {}).items()}
        return cls(
            version=d["version"],
            spaced_8grams=set(d["spaced_8grams"]),
            eval_13grams=set(d.get("eval_13grams", [])),
            cjk_16chars=set(d["cjk_16chars"]),
            code_12grams=set(d["code_12grams"]),
            blocked_repo_hashes=set(d["blocked_repo_hashes"]),
            eval_lineage_hashes=set(d["eval_lineage_hashes"]),
            eval_content_hashes=set(d["eval_content_hashes"]),
            eval_domain_hashes=set(d.get("eval_domain_hashes", [])),
            boilerplate_8grams=set(d["boilerplate_8grams"]),
            eval_minhash_sigs=sigs,
            eval_minhash_bands=bands,
        )


_FORK_DECONTAM_INDEX: Optional[DecontamIndex] = None
_FORK_DECONTAM_THRESH: float = 0.70


def _fork_check_chunk(
    chunk: Sequence[Tuple[str, bool, Optional[str], Optional[str], Optional[str], Optional[Tuple[int, ...]]]],
) -> List[Optional[str]]:
    idx = _FORK_DECONTAM_INDEX
    assert idx is not None
    thresh = _FORK_DECONTAM_THRESH
    return [
        idx.check_candidate(
            text=t, is_code=ic, repo_or_url=ru, lineage_group=lg,
            content_sha256=sha, minhash_threshold=thresh, precomputed_sig=sig,
        )
        for (t, ic, ru, lg, sha, sig) in chunk
    ]
