# SPDX-License-Identifier: Apache-2.0
"""Pinned canonical enums, validation helpers, and deterministic IDs for EidoCal-PTQ v1.2.0."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "eidocal.mix.v2"
PANTRY_VERSION = "1.2.2"

# Pinned 8 domains (1:1 with EidoCal-PTQ v1.1)
DOMAINS: Tuple[str, ...] = (
    "code",
    "structured_tools",
    "math",
    "science",
    "general_prose",
    "tech_docs",
    "legal",
    "grounded_chat",
)

# 6 natural-language domains governed by top-level `languages:` under per_domain scope
NATURAL_LANGUAGE_DOMAINS: Tuple[str, ...] = (
    "math",
    "science",
    "general_prose",
    "tech_docs",
    "legal",
    "grounded_chat",
)

# Pinned 3 formats
FORMATS: Tuple[str, ...] = ("raw_text", "chat", "multiturn")

# Structurally supported formats per domain in v1.2.0
DOMAIN_SUPPORTED_FORMATS: Dict[str, Tuple[str, ...]] = {
    "code": ("raw_text", "chat", "multiturn"),
    "structured_tools": ("raw_text", "chat", "multiturn"),
    "math": ("raw_text", "chat"),
    "science": ("raw_text", "chat"),
    "general_prose": ("raw_text",),
    "tech_docs": ("raw_text", "chat"),
    "legal": ("raw_text",),
    "grounded_chat": ("chat", "multiturn"),
}

# Pinned 17 human languages (16 original + Czech added in v1.2.2)
HUMAN_LANGUAGES: Tuple[str, ...] = (
    "english",
    "chinese",
    "japanese",
    "korean",
    "spanish",
    "german",
    "french",
    "russian",
    "arabic",
    "portuguese",
    "italian",
    "hindi",
    "vietnamese",
    "polish",
    "turkish",
    "dutch",
    "czech",
)

# Pinned 36 programming languages (pure config/schema formats live in structured_tools)
PROGRAMMING_LANGUAGES: Tuple[str, ...] = (
    "python",
    "rust",
    "java",
    "cpp",
    "c",
    "go",
    "typescript",
    "javascript",
    "zig",
    "cuda",
    "kotlin",
    "swift",
    "csharp",
    "shell",
    "sql",
    "ruby",
    "php",
    "scala",
    "elixir",
    "haskell",
    "ocaml",
    "lua",
    "r",
    "julia",
    "dart",
    "perl",
    "assembly",
    "glsl",
    "html",
    "css",
    "dockerfile",
    "hcl",
    "nix",
    "cmake",
    "makefile",
    "verilog",
)

EFFORT_TIERS: Tuple[str, ...] = ("none", "low", "medium", "high", "max")
BUDGET_BASES: Tuple[str, ...] = ("non_pad_tokens", "loss_tokens", "padded_slots")
LENGTH_BUCKETS: Tuple[str, ...] = ("2k", "4k", "8k", "xlong")
SOURCE_TIERS: Tuple[str, ...] = ("in_family", "ood_only")
SPLITS: Tuple[str, ...] = ("pool", "eval_dev_384", "eval_confirm_1152", "eval_diagnostics")

# Strict non-copyleft permissive SPDX allowlist
ALLOWED_SPDX: Tuple[str, ...] = (
    "MIT",
    "Apache-2.0",
    "Apache-2.0 WITH LLVM-exception",
    "CC-BY-4.0",
    "CC0-1.0",
    "Public-Domain",
    "BSD-3-Clause",
    "BSD-2-Clause",
    "ISC",
    "0BSD",
    "Unlicense",
)
ALLOWED_SPDX_SET = frozenset(ALLOWED_SPDX)

# Canonical extension -> programming_language map for ground-truth code verification
EXT_TO_PROG_LANG: Dict[str, str] = {
    ".py": "python", ".pyi": "python",
    ".rs": "rust",
    ".java": "java",
    ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp", ".hxx": "cpp",
    ".c": "c", ".h": "c",
    ".go": "go",
    ".ts": "typescript", ".tsx": "typescript", ".mts": "typescript",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".zig": "zig",
    ".cu": "cuda", ".cuh": "cuda",
    ".kt": "kotlin", ".kts": "kotlin",
    ".swift": "swift",
    ".cs": "csharp",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell",
    ".sql": "sql",
    ".rb": "ruby",
    ".php": "php",
    ".scala": "scala", ".sc": "scala",
    ".ex": "elixir", ".exs": "elixir",
    ".hs": "haskell",
    ".ml": "ocaml", ".mli": "ocaml",
    ".lua": "lua",
    ".r": "r", ".R": "r",
    ".jl": "julia",
    ".dart": "dart",
    ".pl": "perl", ".pm": "perl",
    ".s": "assembly", ".S": "assembly", ".asm": "assembly",
    ".glsl": "glsl", ".vert": "glsl", ".frag": "glsl", ".comp": "glsl",
    ".html": "html", ".htm": "html",
    ".css": "css", ".scss": "css",
    ".tf": "hcl", ".hcl": "hcl",
    ".nix": "nix",
    ".cmake": "cmake",
    ".mk": "makefile",
    ".v": "verilog", ".sv": "verilog", ".svh": "verilog",
}


def normalize_tool_calls_str(raw_tc: Any) -> Optional[str]:
    """Normalize heterogeneous `messages[].tool_calls` (list, dict, or JSON str) to a canonical JSON string.

    Prevents PyArrow `ArrowInvalid` type conflicts (string vs list vs heterogeneous nested `arguments` structs)
    across JSONL slices (`calib.jsonl`, `eval*.jsonl`) and Parquet shards.
    """
    if raw_tc is None:
        return None
    if isinstance(raw_tc, str):
        s = raw_tc.strip()
        if not s or s in ("[]", "null", "None"):
            return None
        try:
            parsed = json.loads(s)
        except Exception:
            return s
        if not parsed:
            return None
        return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
    if isinstance(raw_tc, (list, dict)):
        if not raw_tc:
            return None
        return json.dumps(raw_tc, ensure_ascii=False, separators=(",", ":"))
    s = str(raw_tc).strip()
    return s if s else None


def compute_content_sha256(
    *,
    fmt: str,
    text: Optional[str] = None,
    messages: Optional[List[Dict[str, Any]]] = None,
    tools_json: Optional[str] = None,
) -> str:
    """Canonical content SHA-256 used as `sha256` / `row_sha256` for 1:1 sidecar joins."""
    if fmt == "raw_text":
        payload = json.dumps({"format": "raw_text", "text": text or ""}, sort_keys=True, ensure_ascii=False)
    else:
        payload = json.dumps(
            {"format": fmt, "messages": messages or [], "tools_json": tools_json},
            sort_keys=True,
            ensure_ascii=False,
        )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_row_id(domain: str, fmt: str, source_dataset: str, content_sha256: str) -> str:
    """Deterministic 64-bit row_id: `ec12_<domain>_<format>_<sha16>`."""
    raw = f"{source_dataset}\0{content_sha256}".encode("utf-8")
    h16 = hashlib.sha256(raw).hexdigest()[:16]
    return f"ec12_{domain}_{fmt}_{h16}"


def derive_row_seed(base_seed: int, row_id: str) -> int:
    """Deterministic per-row seed invariant to concurrency, resume order, or subsetting."""
    digest = hashlib.sha256(f"{int(base_seed)}:{row_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 2147483647


def length_bucket_from_tokens(est_tokens: int) -> str:
    """Canonical length stratum matching v1.1 + xlong."""
    if est_tokens <= 2048:
        return "2k"
    if est_tokens <= 4096:
        return "4k"
    if est_tokens <= 8192:
        return "8k"
    return "xlong"


def count_logical_turns(messages: Optional[List[Dict[str, Any]]]) -> int:
    """Count non-system logical turns (consecutive parallel `tool` messages count as 1 observation turn)."""
    if not messages:
        return 0
    n = 0
    prev_role = None
    for m in messages:
        role = m.get("role")
        if role == "system":
            continue
        if role == "tool" and prev_role == "tool":
            continue
        n += 1
        prev_role = role
    return n


def parse_token_count(val: Any) -> int:
    """Parse integer or K/M/B suffixed token budget (e.g. '4M' -> 4_000_000, '512K' -> 512_000)."""
    if isinstance(val, int) and not isinstance(val, bool):
        if val <= 0:
            raise ValueError(f"Token budget must be > 0, got {val}")
        return val
    if isinstance(val, float):
        if val <= 0:
            raise ValueError(f"Token budget must be > 0, got {val}")
        return int(round(val))
    if isinstance(val, str):
        s = val.strip().upper().replace("_", "").replace(",", "")
        m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([KMB]?)", s)
        if not m:
            raise ValueError(f"Invalid token count string: {val!r}")
        num = float(m.group(1))
        mult = {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}[m.group(2)]
        out = int(round(num * mult))
        if out <= 0:
            raise ValueError(f"Token budget must be > 0, got {val!r}")
        return out
    raise ValueError(f"Unsupported token count type: {type(val).__name__}")


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def suggest_key(bad_key: str, valid_keys: Sequence[str], max_dist: int = 3) -> Optional[str]:
    best, best_d = None, max_dist + 1
    for vk in valid_keys:
        d = _levenshtein(bad_key.lower(), vk.lower())
        if d < best_d:
            best, best_d = vk, d
    return best


def validate_known_keys(keys: Iterable[str], valid_keys: Sequence[str], context: str) -> None:
    vset = set(valid_keys)
    for k in keys:
        if k not in vset:
            hint = suggest_key(str(k), valid_keys)
            suffix = f" (did you mean {hint!r}?)" if hint else ""
            raise ValueError(f"Unknown key {k!r} in {context}{suffix}. Valid keys: {list(valid_keys)}")


def contains_nul_byte(value: Any) -> bool:
    """Return True if a string, bytes object, or nested list/dict payload contains an embedded NUL (`\\x00`).

    Used by EidoCal hygiene verification to reject binary/corrupted text and chat rows
    (catching the 65 embedded-NUL rows discovered in upstream v1.2.1 `eval_*` splits).
    """
    if isinstance(value, str):
        return "\x00" in value
    if isinstance(value, (bytes, bytearray)):
        return b"\x00" in value
    if isinstance(value, list):
        return any(contains_nul_byte(item) for item in value)
    if isinstance(value, dict):
        return any(contains_nul_byte(k) or contains_nul_byte(v) for k, v in value.items())
    return False
