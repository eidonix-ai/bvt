#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Multi-Source Curated Pantry Builder (`build_eidocal_ptq_v12.py`) for EidoCal-PTQ v1.2.0 (CPU-only, local NVMe).

Implements the locked §2.4 live-verified ungated permissive upstream roster with:
  - Strict per-row/per-file non-copyleft permissive SPDX allowlist + full-document conflict scan
  - Strict `in_family` vs. `ood_only` source disjointness across all 8 domains
  - Multi-source per-cell blending (never mirroring a single upstream corpus)
  - 4-channel hash-only `decontam_index.bin` (spaced 8-gram, CJK 16-char, code AST 12-gram +
    SWE-bench/Multi-SWE-bench repo blocklist, 128-perm MinHash LSH)
  - Selective partitioning: `pool/code/<programming_language>.parquet` + `pool/<domain>/<lang>.parquet`
    (emitting ONLY populated shards!)
  - Drop-in `calib.jsonl` (from default 54.90/20.22/24.88 PTQ recipe), `manifest.json`, and `SHA256SUMS.txt`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from .decontam import DecontamIndex, compute_minhash_sig, minhash_band_keys, minhash_jaccard
from .eidocal_mix import default_ptq_recipe, run_mix
from .schema import (
    ALLOWED_SPDX_SET,
    DOMAINS,
    EXT_TO_PROG_LANG,
    HUMAN_LANGUAGES,
    PANTRY_VERSION,
    PROGRAMMING_LANGUAGES,
    compute_content_sha256,
    count_logical_turns,
    length_bucket_from_tokens,
    make_row_id,
)
from .verify_eidocal_ptq import verify_cross_split_and_ood_invariants, verify_row_hygiene

# Locked §2.4A In-Family Upstreams (strictly disjoint from OOD_ONLY_SOURCES!)
IN_FAMILY_SOURCES: Dict[str, List[str]] = {
    "code": [
        "common-pile/stackv2_edu_filtered",
        "bigcode/commitpackft",
        "nvidia/Nemotron-SFT-SWE-v3",
        "nvidia/Nemotron-Terminal-Corpus",
        "nebius/SWE-rebench-V2",
        "nebius/SWE-rebench-V2-PRs",
        "nebius/SWE-rebench-openhands-trajectories",
    ],
    "structured_tools": [
        "Agent-Ark/Toucan-1.5M",
        "nvidia/Nemotron-Post-Training-Dataset-v1",
        "nvidia/Nemotron-RL-agent-workplace_assistant",
        "common-pile/stackv2_edu_filtered",
    ],
    "math": [
        "OVHaiLLM/Math-Enrich-Multilingual",
        "nvidia/OpenMathReasoning",
        "open-thoughts/OpenThoughts3-1.2M",
        "common-pile/arxiv_papers_filtered",
    ],
    "science": [
        "nvidia/Nemotron-Science-v1",
        "nvidia/OpenScienceReasoning-2",
        "open-thoughts/OpenThoughts3-1.2M",
        "common-pile/arxiv_papers_filtered",
        "HuggingFaceTB/cosmopedia",
    ],
    "general_prose": [
        "HPLT/HPLT2.0_cleaned",
        "common-pile/news_filtered",
        "common-pile/pressbooks_filtered",
        "common-pile/doab_filtered",
        "HuggingFaceTB/dclm-edu",
        "HuggingFaceTB/cosmopedia",
    ],
    "tech_docs": [
        "common-pile/stackv2_edu_filtered",
        "common-pile/github_archive_filtered",
        "HuggingFaceTB/cosmopedia",
    ],
    "legal": [
        "coastalcph/multi_eurlex",
        "ddrg/super_eurlex",
        "nvidia/Nemotron-Pretraining-Legal-v1",
        "common-pile/caselaw_access_project_filtered",
    ],
    "grounded_chat": [
        "CohereLabs/aya_collection",
        "nvidia/HelpSteer2",
        "common-pile/github_archive_filtered",
    ],
}

# Locked §2.4B Strictly Disjoint OOD-Only Upstreams (NEVER in pool/!)
OOD_ONLY_SOURCES: Dict[str, List[str]] = {
    "grounded_chat": ["OpenAssistant/oasst2"],
    "structured_tools": ["HuggingFaceTB/smoltalk2"],
    "code": ["codeparrot/github-code-clean", "common-pile/python_enhancement_proposals_filtered"],
    "math": ["open-r1/OpenR1-Math-220k"],
    "science": ["common-pile/pubmed_filtered", "qiaojin/PubMedQA"],
    "legal": ["common-pile/usgpo_filtered", "common-pile/regulations_filtered"],
    "tech_docs": ["common-pile/libretexts_filtered", "common-pile/uspto_filtered"],
    "general_prose": [
        "common-pile/project_gutenberg_filtered",
        "common-pile/oercommons_filtered",
        "common-pile/youtube_filtered",
    ],
}

# HPLT/HPLT2.0_cleaned exact HF config slugs for all 16 pinned human languages
HPLT2_CONFIG_BY_LANG: Dict[str, str] = {
    "english": "eng_Latn",
    "chinese": "zho_Hans",
    "japanese": "jpn_Jpan",
    "korean": "kor_Hang",
    "spanish": "spa_Latn",
    "german": "deu_Latn",
    "french": "fra_Latn",
    "russian": "rus_Cyrl",
    "arabic": "ara_Arab",
    "portuguese": "por_Latn",
    "italian": "ita_Latn",
    "hindi": "hin_Deva",
    "vietnamese": "vie_Latn",
    "polish": "pol_Latn",
    "turkish": "tur_Latn",
    "dutch": "nld_Latn",
}

# OVHaiLLM/Math-Enrich-Multilingual exact config slugs (15/16 target languages)
MATH_ENRICH_CONFIG_BY_LANG: Dict[str, str] = {
    "english": "enrich.en",
    "chinese": "enrich.zh",
    "japanese": "enrich.ja",
    "korean": "enrich.ko",
    "spanish": "enrich.es",
    "german": "enrich.de",
    "french": "enrich.fr",
    "russian": "enrich.ru",
    "arabic": "enrich.ar",
    "portuguese": "enrich.pt",
    "italian": "enrich.it",
    "hindi": "enrich.hi",
    "polish": "enrich.pl",
    "turkish": "enrich.tr",
    "dutch": "enrich.nl",
}

# SPDX normalization map for common upstream metadata variants
SPDX_NORMALIZE: Dict[str, str] = {
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "apache-2.0 with llvm-exception": "Apache-2.0 WITH LLVM-exception",
    "cc-by-4.0": "CC-BY-4.0",
    "cc by 4.0": "CC-BY-4.0",
    "cc0-1.0": "CC0-1.0",
    "cc0": "CC0-1.0",
    "public-domain": "Public-Domain",
    "public domain": "Public-Domain",
    "pd": "Public-Domain",
    "bsd-3-clause": "BSD-3-Clause",
    "bsd-2-clause": "BSD-2-Clause",
    "isc": "ISC",
    "0bsd": "0BSD",
    "unlicense": "Unlicense",
}


def normalize_spdx(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    s = str(raw).strip()
    if s in ALLOWED_SPDX_SET:
        return s
    sl = s.lower()
    if sl in SPDX_NORMALIZE:
        return SPDX_NORMALIZE[sl]
    # Strictly disallow any ShareAlike, NonCommercial, NoDerivs, or Copyleft strings
    if any(bad in sl for bad in ("by-sa", "sharealike", "by-nc", "noncommercial", "by-nd", "gpl", "lgpl", "agpl", "mpl", "odc-by", "llama")):
        return None
    if "creativecommons.org/licenses/by/4.0" in sl or "creative commons - attribution" in sl or "cc-by 4.0" in sl:
        return "CC-BY-4.0"
    if "creativecommons.org/publicdomain/zero/1.0" in sl or "cc0 1.0" in sl:
        return "CC0-1.0"
    if "public domain" in sl or "creativecommons.org/publicdomain/mark" in sl:
        return "Public-Domain"
    if "mit license" in sl:
        return "MIT"
    if "apache license 2.0" in sl or "apache-2.0" in sl:
        return "Apache-2.0"
    if "bsd 3-clause" in sl or "bsd-3-clause" in sl:
        return "BSD-3-Clause"
    if "bsd 2-clause" in sl or "bsd-2-clause" in sl:
        return "BSD-2-Clause"
    return None


def assert_roster_disjointness() -> None:
    """Fail-closed sanity check that §2.4A and §2.4B have ZERO upstream overlap."""
    in_set = {r for repos in IN_FAMILY_SOURCES.values() for r in repos}
    ood_set = {r for repos in OOD_ONLY_SOURCES.values() for r in repos}
    overlap = in_set & ood_set
    if overlap:
        raise RuntimeError(f"Roster violation: ood_only_sources overlaps in_family_sources: {sorted(overlap)}")


def estimate_cl100k_tokens(text: str) -> int:
    try:
        import tiktoken  # type: ignore
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text, disallowed_special=()))
    except Exception:
        # Clean deterministic fallback (~3.8 chars/token for mixed prose/code)
        return max(1, int(round(len(text) / 3.8)))


def shard_rel_path(row: Dict[str, Any]) -> str:
    """Selective partitioning: `pool/code/<prog_lang>.parquet` and `pool/<domain>/<lang_or_untagged>.parquet`."""
    dom = str(row["domain"])
    if dom == "code":
        pl = str(row.get("programming_language") or "untagged")
        return f"pool/code/{pl}.parquet"
    lang = str(row.get("language") or "untagged")
    return f"pool/{dom}/{lang}.parquet"


def write_pantry_bundle(
    out_dir: Path,
    pool_rows: Sequence[Dict[str, Any]],
    eval_rows: Sequence[Dict[str, Any]],
    decontam_index: DecontamIndex,
    *,
    default_calib_tokens: str = "4M",
    on_shortfall: str = "cap_and_redistribute",
) -> Dict[str, Any]:
    """Verify, partition, write Parquet shards + eval JSONLs + decontam_index.bin + manifest + SHA256SUMS."""
    assert_roster_disjointness()
    audit = verify_cross_split_and_ood_invariants(pool_rows, eval_rows, decontam_index=decontam_index)

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore
        has_arrow = True
    except ImportError:
        has_arrow = False

    # 1. Partition pool_rows into ONLY populated shards
    by_shard: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in pool_rows:
        by_shard[shard_rel_path(r)].append(r)

    shard_index: Dict[str, Dict[str, Any]] = {}
    written_files: List[Path] = []
    for rel, rows in sorted(by_shard.items()):
        p = out_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if has_arrow:
            # Serialize nested `messages` as JSON string or list-of-struct cleanly for Arrow parity
            norm_rows = []
            for r in rows:
                rr = dict(r)
                if rr.get("messages") is not None:
                    rr["messages"] = json.dumps(rr["messages"], ensure_ascii=False)
                norm_rows.append(rr)
            tbl = pa.Table.from_pylist(norm_rows)
            pq.write_table(tbl, p, compression="zstd")
        else:
            p = p.with_suffix(".jsonl")
            rel = str(p.relative_to(out_dir))
            with p.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        written_files.append(p)
        shard_index[rel] = {
            "rows": len(rows),
            "est_tokens": sum(int(r["est_tokens"]) for r in rows),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }

    # 2. Write eval splits
    eval_by_split: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in eval_rows:
        eval_by_split[str(r["split"])].append(r)
    for sp, fname in [
        ("eval_dev_384", "eval_dev_384.jsonl"),
        ("eval_confirm_1152", "eval_confirm_1152.jsonl"),
        ("eval_diagnostics", "eval_diagnostics_v12.jsonl"),
    ]:
        p = out_dir / fname
        with p.open("w", encoding="utf-8") as f:
            for r in eval_by_split.get(sp, []):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        written_files.append(p)

    eval_union = out_dir / "eval.jsonl"
    with eval_union.open("w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    written_files.append(eval_union)

    # 3. Save hash-only decontam_index.bin
    dec_path = out_dir / "decontam_index.bin"
    dec_sha = decontam_index.save(dec_path)
    written_files.append(dec_path)

    # 4. Materialize drop-in root calib.jsonl from default recipe
    mix_res = run_mix(
        pool_rows,
        default_ptq_recipe(),
        cli_tokens=default_calib_tokens,
        cli_on_shortfall=on_shortfall,
    )
    calib_path = out_dir / "calib.jsonl"
    with calib_path.open("w", encoding="utf-8") as f:
        for item in mix_res["selected"]:
            f.write(json.dumps(item["row"], ensure_ascii=False) + "\n")
    written_files.append(calib_path)

    # 5. Write manifest.json + SHA256SUMS.txt
    manifest = {
        "schema": "eidocal.ptq.manifest.v3",
        "dataset_name": "eidocal-ptq",
        "version": PANTRY_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "token_counter": "tiktoken:cl100k_base",
        "domains": list(DOMAINS),
        "human_languages": list(HUMAN_LANGUAGES),
        "programming_languages": list(PROGRAMMING_LANGUAGES),
        "in_family_upstream_sources": sorted({r for rs in IN_FAMILY_SOURCES.values() for r in rs}),
        "ood_only_upstream_sources": sorted({r for rs in OOD_ONLY_SOURCES.values() for r in rs}),
        "decontam_index_sha256": dec_sha,
        "pool_rows": len(pool_rows),
        "pool_est_tokens": sum(int(r["est_tokens"]) for r in pool_rows),
        "eval_rows": len(eval_rows),
        "shards": shard_index,
        "default_calib_receipt": mix_res["receipt"],
        "verification": audit,
    }
    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    written_files.append(man_path)

    sums_lines = []
    for p in sorted(written_files, key=lambda x: str(x.relative_to(out_dir))):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        sums_lines.append(f"{h}  {p.relative_to(out_dir)}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    assert_roster_disjointness()
    print(
        f"EidoCal-PTQ v{PANTRY_VERSION} builder ready: "
        f"{len({r for rs in IN_FAMILY_SOURCES.values() for r in rs})} in_family upstreams, "
        f"{len({r for rs in OOD_ONLY_SOURCES.values() for r in rs})} disjoint ood_only upstreams (0 overlap)."
    )
