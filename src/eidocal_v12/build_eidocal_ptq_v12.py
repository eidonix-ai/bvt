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
import functools
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from .decontam import DecontamIndex, compute_minhash_sig, minhash_band_keys, minhash_jaccard
from .eidocal_mix import _normalize_row_for_jsonl, _order_rows_for_arrow_jsonl, default_ptq_recipe, run_mix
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

# Locked §2.4A In-Family Upstreams (1:1 authoritative roster — strictly disjoint from OOD_ONLY_SOURCES!)
IN_FAMILY_SOURCES: Dict[str, List[str]] = {
    "code": [
        "common-pile/stackv2_edu_filtered",
        "bigcode/commitpackft",
        "nvidia/Nemotron-SFT-SWE-v3",
        "nvidia/Nemotron-Terminal-Corpus",
        "nebius/SWE-rebench-V2",
        "nvidia/HelpSteer3",
    ],
    "structured_tools": [
        "Agent-Ark/Toucan-1.5M",
        "nvidia/Nemotron-Post-Training-Dataset-v1",
        "bigcode/commitpackft",
        "common-pile/stackv2_edu_filtered",
    ],
    "math": [
        "OVHaiLLM/Math-Enrich-Multilingual",
        "nvidia/OpenMathReasoning",
        "common-pile/arxiv_papers_filtered",
    ],
    "science": [
        "nvidia/OpenScienceReasoning-2",
        "common-pile/arxiv_papers_filtered",
        "nvidia/HelpSteer3",
    ],
    "general_prose": [
        "PleIAs/common_corpus",
        "common-pile/news_filtered",
        "common-pile/pressbooks_filtered",
        "common-pile/doab_filtered",
        "HuggingFaceTB/cosmopedia",
    ],
    "tech_docs": [
        "common-pile/stackv2_edu_filtered",
        "common-pile/github_archive_filtered",
        "nvidia/HelpSteer2",
    ],
    "legal": [
        "coastalcph/multi_eurlex",
        "nvidia/Nemotron-Pretraining-Legal-v1",
        "common-pile/caselaw_access_project_filtered",
    ],
    "grounded_chat": [
        "CohereLabs/aya_collection",
        "nvidia/HelpSteer2",
        "nvidia/HelpSteer3",
    ],
}

# Locked §2.4B Strictly Disjoint OOD-Only Upstreams (NEVER in pool/!)
OOD_ONLY_SOURCES: Dict[str, List[str]] = {
    "grounded_chat": ["OpenAssistant/oasst2", "CohereLabs/aya_evaluation_suite"],
    "structured_tools": ["HuggingFaceTB/smoltalk2"],
    "code": ["bigcode/the-stack-smol-xl", "common-pile/python_enhancement_proposals_filtered"],
    "math": ["open-r1/OpenR1-Math-220k"],
    "science": ["common-pile/pubmed_filtered"],
    "legal": ["common-pile/usgpo_filtered"],
    "tech_docs": ["common-pile/libretexts_filtered"],
    "general_prose": ["common-pile/project_gutenberg_filtered"],
}

# Upstream licensor & license URI metadata for CC-BY-4.0 §3(a)(1) & Apache-2.0 attribution compliance
UPSTREAM_ATTRIBUTION: Dict[str, Tuple[str, str]] = {
    "OpenAssistant/oasst2": ("LAION / OpenAssistant Contributors", "https://www.apache.org/licenses/LICENSE-2.0"),
    "CohereLabs/aya_evaluation_suite": ("Cohere Labs / Aya Contributors (OOD Multilingual Evaluation Suite)", "https://www.apache.org/licenses/LICENSE-2.0"),
    "bigcode/the-stack-smol-xl": ("BigCode Project Contributors (OOD Polyglot Code, per-row permissive SPDX)", "Per-row SPDX (MIT / Apache-2.0 / BSD / ISC)"),
    "HuggingFaceTB/smoltalk2": ("Hugging Face (SmolTalk2 smolagents_toolcalling_traces_think)", "https://www.apache.org/licenses/LICENSE-2.0"),
    "open-r1/OpenR1-Math-220k": ("Hugging Face Open-R1 Contributors", "https://www.apache.org/licenses/LICENSE-2.0"),
    "bigcode/commitpackft": ("BigCode Project Contributors (per-row permissive SPDX)", "Per-row SPDX (MIT / Apache-2.0 / BSD / ISC)"),
    "common-pile/stackv2_edu_filtered": ("Common Pile / BigCode Stack v2 Authors (per-row permissive SPDX)", "Per-row SPDX (MIT / Apache-2.0 / BSD / ISC)"),
    "common-pile/github_archive_filtered": ("Common Pile / GitHub Archive Contributors (per-row permissive SPDX)", "Per-row SPDX (MIT / Apache-2.0 / BSD / ISC)"),
    "common-pile/arxiv_papers_filtered": ("Common Pile / arXiv Authors (per-row CC-BY-4.0 / CC0 / Public-Domain)", "Per-row SPDX (CC-BY-4.0 / CC0-1.0 / Public-Domain)"),
    "common-pile/pubmed_filtered": ("Common Pile / PubMed Central Open Access Authors", "Per-row SPDX (CC-BY-4.0 / CC0-1.0 / Public-Domain)"),
    "common-pile/libretexts_filtered": ("Common Pile / LibreTexts Contributors", "Per-row SPDX (CC-BY-4.0 / CC0-1.0 / Public-Domain)"),
    "common-pile/news_filtered": ("Common Pile / Open News Contributors", "Per-row SPDX (CC-BY-4.0 / CC0-1.0 / Public-Domain)"),
    "common-pile/pressbooks_filtered": ("Common Pile / Pressbooks Open Textbooks Authors", "Per-row SPDX (CC-BY-4.0 / CC0-1.0 / Public-Domain)"),
    "common-pile/doab_filtered": ("Common Pile / Directory of Open Access Books Authors", "Per-row SPDX (CC-BY-4.0 / CC0-1.0 / Public-Domain)"),
    "common-pile/project_gutenberg_filtered": ("Project Gutenberg / Common Pile (Public Domain Works)", "https://creativecommons.org/publicdomain/mark/1.0/"),
    "common-pile/usgpo_filtered": ("U.S. Government Publishing Office / Common Pile (Public Domain)", "https://creativecommons.org/publicdomain/mark/1.0/"),
    "common-pile/python_enhancement_proposals_filtered": ("Python Software Foundation / PEP Authors (Public Domain / CC0-1.0)", "https://creativecommons.org/publicdomain/mark/1.0/"),
    "common-pile/caselaw_access_project_filtered": ("Harvard Law School Caselaw Access Project / Common Pile (Public Domain)", "https://creativecommons.org/publicdomain/mark/1.0/"),
    "nvidia/Nemotron-SFT-SWE-v3": ("NVIDIA Corporation", "https://creativecommons.org/licenses/by/4.0/"),
    "nvidia/Nemotron-Terminal-Corpus": ("NVIDIA Corporation", "https://creativecommons.org/licenses/by/4.0/"),
    "nebius/SWE-rebench-V2": ("Nebius AI (per-row permissive repository SPDX)", "Per-row SPDX (MIT / Apache-2.0 / BSD-3-Clause / ISC)"),
    "Agent-Ark/Toucan-1.5M": ("Agent-Ark Contributors", "https://www.apache.org/licenses/LICENSE-2.0"),
    "nvidia/Nemotron-Post-Training-Dataset-v1": ("NVIDIA Corporation", "https://creativecommons.org/licenses/by/4.0/"),
    "OVHaiLLM/Math-Enrich-Multilingual": ("OVHcloud AI Contributors", "https://www.apache.org/licenses/LICENSE-2.0"),
    "nvidia/OpenMathReasoning": ("NVIDIA Corporation", "https://creativecommons.org/licenses/by/4.0/"),
    "nvidia/OpenScienceReasoning-2": ("NVIDIA Corporation", "https://creativecommons.org/licenses/by/4.0/"),
    "HuggingFaceTB/cosmopedia": ("Hugging Face (Cosmopedia web_samples_v2)", "https://www.apache.org/licenses/LICENSE-2.0"),
    "coastalcph/multi_eurlex": ("European Union (EUR-Lex, Decision 2011/833/EU) / CoastalNLP", "https://creativecommons.org/licenses/by/4.0/"),
    "nvidia/Nemotron-Pretraining-Legal-v1": ("NVIDIA Corporation", "https://creativecommons.org/licenses/by/4.0/"),
    "CohereLabs/aya_collection": ("Cohere Labs / Aya Contributors (aya_dataset)", "https://www.apache.org/licenses/LICENSE-2.0"),
    "nvidia/HelpSteer2": ("NVIDIA Corporation", "https://creativecommons.org/licenses/by/4.0/"),
    "nvidia/HelpSteer3": ("NVIDIA Corporation", "https://creativecommons.org/licenses/by/4.0/"),
    "PleIAs/common_corpus": ("Pleias / Common Corpus Contributors (Public-Domain & CC0-1.0 Written texts)", "https://creativecommons.org/publicdomain/zero/1.0/"),
}

_SPDX_TO_URI: Dict[str, str] = {
    "MIT": "https://opensource.org/licenses/MIT",
    "Apache-2.0": "https://www.apache.org/licenses/LICENSE-2.0",
    "Apache-2.0 WITH LLVM-exception": "https://spdx.org/licenses/Apache-2.0.html",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "Public-Domain": "https://creativecommons.org/publicdomain/mark/1.0/",
    "BSD-3-Clause": "https://opensource.org/licenses/BSD-3-Clause",
    "BSD-2-Clause": "https://opensource.org/licenses/BSD-2-Clause",
    "ISC": "https://opensource.org/licenses/ISC",
    "0BSD": "https://opensource.org/licenses/0BSD",
    "Unlicense": "https://unlicense.org/",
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


_FORBIDDEN_SPDX_RE = re.compile(
    r"(?:by[\s_-]?sa|share[\s_-]?alike|by[\s_-]?nc|non[\s_-]?commercial|by[\s_-]?nd|no[\s_-]?deriv|"
    r"\b(?:gpl|lgpl|agpl|mpl|epl|eupl|cddl|sspl|bsl|gfdl|openmdw|odc|llama|kimi|qwen|proprietary|modified)\b|"
    r"\bnot\s+in\s+the\s+public\s+domain\b)",
    re.IGNORECASE,
)


def normalize_spdx(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    s = str(raw).strip()
    if s in ALLOWED_SPDX_SET:
        return s
    sl = re.sub(r"\s+", " ", s.lower()).strip()
    if sl in SPDX_NORMALIZE:
        return SPDX_NORMALIZE[sl]
    # Fail closed on ANY copyleft, ShareAlike, NonCommercial, NoDerivs, modified, or compound AND/WITH license
    if _FORBIDDEN_SPDX_RE.search(sl):
        return None
    if (" and " in sl or " with " in sl) and sl != "apache-2.0 with llvm-exception":
        return None
    if sl in (
        "apache license, version 2.0",
        "apache license version 2.0",
        "apache license 2.0",
        "apache 2",
        "the apache license, version 2.0",
    ) or sl.startswith("https://www.apache.org/licenses/license-2.0"):
        return "Apache-2.0"
    if sl in (
        "mit license",
        "the mit license",
        "the mit license (mit)",
        "expat",
    ):
        return "MIT"
    if sl in (
        "creative commons attribution 4.0",
        "creative commons attribution 4.0 international",
        "creative commons attribution 4.0 international license",
        "creative commons - attribution 4.0",
        "cc by 4.0",
        "cc-by 4.0",
    ) or re.fullmatch(
        r"(?:creative commons\s*-\s*attribution\s*-\s*)?https?://creativecommons\.org/licenses/by/4\.0/?(?:legalcode)?",
        sl,
    ):
        return "CC-BY-4.0"
    if sl in (
        "cc0 1.0",
        "cc0 1.0 universal",
        "creative commons zero v1.0 universal",
    ) or re.fullmatch(
        r"(?:creative commons\s*-\s*cc0(?:\s*1\.0)?\s*-\s*)?https?://creativecommons\.org/publicdomain/zero/1\.0/?(?:legalcode)?",
        sl,
    ):
        return "CC0-1.0"
    if sl in (
        "public domain",
        "public domain mark 1.0",
        "us government work",
        "u.s. government work",
    ) or re.fullmatch(
        r"(?:public domain(?:\s*-\s*)?)?https?://creativecommons\.org/publicdomain/mark/1\.0/?",
        sl,
    ):
        return "Public-Domain"
    if sl in ("bsd 3-clause", "bsd 3-clause license", "bsd-3-clause", "new bsd license"):
        return "BSD-3-Clause"
    if sl in ("bsd 2-clause", "bsd 2-clause license", "bsd-2-clause", "simplified bsd license"):
        return "BSD-2-Clause"
    if sl in ("isc license", "isc"):
        return "ISC"
    if sl in ("0bsd", "bsd zero clause license"):
        return "0BSD"
    if sl in ("unlicense", "the unlicense"):
        return "Unlicense"
    return None


def assert_roster_disjointness() -> None:
    """Fail-closed sanity check that §2.4A and §2.4B have ZERO upstream overlap."""
    in_set = {r for repos in IN_FAMILY_SOURCES.values() for r in repos}
    ood_set = {r for repos in OOD_ONLY_SOURCES.values() for r in repos}
    overlap = in_set & ood_set
    if overlap:
        raise RuntimeError(f"Roster violation: ood_only_sources overlaps in_family_sources: {sorted(overlap)}")


@functools.lru_cache(maxsize=1)
def _get_tiktoken_enc() -> Tuple[Any, str]:
    try:
        import tiktoken  # type: ignore
        return tiktoken.get_encoding("cl100k_base"), "tiktoken:cl100k_base"
    except Exception:
        return None, "heuristic:chars_div_3.8"


def estimate_cl100k_tokens(text: str) -> int:
    enc, _ = _get_tiktoken_enc()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return max(1, int(round(len(text) / 3.8)))


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


_APACHE_2_LICENSE_TEXT = """                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, patent trademark,
          and attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright notice to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including without limitation any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      governing terms of use and assume any risks associated with Your
      exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and accept support, fees, or additional liability obligations
      and/or rights consistent with this License. However, in accepting
      such obligations, You may act only on Your own behalf and on Your
      own sole responsibility, not on behalf of any other Contributor,
      and only if You agree to indemnify, defend, and hold each Contributor
      harmless for any liability incurred by, or claims asserted against,
      such Contributor by reason of your accepting any such warranty or
      additional liability.

   END OF TERMS AND CONDITIONS

   Copyright 2026 Eidonix / BVT Contributors
"""


def shard_rel_path(row: Dict[str, Any]) -> str:
    """Selective partitioning: `pool/code/<prog_lang>.parquet` and `pool/<domain>/<lang_or_untagged>.parquet`."""
    dom = str(row["domain"])
    if dom == "code":
        pl = str(row.get("programming_language") or "untagged")
        return f"pool/code/{pl}.parquet"
    lang = str(row.get("language") or "untagged")
    return f"pool/{dom}/{lang}.parquet"


def _get_pantry_arrow_schema(pa: Any) -> Any:
    """Explicit canonical PyArrow schema so every selective shard shares identical column types.

    Without an explicit schema, all-None columns in a single shard (e.g., `language` in
    `pool/code/*.parquet` or `programming_language` in `pool/general_prose/*.parquet`) are
    inferred as `pa.null()`, which causes `datasets.load_dataset("parquet", data_files="pool/**/*.parquet")`
    to fail with `TypeError: Couldn't cast array of type string to null`.
    """
    return pa.schema([
        ("row_id", pa.string()),
        ("v11_row_id", pa.string()),
        ("split", pa.string()),
        ("source_tier", pa.string()),
        ("domain", pa.string()),
        ("sub_domain", pa.string()),
        ("format", pa.string()),
        ("language", pa.string()),
        ("programming_language", pa.string()),
        ("n_turns", pa.int64()),
        ("has_tools", pa.bool_()),
        ("length_bucket", pa.string()),
        ("est_tokens", pa.int64()),
        ("text", pa.string()),
        ("messages", pa.string()),
        ("tools_json", pa.string()),
        ("context_files_json", pa.string()),
        ("source_dataset", pa.string()),
        ("source_revision", pa.string()),
        ("source_url", pa.string()),
        ("license_spdx", pa.string()),
        ("synthetic_origin", pa.string()),
        ("lineage_group", pa.string()),
        ("sha256", pa.string()),
    ])


def _build_credits_and_notice(
    pool_rows: Sequence[Dict[str, Any]],
    eval_rows: Sequence[Dict[str, Any]],
) -> Tuple[str, str]:
    """Generate attribution-complete CREDITS_AND_LICENSES.md and NOTICE from exact realized rows."""
    by_src: Dict[Tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    for r in list(pool_rows) + list(eval_rows):
        key = (str(r["source_tier"]), str(r["source_dataset"]), str(r.get("source_revision") or "HEAD"))
        by_src[key]["rows"] += 1
        by_src[key]["tokens"] += int(r["est_tokens"])
        by_src[key][f"lic:{r['license_spdx']}"] += 1

    lines = [
        f"# EidoCal-PTQ v{PANTRY_VERSION} — Upstream Credits & License Provenance",
        "",
        f"Every row in `EidoCal-PTQ v{PANTRY_VERSION}` is strictly filtered against the non-copyleft permissive",
        "SPDX allowlist (`MIT`, `Apache-2.0`, `Apache-2.0 WITH LLVM-exception`, `CC-BY-4.0`, `CC0-1.0`,",
        "`Public-Domain`, `BSD-3-Clause`, `BSD-2-Clause`, `ISC`, `0BSD`, `Unlicense`) and scanned for",
        "conflicting in-file license headers before admission. No ShareAlike, NonCommercial, GPL/LGPL/AGPL,",
        "MPL, ODC-By, or research-only corpora are included.",
        "",
        "## Modifications Notice (CC-BY-4.0 §3(a)(1)(B) & Apache-2.0 §4(b))",
        "Rows derived from upstream datasets were filtered for permissive licensing, deduplicated,",
        "decontaminated against public evaluation benchmarks, redacted for personal email PII,",
        "and reformatted into the canonical `eidocal.ptq.v1.2` Parquet/JSONL chat schema with",
        "isolated `reasoning_content` fields (without truncating complete documents or reasoning traces).",
        "",
        "## Realized Upstream Breakdown",
        "",
        "| Tier | Upstream Dataset | Licensor / Attribution | Pinned Revision | Rows | Est. Tokens | Realized SPDX | License URI |",
        "|---|---|---|---|---:|---:|---|---|",
    ]
    notice_lines = [
        f"EidoCal-PTQ v{PANTRY_VERSION}",
        "Copyright (c) 2026 Eidonix / BVT Contributors",
        "",
        "This dataset compilation and its curation/verification tooling are distributed under",
        "the Apache License, Version 2.0 (full text in LICENSE). Individual rows carry their exact",
        "upstream attribution and SPDX identifier in the `source_dataset`, `source_revision`,",
        "`source_url`, and `license_spdx` columns.",
        "",
        "Modifications made (CC-BY-4.0 §3(a)(1)(B)): permissive license filtering, deduplication,",
        "benchmark decontamination, personal email redaction, and schema/thinking-tag normalization.",
        "",
        "Realized upstream sources included in this build:",
        "",
    ]
    for (tier, src, rev), cnt in sorted(by_src.items()):
        lics = sorted(k[4:] for k in cnt if k.startswith("lic:"))
        lic_str = ", ".join(lics)
        fallback_uri = _SPDX_TO_URI[lics[0]] if len(lics) == 1 and lics[0] in _SPDX_TO_URI else f"Per-row SPDX ({lic_str})"
        licensor, lic_uri = UPSTREAM_ATTRIBUTION.get(
            src,
            ("Original Upstream Authors (per-row license_spdx & source_url)", fallback_uri),
        )
        lines.append(
            f"| `{tier}` | `{src}` | {licensor} | `{rev[:12]}` | {cnt['rows']:,} | {cnt['tokens']:,} | {lic_str} | {lic_uri} |"
        )
        notice_lines.append(
            f"- {src} | Licensor: {licensor} | rev {rev[:12]} ({tier}) | {cnt['rows']:,} rows [{lic_str}] | {lic_uri}"
        )

    return "\n".join(lines) + "\n", "\n".join(notice_lines) + "\n"


def write_pantry_bundle(
    out_dir: Path,
    pool_rows: Sequence[Dict[str, Any]],
    eval_rows: Sequence[Dict[str, Any]],
    decontam_index: DecontamIndex,
    *,
    default_calib_tokens: str = "4M",
    on_shortfall: str = "cap_and_redistribute",
    extra_manifest: Optional[Dict[str, Any]] = None,
    pool_sigs: Optional[Sequence[Tuple[int, ...]]] = None,
    eval_sigs: Optional[Sequence[Tuple[int, ...]]] = None,
) -> Dict[str, Any]:
    """Verify, partition, write Parquet shards + eval JSONLs + decontam_index.bin + LICENSE + manifest + SHA256SUMS."""
    assert_roster_disjointness()
    audit = verify_cross_split_and_ood_invariants(
        pool_rows,
        eval_rows,
        decontam_index=decontam_index,
        pool_sigs=pool_sigs,
        eval_sigs=eval_sigs,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    # Prune stale pool/ shards when overwriting an existing directory
    pool_dir = out_dir / "pool"
    if pool_dir.exists():
        shutil.rmtree(pool_dir)
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore
        has_arrow = True
        arrow_schema = _get_pantry_arrow_schema(pa)
        schema_fields = arrow_schema.names
    except ImportError:
        has_arrow = False
        arrow_schema = None
        schema_fields = []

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
            norm_rows = []
            for r in rows:
                rr = {k: r.get(k) for k in schema_fields}
                if rr.get("messages") is not None and not isinstance(rr["messages"], str):
                    rr["messages"] = json.dumps(rr["messages"], ensure_ascii=False)
                norm_rows.append(rr)
            tbl = pa.Table.from_pylist(norm_rows, schema=arrow_schema)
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
            "sha256": _sha256_file_stream(p),
        }

    # 2. Write eval splits (with Arrow-uniform message field normalization!)
    eval_by_split: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in eval_rows:
        eval_by_split[str(r["split"])].append(_normalize_row_for_jsonl(r))
    for sp, fname in [
        ("eval_dev_384", "eval_dev_384.jsonl"),
        ("eval_confirm_1152", "eval_confirm_1152.jsonl"),
        ("eval_diagnostics", "eval_diagnostics_v12.jsonl"),
    ]:
        p = out_dir / fname
        ordered_sp = _order_rows_for_arrow_jsonl(eval_by_split.get(sp, []))
        with p.open("w", encoding="utf-8") as f:
            for r in ordered_sp:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        written_files.append(p)

    eval_union = out_dir / "eval.jsonl"
    ordered_union = _order_rows_for_arrow_jsonl([_normalize_row_for_jsonl(r) for r in eval_rows])
    with eval_union.open("w", encoding="utf-8") as f:
        for r in ordered_union:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    written_files.append(eval_union)

    # 3. Save hash-only decontam_index.bin
    dec_path = out_dir / "decontam_index.bin"
    dec_sha = decontam_index.save(dec_path)
    written_files.append(dec_path)

    # 4. Materialize drop-in root calib.jsonl from default recipe (Arrow-uniform schema!)
    mix_res = run_mix(
        pool_rows,
        default_ptq_recipe(),
        cli_tokens=default_calib_tokens,
        cli_on_shortfall=on_shortfall,
    )
    calib_path = out_dir / "calib.jsonl"
    calib_out_rows: List[Dict[str, Any]] = []
    for item in mix_res["selected"]:
        out_row = _normalize_row_for_jsonl(item["row"])
        out_row["target_effort"] = item["target_effort"]
        calib_out_rows.append(out_row)
    calib_out_rows = _order_rows_for_arrow_jsonl(calib_out_rows)
    with calib_path.open("w", encoding="utf-8") as f:
        for out_row in calib_out_rows:
            f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
    written_files.append(calib_path)

    # Fail-closed PyArrow JSONL validation across ALL 5 slices so `datasets.load_dataset(..., "slices")` never crashes!
    if has_arrow:
        import pyarrow.json as paj  # type: ignore
        for fname in ("calib.jsonl", "eval.jsonl", "eval_dev_384.jsonl", "eval_confirm_1152.jsonl", "eval_diagnostics_v12.jsonl"):
            jp = out_dir / fname
            if jp.is_file() and jp.stat().st_size > 0:
                paj.read_json(jp)

    # 4b. Write CREDITS_AND_LICENSES.md, NOTICE, and Apache-2.0 LICENSE
    credits_md, notice_txt = _build_credits_and_notice(pool_rows, eval_rows)
    credits_path = out_dir / "CREDITS_AND_LICENSES.md"
    credits_path.write_text(credits_md, encoding="utf-8")
    written_files.append(credits_path)
    notice_path = out_dir / "NOTICE"
    notice_path.write_text(notice_txt, encoding="utf-8")
    written_files.append(notice_path)
    license_path = out_dir / "LICENSE"
    license_path.write_text(_APACHE_2_LICENSE_TEXT, encoding="utf-8")
    written_files.append(license_path)

    # 5. Write manifest.json + SHA256SUMS.txt (strictly AFTER all extra_manifest fields!)
    _, tok_counter_name = _get_tiktoken_enc()
    manifest: Dict[str, Any] = {
        "schema": "eidocal.ptq.manifest.v3",
        "dataset_name": "eidocal-ptq",
        "version": PANTRY_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "token_counter": tok_counter_name,
        "domains": list(DOMAINS),
        "human_languages": list(HUMAN_LANGUAGES),
        "programming_languages": list(PROGRAMMING_LANGUAGES),
        "in_family_upstream_sources": sorted({str(r["source_dataset"]) for r in pool_rows}),
        "ood_only_upstream_sources": sorted({str(r["source_dataset"]) for r in eval_rows if r.get("source_tier") == "ood_only"}),
        "decontam_index_sha256": dec_sha,
        "pool_rows": len(pool_rows),
        "pool_est_tokens": sum(int(r["est_tokens"]) for r in pool_rows),
        "eval_rows": len(eval_rows),
        "shards": shard_index,
        "default_calib_receipt": mix_res["receipt"],
        "verification": audit,
    }
    if extra_manifest:
        manifest.update(extra_manifest)
    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    written_files.append(man_path)

    sums_lines = []
    for p in sorted(written_files, key=lambda x: str(x.relative_to(out_dir))):
        h = _sha256_file_stream(p)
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
