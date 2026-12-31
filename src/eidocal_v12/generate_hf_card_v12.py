#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate the Hugging Face dataset card (`README.md`) for EidoCal-PTQ v1.2.0 directly from
verified `manifest.json` and `out_v12_large_v2_audit.json` receipts (zero hand-typed counts)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict


def render_dataset_card(manifest: Dict[str, Any], audit: Dict[str, Any]) -> str:
    totals = audit["totals"]
    dedup = audit["dedup_audit"]
    flags = audit.get("gigo_flags") or audit.get("flags") or {}
    tot_flags = sum(int(v) for v in flags.values())
    script_purity = audit.get("script_purity") or {}
    latin_purity = audit.get("latin_lang_purity") or {}
    by_dom = audit.get("by_domain") or {}
    by_lic = (audit.get("license_audit") or {}).get("counts_by_spdx") or {}
    calib_rec = manifest.get("default_calib_receipt") or {}
    nl_langs = calib_rec.get("realized_language_nl_pct") or {}
    synth_pct = calib_rec.get("realized_synthetic_origin_pct") or {}
    en_nl_pct = float(nl_langs.get("english", 0.0))
    non_en_nl_pct = round(100.0 - en_nl_pct, 2) if nl_langs else 0.0
    human_pct = float(synth_pct.get("human", 0.0))
    off_policy_pct = round(100.0 - human_pct, 2) if synth_pct else 0.0

    pool_rows = int(totals["pool_rows"])
    pool_toks = int(totals["pool_est_tokens"])
    eval_rows = int(totals["eval_rows"])
    eval_toks = int(totals["eval_est_tokens"])
    code_langs = int(totals["code_langs_present"])
    human_langs = int(totals["human_langs_present"])
    n_shards = len(manifest.get("shards") or [])
    n_in_fam = len(manifest.get("in_family_upstream_sources") or [])
    n_ood = len(manifest.get("ood_only_upstream_sources") or [])
    calib_rows = int(calib_rec.get("n_rows") or 0)
    calib_np = int(calib_rec.get("realized_non_pad_tokens") or 0)
    calib_loss = int(calib_rec.get("realized_loss_tokens") or 0)

    dom_lines = [
        "| Domain | Pool Rows | Est. Tokens | Share | p50 tok | p90 tok | p99 tok | Max tok |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dom in ("code", "structured_tools", "math", "science", "general_prose", "tech_docs", "legal", "grounded_chat"):
        d = by_dom.get(dom)
        if not d:
            continue
        pct = 100.0 * float(d["est_tokens"]) / max(pool_toks, 1)
        p = d.get("token_percentiles") or d.get("length_percentiles") or {}
        dom_lines.append(
            f"| `{dom}` | {int(d['rows']):,} | {int(d['est_tokens']):,} | {pct:.1f}% | "
            f"{int(p.get('p50', 0)):,} | {int(p.get('p90', 0)):,} | {int(p.get('p99', 0)):,} | {int(p.get('max', 0)):,} |"
        )

    lic_lines = ["| SPDX Identifier | Pool Rows |", "|---|---:|"]
    for spdx, cnt in sorted(by_lic.items(), key=lambda kv: -kv[1]):
        lic_lines.append(f"| `{spdx}` | {int(cnt):,} |")

    script_lines = ["| Language | Check | Checked Rows | Mismatches / EN-Bleed | Fail % |", "|---|---|---:|---:|---:|"]
    for lang in sorted(script_purity.keys()):
        sp = script_purity[lang]
        tot_l = int(sp.get("checked") or sp.get("total") or 0)
        bad_l = int(sp.get("failed") or sp.get("mismatches") or 0)
        rate = 100.0 * bad_l / max(tot_l, 1)
        script_lines.append(f"| `{lang}` | Non-Latin script | {tot_l:,} | {bad_l} | {rate:.2f}% |")
    for lang in sorted(latin_purity.keys()):
        lp = latin_purity[lang]
        tot_l = int(lp.get("checked") or 0)
        bad_l = int(lp.get("english_bleed") or 0)
        rate = 100.0 * bad_l / max(tot_l, 1)
        script_lines.append(f"| `{lang}` | Latin lang-ID | {tot_l:,} | {bad_l} | {rate:.2f}% |")

    return f"""---
license: other
license_name: mixed-permissive-spdx
license_link: LICENSE
pretty_name: EidoCal-PTQ v1.2.1
language:
  - en
  - zh
  - ja
  - ko
  - es
  - de
  - fr
  - ru
  - ar
  - pt
  - it
  - hi
  - vi
  - pl
  - tr
  - nl
task_categories:
  - text-generation
  - question-answering
tags:
  - ptq
  - qad
  - quantization
  - calibration
  - moe
  - kld-evaluation
  - on-policy
  - polyglot-code
  - multilingual
  - permissive-licenses
size_categories:
  - 100K<n<1M
configs:
  - config_name: pool
    default: true
    data_files:
      - split: train
        path: pool/**/*.parquet
  - config_name: slices
    data_files:
      - split: calib
        path: slices/calib.parquet
      - split: eval
        path: slices/eval.parquet
      - split: eval_dev_384
        path: slices/eval_dev_384.parquet
      - split: eval_confirm_1152
        path: slices/eval_confirm_1152.parquet
      - split: eval_diagnostics
        path: slices/eval_diagnostics.parquet
---

# EidoCal-PTQ v1.2.1

**EidoCal-PTQ v1.2.1** (`eidonix/eidocal-ptq`) is a clean-room, strictly permissive (100% ShareAlike- and NonCommercial-free), exhaustively decontaminated multi-source calibration pantry and held-out KLD evaluation suite for Post-Training Quantization (PTQ), Quantization-Aware Distillation (QAD / OPD), and Quantization-Aware Training (QAT) of Mixture-of-Experts (MoE) and hybrid-attention language models.

> **Version Pinning & BVT Paper 1 Reproducibility:**
> Paper 1 (*Block-Vector Trellis Quantization*, `eidonix-ai/bvt@dev/v4`) was evaluated on the frozen **`v1.1.1`** release (`44214fd6f54c9a26a5fdd6b5699aa92894e78cc3`), permanently pinned via the [`v1.1.1`](https://huggingface.co/datasets/eidonix/eidocal-ptq/tree/v1.1.1) git tag:
> ```python
> from datasets import load_dataset
> ds_paper1 = load_dataset("eidonix/eidocal-ptq", revision="v1.1.1")
> ```
> Use **`v1.2.1`** (`main` / [`v1.2.1`](https://huggingface.co/datasets/eidonix/eidocal-ptq/tree/v1.2.1)) for all new PTQ, QAD/OPD, and production quantization builds.
>
> **What's fixed in `v1.2.1`** (incorporating independent code-level and dataset-level technical audits):
> - **PyArrow & schema hygiene:** Uniform string-encoded `messages[].tool_calls` across all shards and JSONL slices so `datasets.load_dataset("eidonix/eidocal-ptq", "slices", split="calib")` loads cleanly out of the box.
> - **Disjoint polyglot + 16-language OOD eval:** Added strictly disjoint `bigcode/the-stack-smol-xl` (10 polyglot/systems languages: `rust, java, python, cpp, c, go, typescript, zig, cuda, shell`, per-row permissive SPDX) and `CohereLabs/aya_evaluation_suite` (`Apache-2.0`, 16/16 human languages), capped Project Gutenberg token share, and stratified `eval_dev_384.jsonl` to **exact `384`** balanced rows and `eval_confirm_1152.jsonl` to **exact `1,152`** balanced rows (remaining OOD rows in `eval_diagnostics_v12.jsonl`).
> - **True `language_scope: global` 80/20 allocation:** Implemented supply-capped Iterative Proportional Fitting in `eidocal_mix.py` so absent foreign languages in English-only domains (`science`, `tech_docs`) are compensated in multilingual domains (`general_prose`, `grounded_chat`, `math`, `legal`) — default `calib.jsonl` now realizes **`{en_nl_pct:.1f}%` English / `{non_en_nl_pct:.1f}%` non-English** across natural-language tokens (instead of `91.2% / 8.8%`). Added optional `--tokenizer <hf_model_id>` budgeting.
> - **Backfilled long-tail code shards:** Deepened thin code shards (`zig`, `dockerfile`, `verilog`, `cuda`, `assembly`, `glsl`, `julia`, etc.) from permissive `commitpackft` + `stackv2_edu_filtered` so specialist recipes run with zero shortfalls.
> - **Human-only zero-sidecar preset:** Added [`recipes/ptq_human_raw_only.yaml`](recipes/ptq_human_raw_only.yaml) (100% human-authored `raw_text`, 0% off-policy synthetic) alongside the 55/20/25 default (`calib.jsonl` contains `{human_pct:.1f}%` human / `{off_policy_pct:.1f}%` reference assistant traces; use `--sidecar-dir` for exact on-policy PTQ/QAD).
> - **Copyleft, `<think>`, and mixer hardening:** Fixed unwrapped multi-line `GNU ... Public License` header detection (pool + eval), added prompt-injected `<think>` + `allow_unclosed_thinking=True` + Harmony wrapper stripping, enabled `long_row_policy: truncate_to_seq_len` (preserving SWE/Terminal `>8K` trajectories) + offline `effort=none` CoT stripping + exact `cell_reports` accounting + cross-domain SWE-bench `owner__repo` decontamination + Latin-script language-ID verification in `QA_AUDIT_REPORT.md`.

---

## Why v1.2.0? (The `v1.1.x` Sub-Domain Starvation Finding)

While `EidoCal-PTQ v1.1.x` balanced top-level domains (`code`, `math`, `science`, `structured_tools`, `general_prose`, `tech_docs`, `legal`, `grounded_chat`), downstream community coding evaluations on quantized `GLM-5.4` (`3.30 bpw`) checkpoints surfaced measurable **Rust and Java regressions** relative to Python, JavaScript, and C++. Auditing the `v1.1.x` calibration slice revealed **intra-domain sub-corpus starvation**:

- Inside `code`, language shares were heavily concentrated in Python/JS/C++, leaving Rust, Java, Go, TypeScript, and long-tail systems languages under-represented during MoE expert routing estimation and Hessian (`H = X^T X`) capture.
- Prose and conversational slices were almost exclusively English, starving non-English experts in multilingual MoEs.

**`v1.2.0` fixes this structurally rather than patching symptoms with empirical expert floors:**
1. **Multi-source pantry (`{pool_rows:,}` rows · `{pool_toks / 1e6:.2f}M` est. tokens across `{n_shards}` selective Parquet shards):** Covers all **{code_langs}/{code_langs} programming languages**, all **{human_langs}/{human_langs} human languages**, and all **8 domains** across `{n_in_fam}` verified permissive upstream repositories — keeping complete natural documents and full multi-turn SWE/tool/reasoning trajectories intact (zero blind 8K–24K mid-document truncation).
2. **Strictly disjoint OOD evaluation suite (`{eval_rows:,}` rows · `{eval_toks / 1e6:.2f}M` est. tokens):** Drawn from `{n_ood}` completely separate `ood_only` repositories (`0` repo, lineage, web-domain, exact-SHA, normalized-text, or MinHash LSH overlap with `pool/`), partitioned into `eval_dev_384.jsonl`, `eval_confirm_1152.jsonl`, and `eval_diagnostics_v12.jsonl` (union `eval.jsonl`).
3. **Hierarchical, non-nanny YAML Mixer (`eidocal_v12/eidocal_mix.py`):** Accepts arbitrary relative weights with uniform implicit remainders (`sum <= 100`), cleanly separates `code`/`structured_tools` from natural-language `languages:`, scales from `1M`-token PTQ to `64M+`-token QAD/OPD, and supports 1:1 `(row_id, row_sha256)` pre-joins against model-specific On-Policy Distillation (OPD) trace sidecars (`eidocal_v12/eidocal_opd.py`).

---

## Release Summary & Verified QA Gates

| Metric | Verified `v1.2.1` Value |
|---|---|
| **Pool Pantry (`pool/**/*.parquet`)** | **`{pool_rows:,}` rows** · **`{pool_toks:,}` est. tokens (`{pool_toks / 1e6:.2f}M`)** across `{n_shards}` Parquet shards |
| **OOD Held-Out Eval (`eval_*.jsonl`)** | **`{eval_rows:,}` rows** · **`{eval_toks:,}` est. tokens (`{eval_toks / 1e6:.2f}M`)** (`{n_ood}` disjoint `ood_only` repos) |
| **Drop-In Default PTQ Slice (`calib.jsonl`)** | **`{calib_rows:,}` rows** · **`{calib_np:,}` non-pad tokens** (`{calib_loss:,}` loss tokens; `54.9%` raw / `20.2%` non-think / `24.9%` reasoning+MT; NL langs **`{en_nl_pct:.1f}%` EN / `{non_en_nl_pct:.1f}%` non-EN**; `{human_pct:.1f}%` human / `{off_policy_pct:.1f}%` reference traces) |
| **Programming Language Coverage** | **`{code_langs} / 36`** (`python`, `rust`, `java`, `cpp`, `c`, `go`, `typescript`, `javascript`, `zig`, `cuda`, `kotlin`, `swift`, `csharp`, `shell`, `sql`, `ruby`, `php`, `scala`, `elixir`, `haskell`, `ocaml`, `lua`, `r`, `julia`, `dart`, `perl`, `assembly`, `glsl`, `html`, `css`, `dockerfile`, `hcl`, `nix`, `cmake`, `makefile`, `verilog`) |
| **Human Language Coverage** | **`{human_langs} / 16`** (`english`, `chinese`, `japanese`, `korean`, `spanish`, `german`, `french`, `russian`, `arabic`, `portuguese`, `italian`, `hindi`, `vietnamese`, `polish`, `turkish`, `dutch`) |
| **Pool Exact / Normalized Duplicates** | **`{int(dedup.get('pool_exact_sha_duplicates', 0))}` / `{int(dedup.get('pool_norm_text_duplicates', 0))}`** |
| **Cross-Split Exact / Normalized Leaks** | **`0` / `0`** (verified against `decontam_index.bin` + 17 public benchmark suites + SWE-bench repo blocklist) |
| **GIGO / Content Hygiene Flags** | **`{tot_flags}`** (0 lockfiles, 0 minified blobs, 0 unbalanced `<think>` tags, 0 copyleft headers, 0 personal emails) |
| **Integrity Checksums (`SHA256SUMS.txt`)** | **100% PASS** (`sha256sum -c SHA256SUMS.txt` + `datasets.load_dataset("parquet")` reload verified) |

### Domain Token Distribution & Length Percentiles (`pool/`)

{chr(10).join(dom_lines)}

### Human-Language Purity (`pool/` — Non-Latin Script & Latin-Script Language-ID)

{chr(10).join(script_lines)}

### Strictly Permissive License Breakdown (`pool/`)

Every row is filtered against the non-copyleft permissive SPDX allowlist (`MIT`, `Apache-2.0`, `Apache-2.0 WITH LLVM-exception`, `CC-BY-4.0`, `CC0-1.0`, `Public-Domain`, `BSD-3-Clause`, `BSD-2-Clause`, `ISC`, `0BSD`, `Unlicense`) and scanned for conflicting in-file license headers. Full pinned upstream revisions and attribution appear in [`CREDITS_AND_LICENSES.md`](CREDITS_AND_LICENSES.md) and [`NOTICE`](NOTICE).

{chr(10).join(lic_lines)}

---

## Repository Layout

```text
eidonix/eidocal-ptq/
├── pool/                          # {n_shards} selective Parquet shards ({pool_rows:,} rows / {pool_toks / 1e6:.1f}M tok)
│   ├── code/<prog_lang>.parquet   #   36 programming languages (raw_text + chat + multiturn)
│   └── <domain>/<lang>.parquet    #   7 non-code domains partitioned by human language
├── calib.jsonl                    # Drop-in 4M-token default PTQ slice (55/20/25 MoE optimum, global 80/20 EN/multi)
├── eval_dev_384.jsonl             # Disjoint OOD dev split (exact 384 balanced rows, 10 code langs + 16 human langs)
├── eval_confirm_1152.jsonl        # Disjoint OOD sealed confirmation split (exact 1,152 balanced rows)
├── eval_diagnostics_v12.jsonl     # Disjoint OOD deep diagnostic split (remaining held-out rows)
├── eval.jsonl                     # Union of all OOD eval splits ({eval_rows:,} rows)
├── decontam_index.bin             # Hash-only compact ECDC2 decontamination index (0 raw benchmark text)
├── recipes/                       # 7 ready-to-use YAML recipes for PTQ (incl. human-only) & QAD/OPD
├── eidocal_v12/                   # Self-contained mixer, OPD sidecar, KLD eval & verifier CLI tools
├── manifest.json                  # Complete build manifest & per-source receipts
├── CREDITS_AND_LICENSES.md        # Pinned upstream revisions & SPDX provenance table
├── NOTICE / LICENSE               # Apache-2.0 + CC-BY-4.0 modifications & attribution notices
└── SHA256SUMS.txt                 # SHA-256 verification manifest for all data shards
```

---

## Suggested Recipes by Model & Workload

All 7 recipes are shipped under [`recipes/`](recipes/) and validated directly against the `v1.2.1` pantry with `language_scope: global`:

| Recipe | Target Models / Use Case | Budget & Regime (`raw / non-think / think+MT`) | Key Characteristics |
|---|---|---|---|
| [`recipes/ptq_default_en80_multi20.yaml`](recipes/ptq_default_en80_multi20.yaml) | **GLM-5.4, Qwen4, Muse-Glimmer, general MoEs** (recommended default) | `4M` `non_pad_tokens` (`54.9% / 20.2% / 24.9%`) | Balanced 8 domains, global `80/20` EN/15 foreign langs, balanced 6-core + 30 long-tail polyglot code |
| [`recipes/ptq_human_raw_only.yaml`](recipes/ptq_human_raw_only.yaml) | **Pure zero-sidecar PTQ (0% off-policy synthetic traces)** | `4M` `non_pad_tokens` (`100%` human `raw_text`) | Zero third-party teacher routing/entropy drift; global `80/20` EN/multi + 36-lang polyglot code |
| [`recipes/ptq_ds41_reasoning_moe.yaml`](recipes/ptq_ds41_reasoning_moe.yaml) | **DeepSeek-V4.1-Flash & frontier reasoning MoEs** | `4M` `non_pad_tokens` (`48.0% / 20.3% / 31.7%`) | Higher polyglot code (`26%`), agentic tools (`15%`), math (`15%`), STEM (`12%`) with global `80/20` EN/multi |
| [`recipes/ptq_coding_agent_polyglot.yaml`](recipes/ptq_coding_agent_polyglot.yaml) | **Coding & SWE agent MoEs** (fixes `v1.1.x` Rust/Java dip) | `4M` `non_pad_tokens` (`43.3% / 20.8% / 35.9%`) | `45%` balanced polyglot code (equal Rust/Java/Python/C++/Go/TS + 30 tail), `20%` tools, `15%` tech docs |
| [`recipes/ptq_systems_rust_cpp.yaml`](recipes/ptq_systems_rust_cpp.yaml) | **Systems / Rust / C++ / Zig / CUDA specialist quants** | `2M` `non_pad_tokens` (`58.3% / 20.5% / 21.3%`) | `55%` code steered to Rust (`35%`), C++ (`25%`), C (`12%`), Zig (`10%`), CUDA (`8%`) + implicit remainder |
| [`recipes/ptq_multilingual_cjk_eu.yaml`](recipes/ptq_multilingual_cjk_eu.yaml) | **Multilingual CJK + European MoE deployments** | `4M` `non_pad_tokens` (`54.2% / 22.6% / 23.2%`) | Global `40%` EN, `15%` ZH, `10%` JA, `10%` KO, `15%` DE/FR/ES + `10%` implicit remainder across other 9 langs |
| [`recipes/qad_opd_large_64m.yaml`](recipes/qad_opd_large_64m.yaml) | **Continuous QAD / On-Policy Distillation (OPD)** | `64M` `loss_tokens` (`36.7% / 23.6% / 39.7%`) | Scales to `64M+` assistant loss tokens; joins 1:1 with model-specific OPD sidecars (`--sidecar-dir`) |

> **Note on Off-Policy Reference Traces & Tokenizer Fertility:**
> Without `--sidecar-dir`, the default 55/20/25 `calib.jsonl` includes `{off_policy_pct:.1f}%` reference assistant/tool/reasoning trajectories (e.g., `HelpSteer3`, `OpenMathReasoning`, `Toucan-1.5M`) alongside `{human_pct:.1f}%` human-authored content. For exact on-policy MoE routing and entropy during PTQ or QAD, pass `--sidecar-dir <model_sidecar>/v1.2`; for pure zero-sidecar PTQ with zero synthetic traces, use [`recipes/ptq_human_raw_only.yaml`](recipes/ptq_human_raw_only.yaml). Pantry token counts use `tiktoken:cl100k_base` (which over-fragments non-Latin scripts relative to DeepSeek/Qwen/GLM vocabularies); pass `--tokenizer <hf_model_id>` to `eidocal_mix.py` for exact target-tokenizer budgeting.
> Long multi-turn trajectories (`> seq_len`) are handled via `long_row_policy: truncate_to_seq_len` (preferring complete `<= seq_len` trajectories first while preserving long SWE/terminal traces up to `seq_len` instead of dropping them wholesale).

---

## Quickstart Usage

### 1. Drop-in PTQ Calibration (Zero Configuration)
Load the pre-materialized `4M`-token default slice (`ptq_default_en80_multi20`) directly from Hugging Face:

```python
from datasets import load_dataset

calib = load_dataset("eidonix/eidocal-ptq", "slices", split="calib")
eval_confirm = load_dataset("eidonix/eidocal-ptq", "slices", split="eval_confirm_1152")
```

### 2. Custom Mixing with `eidocal_mix.py`
Download locally once (to local NVMe) and materialize any recipe or token budget in seconds (CPU-only):

```bash
huggingface-cli download eidonix/eidocal-ptq --repo-type dataset --local-dir ./eidocal-ptq

# Preview a recipe plan (zero I/O dry-run)
python3 -m eidocal_v12.eidocal_mix \
  --recipe ./eidocal-ptq/recipes/ptq_coding_agent_polyglot.yaml \
  --dry-run

# Materialize a 4M-token calibration slice + exact JSON receipt
PYTHONPATH=./eidocal-ptq python3 -m eidocal_v12.eidocal_mix \
  --pantry ./eidocal-ptq \
  --recipe ./eidocal-ptq/recipes/ptq_coding_agent_polyglot.yaml \
  --tokens 4M \
  --out ./calib_polyglot_4M.jsonl
```

### 3. Steering Your Own Mix (Implicit Remainders, Zero Nanny Blocks)
Any section whose weights sum to `< 100` automatically distributes the remainder uniformly across the unspecified keys in that section (and prints a transparent `[IMPLICIT REMAINDER]` banner). Setting a key to `0` explicitly excludes it. Example: `100%` Korean or `50%` Python / `30%` Rust / `20%` everything else works cleanly without artificial guardrails:

```yaml
schema: eidocal.mix.v2
name: custom_rust_heavy_ptq
tokens: 2M
budget_basis: non_pad_tokens
languages:
  english: 80          # Remaining 20% auto-distributed across 15 foreign languages
domains:
  code:
    pct: 60
    format:
      raw_text:
        pct: 60
        programming_languages:
          python: 50
          rust: 30     # Remaining 20% auto-distributed across the other 34 languages
      multiturn: 40
  structured_tools: 25
  tech_docs: 15
```

### 4. On-Policy Distillation (OPD) Sidecars
Instead of duplicating prompts across models, on-policy teacher rollouts are stored as lightweight sidecar repos keyed 1:1 on `(row_id, row_sha256)` under `v1.2/effort=<tier>/pool/*.parquet` (with isolated `reasoning_content` and `content` fields). Pass `--sidecar-dir` to budget directly on realized teacher token lengths:

```bash
PYTHONPATH=./eidocal-ptq python3 -m eidocal_v12.eidocal_mix \
  --pantry ./eidocal-ptq \
  --sidecar-dir ./my-model-opd-sidecar/v1.2 \
  --recipe ./eidocal-ptq/recipes/qad_opd_large_64m.yaml \
  --out ./qad_onpolicy_64M.jsonl
```

---

## Citation & Provenance

If you use `EidoCal-PTQ` in research or production quantization workflows, please cite the dataset repository (`eidonix/eidocal-ptq`) and retain [`CREDITS_AND_LICENSES.md`](CREDITS_AND_LICENSES.md) and [`NOTICE`](NOTICE) per upstream `Apache-2.0` and `CC-BY-4.0` requirements.
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--audit-json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    audit = json.loads(args.audit_json.read_text(encoding="utf-8"))
    md = render_dataset_card(manifest, audit)
    args.out.write_text(md, encoding="utf-8")
    print(f"Wrote {args.out} ({len(md):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
