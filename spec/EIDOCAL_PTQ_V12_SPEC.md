# EidoCal-PTQ v1.2.0 Specification — Multi-Source Calibration Pantry, Sidecar-Aware Mixer (`eidocal-mix`), and On-Policy Trace Pipeline (`eidocal-opd`)

**Status:** Locked v1.2.0 Specification (Post-3-Round Independent Adversarial Review, December 2026)  
**Repository / Release Target:** Public Hugging Face dataset `eidonix/eidocal-ptq` (version `1.2.0`; `v1.1.1+` remains permanently tagged at git tag `v1.1.1` for Paper 1 reproducibility)  
**Sidecar Convention:** Zero-duplication per-model trace repos `eidonix/eidocal-ptq-traces-<model_slug>` (building directly on `v1.1`'s published `glm54`, `deepseek-v41-flash`, `muse-glimmer-1.5-30b`, `nemochonk-flash-422b`, and `nemochonk-nano-95b` sidecars)  
**Scope Firewall:** Strictly post-Paper-1 production PTQ / QAD / QAT / SFT calibration & evaluation infrastructure. Separate from `bvt` `feat/v4.1` codec/depth-allocation code (which lives in `eidonix-ai/bvt`), and zero mixing with `v1.1.1+` Paper 1 receipts.

---

## 1. Design Philosophy, Empirical Lessons Learned & Use Cases

### 1.1 Empirical Calibration Laws Carried Forward
Every default and invariant in `v1.2.0` is grounded in measured MoE & hybrid-attention findings from `v1.0`/`v1.1` (`DS-4.1-543B`, `Qwen4-35B-A3B`, `GLM-5.4-754B`, `Muse-Glimmer-1.5-30B`) and cited `nagi-quant` boundary laws:

1. **Exact Non-Pad Forward-Token Budgeting for PTQ (`v1.1` `sample_recipe.py` & DS-4.1 Discovery):** Row-level sampling let long reasoning/math/legal rows (`39.8%–50.9%` actual tokens) collapse `raw_text/code` to `2.4%`, spiking 384-expert routing skew `19.4× → 31.4×` and starving `5.6×` more experts (`22 → 124`). Critically, `v1.1`'s measured `55/20/25` optimum was budgeted on **`non_pad_tokens` (`real_n` = all forward-pass tokens entering MoE routing and $H = \frac{1}{N}\sum X^\top X$)** — *not* assistant-only `loss_tokens`. `v1.2.0` makes `budget_basis` an explicit 3-value enum (`non_pad_tokens` for PTQ/QAT, `loss_tokens` for QAD/SFT, `padded_slots` optional) and always logs **both** counts.
2. **MoE Style Saturation Law (`DS-4.1` 7-Arm Sweep):**
   - `raw_text` saturates **~7× slower** ($k = 3.18$, half-saturation `31.4%`) because unanchored code/prose/docs activate the broadest expert set.
   - `chat` (non-thinking visible assistant, `effort: none`, `enable_thinking=False`) saturates fast ($k = 25.2$, half-saturation `4.0%`, ~90% by `20%`).
   - `multiturn` (full `<think>` reasoning + multi-turn + tool-calling, `effort: high`, `enable_thinking=True`) saturates at $k = 21.7$ (half-saturation `4.6%`, ~90% by `24%`).
   - **Measured MoE PTQ Convex Optimum:** **`~55% raw_text / ~20% chat (effort=none) / ~25% multiturn (effort=high)`** by `non_pad_tokens`. Never calibrate MoEs on `100% raw_text` (starves chat/reasoning experts past uncalibrated `H=I`).
3. **MoE Domain Steering Law (`DS-4.1` 40L Live FLARE, Slope `-2.58%` KLD per `+1 pp`, $r = -0.850$):**
   - `legal` and `math` plateau past `~8–10%` token share, while broad-expert domains (`code`, `tech_docs`, `general_prose`, `structured_tools`) hit a steep starvation cliff below `5–8%`. Keeping **`math` and `science` separate** (1:1 with `v1.1`'s 8-domain taxonomy) lets recipes pin `math` (`10%`) and `legal` (`8%`) at their saturation knees while feeding surplus budget to `code` (`22%`), `general_prose` (`13%`), `structured_tools` (`13%`), and `tech_docs` (`12%`).
4. **Code & Schemas Are Not "English" (Clean Axis Separation):**
   - `code` (`raw_text` source files) is governed by **`programming_languages:`** (`language: null`) — not conflated with human English!
   - `structured_tools` (`raw_text` JSON/YAML/OpenAPI/Protobuf schemas) is language-agnostic (`language: null`).
   - Top-level `languages:` acts as a **clean per-domain default for natural-language domains** (`general_prose`, `grounded_chat`, `math`, `tech_docs`, `legal`, `science`) — never coupling all 8 domains in a distorted global Sinkhorn matrix that dumps foreign tokens onto `general_prose` just because `code` is Rust/Python or `arXiv` physics is English!
5. **Coding Sub-Mix Diversity (`GLM-5.4 3.30bpw` Rust/Java Regression):** `v1.1` omitted `"java"` from `commitpackft` and pulled `stack-edu` shards that were 100% `.py`, starving Rust/Java experts. `v1.2.0` stratifies `code` strictly by **verified file extension + token budget** across 6 core languages (`python`, `rust`, `java`, `cpp`, `go`, `typescript`) + 30 secondary languages (`zig`, `cuda`, `kotlin`, `swift`, `shell`, `sql`, etc.).
6. **BOS & Chat-Template Hygiene (`v1.1.0 → v1.1.1` BOS Fix & `nagi-quant` Laws #9/#19/#22/#24):**
   - Exact model-native BOS parity (`0` double-BOS, `BOS` masked `0` in `assistant_mask`), native `chat_template.jinja` rendering (`4.66×` nullspace explosion otherwise), and genuine `4K–8K` context strata (`2k` / `4k` / `8k`, avoiding `1K` premature-exit anti-proxy).
7. **Tool, Not a Nanny (User Autonomy Principle):**
   - Multi-source diversity is **our curation responsibility when building `pool/`** (never mirroring a single upstream dataset).
   - At runtime, **`eidocal-mix` NEVER blocks a user's mix preference** (single-domain supplements, 100% Rust+Zig, 100% Korean, custom concentrations). Fail-closed guards apply **strictly** to legal/license compliance, PII/secret hygiene, eval decontamination, schema validity, and token-alignment correctness — while distributional skew or small-cell thinning prints a **clear, transparent summary table + warning**.

### 1.2 Supported Downstream Workflows (One Pantry, One CLI)
| Workflow | Scale | Canonical CLI Flow | Output |
|---|---|---|---|
| **Well-Rounded MoE PTQ** *(Primary Default)* | `1M–8M` `non_pad_tokens` | `eidocal-mix --traces eidonix/eidocal-ptq-traces-glm54 --effort chat=none,multiturn=high --tokenizer <dir> --emit-pack out.pt` *(no `--recipe` needed → uses §3.1 default!)* | `.pt` tokenized pack (`input_ids`, `assistant_mask`, exact BOS & prefix parity) + `mix_receipt.json` |
| **QAD / Continuous OPD** *(2-Stage, Zero Deadlock)* | `64M–1B` `loss_tokens` | 1) `eidocal-mix --recipe qad.yaml --tokens 256M --on-shortfall stream_upstream --oversample 1.25 --emit-prompts qad_prompts.parquet` *(emits `target_effort` per row)*<br>2) `eidocal-opd --prompts qad_prompts.parquet --out-sidecar <sidecar>`<br>3) `eidocal-mix --prompts qad_prompts.parquet --traces <sidecar> --effort chat=none,multiturn=high --emit-pack out_shards/` | Resumable sharded `.parquet` (`input_ids`, compact `assistant_spans`, `BOS=0`) |
| **QAT / Continual Pretraining** | `100M–1B` `non_pad_tokens` | `eidocal-mix --recipe qat_raw.yaml --tokens 512M --on-shortfall stream_upstream --emit-pack out_shards/` | Dense packed `seq_len=8192` EOS-delimited `.parquet` shards (`pack_group_by: [domain]` or `none`) |
| **SFT / Fine-Tuning** | `10M–100M` `loss_tokens` | `eidocal-mix --recipe sft_polyglot.yaml --tokens 50M --traces <sidecar> --out sft.jsonl` *(or `--trace-policy reference_only`)* | Standard OpenAI `messages` + `tools` JSONL/Parquet (`trl` / `axolotl` / `LLaMA-Factory` ready; fail-closed on missing assistant turns unless `--allow-prompt-only`) |
| **Single-Domain Supplement** | Any | `eidocal-mix --recipe rust_zig_only.yaml --out rust_zig.jsonl` *(downloads ONLY `pool/code/{rust,zig}.parquet`!)* | JSONL / Parquet / `.pt`, zero nanny blocks |

---

## 2. Canonical Pantry Schema (`pool/`), Selective Partitioning & Strict OOD Separation

### 2.1 Smart Selective Partitioning (Zero Empty Shards, Fast Targeted Pulls)
`code` is partitioned by **`programming_language`** (36 files) so a Rust+Zig pull fetches literally just `rust.parquet` + `zig.parquet` instead of downloading all 36 languages; the other 7 domains are partitioned by **`<language>.parquet`** (or `untagged.parquet` for `language == null` schemas). **Only populated shards are emitted** and indexed in `manifest.json`:
```text
eidonix/eidocal-ptq (v1.2.0)
├── calib.jsonl                          # Drop-in 4M-token default PTQ mix (recipes/ptq_default_en80_multi20.yaml)
├── eval.jsonl                           # Frozen v1.2 held-out eval union
├── eval_dev_384.jsonl                   # Fast dev KLD gate (balanced in_family + ood_only)
├── eval_confirm_1152.jsonl              # Tier-2 confirm KLD gate (balanced in_family + ood_only)
├── eval_diagnostics_v12.jsonl           # Polyglot code (6 core + 3 sec) + 15-lang + tools + 4K-8K long-ctx slices
├── pool/
│   ├── code/<programming_language>.parquet       # 36 files (python.parquet, rust.parquet, zig.parquet, ...)
│   ├── structured_tools/<lang_or_untagged>.parquet
│   ├── math/<language>.parquet
│   ├── science/<language>.parquet
│   ├── general_prose/<language>.parquet
│   ├── tech_docs/<language>.parquet
│   ├── legal/<language>.parquet
│   └── grounded_chat/<language>.parquet
├── recipes/                             # ptq_default_en80_multi20.yaml, ptq_default_en94_multi06.yaml, qad/qat/sft/supplements
├── decontam_index.bin                   # Hash-only Bloom/XXH64/MinHash + repo-hash index (zero raw benchmark strings!)
├── eidocal_mix.py                       # Unified CPU-only mixer + sidecar joiner + pack emitter
├── eidocal_opd.py                       # Token-ID-exact OPD & verbatim mock-tool agentic sidecar generator
├── eval_eidocal_kld.py                  # Upgraded v1.2 No-MTP KLD harness (dual v1.1/v1.2 schema, span-exact masking)
├── verify_eidocal_ptq.py                # Exhaustive independent verifier (explicit RuntimeError guards, zero `assert`)
├── manifest.json                        # Exact per-shard/per-cell capacities, pinned enums, upstream SHAs, OOD roster
├── CREDITS_AND_LICENSES.md / NOTICE / LICENSE
└── SHA256SUMS.txt
```

### 2.2 Unified Row Schema (`pool/` & `eval_*.jsonl`)
Every row conforms to one flat Arrow-verified schema:

| Field | Type | Description |
|---|---|---|
| `row_id` | `str` | Globally unique 64-bit deterministic ID (`ec12_<domain>_<format>_<sha16>` from `sha256(source_dataset + "\0" + canonical_content)`) |
| `v11_row_id` | `str \| null` | Preserved `v1.1` `row_id` when an unchanged permissive `v1.1` row is carried forward |
| `split` | `str` | `"pool"`, `"eval_dev_384"`, `"eval_confirm_1152"`, or `"eval_diagnostics"` |
| `source_tier` | `str` | `"in_family"` (calibration + in-family eval) or `"ood_only"` (exclusively held-out OOD eval — **strictly disjoint from `pool/`!**) |
| `domain` | `str` | Pinned 8-domain enum (1:1 with `v1.1`): `code`, `structured_tools`, `math`, `science`, `general_prose`, `tech_docs`, `legal`, `grounded_chat` |
| `sub_domain` | `str` | Fine-grained source category (e.g., `swe_issue_seed`, `swe_agent_traj`, `terminal_ops`, `mcp_tools`, `schema_config`, `arxiv_math`, `z3_multilingual_math`, `arxiv_science`, `modern_web_prose`, `news`, `open_books`, `markdown_docs`, `eu_legal`, `us_ecfr`, `us_caselaw`, `ifeval_chat`) |
| `format` | `str` | Pinned 3-format enum: `raw_text`, `chat`, `multiturn` |
| `language` | `str \| null` | `null` for language-agnostic `code` `raw_text` source files & `structured_tools` `raw_text` schemas; otherwise one of the pinned 16 human languages: `english`, `chinese`, `japanese`, `korean`, `spanish`, `german`, `french`, `russian`, `arabic`, `portuguese`, `italian`, `hindi`, `vietnamese`, `polish`, `turkish`, `dutch` |
| `programming_language` | `str \| null` | Populated for `domain == "code"` (and coding `tech_docs` where applicable); `null` otherwise. Pinned 36-language enum: `python`, `rust`, `java`, `cpp`, `c`, `go`, `typescript`, `javascript`, `zig`, `cuda`, `kotlin`, `swift`, `csharp`, `shell`, `sql`, `ruby`, `php`, `scala`, `elixir`, `haskell`, `ocaml`, `lua`, `r`, `julia`, `dart`, `perl`, `assembly`, `glsl`, `html`, `css`, `dockerfile`, `hcl`, `nix`, `cmake`, `makefile`, `verilog` *(pure config/schema formats `json`, `yaml`, `toml`, `graphql`, `protobuf`, `openapi` live cleanly in `domain == "structured_tools"`)* |
| `n_turns` | `int` | Non-`system` message count: `0` for `raw_text`; `2` for single-turn `chat`; `≥ 4` for `multiturn` (parallel `tool` replies after one `assistant` call count as `1` logical observation turn so `multiturn` requires `≥ 2` `assistant` turns, or `≥ 1` prompt turn with `context_files_json` for mock-tool expansion) |
| `has_tools` | `bool` | `true` iff JSON-Schema-validated tool definitions exist in `tools_json` |
| `length_bucket` | `str` | Canonical `cl100k_base` length stratum (matching `v1.1` + `xlong`): `"2k"` (`≤ 2048`), `"4k"` (`2049–4096`), `"8k"` (`4097–8192`), `"xlong"` (`> 8192`) |
| `est_tokens` | `int` | Exact `tiktoken:cl100k_base` token count (reference payload) |
| `text` | `str \| null` | Non-null iff `format == "raw_text"` |
| `messages` | `list[dict] \| null` | Non-null iff `format ∈ {"chat", "multiturn"}`; canonical OpenAI message list (`role ∈ {"system", "user", "assistant", "tool"}`, `content`, optional validated `tool_calls` / `tool_call_id`) |
| `tools_json` | `str \| null` | Canonical JSON-Schema-validated tool array (`null` if `has_tools == false`) |
| `context_files_json` | `str \| null` | Optional self-contained read-only file/diff snapshot (`{"path": "content", ...}`, `≤ 256 KB`) populated offline at `base_commit` during pantry build for permissive `swe_issue_seed` rows |
| `source_dataset` | `str` | Upstream HF dataset repo ID |
| `source_revision` | `str` | Exact pinned upstream git commit SHA |
| `source_url` | `str \| null` | Original file/document/repo reference URL |
| `license_spdx` | `str` | Per-row / per-file verified SPDX identifier from the strict permissive allowlist |
| `synthetic_origin` | `str \| null` | Explicit provenance tag (`"human" \| "programmatic_z3" \| "gemma4" \| "qwen3" \| "deepseek" \| "gpt_oss" \| "mixtral" \| "nemotron" \| "parent_opd" \| null`) |
| `lineage_group` | `str` | Normalized `owner/repo` / registered web domain / book / conversation family key |
| `sha256` | `str` | Content SHA-256 of canonical serialized prompt/payload (joined as `row_sha256` in trace sidecars) |

### 2.3 Strict Permissive Licensing Policy (Zero Copyleft, Zero Model-Output Restrictions)
- **Allowed SPDX Identifiers (Strictly Non-Copyleft Permissive):**
  - Content & General: `MIT`, `Apache-2.0`, `Apache-2.0 WITH LLVM-exception`, `CC-BY-4.0`, `CC0-1.0`, `Public-Domain`.
  - Permissive Code Extensions: `BSD-3-Clause`, `BSD-2-Clause`, `ISC`, `0BSD`, `Unlicense`.
- **Strictly Forbidden (Fail-Closed at Ingest & Verification — Both Repo License AND Synthetic Generator License!):**
  - Any ShareAlike / Copyleft (`CC-BY-SA-*`, `GPL-*`, `LGPL-*`, `AGPL-*`, `MPL-*`), Non-Commercial (`CC-BY-NC-*`), Database-Restricted (`ODC-By`, `OpenMDW-*`).
  - Any Model-Restricted / MAU-Capped / Proprietary Synthetic Outputs: **Anthropic/Claude** (`SWE-smith-trajectories` dropped), **Llama-3.1/3.3** (`nebius/SWE-agent-trajectories`, `Smol-Magpie-Ultra` dropped), **Qwen2.5-72B** non-Apache Qwen License (`Nemotron-PrismMath` dropped), **Kimi-K2** 100M MAU Modified MIT (`Toucan-1.5M/Kimi-K2` excluded), **OpenAI GPT-3.5/4** (`glaive-function-calling-v2`, `ultrachat_200k`, `cosmopedia/stories`, Glaive slices of `Nemotron-Agentic-v1` / `hermes-function-calling-v1` dropped).
- **Full-Document In-File Conflict Scan (Carried from `v1.1`):** Every row's raw text/code/TOML/YAML/JSON header is scanned for conflicting copyleft/ShareAlike declarations and rejected fail-closed.

### 2.4 Live-Verified, Ungated Multi-Source Upstream Roster (Strict `in_family` ∩ `ood_only` == ∅)
Every single repository listed below was **live-verified via the HF API + README audit** (`gated=False`, full text hosted directly on HF, zero forbidden generator licenses):

#### A. Pantry & In-Family Upstreams (`pool/` + `in_family` Eval Slices, ~80K–150K Rows, ~250M–500M Tokens)
During pantry curation (`build_eidocal_ptq_v12.py`), we actively blend multiple independent sources per domain (targeting diverse multi-source coverage, never mirroring one corpus) and deduplicate cross-source via 128-perm MinHash LSH (`J ≥ 0.70`) + global registered-domain tracking:

| Domain | Format(s) | Live-Verified Ungated Permissive Upstreams (Exact Subsets & Per-Row Filters) |
|---|---|---|
| **`code`** | `raw_text`, `chat`, `multiturn`, `swe_issue_seed` | • `common-pile/stackv2_edu_filtered` (per-file SPDX; extension-stratified across all 36 langs; text hosted directly on HF)<br>• `bigcode/commitpackft` (per-file SPDX across all 36 langs)<br>• `nvidia/Nemotron-SFT-SWE-v3` (`CC-BY-4.0 / Apache-2.0 / MIT / BSD-3 / BSD-2`)<br>• `nvidia/Nemotron-Terminal-Corpus` (`CC-BY-4.0`, `DeepSeek-V3.2` MIT, multi-turn bash/DevOps/coding)<br>• `nebius/SWE-rebench-V2` & `SWE-rebench-V2-PRs` (`CC-BY-4.0`, per-row `repo`/`language`/`license` SPDX — Rust, Go, Java, TS, JS, C, C++, Python; offline pantry builder fetches bounded `≤ 256 KB` snapshots at `base_commit` with per-file in-header SPDX verification into `context_files_json`!)<br>• `nebius/SWE-rebench-openhands-trajectories` (`CC-BY-4.0`, `Qwen3-Coder-480B` Apache-2.0, per-repo SPDX filtered) |
| **`structured_tools`** | `raw_text`, `chat`, `multiturn` | • `Agent-Ark/Toucan-1.5M` (**strictly `Qwen3` + `GPT-OSS-120B` configs ONLY — `Apache-2.0`; `Kimi-K2` excluded!** — 495 MCP servers, 2,000+ tools)<br>• `nvidia/Nemotron-Post-Training-Dataset-v1` (**`tool_calling` split ONLY** — live-verified non-empty prompts, JSON-Schema `tools`, `CC-BY-4.0`, `Qwen3-235B-A22B`)<br>• `nvidia/Nemotron-RL-agent-workplace_assistant` (`CC-BY-4.0`)<br>• Clean permissive `json`/`yaml`/`toml`/`graphql`/`protobuf`/OpenAPI schemas from `common-pile/stackv2_edu_filtered` (`raw_text`, `language: null`, zero MySQL DDL padding) |
| **`math`** | `raw_text`, `chat` *(serves both `effort=none` & `effort=high`)* | • `OVHaiLLM/Math-Enrich-Multilingual` (`Apache-2.0`, `Gemma-4-31B-it` Apache-2.0, **15/16 target langs**, strictly filtered to `enrich.*` configs with **`judge_overall_keep == True`**, never English `seeds` as multilingual)<br>• `nvidia/OpenMathReasoning` (`CC-BY-4.0`, `DeepSeek-R1`/`QwQ-32B`, zero `CC-BY-SA`)<br>• `open-thoughts/OpenThoughts3-1.2M` (math split, `Apache-2.0`, `QwQ-32B` Apache-2.0)<br>• `common-pile/arxiv_papers_filtered` (math categories, per-row `CC-BY-4.0`/`CC0`) |
| **`science`** | `raw_text`, `chat` *(serves both `effort=none` & `effort=high`)* | • `nvidia/Nemotron-Science-v1` (`GPT-OSS-120B`) & `nvidia/OpenScienceReasoning-2` (`DeepSeek-R1-0528`, `CC-BY-4.0`)<br>• `open-thoughts/OpenThoughts3-1.2M` (science split, `Apache-2.0`)<br>• `common-pile/arxiv_papers_filtered` (physics/bio/CS/chem, per-row `CC-BY-4.0`/`CC0`)<br>• `HuggingFaceTB/cosmopedia` (**strictly `openstax` + `stanford` splits**, Mixtral Apache-2.0) |
| **`general_prose`** | `raw_text` | • **`HPLT/HPLT2.0_cleaned`** (`CC0-1.0` Public Domain, **all 16/16 target languages hosted directly on HF!**)<br>• `common-pile/news_filtered` (per-row `CC-BY-4.0`/`CC0`/`PD`)<br>• `common-pile/pressbooks_filtered` & `common-pile/doab_filtered` (**strictly per-row `CC-BY-4.0`/`CC0` only — all `CC-BY-SA` stripped!**)<br>• `HuggingFaceTB/dclm-edu` (`CC-BY-4.0`) & `HuggingFaceTB/cosmopedia` (**`web_samples_v2` only; `stories` excluded!**) |
| **`tech_docs`** | `raw_text`, `chat` | • Multilingual & English technical READMEs/API/Sphinx/Markdown docs from `common-pile/stackv2_edu_filtered` (lang-ID + per-file SPDX)<br>• `common-pile/github_archive_filtered` (per-repo permissive SPDX, engineering Q&A/PR discussions)<br>• `HuggingFaceTB/cosmopedia` (**`wikihow` split**, Mixtral Apache-2.0) |
| **`legal`** | `raw_text` | • `coastalcph/multi_eurlex` (`CC-BY-4.0`, 23 EU langs) & `ddrg/super_eurlex` (**normalized to `CC-BY-4.0`**, deduplicated against `multi_eurlex` by CELEX ID)<br>• `nvidia/Nemotron-Pretraining-Legal-v1` (**pinned strictly to clean configs:** `eCFR`, `California-Code-Of-Regulations`, `NYCourts-Judicial-Ethics-Opinions`, `eCFR-QA` — excluding `<CLAUSE>`/Caselaw-derived configs!)<br>• `common-pile/caselaw_access_project_filtered` (`Public-Domain` / `CC0`) |
| **`grounded_chat`** | `chat`, `multiturn` | • `CohereLabs/aya_collection` (`Apache-2.0`, 115 langs — covers all 15 foreign langs)<br>• `nvidia/HelpSteer2` (`CC-BY-4.0`, multi-turn & single-turn instruction following)<br>• `common-pile/github_archive_filtered` (multi-turn `n_turns ≥ 4` engineering/community discussion threads, per-repo permissive SPDX) |

#### B. Strictly Disjoint Held-Out OOD-Only Upstreams (`source_tier == "ood_only"`, NEVER in `pool/`!)
All 8 domains have **named, live-verified, ungated, strictly permissive** OOD upstreams with **zero** `source_dataset` or derivative overlap with `pool/`:
1. **`grounded_chat` OOD:** `OpenAssistant/oasst2` (`Apache-2.0`, **human-only filter:** `synthetic == False, review_result == True, deleted == False, rank == 0`, multilingual multi-turn across `en, es, ru, de, zh, fr, pt, it, ja, pl, nl`)
2. **`structured_tools` OOD:** `HuggingFaceTB/smoltalk2` (**`smolagents_toolcalling_traces_think` split ONLY** — `DeepSeek-V3-0324` `Apache-2.0`, 100% excluded from `pool/`)
3. **`code` OOD:** `codeparrot/github-code-clean` (`Apache-2.0`, per-repo SPDX verified + `owner/repo` strictly disjoint from `pool/`) + `common-pile/python_enhancement_proposals_filtered` (`Public-Domain`/`CC0`, verified `metadata.license`)
4. **`math` OOD:** `open-r1/OpenR1-Math-220k` (`Apache-2.0`, DeepSeek-R1, strictly `correctness_math_verify == True` + LaTeX-normalized 8-gram decontaminated against `MATH-500`/`AIME`; 100% excluded from `pool/`)
5. **`science` OOD:** `common-pile/pubmed_filtered` (per-row `CC-BY-4.0`/`CC0` verified) + `qiaojin/PubMedQA` (`MIT`)
6. **`legal` OOD:** `common-pile/usgpo_filtered` (`Public-Domain`) + `common-pile/regulations_filtered` (`Public-Domain`, verified `metadata.license`; strictly disjoint from EU EUR-Lex, eCFR, and Caselaw)
7. **`tech_docs` OOD:** `common-pile/libretexts_filtered` (strictly per-row `CC-BY-4.0`/`CC0` only — `CC-BY-SA` stripped) + `common-pile/uspto_filtered` (`Public-Domain` engineering specs)
8. **`general_prose` OOD:** `common-pile/project_gutenberg_filtered` (`Public-Domain`, clean post-1900 literary prose) + `common-pile/oercommons_filtered` (per-row `CC-BY-4.0`/`CC0`, verified `metadata.license`) + `common-pile/youtube_filtered` (curated non-auto-ASR `CC-BY`, verified `metadata.license`)

---

## 3. Formal Mixer Schema (`eidocal-mix`) & Proven Default PTQ Recipe

### 3.1 Proven Default Mix (Used Automatically When No `--recipe` Is Given & For Root `calib.jsonl`)
Anchored directly in our measured **`55/20/25` MoE style saturation optimum** + **`mix_F` 8-domain steering optimum** + **clean per-domain `80/20` EN/Foreign** (no code/English conflation!) + **balanced polyglot code**:
```yaml
schema: eidocal.mix.v2
name: ptq_default_en80_multi20
tokens: 4M                         # K / M / B suffix or integer (scale freely: 1M PTQ -> 1B QAD)
budget_basis: non_pad_tokens       # non_pad_tokens (PTQ/QAT default) | loss_tokens (QAD/SFT) | padded_slots
seq_len: 8192                      # hard max len for chat/multiturn; exact packing window for raw_text
pack_raw_text: true                # EOS-delimited packing w/ exact BOS parity (never truncates chat/multiturn)
pack_group_by: [domain, language, programming_language]   # PTQ default; use [domain] or none for dense QAT
seed: 20261230
on_shortfall: error                # error | stream_upstream | cap_and_redistribute | repeat_up_to_2x

# Per-format reasoning effort when joined with a trace sidecar (--traces):
trace_effort:
  chat: none                       # 20% non-thinking visible assistant (enable_thinking=False)
  multiturn: high                  # 25% full <think> reasoning + multi-turn + agentic (enable_thinking=True)

# Per-domain default human language mix for the 6 natural-language domains
# (`code` and `structured_tools` remain human-language unconstrained unless explicitly overridden;
#  omitting `languages:` leaves all domains unconstrained; realized overall foreign share ~11-13%)
language_scope: per_domain         # per_domain (default, zero cross-domain dumping!) | global (over language != null subtotal)
languages:
  english: 80                      # implicit remainder 20% split equally across the 15 foreign languages
                                   # over the languages present in each natural-language domain

# Domains (sum of pct <= 100 over pinned 8-domain enum; each domain defined ONCE!)
# Exact verified regime aggregate: raw_text = 54.90% / non-thinking (effort=none) = 20.22% / reasoning+multiturn (effort=high) = 24.88%
domains:
  code:
    pct: 22
    format:
      raw_text:
        pct: 55
        programming_languages:
          python: 14
          rust: 14
          java: 14
          cpp: 14
          go: 13
          typescript: 13           # sum=82 -> implicit 18% split equally across all 30 other pinned code langs
      chat:
        pct: 20
        programming_languages: { python: 18, rust: 17, java: 17, cpp: 16, go: 16, typescript: 16 }
      multiturn:
        pct: 25
        programming_languages: { python: 18, rust: 17, java: 17, cpp: 16, go: 16, typescript: 16 }

  structured_tools:
    pct: 13
    format: { raw_text: 25, chat: 20, multiturn: 55 }

  general_prose:
    pct: 13
    format: { raw_text: 100 }

  tech_docs:
    pct: 12
    format: { raw_text: 75, chat: 25 }

  science:
    pct: 11
    format:
      raw_text: 55
      chat:
        pct: 45
        effort: { none: 56, high: 44 }   # single-turn science serves BOTH non-thinking & <think> reasoning!

  grounded_chat:
    pct: 11
    format: { chat: 50, multiturn: 50 }

  math:
    pct: 10                        # pinned at measured 10% MoE saturation knee
    format:
      raw_text: 35
      chat:
        pct: 65
        effort: { none: 30, high: 70 }   # single-turn math serves BOTH non-thinking & <think> reasoning!

  legal:
    pct: 8                         # pinned at measured 8-10% MoE saturation knee
    format: { raw_text: 100 }
```
*(Exact verified regime math: `raw_text = 22×.55 + 13×.25 + 13×1 + 12×.75 + 11×.55 + 10×.35 + 8×1 = 54.90%`; `non-thinking (effort=none) = 22×.20 + 13×.20 + 12×.25 + 11×.45×.56 + 11×.50 + 10×.65×.30 = 20.222%`; `reasoning + multiturn (effort=high) = 22×.25 + 13×.55 + 11×.45×.44 + 11×.50 + 10×.65×.70 = 24.878%`; total = `100.000%` — zero empty cells! Shipped alongside `recipes/ptq_default_en94_multi06.yaml`, `recipes/qad_128m_default.yaml`, `recipes/qat_raw_256m.yaml`, `recipes/sft_polyglot_chat.yaml`, `recipes/coding_rust_zig_only.yaml`, and `recipes/supplement_korean_only.yaml`.)*

### 3.2 Exact Resolution & Validation Rules (Simple, Deterministic, Zero Nannying)
1. **Pinned Canonical Enums:** `schema: eidocal.mix.v2` pins exactly **8 domains**, **3 formats**, **16 human languages**, and **36 programming languages** so future `v1.2.x` pool patches never silently alter existing recipes.
2. **Strict `sum ≤ 100` (`1e-6` Float Tolerance):** `sum > 100 + 1e-6` fails validation; `|sum - 100| ≤ 1e-6` normalizes cleanly to `100.0`; all values `≥ 0`; `k: 0` explicitly excludes `k` from implicit remainder.
3. **Clean Remainder & Omission Semantics:**
   - **Omitted `languages:`:** Human language is **unconstrained** (samples naturally from the selected domain shards — so `rust_zig_only.yaml` works cleanly without demanding Hindi Zig! Use `languages: uniform` if equal 1/16 is explicitly desired).
   - **Present `languages:` with `sum < 100`:** Remainder splits equally across unspecified languages in the pinned 16-language enum. Under default `language_scope: per_domain`, top-level `languages:` applies **only to the 6 natural-language domains** (`general_prose`, `grounded_chat`, `math`, `tech_docs`, `legal`, `science`), intersecting each domain's available languages and renormalizing cleanly (never dumping foreign tokens onto another domain!); `code` and `structured_tools` remain human-language unconstrained unless they specify their own `languages:` block. Under opt-in `language_scope: global`, target `languages:` percentages apply to the `language != null` subtotal via proportional deficit redistribution across domains with available language support.
   - **Inherited `programming_languages`:** If a domain-level `programming_languages:` block is inherited by a format (`chat`/`multiturn`) that lacks some secondary languages, it intersects available languages for that format and renormalizes with an explicit warning.
   - **Omitted `format:` on a Domain:** Inherits top-level `default_format:` (intersected with domain-supported formats and renormalized) if set; otherwise splits `100%` equally across supported formats.
   - **Present `domains:` or `format:` with `sum < 100`:** Remainder splits equally across unspecified keys in the pinned enum, with a **loud expansion banner** printed in dry-run/receipt so typos never hide.
4. **Hierarchical Subtree Shadowing:** Nested `format.<fmt>.programming_languages` or `format.<fmt>.languages` strictly shadows its parent for that subtree. Unknown keys fail closed with Levenshtein `"did you mean?"` hints.

### 3.3 Sidecar-Aware Budgeting, Granularity & Pack Emission
1. **Sidecar Pre-Join (`--traces <repo_or_dir> --effort chat=none,multiturn=high [--trace-policy require|prefer|reference_only]`):**
   - Joins `(row_id, row_sha256)` against orthogonal effort folders (`v1.2/effort=<tier>/pool/*.parquet`) **before** budgeting, replacing reference lengths with **realized on-policy teacher lengths** (`non_pad_tokens` and `loss_tokens`) so `<think>` expansion never warps mix ratios!
   - Bare `--effort high` is rejected when both `chat` and `multiturn` have non-zero weight (preventing accidental corruption of the `20%` non-thinking split); require explicit `--effort chat=none,multiturn=high` (or `all=high`).
   - Under `--trace-policy require` (default when `--traces` is passed; applies strictly to `format ∈ {"chat", "multiturn"}`, never `raw_text`), missing sidecar cells report the exact missing `row_id`s and print the one-line `eidocal-opd --fill-missing` command. For `budget_basis: loss_tokens`, `raw_text` loss tokens are defined as `non_pad_tokens - n_bos_tokens` (`assistant_mask == 1` on all non-BOS tokens).
2. **Transparent Summary Tables (No Nanny Blocking):**
   - Always prints exact target vs. realized **`non_pad_tokens` AND `loss_tokens`** per `domain × format`, per `programming_language`, and per `language`, flagging any missing domain-language support or small-cell overshoot as clear informational warnings.
3. **Packing, BOS Parity, Small-Cell Granularity & Fast `< 1s` Dry-Run:**
   - `pack_raw_text: true` packs documents by `pack_group_by` (`[domain, language, programming_language]` for PTQ; `[domain]` or `none` for dense QAT, plus `drop_last_partial_block: false|true`), enforcing **exact model-native BOS parity** (`0` double-BOS, `BOS` masked `0`).
   - Never truncates `chat`/`multiturn` (`seq_len` is a hard max filter unless `allow_long_unpacked: true`). For tiny cells (`cell_budget < shortest_row`), `allow_single_row_above_budget: true` (default) accepts 1 shortest whole row `≤ seq_len` with a warning (or deterministically skips if `false`, logged in `mix_receipt.json`).
   - Intra-cell stratification balances `sub_domain` token share first, then `length_bucket` (`2k` / `4k` / `8k`) present within that `sub_domain` and `≤ cell_budget`.
   - `--tokenizer <hf_dir>` caches `tokens_<tok_sha12>.npy` sidecars so subsequent dry-runs and mixes run in `< 1s` on exact target-model tokens.
   - `--emit-pack` emits `.pt` (PTQ, exact `full_ids[:len(prompt_ids)] == prompt_ids` prefix parity + BOS check + non-empty `assistant_mask`), sharded `.parquet` (QAD/QAT), or OpenAI `messages`+`tools` JSONL (SFT, fail-closed on missing assistant replies unless `--allow-prompt-only`), plus `mix_receipt.json`.
   - Shortfall modes: `error` *(default)* | `stream_upstream` (deterministic pinned-SHA streaming through local `decontam_index.bin` + SPDX/PII checks; for QAD with `--traces`, uses the clean 2-stage `--emit-prompts` flow in §1.2) | `cap_and_redistribute` | `repeat_up_to_2x`.

---

## 4. Zero-Duplication On-Policy Trace Sidecars & Verbatim Agentic Pipeline (`eidocal-opd`)

### 4.1 Orthogonal Zero-Duplication Sidecar Layout (`eidonix/eidocal-ptq-traces-<model_slug>`)
```text
eidocal-ptq-traces-<model_slug>/
├── v1.2/
│   ├── effort=none/{pool,eval}/shard_00000.parquet      # Non-thinking visible assistant (enable_thinking=False)
│   ├── effort=low/{pool,eval}/shard_00000.parquet
│   ├── effort=medium/{pool,eval}/shard_00000.parquet
│   ├── effort=high/{pool,eval}/shard_00000.parquet      # Full <think> reasoning + mock-tool agentic
│   ├── effort=max/{pool,eval}/shard_00000.parquet
│   └── kld_teacher_packs/                               # Frozen No-MTP teacher top-K logit packs (.pt)
├── trace_manifest.json                                  # Teacher model/rev/engine/license/decoding/stats
├── LICENSE                                              # Explicit --sidecar-license (isolated from pantry!)
└── SHA256SUMS.txt
```
- **Inherited `v1.1` Hardened Guarantees:** Fail-closed resume check on `trace_manifest.json` (model/rev/effort/decoding/pantry SHA-256), deterministic per-row seed `sha256(f"{base_seed}:{row_id}")`, zero duplicate `row_id`s, mandatory `--teacher-license` & `--sidecar-license`, atomic `row_id` WAL resume, and compact `assistant_spans: list[tuple[int, int]]` storage.

### 4.2 Token-ID-Exact Protocol & Verbatim Multi-Turn `mock_tool_agentic`
1. **Single-Turn & `last_turn` Multi-Turn (`--mode last_turn`, default):**
   - Renders prompt locally via exact `tokenizer.apply_chat_template(..., tools=tools_obj, enable_thinking=..., add_generation_prompt=True, tokenize=True)` → `prompt_ids` (stripping stale `<think>` from prior off-policy reference assistant turns per the model template; supports `--sample-cutpoints` across turn indices $t \in \{1,\dots,K\}$).
   - Sends `prompt_ids` directly to `/v1/completions` (or native token-ID-returning server mode on FLARE/vLLM/SGLang/`llama-server`) and stores verbatim `input_ids = prompt_ids + completion_token_ids` with `assistant_spans = [(len(prompt_ids), len(input_ids))]` — **all prompt, `BOS`, `tool`, and prior off-policy assistant tokens strictly masked `0`!**
2. **Parent-Model Polyglot Agentic Expansion (`--mock-tool-agentic auto`, for `context_files_json` seeds):**
   - Unchecked `full_rollout` on `has_tools == true` fails closed (frozen `tool_call_id`s/outputs immediately diverge).
   - Instead, on `swe_issue_seed` rows carrying bundled read-only `context_files_json` + canonical tools (`list_files`, `read_file`, `search_code`, `propose_patch`):
     - Uses a registered **`--tool-parser auto|qwen|glm|deepseek|harmony`** *solely* to extract `(tool_name, args)` from turn $t$'s raw completion (never to re-serialize `input_ids`!).
     - Maintains **100% verbatim token-ID continuity** across turns `1..6` via a **startup-verified template delta appender**: appends `raw_completion_ids_t + delta_tool_obs_ids([obs_1, ..., obs_m])` (supporting parallel tool observations) directly to `running_ids`, verified once at startup against `apply_chat_template` on a 2-turn tool probe **that includes a `<think>...</think>` block in turn 1** (verifying interleaved-`<think>` preservation!).
     - Records **all** on-policy assistant spans `assistant_spans = [(s_1, e_1), ..., (s_K, e_K)]` with every prompt and tool-observation span strictly masked `0`.
     - Explicit error/stop rules: missing path returns `{"error": "not_in_snapshot", "available_files": [...]}`; stops cleanly on `propose_patch` or non-tool final assistant reply; drops row on unparseable tool call after 1 error-observation retry.
3. **Hard Quality Gates & Telemetry:** Drops `finish_reason == "length"`, unclosed `<think>`, malformed `tool_calls`, **3-channel loop detector** (`nagi-quant` Law #16: 16-gram + short motif + monotonic arithmetic spiral), empty response, or HTTP error. Logs realized `non_pad_tokens`, `loss_tokens`, and detected `<think>` vs. visible-answer language shares in `trace_manifest.json`. Supports `--fill-missing <missing_ids.json>` for incremental community sidecar contributions.

---

## 5. Multi-Channel Decontamination, Exhaustive Verification & `eval_eidocal_kld.py` v1.2

### 5.1 Hash-Only Multi-Channel Decontamination (`decontam_index.bin`)
`decontam_index.bin` stores **only 64-bit hashes / Bloom / MinHash signatures (zero raw benchmark strings)** and includes **both** all external benchmark suites AND all `eval_dev_384` / `eval_confirm_1152` / `eval_diagnostics_v12` row + `lineage_group` hashes (guaranteeing `stream_upstream` can never leak held-out eval splits!):
1. **Spaced Scripts:** NFKC + lowercase + punctuation/LaTeX-macro normalization (`\dfrac→\frac`) → **8-gram word** match (with checksummed boilerplate allowlist).
2. **Non-Spaced / CJK Scripts (`zh, ja, ko`):** NFKC + whitespace/punctuation strip → **16-character normalized n-gram** match.
3. **Code:** Identifier/whitespace-normalized **12-gram token** match + **hard repository hash blocklist** excluding every `owner/repo` in `SWE-bench Verified/Lite/Multilingual`, `Multi-SWE-bench`, and `PR-Review-Bench`.
4. **Near-Duplicate Guard:** 128-perm MinHash LSH (`Jaccard ≥ 0.70`) + strict `lineage_group` & registered-web-domain disjointness between `pool/` and all `eval_*.jsonl` splits.

**Decontamination Target Suites:** `AIME 24/25/26`, `GPQA Diamond`, `MATH-500`, `HumanEval / HumanEval+`, `MBPP / MBPP+`, `MultiPL-E`, `BigCodeBench`, `Aider Polyglot`, `LiveCodeBench`, `SWE-bench Verified/Lite/Multilingual`, `Multi-SWE-bench`, `PR-Review-Bench`, `BFCL v2/v3/v4`, `Tau-bench`, `MMLU-Pro`, `Global-MMLU`, `MGSM`, `IFEval`, `FLORES-200`, `WikiText-2`, `OOD-15`, `LongCtx-32K`, `RULER`, and `C4` validation.

### 5.2 Exhaustive Independent Verification (`verify_eidocal_ptq.py` — Explicit `RuntimeError`, Zero `assert`)
1. HF `datasets.load_dataset(...)` Arrow schema compatibility across every `pool/` shard & `eval_*.jsonl` (0 errors).
2. Strict split, `lineage_group`, registered-web-domain, MinHash LSH (`J ≥ 0.70`), and `ood_only` source-tier disjointness (`pool ∩ eval == ∅`, `eval_dev_384 ∩ eval_confirm_1152 == ∅`, `ood_only_sources ∩ pool_sources == ∅`).
3. Strict permissive SPDX + **full-document in-file license conflict scan** across every row (code headers, TOML/YAML/JSON declarations — 0 copyleft / 0 ShareAlike / 0 `ODC-By` / 0 forbidden generator taint).
4. Full-payload + recursive `tools_json` + `context_files_json` hygiene scan: 0 PII / personal emails / UUID API-key defaults / credential URIs / `\ufffd` replacement characters.
5. Control-token & structural integrity: 0 leaked `<extra_id_1>`, `<|assistant|>`, `<CLAUSE>`, `<DOCUMENT>`, embedded raw transcripts; valid JSON-Schema `tools_json`.
6. Ground-truth code extension/lexer & language-ID audit across every shard + recipe arithmetic unit test + `CREDITS_AND_LICENSES.md` / `NOTICE` / `LICENSE` / `manifest.json` / `SHA256SUMS.txt` verification.

### 5.3 Held-Out KLD Evaluation (`eval_eidocal_kld.py` v1.2 Upgrade & `eval_diagnostics_v12.jsonl`)
- **`eval_eidocal_kld.py` v1.2 Contract:**
  - Accepts **both** `v1.1` (`style`/`eval_tier`) and `v1.2` (`format`/`source_tier`) schemas without breaking Paper 1 scripts.
  - Consumes sharded `v1.2/effort=*/eval/*.parquet` sidecars directly via explicit `--effort chat=none,multiturn=high` (hashed into `protocol_hash`), using verbatim `input_ids` + `assistant_spans` (zero client re-tokenization!).
  - **Span-Exact Position Sampling:** On `chat`/`multiturn` rows, samples scored KLD positions **strictly inside the union of `assistant_spans` (`mask == 1`)** — never scoring masked-`0` prompts or interleaved `tool` observations!
  - Preserves `v1.1`'s fail-closed **No-MTP Prometheus counter verification**, full **`protocol_hash`**, and **`kld_teacher_packs/`**, and adds `by_language`, `by_programming_language`, `by_diagnostic_slice`, and `ctx_4k_8k` / `ctx_gt_8k` aggregations.
- **`eval_diagnostics_v12.jsonl` Coverage:** `≥ 32` sequences and `≥ 32K–64K` total sequence tokens per diagnostic slice (configurable `positions_per_row=8` fast profile or `17` full profile, supporting 10K cluster-bootstrap CIs per [BENCHMARK_STANDARD.md](BENCHMARK_STANDARD.md)):
  - **Core Code (6):** `python`, `rust`, `java`, `cpp`, `go`, `typescript` + **Secondary Code (3):** `zig`, `sql`, `shell`
  - **Multilingual Tier-A (8):** `zh`, `ja`, `ko`, `es`, `de`, `fr`, `ru`, `ar` + **Tier-B (7):** `pt`, `it`, `hi`, `vi`, `pl`, `tr`, `nl`
  - **Multi-Turn `tools_json` / MCP & Polyglot SWE Debugging**
  - **Long-Context (`4K–8K`) Reasoning & Prose**
