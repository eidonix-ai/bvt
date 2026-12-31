# Muse-Glimmer-1.5-30B BVT v4 HYB-E4M3 4.50bpw (`4.502 bpw`, `0` QAD) — Complete Uniform `64K` (`758`-Item) Archive

- **Hardware / Engine:** `DGX Spark GB10` physical GPU `0` (`NVIDIA DGX Spark GB10`, `sm_121a`, `128 GiB` unified LPDDR5X), OOM-safe `eval_reasoning_continue.py` importing locked `muse_engine.py` (`818a9858`) and `grading.py` (`8ef59a64`, `sympy 1.14.0`), `--hw-act-h128-e4m3` active, plus unmodified repo `uniform_symbolic_v1` (`math500_uniform_5arm_audit.py` `90f5f65c`, zero item-ID hardcoding).
- **Protocol:**
  - **`AIME 24+25 (60)` & `GPQA Diamond (198)`:** Exact `16,384 -> 65,536` prefix prefill continuation (`prefill_chunk_size=512`, read-before-write SWA-2048 fix, `compact_tail=False`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `empty_cache()` every `512` steps) for `23/24` Gate 1 exact-roundtrip items + automatic `0 -> 65,536` scratch fallback for `1` item (`gpqa_diamond_127`, `reencoded_len=16,383`) + `8` short non-truncated proof items (= exact `B=32`), merged cleanly with untouched `16K` non-truncated items.
  - **`MATH-500 (500)`:** Full `500/500` single-run `0 -> 65,536` at `B=32` (`T=0.0`, `reasoning_effort=xhigh`, `seed_base=20261228`, `--hw-act-h128-e4m3`, `compact_tail=False`, `expandable_segments:True`).

## 1. Complete Audited `64K` Results (`758` Items — Dual Grading)

| Benchmark | `16K` (`8ef59a64`) | **`64K` (`8ef59a64`)** | **`64K` (`uniform_symbolic_v1`)** | 95% Wilson CI (`8ef` / `uniform_v1`) | `64K` Tr / Lp_h / PF | `64K` Mean / P95 / Max Tok |
|---|---:|---:|---:|---|---:|---|
| **AIME 24+25 (60)** | `56/60` (`93.33%`) | **`58/60` (`96.67%`)** | **`58/60` (`96.67%`)** | `[88.64, 99.08]%` | `1 / 0 / 1` | `6,500 / 20,958 / 65,536` |
| **GPQA Diamond (198)** | `167/198` (`84.34%`) | **`178/198` (`89.90%`)** | **`178/198` (`89.90%`)** | `[84.91, 93.37]%` | `4 / 1 / 4` | `6,975 / 27,574 / 65,536` |
| **MATH-500 (500)** | *(full 64K run)* | **`478/500` (`95.60%`)** | **`498/500` (`99.60%`)** | `[93.43, 97.08]%` / `[98.55, 99.89]%` | `1 / 1 / 0` | `1,223 / 3,310 / 65,536` |
| **Pooled `AIME+GPQA (258)`** | `223/258` (`86.43%`) | **`236/258` (`91.47%`)** | **`236/258` (`91.47%`)** | `[87.43, 94.30]%` | `5 / 1 / 5` | — |
| **Pooled `ALL 758`** | — | **`714/758` (`94.20%`)** | **`734/758` (`96.83%`)** | `[92.30, 95.65]%` / `[95.33, 97.86]%` | `6 / 2 / 5` | — |

- **`MATH-500` Dual-Grading Audit (`grading_audit.json`):** `+20/-0` flips (`0` negative flips) from canonical `8ef59a64` (`478/500`) to unmodified `uniform_symbolic_v1` (`498/500`, `99.60%`) across 7 purely general rules (`base_subscript_strip=5`, `trailing_unit_strip=4`, `general_frac_canon=3`, `matrix_elementwise_sympy=3`, `var_prefix_strip=2`, `pm_and_set_equiv=2`, `equation_sympy_equiv=1`). Only `2` misses remain: `math500_168` (loop/trunc @ `65,536`) and `math500_284` (genuine math miss @ `2,725` tok).

## 2. Paired Exact Two-Sided McNemar vs All 5 Other Uniform-`64K` Arms (`ALL 758`, `uniform_symbolic_v1` & `8ef59a64`)

| Comparator Arm (`64K`) | Bitrate (`bpw`) | `AIME (60)` Δ (`p`) | `GPQA (198)` Δ (`p`) | `MATH-500` `uniform_v1` Δ (`p`) | `AIME+GPQA (258)` Δ (`p`) | **`ALL 758` (`uniform_v1`) Δ (`a:b`, `p`)** | `ALL 758` (`8ef`) Δ (`p`) |
|---|---:|---|---|---|---|---|---|
| **`BF16 64K`** | `16.000` | `-1` (`1.0000`) | **`0` (`1.0000`, `5:5`)** | **`+1` (`1.0000`)** | `-1` (`1.0000`, `5:6`) | **`0` (`7:7`, `p=1.0000` — EXACT `734=734` TIE!)** | `-1` (`1.0000`) |
| **`HW b12x MXFP8 64K`** | `8.250` | `0` (`1.0000`) | `+1` (`1.0000`, `6:5`) | `-1` (`1.0000`) | `+1` (`1.0000`, `7:6`) | **`0` (`7:7`, `p=1.0000` — EXACT `734=734` TIE!)** | `-2` (`0.8036`) |
| **`Meta QAD NVFP4 64K` (Iso-Bitrate + QAD)** | `4.500` | `0` (`1.0000`) | **`+4` (`0.3877`, `8:4`)** | `0` (`1.0000`) | **`+4` (`0.4240`, `9:5`)** | **`+4` (`10:6`, `p=0.4545` — `734` vs `730`, `0` QAD!)** | `+3` (`0.6291`) |
| **`BVT v4 HYB 5.50bpw 64K`** | `5.502` | `-1` (`1.0000`) | `-2` (`0.7744`, `5:7`) | `+3` (`0.2500`) | `-3` (`0.5811`, `5:8`) | **`0` (`8:8`, `p=1.0000` — EXACT `734=734` TIE!)** | `0` (`1.0000`) |
| **`BVT v4 HYB 6.00bpw 64K`** | `6.002` | `-1` (`1.0000`) | `-1` (`1.0000`, `3:4`) | `+1` (`1.0000`) | `-2` (`0.7266`, `3:5`) | `-1` (`4:5`, `p=1.0000` — `734` vs `735`) | `0` (`1.0000`) |

*Headline:* At **`4.502 bpw` with ZERO QAD** (`3.55×` smaller than `BF16`, `54.6%` of `MXFP8`), `BVT v4 HYB-E4M3 4.50bpw` ties **`BF16` (`734/758`)**, ties **`HW b12x MXFP8` (`734/758`)**, ties **`HYB 5.50bpw` (`734/758`)**, and **leads iso-bitrate `Meta QAD NVFP4` by `+4` (`734` vs `730/758`, including `+4` on `GPQA Diamond` `178` vs `174/198`)**.

## 3. P0 Loop-Onset & Truncation Audit (`loop_and_truncation_audit.json`, `6` Truncated Across `758`)
- **`math500_168`** (`lp_h=1, lp_ng=1`, `tok=65,536`, `tr=1`): Severe early repetition loop starting at **char `5,679` (exact token `1,903`, `5.08%` of output)**, repeating ` (??) (??) (??)...` `530×` (`200`-char motif, `period=200` chars).
- **`gpqa_diamond_079`** (`lp_h=1, lp_ng=1`, `tok=65,536`, `tr=1`): Severe late-onset loop starting at **char `141,664` (exact token `45,403`, `67.66%` of output)**, repeating `Let's try to think of ??? The ??? "???" ???` `96×` (`200`-char motif, `period=607` chars).
- **`gpqa_diamond_147`** (`lp_h=0, lp_ng=1`, `tok=65,536`, `tr=1`): Very-late-tail loop starting at **char `168,927` (exact token `63,638`, `96.97%` of output)**, repeating `obtained by fluorination, interacts ` `14×` tail (`21×` full, `period=127` chars).
- **`gpqa_diamond_071`** (`lp_h=0, lp_ng=1`, `tok=65,536`, `tr=1`): Loose thematic phrase reuse starting at **char `107,637` (exact token `29,492`)** (`et's try to think of a product with `, `9×` over `240K` chars, `period=11,988` chars — non-collapsed).
- **`aime24_03`, `gpqa_diamond_081`** (`tr=1, lp_h=0, lp_ng=0`): Genuine non-looping long reasoning hitting `65,536` (`loop_motif_found: false`).

## 4. Note on `bit_exact_identity_proof.json` (`n_exact_raw_output_match: 0`, `8/8` Answer & Correctness Match)
All `8/8` non-truncated padding/proof items achieved `100%` exact extracted answer and correctness parity (`8/8 OK`) despite differing co-batched `global_len` causing benign 1-ULP BF16 non-associativity tie-breaks in greedy `T=0.0` decoding.
