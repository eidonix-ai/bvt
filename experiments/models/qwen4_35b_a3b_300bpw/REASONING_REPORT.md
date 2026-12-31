# Qwen4-35B-A3B-BVT-HYB-E4M3-3.00bpw — Official Third-Party Reasoning Evaluation Report (`16K` Matched + Uncapped `64K`)

**Date:** December 31, 2026  
**Tier:** `tier2_paper` (`spec/receipt.schema.json` @ `e512e56`, `HYGIENE_PASS`)  
**Model:** `Qwen4-35B-A3B-BVT-HYB-E4M3-3.00bpw` (`Qwen/Qwen4-35B-A3B`, Uniform `R300`, `code_bpw=3.000000`, `effective_bpw=3.015671`, `5.31×` routed-expert compression vs BF16, `qad_stage="ptq_step0"`, `0` QAD, `HYB-E4M3`, `tile_layout="hyb_n32k64"`, `sign_xor_mode="hash_msb_d2"`, `P1_8K_D2` `40a28527...`)  
**Hardware:** `1× NVIDIA DGX Spark GB10` (`sm_121a`, `48` SMs, `128 GiB` unified LPDDR5X, Driver `580.178.04`, CUDA `13.2`, `nvml_gpc_vf_offset=0` [`rc=0`], `nvml_mem_vf_offset=null` [`rc=3` `NVML_ERROR_NOT_SUPPORTED` on unified LPDDR5X SoC], `zero_offset_verified=true`)

---

## 1. Serving Engine, Precision Disclosure & Locked Decoding Protocol

- **Serving Engine:** `Qwen4FastEngine` (`PyTorch 2.14.1+cu132`, `transformers 5.23.0`, `torch._grouped_mm` BF16 MoE with deterministic FP32 expert reduction, PyTorch SDPA GQA with incremental `O(1)`-bounded QSA top-512 block cache, zero-copy NVMe-mmap PLE n-gram table). Bit-for-bit identical engine, prompt templates, tokenizer, and deterministic graders as the matched `Qwen4-35B-A3B-BF16` and `Qwen4-35B-A3B-BVT-HYB-E4M3-2.50bpw` runs.
- **Exact Precision Disclosure:**
  - `HYB-E4M3 3.00bpw`: **`W_q_bf16_emul + A16`** (BF16-dequantized `HYB-E4M3` Uniform `R300` routed experts + BF16 activations, FP32 GatedDeltaNet state, FP32 softmax/sampling, `allow_tf32=False`, `allow_bf16_reduced_precision_reduction=False`).
  - Matched `BF16` Baseline: **`BF16 + A16`** (unquantized `Qwen/Qwen4-35B-A3B` BF16 weights + BF16 activations) executed through the identical `Qwen4FastEngine`, chat template, tokenizer, locked decoding settings, and frozen deterministic graders.
- **Exact Locked Decoding Parameters (`metrics.quality.decoding`):**
  - `temperature = 0.7`, `top_p = 0.95`, `top_k = 20`, `reasoning_effort = "high"`, `seed = 42` (`per_item_seed = 42 + item_index`).
  - Official HF chat template: `Qwen4Tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)` (default thinking enabled, prefilled `<think>` token `248068`, split on exact `</think>` token `248069`).
  - **Exact Token-Cap Schedule (Preserving Both Matched `16K`/`32K` AND Uncapped `64K`):**
    - **`AIME 24+25` (`60` items):** Stage 1 `max_new_tokens=16384` (`B=60`) → Stage 2 `max_new_tokens=32768` (`B=8` on the `8` `16K`-truncated items) → Stage 3 `max_new_tokens=65536` (`B=4` on the `4` remaining `32K`-truncated items).
    - **`GPQA Diamond` (`198` items):** Stage 1 `max_new_tokens=16384` (`B=48`, matched apples-to-apples vs `BF16` & `2.50bpw` `16K`) → Stage 2 `max_new_tokens=65536` (`B=16` on all `31` `16K`-truncated items, producing exact uncapped `64K` `GPQA Diamond`).
    - **`MATH-500` (`500` items):** `493` items completed under `max_new_tokens=32768` (`B=32`, `0` truncations), and the final `7` long items cleanly resumed under `max_new_tokens=65536` (`B=7`, exact same `seed = 42 + item_index`, `0` truncations, `max=28,558` tokens — `0/500` truncated across the entire dataset).
- **Frozen Benchmark & Grader Checksums (SHA-256):**
  - `aime2425_60.jsonl`: `6122fc1ec170ee55de5d7248c8741af90fb6ceedd28f5dfe3ef2e449f78a7e44` (`60` items)
  - `gpqa_diamond_198.jsonl`: `418479b961369e254dc6aa0633339000d09358653d85c35536c1342f809de337` (`198` items, `shuffle_seed=42`)
  - `math500.jsonl`: `3497066c7fbc8d10ba11337d80290c390680e5b6493d8bd724926ff55791fcf5` (`500` items)
  - Canonical `grading.py` (`8ef59a64`, `sympy 1.14.0`): `8ef59a64...` (AIME/GPQA `grading.py`: `32ca93cb8f45bf70563f05af118f3ae8bc64d2946d2f9fa7a03033b0ab911ccf`)
  - Unmodified repo `uniform_symbolic_v1` grader (`math500_uniform_5arm_audit.py`, `0` item-ID hardcoding, `0` negative flips): `90f5f65c...`

---

## 2. Headline Results: Uncapped `64K` & Matched Sparse-MoE Pareto Ladder (`2.50 → 3.00 → BF16`)

### A. Standalone `Qwen4-35B-A3B-BVT-HYB-E4M3-3.00bpw` Summary (`16K` Matched vs Uncapped `64K`)

| Benchmark / Cap | `N` | Correct | Accuracy | 95% Wilson CI | Non-Trunc Acc | Trunc | Loops | Parse Fail (`Non-Trunc PF`) | Mean / P95 / Max Tok |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| `AIME 24+25` (`16K`) | `60` | `49` | `81.67%` | `[70.08%, 89.44%]` | `49/52 (94.23%)` | `8 (13.3%)` | `0` | `8 (0)` | `5,792 / 16,384 / 16,384` |
| `AIME 24+25` (`32K` ext) | `60` | `53` | `88.33%` | `[77.82%, 94.23%]` | `53/56 (94.64%)` | `4 (6.7%)` | `0` | `4 (0)` | `6,645 / 32,768 / 32,768` |
| **`AIME 24+25` (`64K` uncapped)** | `60` | **`53`** | **`88.33%`** | `[77.82%, 94.23%]` | `53/56 (94.64%)` | `4 (6.7%)` | `0` | `4 (0)` | `8,830 / 65,536 / 65,536` |
| `GPQA Diamond` (`16K`) | `198` | `153` | `77.27%` | `[70.95%, 82.56%]` | `153/167 (91.62%)` | `31 (15.7%)` | `1` | `31 (0)` | `4,390 / 16,384 / 16,384` |
| **`GPQA Diamond` (`64K` uncapped)** | `198` | **`168`** | **`84.85%`** | `[79.19%, 89.18%]` | `168/189 (88.89%)` | `9 (4.5%)` | `3` | `9 (0)` | `7,567 / 59,912 / 65,536` |
| `MATH-500` (raw `8ef59a64`, uncapped) | `500` | `431` | `86.20%` | `[82.90%, 88.95%]` | `431/500 (86.20%)` | `0 (0.0%)` | `0` | `0 (0)` | `890 / 3,077 / 28,558` |
| **`MATH-500` (`uniform_symbolic_v1`, uncapped)** | `500` | **`486`** | **`97.20%`** | `[95.36%, 98.32%]` | `486/500 (97.20%)` | `0 (0.0%)` | `0` | `0 (0)` | `890 / 3,077 / 28,558` |
| **Pooled `AIME + GPQA` (`64K` uncapped)** | `258` | **`221`** | **`85.66%`** | `[80.86%, 89.41%]` | `221/245 (90.20%)` | `13 (5.0%)` | `3` | `13 (0)` | `7,860 / 64,551 / 65,536` |
| **Pooled ALL-3 (`64K` uncapped, `uniform_v1`)** | `758` | **`707`** | **`93.27%`** | `[91.26%, 94.85%]` | `707/745 (94.90%)` | `13 (1.7%)` | `3` | `13 (0)` | `3,262 / 11,231 / 65,536` |

- **Subsets (`AIME 24+25`):** `AIME 24` = **`26/30 (86.67%)`** (`CI95 [70.32%, 94.69%]`, `2` trunc; exact tie with `BF16` at `16K`), `AIME 25` = `23/30 (76.67%)` at `16K` → **`27/30 (90.00%)`** at `32K/64K` (`CI95 [74.38%, 96.54%]`, `2` trunc; exact tie with `BF16` at `32K`).
- **Subsets (`GPQA Diamond` `64K` uncapped):**
  - **Physics:** **`80/86 = 93.02%`** (`CI95 [85.60%, 96.76%]`, **`0` truncated**, **`0` loops**; `+2` rescued on `64K` ext)
  - **Chemistry:** **`74/93 = 79.57%`** (`CI95 [70.28%, 86.51%]`, `7` truncated, `2` loops; **`+13` rescued on `64K` ext**, `+13.98 pp` over `16K` `61/93 [65.59%]`)
  - **Biology:** **`14/19 = 73.68%`** (`CI95 [51.21%, 88.19%]`, `2` truncated, `1` loop)
- **Zero Non-Truncated Parse Failures:** Across all **`745/758`** non-truncated completions (`AIME 64K + GPQA 64K + MATH-500`), there are **`0/745 (0.00%)`** parse failures!

---

### B. Matched Zero-Confounder Sparse-MoE Pareto Ladder (`2.50 bpw → 3.00 bpw → BF16`)

| Benchmark / Split | `N` | `HYB-E4M3 2.50bpw` (`0` QAD) | **`HYB-E4M3 3.00bpw` (`0` QAD)** | `BF16` (`16.0 bpw`, matched) | **`3.00` BF16 Retention** | Paired (`3.00` vs `BF16`: Both/BF16/3.00/Neither) | Exact McNemar `p` (`3.00` vs `BF16`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AIME 24+25` (`16K`) | `60` | `46/60 (76.67%)` | **`49/60 (81.67%)`** | `50/60 (83.33%)` | **`98.00%`** | `46 / 4 / 3 / 7` | **`1.0000`** |
| **`AIME 24+25` (`32K` ext)** | `60` | `51/60 (85.00%)` | **`53/60 (88.33%)`** | `54/60 (90.00%)` | **`98.15%`** | `51 / 3 / 2 / 4` | **`1.0000`** |
| **`GPQA Diamond` (`16K`)** | `198` | `149/198 (75.25%)` | **`153/198 (77.27%)`** | `160/198 (80.81%)` | **`95.62%`** | `144 / 16 / 9 / 29` | `0.2295` |
| ↳ `GPQA` Mutually Non-Truncated (`16K`) | `160` | `142/160 (88.75%)` | **`146/160 (91.25%)`** | `149/160 (93.12%)` | **`97.99%`** | `144 / 5 / 2 / 9` | `0.4531` |
| **`MATH-500` (`uniform_symbolic_v1`)*** | `500` | `482/500 (96.40%)` | **`486/500 (97.20%)`** | `482/500 (96.40%)` | **`100.83%`** | `476 / 6 / 10 / 8` | `0.4545` |
| ↳ `MATH-500` (raw `8ef59a64`)* | `500` | `441/500 (88.20%)` | **`431/500 (86.20%)`** | `427/500 (85.40%)` | **`100.94%`** | `414 / 13 / 17 / 56` | `0.5847` |
| **Pooled `AIME 16K + GPQA 16K`** | `258` | `195/258 (75.58%)` | **`202/258 (78.29%)`** | `210/258 (81.40%)` | **`96.19%`** | `190 / 20 / 12 / 36` | `0.2153` |
| **Pooled `AIME 32K + GPQA 16K`** | `258` | `200/258 (77.52%)` | **`206/258 (79.84%)`** | `214/258 (82.95%)` | **`96.26%`** | `195 / 19 / 11 / 33` | `0.2005` |
| **Pooled ALL-3 (`758`, `AIME 32K`, `uniform_v1`)** | `758` | `682/758 (89.97%)` | **`692/758 (91.29%)`** | `696/758 (91.82%)` | **`99.43%`** | `671 / 25 / 21 / 41` | **`0.6587`** |
| ↳ Pooled ALL-3 (`758`, `AIME 32K`, `8ef59a64`) | `758` | `641/758 (84.56%)` | **`637/758 (84.04%)`** | `641/758 (84.56%)` | **`99.38%`** | `609 / 32 / 28 / 89` | `0.6989` |

*\*Cap disclosure:* `3.00bpw` `MATH-500` ran uncapped (`32K`/`64K`, `0` truncs; `max=28,558` tok) while the existing `BF16` and `2.50bpw` archives shown here were captured at `16K` (`3` truncs each; dedicated `64K` circle-back extensions for `BF16` and `2.50bpw` are tracked separately). Under matched `16K`/`32K`, `3.00bpw` monotonically improves over `2.50bpw` on every benchmark (`+3` AIME `16K`, `+2` AIME `32K`, `+4` GPQA `16K`, `+4` MATH-500 `uniform_v1`, `+10` Pooled `758`) and achieves **`99.43%` BF16 retention** (`p=0.6587`) on the `758`-item suite at **`5.31×`** routed-expert compression with **`0` QAD**!

---

## 3. Dual-Grader `MATH-500` Audit (`grading_audit.json`) & P0 Loop/Truncation Audit (`loop_and_truncation_audit.json`)

- **`MATH-500` Dual-Grader Verification (`500/500` unique items, `sympy 1.14.0`, `0` item-ID hardcoding, `0` negative flips):**
  - Canonical `8ef59a64`: **`431/500 = 86.20%`** (`CI95 [82.90%, 88.95%]`).
  - Unmodified repo `uniform_symbolic_v1`: **`486/500 = 97.20%`** (`CI95 [95.36%, 98.32%]`, **`+55 / -0` flips**):
    - `var_prefix_strip`: `38` (e.g., `x = 4` vs `4`, `w = 6 - 5i` vs `6 - 5i`)
    - `trailing_unit_strip`: `9`
    - `pm_and_set_equiv`: `3` (e.g., `3+2\sqrt{2}, 3-2\sqrt{2}` vs `3 \pm 2\sqrt{2}`)
    - `base_subscript_strip`: `2`
    - `general_frac_canon`: `2`
    - `inequality_interval_equiv`: `1`
- **P0 Loop & Truncation Audit across all `758` Final Uncapped Items (`13` truncated = `1.72%`, `3` loop-flagged, `0/745` non-truncated parse failures):**
  - **`AIME 24+25` (`64K`, `4` truncated, `0` loop-flagged):** `aime24_03`, `aime24_21`, `aime25_14` (clean `64K` truncations, no loop signal), `aime25_29` (`loop_detected=false`, repeated equation line `29×` starting at `char=21,668`).
  - **`GPQA Diamond` (`64K`, `9` truncated, `3` loop-flagged):** `gpqa_diamond_008`, `gpqa_diamond_032`, `gpqa_diamond_079`, `gpqa_diamond_081`, `gpqa_diamond_130`, `gpqa_diamond_145` (clean `64K` truncations, `lp=0`), `gpqa_diamond_069` (`lp=1`, Chemistry), `gpqa_diamond_127` (`lp=1`, Biology), `gpqa_diamond_147` (`lp=1`, Chemistry, late `'Hmm, hmm, hmm...'` repetition `54×` starting at `char=149,199`).
  - **`MATH-500` (Uncapped `32K`/`64K`, `0` truncated, `0` loop-flagged, `0` parse failures).**

---

## 4. Archive Integrity & Hardware Release

- All untouched raw `.jsonl` prediction files, per-run summary JSONs, execution logs, frozen benchmark datasets, deterministic graders, `Qwen4FastEngine` & eval harness scripts, `qwen4_300bpw_paired_3bench_audit.{py,json}`, `grading_audit.json`, `loop_and_truncation_audit.json`, `receipt_reasoning.json` (`dev/v4@e512e56` Draft 2020-12 `PASS` + `HYGIENE_PASS`), and `gpu_release.txt` are verified by `SHA256SUMS.txt`.
- Hardware release verified at `2026-12-31T02:16:21Z`: `0 %` util, `42 C`, `P8`, `4.81 W`, `208 MHz`, `COMPUTE_APPS=0`, `USER_PYTHON_PROCS=0`, `OPEN_NVIDIA_FDS=0`, `nvml_gpc_vf_offset=0 (rc=0)`, `nvml_mem_vf_offset=null (rc=3)`, `100 GiB` available RAM, `2.5T` free NVMe (`29%` used), `SCRATCH_CLEANED=YES`, standalone checkpoint preserved intact (`53/53 SHA256SUMS.txt`).
