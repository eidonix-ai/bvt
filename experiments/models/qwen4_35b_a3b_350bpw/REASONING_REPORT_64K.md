# Qwen4-35B-A3B-BVT-HYB-E4M3-3.50bpw — Uniform `64K` Third-Party Reasoning Audit Report (`N = 758`)

**Model:** `Qwen4-35B-A3B-BVT-HYB-E4M3-3.50bpw` (frozen `dev/v4` `e512e56`, `Uniform R350`, `code_bpw = 3.500000`, `effective_bpw = 3.515671` [`4.55×` routed-expert compression vs BF16], `0` QAD)  
**Protocol:** Single-run `0 → 64K` (`--max-new-tokens 65536`), `T = 0.7`, `top_p = 0.95`, `top_k = 20`, `seed = 42` (`42 + item_index`, verified `758/758`), `reasoning_effort = "high"`, `allow_tf32 = False`, `allow_bf16_reduced_precision_reduction = False`  
**Precision Disclosure:** `W_q_bf16_emul + A16` (BF16-dequantized `HYB-E4M3` `3.50bpw` Uniform `R350` routed experts + BF16 activations, FP32 GatedDeltaNet state, FP32 softmax/sampling)  
**Hardware Split (Bit-Identical Checkpoint & Matched Software Stack):**
- `gb10a:0` (`NVIDIA DGX Spark GB10`, `128 GiB` unified LPDDR5X, `nvml_gpc_vf_offset = 0`): `AIME 24+25` (`60`, `B = 12`, `21,808.57 s`, `24.48 tok/s`) + `MATH-500` (`500`, `B = 8`, `19,314.61 s`, `25.53 tok/s`)
- `gb10b:0` (`NVIDIA DGX Spark GB10`, `128 GiB` unified LPDDR5X, `nvml_gpc_vf_offset = 0`): `GPQA Diamond` (`198`, `B = 12`, `53,579.64 s`, `26.71 tok/s`)
- Total emitted tokens across `758` items: **`2,458,232` tokens** (`94,702.82 s` aggregate compute; `0` OOM, `0` errors, **`0/748 [0.000%]` non-truncated parse fails**).

---

## 1. Headline 4-Arm Uniform-`64K` Vernier Ladder (`Qwen4-35B-A3B`, `N = 758`)

Completes the full 4-point `Qwen4-35B-A3B` Uniform-`64K` reasoning ladder (`2.50 / 3.00 / 3.50 / BF16`, `0` QAD):

| Arm | Effective `bpw` | Compression vs BF16 | AIME 24+25 (`60`) | GPQA Diamond (`198`) | Pooled AIME+GPQA (`258`) | MATH-500 (`8ef59a64`) | MATH-500 (`uniform_v1`) | **Pooled ALL 758 (`8ef59a64`)** | **Pooled ALL 758 (`uniform_v1`)** | BF16 Ret. (`v1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BF16` (`16.0 bpw`)** | `16.000000` | `1.00×` | `56/60` (`93.33%`) | `173/198` (`87.37%`) | `229/258` (`88.76%`) | `430/500` (`86.00%`) | `485/500` (`97.00%`) | `659/758` (`86.94%`) | `714/758` (`94.20%`) | `100.00%` |
| **`HYB-E4M3 3.50bpw`** | **`3.515671`** | **`4.55×`** | **`57/60` (`95.00%`)** | **`173/198` (`87.37%`)** | **`230/258` (`89.15%`)** | **`430/500` (`86.00%`)** | **`485/500` (`97.00%`)** | **`660/758` (`87.07%`)** | **`715/758` (`94.33%`)** | **`100.14%`** |
| `HYB-E4M3 3.00bpw` | `3.015671` | `5.31×` | `53/60` (`88.33%`) | `168/198` (`84.85%`) | `221/258` (`85.66%`) | `431/500` (`86.20%`) | `486/500` (`97.20%`) | `652/758` (`86.02%`) | `707/758` (`93.27%`) | `99.02%` |
| `HYB-E4M3 2.50bpw` | `2.499997` | `6.40×` | `52/60` (`86.67%`) | `161/198` (`81.31%`) | `213/258` (`82.56%`) | `442/500` (`88.40%`) | `483/500` (`96.60%`) | `655/758` (`86.41%`) | `696/758` (`91.82%`) | `97.48%` |

**Key Finding:** At **`3.515671` effective bpw** (`4.55×` routed-expert compression, **`0` QAD**), `Qwen4-35B-A3B-BVT-HYB-E4M3-3.50bpw` achieves **full BF16 parity across all three benchmarks**: **`+1` over BF16 on AIME 24+25 (`57/60` vs `56/60`)**, **exact `173=173` tie on GPQA Diamond**, **exact `485=485` (`430=430` `8ef`) tie on MATH-500**, and **`715/758 (94.33%)` vs `714/758 (94.20%)` (`100.14%` BF16 retention, `14:13`, exact McNemar `p = 1.0000`)** on Pooled ALL `758`. Monotonic Vernier scaling across `2.50 → 3.00 → 3.50 bpw` yields **`+19` net items (`+2.51 pp`, `p = 0.0026`)** over `2.50bpw` and **`+8` net items (`+1.06 pp`, `p = 0.2295`)** over `3.00bpw`.

---

## 2. Detailed Paired Statistical Audit (`3.50bpw` vs `BF16`, `3.00bpw`, & `2.50bpw`)

### 2.1 `3.50bpw 64K` vs `BF16 64K`

| Benchmark / Pool | `N` | `3.50bpw` (`95%` Wilson CI) | `BF16` (`95%` Wilson CI) | `Δ` (`pp`) | BF16 Ret. | Discordant (`3.50` only : `BF16` only) | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AIME 24+25** | `60` | **`57/60` (`95.00%`)** `[86.30, 98.29]` | `56/60` (`93.33%`) `[84.07, 97.38]` | `+1` (`+1.67`) | `101.79%` | `2 : 1` | `1.000000` |
| — AIME 24 | `30` | `29/30` (`96.67%`) `[83.33, 99.41]` | `28/30` (`93.33%`) `[78.68, 98.15]` | `+1` (`+3.33`) | `103.57%` | `1 : 0` | `1.000000` |
| — AIME 25 | `30` | `28/30` (`93.33%`) `[78.68, 98.15]` | `28/30` (`93.33%`) `[78.68, 98.15]` | `0` (`0.00`) | `100.00%` | `1 : 1` | `1.000000` |
| **GPQA Diamond** | `198` | **`173/198` (`87.37%`)** `[82.03, 91.30]` | `173/198` (`87.37%`) `[82.03, 91.30]` | `0` (`0.00`) | `100.00%` | `6 : 6` | `1.000000` |
| — GPQA Mutually Non-Trunc | `188` | `172/188` (`91.49%`) `[86.62, 94.69]` | `172/188` (`91.49%`) `[86.62, 94.69]` | `0` (`0.00`) | `100.00%` | `5 : 5` | `1.000000` |
| **Pooled AIME+GPQA** | `258` | **`230/258` (`89.15%`)** `[84.76, 92.38]` | `229/258` (`88.76%`) `[84.32, 92.06]` | `+1` (`+0.39`) | `100.44%` | `8 : 7` | `1.000000` |
| **MATH-500 (`8ef59a64`)** | `500` | `430/500` (`86.00%`) `[82.68, 88.77]` | `430/500` (`86.00%`) `[82.68, 88.77]` | `0` (`0.00`) | `100.00%` | `12 : 12` | `1.000000` |
| **MATH-500 (`uniform_v1`)** | `500` | **`485/500` (`97.00%`)** `[95.11, 98.17]` | `485/500` (`97.00%`) `[95.11, 98.17]` | `0` (`0.00`) | `100.00%` | `6 : 6` | `1.000000` |
| **Pooled ALL 758 (`8ef59a64`)** | `758` | `660/758` (`87.07%`) `[84.49, 89.27]` | `659/758` (`86.94%`) `[84.35, 89.15]` | `+1` (`+0.13`) | `100.15%` | `20 : 19` | `1.000000` |
| **Pooled ALL 758 (`uniform_v1`)** | `758` | **`715/758` (`94.33%`)** `[92.45, 95.76]` | `714/758` (`94.20%`) `[92.30, 95.65]` | `+1` (`+0.13`) | `100.14%` | `14 : 13` | `1.000000` |

### 2.2 `3.50bpw 64K` vs `3.00bpw 64K` & `2.50bpw 64K`

| Benchmark / Pool | `N` | `3.50bpw` vs `3.00bpw` (`Δ`, `b:c`, `p`) | `3.50bpw` vs `2.50bpw` (`Δ`, `b:c`, `p`) |
|---|---:|---:|---:|
| **AIME 24+25** | `60` | `57` vs `53` (`+4`, `+6.67 pp`, `5:1`, `p = 0.2188`) | `57` vs `52` (`+5`, `+8.33 pp`, `6:1`, `p = 0.1250`) |
| **GPQA Diamond** | `198` | `173` vs `168` (`+5`, `+2.53 pp`, `10:5`, `p = 0.3018`) | **`173` vs `161` (`+12`, `+6.06 pp`, `15:3`, `p = 0.0075`)** |
| **Pooled AIME+GPQA** | `258` | `230` vs `221` (`+9`, `+3.49 pp`, `15:6`, `p = 0.0784`) | **`230` vs `213` (`+17`, `+6.59 pp`, `21:4`, `p = 0.0009`)** |
| **MATH-500 (`8ef59a64`)** | `500` | `430` vs `431` (`-1`, `-0.20 pp`, `12:13`, `p = 1.0000`) | `430` vs `442` (`-12`, `-2.40 pp`, `7:19`, `p = 0.0290`) |
| **MATH-500 (`uniform_v1`)** | `500` | `485` vs `486` (`-1`, `-0.20 pp`, `6:7`, `p = 1.0000`) | `485` vs `483` (`+2`, `+0.40 pp`, `7:5`, `p = 0.7744`) |
| **Pooled ALL 758 (`8ef59a64`)** | `758` | `660` vs `652` (`+8`, `+1.06 pp`, `27:19`, `p = 0.3020`) | `660` vs `655` (`+5`, `+0.66 pp`, `28:23`, `p = 0.5758`) |
| **Pooled ALL 758 (`uniform_v1`)** | `758` | `715` vs `707` (`+8`, `+1.06 pp`, `21:13`, `p = 0.2295`) | **`715` vs `696` (`+19`, `+2.51 pp`, `28:9`, `p = 0.0026`)** |

### 2.3 GPQA Diamond Domain Breakdown (`N = 198`)

| Domain | `N` | `3.50bpw` (`95%` CI, `tr`/`lp`) | `BF16` (`p`) | `3.00bpw` (`p`) | `2.50bpw` (`p`) |
|---|---:|---:|---:|---:|---:|
| **Physics** | `86` | **`84/86` (`97.67%`)** `[91.91, 99.36]`, `tr=0, lp=0` | `83/86` (`96.51%`, `p=1.0000`) | `80/86` (`93.02%`, `p=0.1250`) | `82/86` (`95.35%`, `p=0.5000`) |
| **Chemistry** | `93` | **`74/93` (`79.57%`)** `[70.28, 86.51]`, `tr=7, lp=2` | `75/93` (`80.65%`, `p=1.0000`) | `74/93` (`79.57%`, `p=1.0000`) | `68/93` (`73.12%`, `p=0.1460`) |
| **Biology** | `19` | **`15/19` (`78.95%`)** `[56.67, 91.49]`, `tr=2, lp=1` | `15/19` (`78.95%`, `p=1.0000`) | `14/19` (`73.68%`, `p=1.0000`) | `11/19` (`57.89%`, `p=0.1250`) |

### 2.4 Dual-Grading Verification on MATH-500 (`sympy 1.14.0`, Zero Item-ID Hardcoding)

- Canonical grader `8ef59a64`: `430/500 (86.00%)`, exact `500/500` match against recorded raw `math500_predictions.jsonl`.
- Unmodified repo `uniform_symbolic_v1` (`90f5f65c`): `485/500 (97.00%)`, **`+55` positive / `0` negative flips** (`var_prefix_strip: 40`, `trailing_unit_strip: 8`, `pm_and_set_equiv: 3`, `general_frac_canon: 2`, `base_subscript_strip: 1`, `inequality_interval_equiv: 1`), zero item-ID hardcoding.

---

## 3. P0 Loop & Truncation Diagnostics (`N = 758`, Exact Qwen4 Tokenizer)

- **Truncation Rate:** **`10/758` (`1.32%`)** (`1` AIME + `9` GPQA + `0` MATH-500) — **lowest of all 4 `64K` arms** (`BF16`: `12/758`, `3.00bpw`: `13/758`, `2.50bpw`: `15/758`).
- **Non-Truncated Parse Fails:** **`0/748` (`0.000%`)** across all 3 benchmarks (`100%` of `parse_fail` cases are `65,536`-token truncations inside `<think>`).
- **Clean `>16K` Non-Truncated Rescues:** **`16/22` solved `OK`** (`5/6` AIME, `8/12` GPQA incl. `gpqa_diamond_185 OK @ 43,936 tok`, `3/4` MATH-500).
- **Per-Item Diagnostics for All `10` Truncated Items (`65,536` tokens each):**

| Item ID | Bench / Domain | Harness Loop | Exact Qwen4 Token Onset | Onset Char | Repeats | Classification & Motif |
|---|---|---:|---:|---:|---:|---|
| `aime25_14` | AIME 25 | `False` | `—` | `—` | `0` | Clean non-loop long exploration (max line rep `2×`) |
| `gpqa_diamond_008` | GPQA / Chem | `False` | `—` | `—` | `0` | Clean non-loop long exploration (max line rep `2×`) |
| `gpqa_diamond_032` | GPQA / Chem | `False` | `—` | `—` | `0` | Clean non-loop long exploration (max line rep `3×`) |
| `gpqa_diamond_079` | GPQA / Bio | **`True`** | **`37,629`** (tail `38,744`) | `93,228` | `128×` (`10×` cycle) | **Genuine loop** (`~6,811`-char periodic cycle: `'Let me try: maybe the algorithm is: f(s) = ...'`) |
| `gpqa_diamond_081` | GPQA / Chem | `False` | `—` | `—` | `0` | Clean non-loop long exploration |
| `gpqa_diamond_115` | GPQA / Chem | `False` | `—` | `—` | `0` | Clean non-loop long exploration |
| `gpqa_diamond_127` | GPQA / Bio | `False` | `8,194`* | `17,965`* | `16×`* | Clean truncation; sliding 100-char hits quoted 100-bp DNA prompt sequence (`tail_probe=1×`, active codon indexing at tail) |
| `gpqa_diamond_130` | GPQA / Chem | **`True`** | **`9,258`** | `31,078` | `76×` (`74×` cycle) | **Genuine loop** (`~2,551`-char verbatim re-read cycle: `'Maybe the question is about a different reaction. Let\'s re-read carefully.'`) |
| `gpqa_diamond_145` | GPQA / Chem | `False` | `—` | `—` | `0` | Clean non-loop long exploration (max line rep `2×`) |
| `gpqa_diamond_147` | GPQA / Chem | **`True`** | **`39,942`** (tail `41,768`) | `93,706` | `6×` | **Genuine loop** (`~10,121`-char periodic cycle: `'try to think about which compound is "A4" given the story...'`) |

`8/9` truncated GPQA items in `3.50bpw` overlap identically with `BF16`'s `9` truncated GPQA items (`008, 032, 079, 081, 127, 130, 145, 147`); `3.50bpw` uniquely rescued `gpqa_diamond_185` (`OK @ 43,936 tok`) while truncating on `gpqa_diamond_115`.

---

## 4. Schema Validation, Hygiene, and Release Proof

- **Tier-2 Receipt:** `receipt_reasoning_64k.json` passes `Draft202012Validator` against `bvt_v4_spec/spec/receipt.schema.json` (`e512e56`) with **`0` errors** (`"memory_architecture": "unified_lpddr5x"`, `"nvml_gpc_vf_offset": 0`).
- **Hardware Releases:** Both `gb10a:0` (`gpu_release_gb10a.txt`, `0% / 39C / 4.64W / 0 apps`) and `gb10b:0` (`gpu_release_gb10b.txt`, `0% / 38C / 4.65W / 0 apps`, `115 GiB` avail RAM, `SCRATCH_CLEANED=YES`) explicitly verified idle and released.
- **Checksums:** All raw `.jsonl` files preserved byte-for-byte untouched and verified `100% OK` in `SHA256SUMS.txt`.
