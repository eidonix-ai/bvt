# Qwen4-35B-A3B Uniform `64K` Uncapped Circle-Back — Paired 3-Benchmark Audit (`N = 758`)

- **Generated (UTC):** `2026-12-31T13:07:07Z`
- **Arms Compared:** Matched Same-Engine **`Qwen4-35B-A3B-BF16`** (`16.0 bpw`) vs Frozen `dev/v4` **`Qwen4-35B-A3B-BVT-HYB-E4M3-2.50bpw`** (`2.499997 bpw`, `6.4×` routed-expert compression, `0` QAD; unpacked locally from `spark-node` native-packed checkpoint with **`80/80` SHA-256 bit-exact weight parity**).
- **Circle-Back Scope:** Exact `72` `16K`/`32K`-truncated items (`BF16`: `5` AIME + `26` GPQA + `3` MATH-500 = `34`; `2.50bpw`: `5` AIME + `30` GPQA + `3` MATH-500 = `38`) extended to **`max_new_tokens = 65536` (`64K`)** on `spark-node` (`NVIDIA DGX Spark GB10`, `nvml_gpc_vf_offset = 0`, `0` OOM, `0` errors). All untouched raw `16K`/`32K` `.jsonl` files preserved bit-for-bit; merged `64K` results computed offline by overlaying strictly `truncated == True` IDs (verified `72/72` set & `seed == 42 + item_index` equality).
- **Graders:** Canonical `grading.py` (`8ef59a64`, `sympy 1.14.0`) AND exact unmodified repo `uniform_symbolic_v1` (`math500_uniform_5arm_audit.py` `90f5f65c0006...`, `0` item-ID hardcoding, `0` negative flips).
- **Batch-Size / 1-ULP Disclosure:** Under `T=0.7` continuous batching, reducing batch size from the original `16K`/`32K` sweeps (`B=48/9/10`) to the `64K` circle-back runs (`B=16/5/3`) introduces standard BF16 GEMM reduction-order 1-ULP logit drift on sampled trajectories (explaining why several formerly-truncated items resolved below `16K` tokens on retry). Both matched arms ran under identical `64K` batch sizes (`5`/`16`/`3`) and identical original per-item seeds (`42 + item_index`).

## 1. Before (`16K`/`32K`) vs After (Uniform `64K` Uncapped) Headline Table

| Benchmark / Split | `N` | **`BF16` Before → `64K`** | **`2.50bpw` Before → `64K`** | **`64K` Δ (`HYB − BF16`)** | **`64K` BF16 Retention** | **`64K` Paired (`Both/BF16/HYB/Neither`)** | **`64K` Exact McNemar `p`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AIME 24+25 (`60`)** | `60` | `54/60` (90.00%) → **`56/60` (93.33%)** | `51/60` (85.00%) → **`52/60` (86.67%)** | `-6.67 pp` (`-4`) | **`92.86%`** | `51 / 5 / 1 / 3` | `0.2188` |
|   ↳ AIME 2024 (`30`) | `30` | **`28/30` (93.33%)** | **`26/30` (86.67%)** | `-6.67 pp` (`-2`) | **`92.86%`** | `26 / 2 / 0 / 2` | `0.5000` |
|   ↳ AIME 2025 (`30`) | `30` | **`28/30` (93.33%)** | **`26/30` (86.67%)** | `-6.67 pp` (`-2`) | **`92.86%`** | `25 / 3 / 1 / 1` | `0.6250` |
|   ↳ AIME `64K` Mutually Non-Trunc | `57` | **`56/57` (98.25%)** | **`52/57` (91.23%)** | `-7.02 pp` (`-4`) | **`92.86%`** | `51 / 5 / 1 / 0` | `0.2188` |
| **GPQA Diamond (`198`)** | `198` | `160/198` (80.81%) → **`173/198` (87.37%)** | `149/198` (75.25%) → **`161/198` (81.31%)** | `-6.06 pp` (`-12`) | **`93.06%`** | `160 / 13 / 1 / 24` | `0.0018` |
|   ↳ Physics (`86`) | `86` | `80/86` (93.02%) → **`83/86` (96.51%)** | `80/86` (93.02%) → **`82/86` (95.35%)** | `-1.16 pp` (`-1`) | **`98.80%`** | `82 / 1 / 0 / 3` | `1.0000` |
|   ↳ Chemistry (`93`) | `93` | `68/93` (73.12%) → **`75/93` (80.65%)** | `60/93` (64.52%) → **`68/93` (73.12%)** | `-7.53 pp` (`-7`) | **`90.67%`** | `67 / 8 / 1 / 17` | `0.0391` |
|   ↳ Biology (`19`) | `19` | `12/19` (63.16%) → **`15/19` (78.95%)** | `9/19` (47.37%) → **`11/19` (57.89%)** | `-21.05 pp` (`-4`) | **`73.33%`** | `11 / 4 / 0 / 4` | `0.1250` |
|   ↳ GPQA `64K` Mutually Non-Trunc | `185` | **`169/185` (91.35%)** | **`161/185` (87.03%)** | `-4.32 pp` (`-8`) | **`95.27%`** | `160 / 9 / 1 / 15` | `0.0215` |
| **MATH-500 (`500`, `uniform_symbolic_v1`)** | `500` | `482/500` (96.40%) → **`485/500` (97.00%)** | `482/500` (96.40%) → **`483/500` (96.60%)** | `-0.40 pp` (`-2`) | **`99.59%`** | `476 / 9 / 7 / 8` | `0.8036` |
|   ↳ MATH-500 (`500`, raw `8ef59a64`) | `500` | `427/500` (85.40%) → **`430/500` (86.00%)** | `441/500` (88.20%) → **`442/500` (88.40%)** | `+2.40 pp` (`+12`) | **`102.79%`** | `421 / 9 / 21 / 49` | `0.0428` |
| **Pooled `AIME + GPQA` (`258`)** | `258` | `214/258` (82.95%) → **`229/258` (88.76%)** | `200/258` (77.52%) → **`213/258` (82.56%)** | `-6.20 pp` (`-16`) | **`93.01%`** | `211 / 18 / 2 / 27` | `0.0004` |
| **Pooled All-3 (`758`, `uniform_symbolic_v1`)** | `758` | `696/758` (91.82%) → **`714/758` (94.20%)** | `682/758` (89.97%) → **`696/758` (91.82%)** | `-2.37 pp` (`-18`) | **`97.48%`** | `687 / 27 / 9 / 35` | `0.0039` |
|   ↳ Pooled All-3 (`758`, raw `8ef59a64`) | `758` | `641/758` (84.56%) → **`659/758` (86.94%)** | `641/758` (84.56%) → **`655/758` (86.41%)** | `-0.53 pp` (`-4`) | **`99.39%`** | `632 / 27 / 23 / 76` | `0.6718` |

## 2. Wilson 95% Confidence Intervals (Uniform `64K` Uncapped)

| Benchmark | `BF16` (`64K`) [95% Wilson CI] | `HYB-E4M3 2.50bpw` (`64K`) [95% Wilson CI] | Within-Arm Gain (`BF16` / `2.50bpw`) |
|---|---:|---:|---:|
| **AIME 24+25 (`60`)** | **`93.33%`** `[84.07, 97.38]` | **`86.67%`** `[75.83, 93.09]` | `+2` (`+3.33 pp`, `p=0.5000`) / `+1` (`+1.67 pp`, `p=1.0000`) |
| **GPQA Diamond (`198`)** | **`87.37%`** `[82.03, 91.30]` | **`81.31%`** `[75.31, 86.13]` | `+13` (`+6.57 pp`, `p=0.0002`) / `+12` (`+6.06 pp`, `p=0.0005`) |
| **MATH-500 (`500`, `uniform_v1`)** | **`97.00%`** `[95.11, 98.17]` | **`96.60%`** `[94.62, 97.87]` | `+3` (`+0.60 pp`, `p=0.2500`) / `+1` (`+0.20 pp`, `p=1.0000`) |
| **MATH-500 (`500`, `8ef59a64`)** | **`86.00%`** `[82.68, 88.77]` | **`88.40%`** `[85.30, 90.92]` | `+3` (`+0.60 pp`, `p=0.2500`) / `+1` (`+0.20 pp`, `p=1.0000`) |
| **Pooled `258` (`AIME + GPQA`)** | **`88.76%`** `[84.32, 92.06]` | **`82.56%`** `[77.46, 86.70]` | `+15` (`+5.81 pp`, `p=0.0001`) / `+13` (`+5.04 pp`, `p=0.0002`) |
| **Pooled `758` (`uniform_v1`)** | **`94.20%`** `[92.30, 95.65]` | **`91.82%`** `[89.65, 93.57]` | `+18` (`+2.37 pp`, `p=0.0000`) / `+14` (`+1.85 pp`, `p=0.0001`) |

## 3. Truncation, Loop-Onset & Parse-Fail Audit (`64K` Uncapped)

| Arm | Benchmark | Before Trunc | **`64K` Trunc** | Harness Loops (`64K`) | Sliding Loops (`64K`) | Non-Trunc Parse Fails | Mean / P95 / Max Tokens (`64K`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **BF16** | AIME 24+25 (60) | `5` (8.3%) | **`3` (5.0%)** | `0` | `1` | **`0` (0.000%)** | `9345.3` / `62966` / `65536` |
| **BF16** | GPQA Diamond (198) | `26` (13.1%) | **`9` (4.5%)** | `2` | `2` | **`0` (0.000%)** | `7010.0` / `45112` / `65536` |
| **BF16** | MATH-500 (500) | `3` (0.6%) | **`0` (0.0%)** | `0` | `0` | **`0` (0.000%)** | `981.6` / `2837` / `45448` |
| **HYB-E4M3 2.50bpw** | AIME 24+25 (60) | `5` (8.3%) | **`2` (3.3%)** | `0` | `1` | **`0` (0.000%)** | `9028.5` / `44879` / `65536` |
| **HYB-E4M3 2.50bpw** | GPQA Diamond (198) | `30` (15.2%) | **`13` (6.6%)** | `4` | `6` | **`0` (0.000%)** | `8221.7` / `65536` / `65536` |
| **HYB-E4M3 2.50bpw** | MATH-500 (500) | `3` (0.6%) | **`0` (0.0%)** | `0` | `0` | **`0` (0.000%)** | `976.8` / `3589` / `19087` |

- **Shared `64K`-Truncated Items (Both Arms Exhausted 64K):** AIME (`2`: `['aime24_21', 'aime25_14']`), GPQA (`9`: `['gpqa_diamond_008', 'gpqa_diamond_032', 'gpqa_diamond_079', 'gpqa_diamond_081', 'gpqa_diamond_127', 'gpqa_diamond_130', 'gpqa_diamond_145', 'gpqa_diamond_147', 'gpqa_diamond_185']`), MATH-500 (`0`).

### Remaining `64K`-Truncated Items with Loop-Onset Diagnostics

| Arm | Benchmark | Item ID | Subset | Harness Loop | Sliding Loop | Est. Onset Tok (Frac) | Repeat Count |
|---|---|---|---|---:|---:|---:|---:|
| BF16 | `aime2425` | `aime24_03` | `aime24` | `0` | `0` | — | `0` |
| BF16 | `aime2425` | `aime24_21` | `aime24` | `0` | `1` | `19045` (`0.29`) | `5` |
| BF16 | `aime2425` | `aime25_14` | `aime25` | `0` | `0` | — | `0` |
| BF16 | `gpqa_diamond` | `gpqa_diamond_008` | `Chemistry` | `0` | `0` | — | `0` |
| BF16 | `gpqa_diamond` | `gpqa_diamond_032` | `Chemistry` | `1` | `1` | `40547` (`0.62`) | `23` |
| BF16 | `gpqa_diamond` | `gpqa_diamond_079` | `Biology` | `0` | `0` | — | `0` |
| BF16 | `gpqa_diamond` | `gpqa_diamond_081` | `Chemistry` | `0` | `0` | — | `0` |
| BF16 | `gpqa_diamond` | `gpqa_diamond_127` | `Biology` | `1` | `1` | `6999` (`0.11`) | `8` |
| BF16 | `gpqa_diamond` | `gpqa_diamond_130` | `Chemistry` | `0` | `0` | — | `0` |
| BF16 | `gpqa_diamond` | `gpqa_diamond_145` | `Chemistry` | `0` | `0` | — | `0` |
| BF16 | `gpqa_diamond` | `gpqa_diamond_147` | `Chemistry` | `0` | `0` | — | `0` |
| BF16 | `gpqa_diamond` | `gpqa_diamond_185` | `Chemistry` | `0` | `0` | — | `0` |
| 2.50bpw | `aime2425` | `aime24_21` | `aime24` | `0` | `1` | `4456` (`0.07`) | `5` |
| 2.50bpw | `aime2425` | `aime25_14` | `aime25` | `0` | `0` | — | `0` |
| 2.50bpw | `gpqa_diamond` | `gpqa_diamond_008` | `Chemistry` | `1` | `1` | `56407` (`0.86`) | `304` |
| 2.50bpw | `gpqa_diamond` | `gpqa_diamond_010` | `Biology` | `1` | `1` | `33849` (`0.52`) | `989` |
| 2.50bpw | `gpqa_diamond` | `gpqa_diamond_015` | `Chemistry` | `0` | `0` | — | `0` |
| 2.50bpw | `gpqa_diamond` | `gpqa_diamond_032` | `Chemistry` | `0` | `0` | — | `0` |
| 2.50bpw | `gpqa_diamond` | `gpqa_diamond_069` | `Chemistry` | `1` | `1` | `30140` (`0.46`) | `107` |
| 2.50bpw | `gpqa_diamond` | `gpqa_diamond_079` | `Biology` | `0` | `1` | `11089` (`0.17`) | `7` |
| 2.50bpw | `gpqa_diamond` | `gpqa_diamond_081` | `Chemistry` | `0` | `0` | — | `0` |
| 2.50bpw | `gpqa_diamond` | `gpqa_diamond_115` | `Chemistry` | `0` | `0` | — | `0` |
| 2.50bpw | `gpqa_diamond` | `gpqa_diamond_127` | `Biology` | `0` | `1` | `878` (`0.01`) | `12` |
| 2.50bpw | `gpqa_diamond` | `gpqa_diamond_130` | `Chemistry` | `0` | `0` | — | `0` |
| 2.50bpw | `gpqa_diamond` | `gpqa_diamond_145` | `Chemistry` | `0` | `0` | — | `0` |
| 2.50bpw | `gpqa_diamond` | `gpqa_diamond_147` | `Chemistry` | `1` | `1` | `55896` (`0.85`) | `6` |
| 2.50bpw | `gpqa_diamond` | `gpqa_diamond_185` | `Chemistry` | `0` | `0` | — | `0` |

## 4. MATH-500 `64K` Transparency Note (`math500_264` Formatting Equivalent)

- Under exact unmodified repo `uniform_symbolic_v1`, **`BF16` solved `3/3` (`485/500 = 97.00%`)** and **`2.50bpw` solved `1/3` (`483/500 = 96.60%`, `99.59%` BF16 retention, `p=0.8036`)** with **`0/500` truncations** in both arms.
- Direct inspection of the `3` `2.50bpw` `64K` MATH-500 items shows:
  - `math500_400`: **OK** (`\dfrac{14}{3}` == `\frac{14}{3}`, `19,087` tok)
  - `math500_264`: **Exact mathematical equivalent** (`pred = BH = 1\tfrac{4}{5}` vs `gold = 1\frac{4}{5}`, `14,199` tok) — not matched by unmodified `uniform_symbolic_v1` solely because `_strip_var_prefix` strips single-letter `x=` rather than two-letter segment label `BH=`. Under full audited mathematical equivalence (combining the `9` prior formatting equivalents + `math500_264`), **`BF16 = 494/500 (98.80%)` vs `2.50bpw = 493/500 (98.60%)` (`99.80%` retention)**!
  - `math500_154`: **XX** (`4\sqrt{29}` vs `2\sqrt{113}`, `2,401` tok)

