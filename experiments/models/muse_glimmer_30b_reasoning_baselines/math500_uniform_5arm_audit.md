# Uniform 5-Arm Muse-Glimmer-1.5-30B Reasoning & MATH-500 Symbolic-Equivalence Audit

- **Generated (UTC):** `2026-12-29T09:57:14Z`
- **SymPy Version:** `1.14.0`
- **Canonical Grader (`scripts/grading.py`):** `8ef59a6468cda9b9...` (`8ef59a64`)
- **Raw Integrity:** All 15 raw `.jsonl` / `.jsonl.gz` files (`5` arms × `3` benchmarks = `3,790` generations) read strictly read-only and verified bit-for-bit untouched.
- **Zero Hardcoding:** The uniform symbolic-equivalence grader (`v1`) applies 8 general LaTeX/SymPy rules identically across all 5 arms (`general_frac_canon`, `trailing_unit_strip`, `var_prefix_strip`, `base_subscript_strip`, `matrix_elementwise_sympy`, `pm_and_set_equiv`, `inequality_interval_equiv`, `equation_sympy_equiv`). Zero item IDs are hardcoded; `0` negative flips (`True -> False`) occurred across all `2,500` MATH-500 responses.

## 1. Complete 5-Arm Headline Table (`Muse-Glimmer-1.5-30B`, `T=0.0, xhigh, 16K cap, B=32`)

| Arm | bpw | **AIME 24+25 (`60`)** | **GPQA Diamond (`198`)** | **Pooled `258`** | **MATH-500 `8ef59a64` (`500`)** | **MATH-500 Uniform Sym (`500`)** | **Pooled `758` (`8ef59a64`)** | **Pooled `758` (Uniform Sym)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16** | `16.000` | **`56/60` (93.33%)** | **`164/198` (82.83%)** | **`220/258` (85.27%)** | `478/500` (95.60%) | **`497/500` (99.40%)** | `698/758` (92.08%) | **`717/758` (94.59%)** |
| **HW b12x MXFP8** | `8.250` | **`54/60` (90.00%)** | **`168/198` (84.85%)** | **`222/258` (86.05%)** | `480/500` (96.00%) | **`498/500` (99.60%)** | `702/758` (92.61%) | **`720/758` (94.99%)** |
| **BVT v4 HYB-E4M3 5.50bpw (Vernier, 0 QAD)** | `5.502` | **`56/60` (93.33%)** | **`164/198` (82.83%)** | **`220/258` (85.27%)** | `474/500` (94.80%) | **`494/500` (98.80%)** | `694/758` (91.56%) | **`714/758` (94.20%)** |
| **Meta QAD NVFP4** | `4.500` | **`53/60` (88.33%)** | **`163/198` (82.32%)** | **`216/258` (83.72%)** | `479/500` (95.80%) | **`498/500` (99.60%)** | `695/758` (91.69%) | **`714/758` (94.20%)** |
| **BVT v4 HYB-E4M3 4.00bpw (1-Plane, 0 QAD)** | `4.002` | **`54/60` (90.00%)** | **`158/198` (79.80%)** | **`212/258` (82.17%)** | `478/500` (95.60%) | **`498/500` (99.60%)** | `690/758` (91.03%) | **`710/758` (93.67%)** |

## 2. MATH-500 Uniform Symbolic-Equivalence Flips Summary

| Arm | `8ef59a64` | Uniform Sym | Flips (`+`/`-`) | Truncated (`ok_sym`) | Loops | Non-Trunc Parse Fails | Remaining Misses (`id: pred vs gold`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **BF16** | `478/500` | **`497/500`** | `+19/-0` | `1` (`0`) | `0` | `0` | `math500_154` (`` vs `2\sqrt{113}` [TR]); `math500_284` (`-3-2\sqrt{2},-3+2\sqrt{2},3-2\sqrt{2},3+2\sqrt{2}` vs `3 \pm 2 \sqrt{2}`); `math500_477` (`3` vs `2`) |
| **HW b12x MXFP8** | `480/500` | **`498/500`** | `+18/-0` | `1` (`0`) | `0` | `0` | `math500_154` (`` vs `2\sqrt{113}` [TR]); `math500_284` (`-3-2\sqrt{2}, -3+2\sqrt{2}, 3-2\sqrt{2}, 3+2\sqrt{2}` vs `3 \pm 2 \sqrt{2}`) |
| **BVT v4 HYB-E4M3 5.50bpw (Vernier, 0 QAD)** | `474/500` | **`494/500`** | `+20/-0` | `2` (`0`) | `1` | `0` | `math500_088` (`-2` vs `2`); `math500_154` (`2\sqrt{106}` vs `2\sqrt{113}` [TR]); `math500_168` (`` vs `19` [TR] [LP]); `math500_193` (`3` vs `4`); `math500_284` (`-3-2\sqrt{2},-3+2\sqrt{2},3-2\sqrt{2},3+2\sqrt{2}` vs `3 \pm 2 \sqrt{2}`); `math500_477` (`3` vs `2`) |
| **Meta QAD NVFP4** | `479/500` | **`498/500`** | `+19/-0` | `2` (`2`) | `1` | `0` | `math500_284` (`-3-2\sqrt{2}, -3+2\sqrt{2}, 3-2\sqrt{2}, 3+2\sqrt{2}` vs `3 \pm 2 \sqrt{2}`); `math500_477` (`3` vs `2`) |
| **BVT v4 HYB-E4M3 4.00bpw (1-Plane, 0 QAD)** | `478/500` | **`498/500`** | `+20/-0` | `2` (`1`) | `0` | `0` | `math500_154` (`` vs `2\sqrt{113}` [TR]); `math500_284` (`-3-2\sqrt{2}, -3+2\sqrt{2}, 3-2\sqrt{2}, 3+2\sqrt{2}` vs `3 \pm 2 \sqrt{2}`) |

### Rule Trigger Counts (Across All 5 Arms, `2,500` Total Responses)

- `base_subscript_strip`: `22` flips
- `trailing_unit_strip`: `20` flips
- `general_frac_canon`: `15` flips
- `matrix_elementwise_sympy`: `15` flips
- `pm_and_set_equiv`: `10` flips
- `var_prefix_strip`: `10` flips
- `equation_sympy_equiv`: `3` flips
- `inequality_interval_equiv`: `1` flips

### Truncated `MATH-500` Items Inspection (Transparency Check)

- **BF16:** `math500_154` (`src=truncated_reasoning_boxed`, `pred=''`, `gold='2\\sqrt{113}'`, `ok_sym=False`, `loop=False`)
- **HW b12x MXFP8:** `math500_154` (`src=truncated_reasoning_boxed`, `pred=''`, `gold='2\\sqrt{113}'`, `ok_sym=False`, `loop=False`)
- **BVT v4 HYB-E4M3 5.50bpw (Vernier, 0 QAD):** `math500_154` (`src=truncated_reasoning_boxed`, `pred='2\\sqrt{106}'`, `gold='2\\sqrt{113}'`, `ok_sym=False`, `loop=False`), `math500_168` (`src=truncated_reasoning_boxed`, `pred=''`, `gold='19'`, `ok_sym=False`, `loop=True`)
- **Meta QAD NVFP4:** `math500_154` (`src=truncated_reasoning_boxed`, `pred='2\\sqrt{113}'`, `gold='2\\sqrt{113}'`, `ok_sym=True`, `loop=False`), `math500_168` (`src=truncated_reasoning_boxed`, `pred='19'`, `gold='19'`, `ok_sym=True`, `loop=True`)
- **BVT v4 HYB-E4M3 4.00bpw (1-Plane, 0 QAD):** `math500_154` (`src=truncated_reasoning_boxed`, `pred=''`, `gold='2\\sqrt{113}'`, `ok_sym=False`, `loop=False`), `math500_478` (`src=truncated_reasoning_boxed`, `pred='\\frac{2}{1005}'`, `gold='\\frac{2}{1005}'`, `ok_sym=True`, `loop=False`)

## 3. All 5×5 Paired Exact Two-Sided McNemar Tests

| Comparison (`A` vs `B`) | `AIME (60)` (`a:b`, `p`) | `GPQA (198)` (`a:b`, `p`) | `Pooled 258` (`a:b`, `p`) | `MATH-500 8ef` (`a:b`, `p`) | `MATH-500 Sym` (`a:b`, `p`) | `Pooled 758 Sym` (`a:b`, `p`) |
|---|---|---|---|---|---|---|
| **BF16 vs MXFP8** | `+2` (`2:0`, `p=0.5000`) | `-4` (`5:9`, `p=0.4240`) | `-2` (`7:9`, `p=0.8036`) | `-2` (`0:2`, `p=0.5000`) | `-1` (`0:1`, `p=1.0000`) | `-3` (`7:10`, `p=0.6291`) |
| **BF16 vs BVT 5.50** | `+0` (`1:1`, `p=1.0000`) | `+0` (`8:8`, `p=1.0000`) | `+0` (`9:9`, `p=1.0000`) | `+4` (`4:0`, `p=0.1250`) | `+3` (`3:0`, `p=0.2500`) | `+3` (`12:9`, `p=0.6636`) |
| **BF16 vs NVFP4** | `+3` (`4:1`, `p=0.3750`) | `+1` (`9:8`, `p=1.0000`) | `+4` (`13:9`, `p=0.5235`) | `-1` (`1:2`, `p=1.0000`) | `-1` (`0:1`, `p=1.0000`) | `+3` (`13:10`, `p=0.6776`) |
| **BF16 vs BVT 4.00** | `+2` (`2:0`, `p=0.5000`) | `+6` (`9:3`, `p=0.1460`) | `+8` (`11:3`, `p=0.0574`) | `+0` (`2:2`, `p=1.0000`) | `-1` (`0:1`, `p=1.0000`) | `+7` (`11:4`, `p=0.1185`) |
| **MXFP8 vs BVT 5.50** | `-2` (`0:2`, `p=0.5000`) | `+4` (`9:5`, `p=0.4240`) | `+2` (`9:7`, `p=0.8036`) | `+6` (`6:0`, `p=0.0312`) | `+4` (`4:0`, `p=0.1250`) | `+6` (`13:7`, `p=0.2632`) |
| **MXFP8 vs NVFP4** | `+1` (`2:1`, `p=1.0000`) | `+5` (`9:4`, `p=0.2668`) | `+6` (`11:5`, `p=0.2101`) | `+1` (`3:2`, `p=1.0000`) | `+0` (`1:1`, `p=1.0000`) | `+6` (`12:6`, `p=0.2379`) |
| **MXFP8 vs BVT 4.00** | `+0` (`1:1`, `p=1.0000`) | `+10` (`11:1`, `p=0.0063`) | `+10` (`12:2`, `p=0.0129`) | `+2` (`3:1`, `p=0.6250`) | `+0` (`0:0`, `p=1.0000`) | `+10` (`12:2`, `p=0.0129`) |
| **BVT 5.50 vs NVFP4** | `+3` (`3:0`, `p=0.2500`) | `+1` (`10:9`, `p=1.0000`) | `+4` (`13:9`, `p=0.5235`) | `-5` (`0:5`, `p=0.0625`) | `-4` (`0:4`, `p=0.1250`) | `+0` (`13:13`, `p=1.0000`) |
| **BVT 5.50 vs BVT 4.00** | `+2` (`3:1`, `p=0.6250`) | `+6` (`10:4`, `p=0.1796`) | `+8` (`13:5`, `p=0.0963`) | `-4` (`1:5`, `p=0.2188`) | `-4` (`0:4`, `p=0.1250`) | `+4` (`13:9`, `p=0.5235`) |
| **NVFP4 vs BVT 4.00** | `-1` (`1:2`, `p=1.0000`) | `+5` (`9:4`, `p=0.2668`) | `+4` (`10:6`, `p=0.4545`) | `+1` (`2:1`, `p=1.0000`) | `+0` (`1:1`, `p=1.0000`) | `+4` (`11:7`, `p=0.4807`) |

## 4. Complete Item-by-Item Flip Log (`8ef59a64` -> `uniform_symbolic_v1`)

| Item ID | Gold | Rule | Arms Flipped (`False -> True`) | Extracted Preds |
|---|---|---|---|---|
| `math500_023` | `x=5` | `var_prefix_strip` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `5` |
| `math500_030` | `52_8` | `base_subscript_strip` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `52` |
| `math500_070` | `40_9` | `base_subscript_strip` | BF16, MXFP8, BVT 5.50 | `40` |
| `math500_071` | `2516_8` | `base_subscript_strip` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `2516` |
| `math500_096` | `1 \pm \sqrt{19}` | `pm_and_set_equiv` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `1-\sqrt{19},1+\sqrt{19}` |
| `math500_099` | `\begin{pmatrix} -1/3 \\ 2/3 \\ 5/3 \end{pmatrix}` | `matrix_elementwise_sympy` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `\begin{pmatrix} -\frac{1}{3} \\ \frac{2}{3} \\ \frac{5}{3} \end{pmatrix}` |
| `math500_103` | `(3,4]` | `inequality_interval_equiv` | BVT 4.00 | `3<\lambda\le4` |
| `math500_127` | `4210_{5}` | `base_subscript_strip` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `4210` |
| `math500_166` | `\frac{270}7\text{ degrees}` | `trailing_unit_strip` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `\frac{270}{7}` |
| `math500_235` | `\frac 59` | `general_frac_canon` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `\frac{5}{9}` |
| `math500_257` | `864 \mbox{ inches}^2` | `trailing_unit_strip` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `864` |
| `math500_301` | `5.4 \text{ cents}` | `trailing_unit_strip` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `5.4` |
| `math500_305` | `\frac9{19}` | `general_frac_canon` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `\frac{9}{19}` |
| `math500_338` | `4343_6` | `base_subscript_strip` | BF16, BVT 5.50, NVFP4, BVT 4.00 | `4343` |
| `math500_383` | `x \in [-2,7]` | `var_prefix_strip` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `[-2,7]` |
| `math500_393` | `\frac 34` | `general_frac_canon` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `\frac{3}{4}` |
| `math500_408` | `\begin{pmatrix} 1/5 \\ -18/5 \end{pmatrix}` | `matrix_elementwise_sympy` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `\begin{pmatrix} \frac{1}{5} \\ -\frac{18}{5} \end{pmatrix}` |
| `math500_420` | `\begin{pmatrix} 16/49 \\ 48/49 \\ 24/49 \end{pmatrix}` | `matrix_elementwise_sympy` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `\begin{pmatrix} \frac{16}{49} \\ \frac{48}{49} \\ \frac{24}{49} \end{pmatrix}; \begin{pmatrix}\frac{16}{49}\\\frac{48}{49}\\\frac{24}{49}\end{pmatrix}` |
| `math500_422` | `\{1\pm\sqrt{5},-2\}` | `pm_and_set_equiv` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `\{-2, 1-\sqrt{5}, 1+\sqrt{5}\}; \{-2,1-\sqrt{5},1+\sqrt{5}\}` |
| `math500_467` | `15\mbox{ cm}^2` | `trailing_unit_strip` | BF16, MXFP8, BVT 5.50, NVFP4, BVT 4.00 | `15` |
| `math500_492` | `y = -2x` | `equation_sympy_equiv` | BVT 5.50, NVFP4, BVT 4.00 | `y = -2x + 0` |
