# Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.00bpw — Uniform `64K` Official Third-Party Reasoning Report

- **Checkpoint:** Frozen `dev/v4` (`e512e56`) `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.00bpw` (Coupled Vernier `2.5+2.5`, `vernier_delta=2`, `eff_bpw=5.002048` [`60.6%` of `8.25 bpw` MXFP8], `qad_stage="ptq_step0"` [`0` QAD], exact `--hw-act-h128-e4m3` hardware activations)
- **Hardware:** `spark-node` physical GPU `0` (`1× NVIDIA DGX Spark GB10`, `sm_121a`, `128 GiB` unified LPDDR5X, `nvml_gpc_vf_offset=0`, `$0` local)
- **Locked Protocol:** Single-run `0 -> 65,536` greedy (`T=0.0`, `reasoning_effort="xhigh"`, `current_date="2026-12-28"`, `seed_base=20261228`, `B=32`) using unmodified `eval_reasoning.py` (`81623b64`), `muse_engine.py` (`818a9858`), `grading.py` (`8ef59a64`, `sympy 1.14.0`), plus unmodified repo `uniform_symbolic_v1` (`math500_uniform_5arm_audit.py` `90f5f65c`, zero item-ID hardcoding).
- **Pre-Flight `--verify-ood15` Parity Gate (`PASS`):** `n_pos=29,127`, `KL=0.018009`, `Top-1=95.492%` (identical across Phase 1 & Phase 2; within `+0.001006` BF16-engine tolerance of archived `0.017003 / 95.678%`).

## 1. Complete 8-Arm Uniform `64K` Leaderboard (`758` Problems)

| Arm (`Uniform 64K`) | `bpw` | AIME 24+25 (`60`) | GPQA Diamond (`198`) | Pooled AIME+GPQA (`258`) | MATH-500 (`8ef59a64`) | MATH-500 (`uniform_v1`) | Pooled ALL `758` (`8ef59a64`) | Pooled ALL `758` (`uniform_v1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BVT v4 HYB-E4M3 6.00bpw` (`0` QAD) | `6.002` | `59/60` (`98.33%`) | `179/198` (`90.40%`) | `238/258` (`92.25%`) | `476/500` (`95.20%`) | `497/500` (`99.40%`) | `714/758` (`94.20%`) | `735/758` (`96.97%`) |
| `BF16` (native) | `16.000` | `59/60` (`98.33%`) | `178/198` (`89.90%`) | `237/258` (`91.86%`) | `478/500` (`95.60%`) | `497/500` (`99.40%`) | `715/758` (`94.33%`) | `734/758` (`96.83%`) |
| `HW b12x MXFP8` | `8.250` | `58/60` (`96.67%`) | `177/198` (`89.39%`) | `235/258` (`91.09%`) | `481/500` (`96.20%`) | `499/500` (`99.80%`) | `716/758` (`94.46%`) | `734/758` (`96.83%`) |
| `BVT v4 HYB-E4M3 5.50bpw` (`0` QAD) | `5.502` | `59/60` (`98.33%`) | `180/198` (`90.91%`) | `239/258` (`92.64%`) | `475/500` (`95.00%`) | `495/500` (`99.00%`) | `714/758` (`94.20%`) | `734/758` (`96.83%`) |
| **`BVT v4 HYB-E4M3 5.00bpw` (`0` QAD)** | **`5.002`** | **`59/60` (`98.33%`)** | **`177/198` (`89.39%`)** | **`236/258` (`91.47%`)** | **`478/500` (`95.60%`)** | **`498/500` (`99.60%`)** | **`714/758` (`94.20%`)** | **`734/758` (`96.83%`)** |
| `BVT v4 HYB-E4M3 4.50bpw` (`0` QAD) | `4.502` | `58/60` (`96.67%`) | `178/198` (`89.90%`) | `236/258` (`91.47%`) | `478/500` (`95.60%`) | `498/500` (`99.60%`) | `714/758` (`94.20%`) | `734/758` (`96.83%`) |
| `Meta QAD NVFP4` | `4.500` | `58/60` (`96.67%`) | `174/198` (`87.88%`) | `232/258` (`89.92%`) | `479/500` (`95.80%`) | `498/500` (`99.60%`) | `711/758` (`93.80%`) | `730/758` (`96.31%`) |
| `BVT v4 HYB-E4M3 4.00bpw` (`0` QAD) | `4.002` | `59/60` (`98.33%`) | `172/198` (`86.87%`) | `231/258` (`89.53%`) | `479/500` (`95.80%`) | `499/500` (`99.80%`) | `710/758` (`93.67%`) | `730/758` (`96.31%`) |

**Key Takeaways:**
- **Exact `734/758` (`96.83%`) tie with native `16.0 bpw BF16` (`6:6`, `p=1.0000`) and `8.25 bpw HW MXFP8` (`7:7`, `p=1.0000`)** at **`5.002 bpw` (`60.6%` of MXFP8, `3.20×` smaller than BF16) with ZERO QAD**, beating **`Meta QAD NVFP4`** by **`+4` (`734` vs `730`, `8:4`, `p=0.3877`)** and **`BVT 4.00bpw`** by **`+4` (`734` vs `730`, `8:4`, `p=0.3877`)**!
- **Completes the 5-Point Dense Vernier `64K` Curve (`4.00 -> 4.50 -> 5.00 -> 5.50 -> 6.00 bpw`):** **`730 -> 734 -> 734 -> 734 -> 735 / 758`** (`uniform_symbolic_v1`). Every Coupled Vernier arm at `>= 4.50 bpw` (`4.50 / 5.00 / 5.50 / 6.00 bpw`) matches or beats native `16.0 bpw BF16` (`734`) and `8.25 bpw HW MXFP8` (`734`) with ZERO QAD.
- **`AIME 24+25` (`60`):** **`59/60 = 98.33%`** (`95% CI [91.14, 99.71]%`; **AIME 24 `29/30 [96.67%]`**, **AIME 25 `30/30 [100.00%]`**) — **exact `60/60` (`0:0`) item-for-item tie with `BF16 64K`, `HYB 6.00bpw`, `HYB 5.50bpw`, and `HYB 4.00bpw`**, **`0` truncations, `0` loops, `0` parse fails** (`max=53,812` tok; `aime24_03` solved cleanly without truncating!).
- **`GPQA Diamond` (`198`):** **`177/198 = 89.39%`** (`95% CI [84.33, 92.96]%`; **Physics `82/86 [95.35%, 0 trunc, 0 loop]`**, **Chemistry `82/93 [88.17%, 1 trunc, 0 loop]`**, **Biology `13/19 [68.42%, 1 trunc, 1 loop]`**), only **`2` truncations (`1.01%`)**, `1` loop, **`0/196 (0.00%)` non-truncated parse fails** — ties `8.25 bpw HW MXFP8` (`177/198`), `+3` vs `Meta QAD NVFP4` (`174/198`), `+5` vs `HYB 4.00bpw` (`172/198`).
- **`MATH-500` (`500`):** **`478/500 = 95.60%`** (`8ef59a64`, `95% CI [93.43, 97.08]%`, exact tie with `BF16`) / **`498/500 = 99.60%`** (unmodified `uniform_symbolic_v1`, **`+20/-0` formatting flips**, `95% CI [98.55, 99.89]%`, **`100.00%` on `5/7` subgroups**: Algebra `124/124`, Geometry `41/41`, Intermediate Algebra `97/97`, Number Theory `62/62`, Prealgebra `82/82`!). Only `2` misses total (`math500_153` loop/trunc, `math500_284` non-trunc).
- **Value of Uniform `64K` Budget:** `19` non-truncated problems across all 3 benchmarks solved cleanly past `16,384` tokens (`4` AIME up to `53,812` tok, `14` GPQA up to `56,677` tok, `1` MATH-500 [`math500_154`] at `50,018` tok), with only **`4/758 (0.53%)` truncations** and **`0/754 (0.00%)` non-truncated parse fails**.

## 2. Paired Exact Two-Sided McNemar vs All 7 Completed Uniform-`64K` Arms

| Comparison (`BVT 5.00bpw` vs Arm) | Benchmark | Delta | `both_ok` / `500_only` / `arm_only` / `both_no` | Exact McNemar `p` |
|---|---|---:|---|---:|
| vs `BF16 64K` | `AIME 24+25 (60)` | `+0 (+0.000 pp)` | `59 / 0 / 0 / 1` | `1.0000` |
| vs `BF16 64K` | `GPQA Diamond (198)` | `-1 (-0.505 pp)` | `173 / 4 / 5 / 16` | `1.0000` |
| vs `BF16 64K` | `Pooled AIME+GPQA (258)` | `-1 (-0.388 pp)` | `232 / 4 / 5 / 17` | `1.0000` |
| vs `BF16 64K` | `MATH-500 (uniform_v1)` | `+1 (+0.200 pp)` | `496 / 2 / 1 / 1` | `1.0000` |
| vs `BF16 64K` | `Pooled ALL 758 (8ef59a64)` | `-1 (-0.132 pp)` | `708 / 6 / 7 / 37` | `1.0000` |
| vs `BF16 64K` | `Pooled ALL 758 (uniform_v1)` | `+0 (+0.000 pp)` | `728 / 6 / 6 / 18` | `1.0000` |
| vs `HW MXFP8 64K` | `AIME 24+25 (60)` | `+1 (+1.667 pp)` | `58 / 1 / 0 / 1` | `1.0000` |
| vs `HW MXFP8 64K` | `GPQA Diamond (198)` | `+0 (+0.000 pp)` | `171 / 6 / 6 / 15` | `1.0000` |
| vs `HW MXFP8 64K` | `Pooled AIME+GPQA (258)` | `+1 (+0.388 pp)` | `229 / 7 / 6 / 16` | `1.0000` |
| vs `HW MXFP8 64K` | `MATH-500 (uniform_v1)` | `-1 (-0.200 pp)` | `498 / 0 / 1 / 1` | `1.0000` |
| vs `HW MXFP8 64K` | `Pooled ALL 758 (8ef59a64)` | `-2 (-0.264 pp)` | `707 / 7 / 9 / 35` | `0.8036` |
| vs `HW MXFP8 64K` | `Pooled ALL 758 (uniform_v1)` | `+0 (+0.000 pp)` | `727 / 7 / 7 / 17` | `1.0000` |
| vs `Meta QAD NVFP4 64K` | `AIME 24+25 (60)` | `+1 (+1.667 pp)` | `58 / 1 / 0 / 1` | `1.0000` |
| vs `Meta QAD NVFP4 64K` | `GPQA Diamond (198)` | `+3 (+1.515 pp)` | `171 / 6 / 3 / 18` | `0.5078` |
| vs `Meta QAD NVFP4 64K` | `Pooled AIME+GPQA (258)` | `+4 (+1.550 pp)` | `229 / 7 / 3 / 19` | `0.3438` |
| vs `Meta QAD NVFP4 64K` | `MATH-500 (uniform_v1)` | `+0 (+0.000 pp)` | `497 / 1 / 1 / 1` | `1.0000` |
| vs `Meta QAD NVFP4 64K` | `Pooled ALL 758 (8ef59a64)` | `+3 (+0.396 pp)` | `706 / 8 / 5 / 39` | `0.5811` |
| vs `Meta QAD NVFP4 64K` | `Pooled ALL 758 (uniform_v1)` | `+4 (+0.528 pp)` | `726 / 8 / 4 / 20` | `0.3877` |
| vs `HYB 6.00bpw 64K` | `AIME 24+25 (60)` | `+0 (+0.000 pp)` | `59 / 0 / 0 / 1` | `1.0000` |
| vs `HYB 6.00bpw 64K` | `GPQA Diamond (198)` | `-2 (-1.010 pp)` | `173 / 4 / 6 / 15` | `0.7539` |
| vs `HYB 6.00bpw 64K` | `Pooled AIME+GPQA (258)` | `-2 (-0.775 pp)` | `232 / 4 / 6 / 16` | `0.7539` |
| vs `HYB 6.00bpw 64K` | `MATH-500 (uniform_v1)` | `+1 (+0.200 pp)` | `496 / 2 / 1 / 1` | `1.0000` |
| vs `HYB 6.00bpw 64K` | `Pooled ALL 758 (8ef59a64)` | `+0 (+0.000 pp)` | `707 / 7 / 7 / 37` | `1.0000` |
| vs `HYB 6.00bpw 64K` | `Pooled ALL 758 (uniform_v1)` | `-1 (-0.132 pp)` | `728 / 6 / 7 / 17` | `1.0000` |
| vs `HYB 5.50bpw 64K` | `AIME 24+25 (60)` | `+0 (+0.000 pp)` | `59 / 0 / 0 / 1` | `1.0000` |
| vs `HYB 5.50bpw 64K` | `GPQA Diamond (198)` | `-3 (-1.515 pp)` | `172 / 5 / 8 / 13` | `0.5811` |
| vs `HYB 5.50bpw 64K` | `Pooled AIME+GPQA (258)` | `-3 (-1.163 pp)` | `231 / 5 / 8 / 14` | `0.5811` |
| vs `HYB 5.50bpw 64K` | `MATH-500 (uniform_v1)` | `+3 (+0.600 pp)` | `494 / 4 / 1 / 1` | `0.3750` |
| vs `HYB 5.50bpw 64K` | `Pooled ALL 758 (8ef59a64)` | `+0 (+0.000 pp)` | `705 / 9 / 9 / 35` | `1.0000` |
| vs `HYB 5.50bpw 64K` | `Pooled ALL 758 (uniform_v1)` | `+0 (+0.000 pp)` | `725 / 9 / 9 / 15` | `1.0000` |
| vs `HYB 4.50bpw 64K` | `AIME 24+25 (60)` | `+1 (+1.667 pp)` | `58 / 1 / 0 / 1` | `1.0000` |
| vs `HYB 4.50bpw 64K` | `GPQA Diamond (198)` | `-1 (-0.505 pp)` | `172 / 5 / 6 / 15` | `1.0000` |
| vs `HYB 4.50bpw 64K` | `Pooled AIME+GPQA (258)` | `+0 (+0.000 pp)` | `230 / 6 / 6 / 16` | `1.0000` |
| vs `HYB 4.50bpw 64K` | `MATH-500 (uniform_v1)` | `+0 (+0.000 pp)` | `497 / 1 / 1 / 1` | `1.0000` |
| vs `HYB 4.50bpw 64K` | `Pooled ALL 758 (8ef59a64)` | `+0 (+0.000 pp)` | `707 / 7 / 7 / 37` | `1.0000` |
| vs `HYB 4.50bpw 64K` | `Pooled ALL 758 (uniform_v1)` | `+0 (+0.000 pp)` | `727 / 7 / 7 / 17` | `1.0000` |
| vs `HYB 4.00bpw 64K` | `AIME 24+25 (60)` | `+0 (+0.000 pp)` | `59 / 0 / 0 / 1` | `1.0000` |
| vs `HYB 4.00bpw 64K` | `GPQA Diamond (198)` | `+5 (+2.525 pp)` | `169 / 8 / 3 / 18` | `0.2266` |
| vs `HYB 4.00bpw 64K` | `Pooled AIME+GPQA (258)` | `+5 (+1.938 pp)` | `228 / 8 / 3 / 19` | `0.2266` |
| vs `HYB 4.00bpw 64K` | `MATH-500 (uniform_v1)` | `-1 (-0.200 pp)` | `498 / 0 / 1 / 1` | `1.0000` |
| vs `HYB 4.00bpw 64K` | `Pooled ALL 758 (8ef59a64)` | `+4 (+0.528 pp)` | `705 / 9 / 5 / 39` | `0.4240` |
| vs `HYB 4.00bpw 64K` | `Pooled ALL 758 (uniform_v1)` | `+4 (+0.528 pp)` | `726 / 8 / 4 / 20` | `0.3877` |

## 3. P0 Loop & Truncation Onset Diagnostics (All 4 Flagged Items Across `758` Problems)

Exact character and Muse-Glimmer tokenizer indices from `loop_and_truncation_audit.json` (`0` non-truncated loops across all `754` non-truncated outputs):

| ID | Benchmark (Subset) | Tokens | `tr` / `lp` / `pf` | Correct | Classification | Onset (`char` / `tok`) | Reps | Repeated Motif Excerpt |
|---|---|---:|:---:|:---:|---|---:|---:|---|
| `gpqa_diamond_079` | GPQA (Biology) | `65,536` | `1 / 1 / 1` | `False` | Degenerate placeholder + paragraph loop | `49,040 / 15,690` (early `'???'` block at `20,090 / 6,386`) | `519×` (`1,563×` `' ??? ??? "???" ???'`) | `Let's try to think of ??? ??? "???" ???` |
| `gpqa_diamond_081` | GPQA (Chemistry) | `65,536` | `1 / 0 / 1` | `False` | Genuine 3D stereochemistry calc | `null` | `0` | None (`0` repeating 20..200-char chunks in final 40K chars) |
| `math500_153` | MATH-500 (Counting & Prob) | `65,536` | `1 / 1 / 0` | `False` | Early tight periodic loop | `1,636 / 576` | `21,653×` | `'??) ('` (`1,353` harness tail-probe hits; `64,960` looped tok) |
| `math500_333` | MATH-500 (Interm. Algebra) | `65,536` | `1 / 1 / 0` | `True` (`3`) | Early tight periodic loop (post-`\boxed{3}`) | `3,677 / 1,212` (`\boxed{3}` at `3,185 / 1,048`) | `32,162×` | `',1'` (`804` harness tail-probe hits during cbrt(2) CF check) |

## 4. Runtime & Hardware Telemetry
- **Phase 1 (`AIME 24+25` + `GPQA Diamond`, `--combined-queue`, `B=32`):** `35,306.07s` (`9.81h`), `1,838,626` emitted tokens (`393,688` AIME + `1,444,938` GPQA), `52.08 tok/s` aggregate, unified RAM flat.
- **Phase 2 (`MATH-500`, `B=32`):** `25,512.94s` (`7.09h`), `756,131` emitted tokens, `29.64 tok/s` aggregate (dominated by the 2 single-slot `64K` loop tails `math500_153` and `math500_333`).
- **Release:** `spark-node:<WORK_DIR>` removed cleanly ONLY AFTER local bit-exact SHA-256 verification across both mirror directories; `spark-node` verified `0%` util, `0` compute apps, `0` user python procs, `nvml_gpc_vf_offset=0`, and all 4 preserved `spark-node` directories untouched (`gpu_release.txt`).
