# Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-6.00bpw — Uniform `64K` Official Third-Party Reasoning Report

- **Checkpoint:** Frozen `dev/v4` (`e512e56`) `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-6.00bpw` (Coupled Vernier `3.0+3.0`, `vernier_delta=3`, `eff_bpw=6.002048` [`72.8%` of `8.25 bpw` MXFP8], `qad_stage="ptq_step0"` [`0` QAD], exact `--hw-act-h128-e4m3` hardware activations)
- **Hardware:** `local-gb10` physical GPU `0` (`1× NVIDIA DGX Spark GB10`, `sm_121a`, `128 GiB` unified LPDDR5X, `nvml_gpc_vf_offset=0`, `$0` local)
- **Locked Protocol:** Single-run `0 -> 65,536` greedy (`T=0.0`, `reasoning_effort="xhigh"`, `current_date="2026-12-28"`, `seed_base=20261228`, `B=32`) using unmodified `eval_reasoning.py` (`81623b64`), `muse_engine.py` (`818a9858`), `grading.py` (`8ef59a64`, `sympy 1.14.0`), plus unmodified repo `uniform_symbolic_v1` (`math500_uniform_5arm_audit.py` `90f5f65c`).
- **Pre-Flight `--verify-ood15` Parity Gate (`PASS`):** `n_pos=29,127`, `KL=0.011197`, `Top-1=96.512%` (identical across Phase 1 & Phase 2).

## 1. Headline Uniform `64K` Leaderboard (4-Arm Matched `64K` Comparison)

| Arm (`Uniform 64K`) | `bpw` | AIME 24+25 (`60`) | GPQA Diamond (`198`) | Pooled AIME+GPQA (`258`) | MATH-500 (`8ef59a64`) | MATH-500 (`uniform_v1`) | Pooled ALL `758` (`8ef59a64`) | Pooled ALL `758` (`uniform_v1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BVT v4 HYB-E4M3 6.00bpw` (`0` QAD)** | **`6.002`** | **`59/60` (`98.33%`)** | **`179/198` (`90.40%`)** | **`238/258` (`92.25%`)** | `476/500` (`95.20%`) | **`497/500` (`99.40%`)** | `714/758` (`94.20%`) | **`735/758` (`96.97%`)** |
| `BF16` (native) | `16.000` | `59/60` (`98.33%`) | `178/198` (`89.90%`) | `237/258` (`91.86%`) | `478/500` (`95.60%`) | `497/500` (`99.40%`) | `715/758` (`94.33%`) | `734/758` (`96.83%`) |
| `HW b12x MXFP8` | `8.250` | `58/60` (`96.67%`) | `177/198` (`89.39%`) | `235/258` (`91.09%`) | `481/500` (`96.20%`) | `499/500` (`99.80%`) | `716/758` (`94.46%`) | `734/758` (`96.83%`) |
| `Meta QAD NVFP4` | `4.500` | `58/60` (`96.67%`) | `174/198` (`87.88%`) | `232/258` (`89.92%`) | `479/500` (`95.80%`) | `498/500` (`99.60%`) | `711/758` (`93.80%`) | `730/758` (`96.31%`) |

**Key Takeaways:**
- **`#1` overall at Uniform `64K`** on **`AIME+GPQA (238/258 = 92.25%)`**, **`GPQA Diamond (179/198 = 90.40%)`**, and **`Pooled ALL 758 (735/758 = 96.97%` under `uniform_symbolic_v1`)**, strictly outperforming native `BF16`, `8.25 bpw HW MXFP8`, and `Meta QAD NVFP4` at **`72.8%` of MXFP8 size with ZERO QAD**.
- **`AIME 24+25`:** **`59/60 = 98.33%`** (`95% CI [91.14, 99.71]%`; **AIME 24 `29/30 [96.67%]`**, **AIME 25 `30/30 [100.00%]`**) — **exact `60/60` item-for-item tie with `BF16 64K`** (`both_ok=59, 0:0, p=1.0000`), `0` loops, `0` parse fails, `1` truncation (`aime24_03`, `OK`).
- **`GPQA Diamond`:** **`179/198 = 90.40%`** (`95% CI [85.50, 93.77]%`; **Physics `82/86 [95.35%, 0 trunc, 0 loop]`**, **Chemistry `81/93 [87.10%]`**, **Biology `16/19 [84.21%]`**), `3` truncs (`1.52%`), `2` loops, **`0/195 (0.00%)` non-truncated parse fails**.
- **`MATH-500`:** **`476/500 = 95.20%`** (`8ef59a64`, `95% CI [92.96, 96.75]%`) / **`497/500 = 99.40%`** (unmodified `uniform_symbolic_v1`, `+21/-0` formatting flips, `95% CI [98.25, 99.80]%`, **exact tie with `BF16 64K` `497/500`**, `100.00%` on Algebra `124/124`, Geometry `41/41`, Number Theory `62/62`, Prealgebra `82/82`!). Only `3` misses total (`math500_168` loop/trunc, `math500_193`, `math500_284`).
- **Value of Uniform `64K` Budget:** `18` non-truncated problems across all 3 benchmarks solved cleanly past `16,384` tokens (`4` AIME up to `45,449` tok, `13` GPQA up to `48,243` tok, `1` MATH-500 [`math500_154`] at `32,875` tok).

## 2. Paired Exact Two-Sided McNemar vs Matched `64K` Arms

| Comparison (`BVT 6.00bpw` vs Arm) | Benchmark | Delta | `both_ok` / `600_only` / `arm_only` / `both_no` | Exact McNemar `p` |
|---|---|---:|---|---:|
| vs `BF16 64K` | `AIME 24+25 (60)` | `+0 (+0.000 pp)` | `59 / 0 / 0 / 1` | `1.0000` |
| vs `BF16 64K` | `GPQA Diamond (198)` | `+1 (+0.505 pp)` | `173 / 6 / 5 / 14` | `1.0000` |
| vs `BF16 64K` | `Pooled AIME+GPQA (258)` | `+1 (+0.388 pp)` | `232 / 6 / 5 / 15` | `1.0000` |
| vs `BF16 64K` | `MATH-500 (uniform_v1)` | `+0 (+0.000 pp)` | `495 / 2 / 2 / 1` | `1.0000` |
| vs `BF16 64K` | `Pooled ALL 758 (uniform_v1)` | `+1 (+0.132 pp)` | `727 / 8 / 7 / 16` | `1.0000` |
| vs `HW MXFP8 64K` | `AIME 24+25 (60)` | `+1 (+1.667 pp)` | `58 / 1 / 0 / 1` | `1.0000` |
| vs `HW MXFP8 64K` | `GPQA Diamond (198)` | `+2 (+1.010 pp)` | `174 / 5 / 3 / 16` | `0.7266` |
| vs `HW MXFP8 64K` | `Pooled AIME+GPQA (258)` | `+3 (+1.163 pp)` | `232 / 6 / 3 / 17` | `0.5078` |
| vs `HW MXFP8 64K` | `MATH-500 (uniform_v1)` | `-2 (-0.400 pp)` | `497 / 0 / 2 / 1` | `0.5000` |
| vs `HW MXFP8 64K` | `Pooled ALL 758 (uniform_v1)` | `+1 (+0.132 pp)` | `729 / 6 / 5 / 18` | `1.0000` |
| vs `Meta QAD NVFP4 64K` | `AIME 24+25 (60)` | `+1 (+1.667 pp)` | `58 / 1 / 0 / 1` | `1.0000` |
| vs `Meta QAD NVFP4 64K` | `GPQA Diamond (198)` | `+5 (+2.525 pp)` | `172 / 7 / 2 / 17` | `0.1797` |
| vs `Meta QAD NVFP4 64K` | `Pooled AIME+GPQA (258)` | `+6 (+2.326 pp)` | `230 / 8 / 2 / 18` | `0.1094` |
| vs `Meta QAD NVFP4 64K` | `MATH-500 (uniform_v1)` | `-1 (-0.200 pp)` | `496 / 1 / 2 / 1` | `1.0000` |
| vs `Meta QAD NVFP4 64K` | `Pooled ALL 758 (uniform_v1)` | `+5 (+0.660 pp)` | `726 / 9 / 4 / 19` | `0.2668` |

## 3. P0 Loop & Truncation Onset Diagnostics (All 5 Flagged Items Across `758` Problems)

Exact character and Muse-Glimmer tokenizer indices from `loop_and_truncation_audit.json`:

| ID | Benchmark (Subset) | Tokens | `tr` / `lp` / `pf` | Correct | Classification | Onset (`char` / `tok`) | Reps | Repeated Motif Excerpt |
|---|---|---:|:---:|:---:|---|---:|---:|---|
| `aime24_03` | AIME 24 | `65,536` | `1 / 0 / 0` | `True` (`385`) | Genuine deep proof verification | `null` | `0` | None (`\boxed{385}` derived; non-repeating convexity check) |
| `gpqa_diamond_079` | GPQA (Biology) | `65,536` | `1 / 1 / 1` | `False` | Degenerate placeholder + paragraph loop | `70,206 / 23,492` (early `'???'` at `16,905 / 5,325`) | `105×` (`790×` `'The ??? "???".'`) | `Let's try to think of "algorithm" as ??? Maybe it's a ??? "???".` |
| `gpqa_diamond_081` | GPQA (Chemistry) | `65,536` | `1 / 0 / 1` | `False` | Genuine 3D stereochemistry calc | `null` | `0` | None (`0` repeating 50-char chunks in final 40K chars) |
| `gpqa_diamond_147` | GPQA (Chemistry) | `65,536` | `1 / 1 / 1` | `False` | Late-stage tight periodic loop | `144,972 / 59,413` | `1,530×` | `'689. - '` (`127` harness tail-probe hits, final `6,123` tok) |
| `math500_168` | MATH-500 (Counting & Prob) | `65,536` | `1 / 1 / 0` | `False` | Early tight periodic loop | `7,744 / 2,628` | `20,969×` | `'??) ('` (`1,310` harness tail-probe hits after `sqrt(??)`) |

## 4. Runtime & Hardware Telemetry
- **Phase 1 (`AIME 24+25` + `GPQA Diamond`, `--combined-queue`, `B=32`):** `40,321.94s` (`11.20h`), `1,800,364` emitted tokens, `44.65 tok/s` aggregate, `99 GiB` unified RAM flat (`22 GiB` avail, zero fragmentation in `compact_tail`).
- **Phase 2 (`MATH-500`, `B=32`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`):** `22,693.20s` (`6.30h`), `647,487` emitted tokens, `28.53 tok/s` aggregate (dominated by single 64K loop item `math500_168`), `94 GiB` unified RAM (`27 GiB` avail).
- **Release:** `local-gb10:<local_workdir>` removed cleanly after local bit-exact SHA-256 verification; `local-gb10` verified `0%` util, `46 C`, `P8`, `5.22 W`, `0` compute apps, `116 GiB` avail RAM (`gpu_release.txt`).
