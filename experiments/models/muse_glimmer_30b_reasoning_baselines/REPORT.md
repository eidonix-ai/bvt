# `Muse-Glimmer-1.5-30B` — Complete 5-Arm Reasoning Baselines & Uniform Symbolic Audit (`AIME 24+25`, `GPQA Diamond`, `MATH-500`)

**Date:** December 29, 2026  
**Hardware:** `1× NVIDIA DGX Spark GB10` (`sm_121a`, `128 GiB` unified LPDDR5X, `nvml_gpc_vf_offset = 0`)  
**Locked Decoding Protocol (Identical Across All 5 Arms, `3,790` Evaluations):** `temperature = 0.0`, `reasoning_effort = "xhigh"`, `max_new_tokens = 16384`, `batch_size = 32` (continuous batching), `seed_base = 20261228`, `current_date_lock = "2026-12-28"`.

| Arm | Eff. bpw | `AIME 24+25` (`60`) | `GPQA Diamond` (`198`) | Pooled `258` | `MATH-500` (`8ef59a64`) | `MATH-500` (Uniform Sym) | Pooled `758` (Sym) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Native BF16`** (`meta-models/Muse-Glimmer-1.5-30B`) | `16.000` | **`56/60` (`93.33%`)** | **`164/198` (`82.83%`)** | **`220/258` (`85.27%`)** | `478/500` (`95.60%`) | **`497/500` (`99.40%`)** | **`717/758` (`94.59%`)** |
| **`HW b12x MXFP8 W8A8`** (`meta-models/Muse-Glimmer-1.5-30B`) | `8.250` | **`54/60` (`90.00%`)** | **`168/198` (`84.85%`)** | **`222/258` (`86.05%`)** | `480/500` (`96.00%`) | **`498/500` (`99.60%`)** | **`720/758` (`94.99%`)** |
| **`BVT v4 HYB-E4M3 5.50bpw` (Vernier, `0` QAD)** | `5.502` | **`56/60` (`93.33%`)** | **`164/198` (`82.83%`)** | **`220/258` (`85.27%`)** | `474/500` (`94.80%`) | **`494/500` (`98.80%`)** | **`714/758` (`94.20%`)** |
| **`Meta QAD NVFP4`** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`) | `4.500` | **`53/60` (`88.33%`)** | **`163/198` (`82.32%`)** | **`216/258` (`83.72%`)** | `479/500` (`95.80%`) | **`498/500` (`99.60%`)** | **`714/758` (`94.20%`)** |
| **`BVT v4 HYB-E4M3 4.00bpw` (1-Plane, `0` QAD)** | `4.002` | **`54/60` (`90.00%`)** | **`158/198` (`79.80%`)** | **`212/258` (`82.17%`)** | `478/500` (`95.60%`) | **`498/500` (`99.60%`)** | **`710/758` (`93.67%`)** |

- **Uniform Symbolic-Equivalence Audit (`math500_uniform_5arm_audit.{json,md}`):** Applies 8 strictly general SymPy/LaTeX canonicalization rules identically across all 5 untouched raw `MATH-500` `.jsonl`/`.jsonl.gz` files (`0` item-ID hardcoding, `0` negative flips across `2,500` responses, `0` non-truncated parse fails across all 5 arms).
- **Headline Exact McNemar (`Pooled 758 Sym`):** `BVT 5.50` vs `BF16` `p = 0.6636` (`9:12`), vs `Meta QAD NVFP4` `p = 1.0000` (`13:13`, exact tie at `714/758`); `BVT 4.00` beats `BF16` on `MATH-500 Sym` (`498/500` vs `497/500`, `p = 1.0000`) and matches `HW MXFP8` & `Meta QAD NVFP4` (`498/500`) with `0` QAD.
