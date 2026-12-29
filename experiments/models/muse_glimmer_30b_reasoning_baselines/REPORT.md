# `Muse-Glimmer-1.5-30B` — Immutable 3-Arm Reasoning Baselines (`AIME 24+25` & `GPQA Diamond`)

**Date:** December 29, 2026  
**Hardware:** `1× NVIDIA DGX Spark GB10` (`sm_121a`, `128 GiB` unified LPDDR5X, `nvml_gpc_vf_offset = 0`)  
**Locked Decoding Protocol (Identical Across All Arms):** `temperature = 0.0`, `reasoning_effort = "xhigh"`, `max_new_tokens = 16384`, `batch_size = 32` (continuous batching), `seed_base = 20261228`, `current_date_lock = "2026-12-28"`.

| Baseline Arm | Eff. bpw | `AIME 24+25` (`60`) | `AIME` 95% Wilson CI | `AIME` `tr / lp` | `GPQA Diamond` (`198`) | `GPQA` 95% Wilson CI | `GPQA` `tr / lp` |
|---|---:|---:|---|---:|---:|---|---:|
| **`Native BF16`** (`meta-models/Muse-Glimmer-1.5-30B`) | `16.00` | **`56 / 60 (93.33%)`** | `[84.07, 97.38]` | `3 / 0` | **`164 / 198 (82.83%)`** | `[76.96, 87.44]` | `24 / 0` |
| **`HW b12x MXFP8 W8A8`** (`meta-models/Muse-Glimmer-1.5-30B`) | `8.25` | **`54 / 60 (90.00%)`** | `[79.85, 95.34]` | `5 / 0` | **`168 / 198 (84.85%)`** | `[79.19, 89.18]` | `21 / 0` |
| **`Meta QAD NVFP4`** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`) | `4.50` | **`53 / 60 (88.33%)`** | `[77.82, 94.23]` | `6 / 0` | **`163 / 198 (82.32%)`** | `[76.41, 87.01]` | `23 / 1` |

*(Paired BVT v4 frozen `HYB-E4M3` arms evaluated under the exact same locked harness report `AIME 24+25 = 54/60 (90.00%)` at `4.00 bpw` [0 QAD] and `56/60 (93.33%)` at `5.50 bpw` Coupled Vernier [0 QAD].)*
