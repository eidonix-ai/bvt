# Qwen4-35B-A3B Matched Zero-Confounder 3-Benchmark Reasoning Audit

- **Generated (UTC):** `2026-12-29T13:40:24Z`
- **Comparison:** Frozen `dev/v4` **`Qwen4-35B-A3B-BVT-HYB-E4M3-2.50bpw`** (`2.500 bpw`, `6.4×` routed-expert compression, `qad_stage="ptq_step0"`, `0` QAD) vs Matched Same-Engine **`Qwen4-35B-A3B-BF16`** (`16.0 bpw`).
- **Serving Engine & Decoding Parity:** Bit-for-bit identical `Qwen4FastEngine` (`PyTorch 2.14.1+cu132`, `transformers 5.23.0`, `allow_tf32=False`, `allow_bf16_reduced_precision_reduction=False`, `T=0.7, top_p=0.95, top_k=20, seed=42 [42+idx], reasoning_effort="high"`). Zero raw `.jsonl` files modified.
- **Graders:** Canonical `grading.py` (`8ef59a64`, `sympy 1.14.0`) AND exact unmodified repo `uniform_symbolic_v1` (`math500_uniform_5arm_audit.py` `90f5f65c0006...`, `0` item-ID hardcoding, `0` negative flips).

## Complete 3-Benchmark Paired Table (`N = 758` Items)

| Benchmark / Split | `N` | **`BF16` (`16.0 bpw`)** | **`HYB-E4M3 2.50bpw` (`0` QAD)** | Δ (`HYB − BF16`) | **BF16 Retention** | Paired (`Both / BF16 / HYB / Neither`) | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|---:|
| AIME 24+25 (`16K`) | `60` | `50/60` (83.33%) | `46/60` (76.67%) | `-6.67 pp` (`-4`) | **`92.00%`** | `44 / 6 / 2 / 8` | `0.2891` |
| **AIME 24+25 (`32K` ext)** | `60` | `54/60` (90.00%) | `51/60` (85.00%) | `-5.00 pp` (`-3`) | **`94.44%`** | `48 / 6 / 3 / 3` | `0.5078` |
| **GPQA Diamond (`16K`)** | `198` | `160/198` (80.81%) | `149/198` (75.25%) | `-5.56 pp` (`-11`) | **`93.12%`** | `143 / 17 / 6 / 32` | `0.0347` |
|   ↳ GPQA Mutually Non-Truncated | `162` | `150/162` (92.59%) | `143/162` (88.27%) | `-4.32 pp` (`-7`) | **`95.33%`** | `143 / 7 / 0 / 12` | `0.0156` |
| **MATH-500 (`16K`, `uniform_symbolic_v1`)** | `500` | `482/500` (96.40%) | `482/500` (96.40%) | `+0.00 pp` (`+0`) | **`100.00%`** | `474 / 8 / 8 / 10` | `1.0000` |
|   ↳ MATH-500 (`16K`, raw `8ef59a64`) | `500` | `427/500` (85.40%) | `441/500` (88.20%) | `+2.80 pp` (`+14`) | **`103.28%`** | `419 / 8 / 22 / 51` | `0.0161` |
| **Pooled `AIME 16K + GPQA` (`258`)** | `258` | `210/258` (81.40%) | `195/258` (75.58%) | `-5.81 pp` (`-15`) | **`92.86%`** | `187 / 23 / 8 / 40` | `0.0107` |
| **Pooled `AIME 32K + GPQA` (`258`)** | `258` | `214/258` (82.95%) | `200/258` (77.52%) | `-5.43 pp` (`-14`) | **`93.46%`** | `191 / 23 / 9 / 35` | `0.0201` |
| **Pooled All-3 (`758`, `AIME 16K`, Sym)** | `758` | `692/758` (91.29%) | `677/758` (89.31%) | `-1.98 pp` (`-15`) | **`97.83%`** | `661 / 31 / 16 / 50` | `0.0400` |
| **Pooled All-3 (`758`, `AIME 32K`, Sym)** | `758` | `696/758` (91.82%) | `682/758` (89.97%) | `-1.85 pp` (`-14`) | **`97.99%`** | `665 / 31 / 17 / 45` | `0.0595` |
|   ↳ Pooled All-3 (`758`, `AIME 32K`, `8ef59a64`) | `758` | `641/758` (84.56%) | `641/758` (84.56%) | `+0.00 pp` (`+0`) | **`100.00%`** | `610 / 31 / 31 / 86` | `1.0000` |

## GPQA Diamond Domain Breakdown (`N = 198`)

| Domain | `N` | `BF16` | `HYB-E4M3 2.50bpw` | Δ | Retention | Paired (`Both/BF16/HYB/Neither`) | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Physics** | `86` | `80/86` (93.02%) | `80/86` (93.02%) | `+0.00 pp` (`+0`) | `100.00%` | `77/3/3/3` | `1.0000` |
| **Chemistry** | `93` | `68/93` (73.12%) | `60/93` (64.52%) | `-8.60 pp` (`-8`) | `88.24%` | `58/10/2/23` | `0.0386` |
| **Biology** | `19` | `12/19` (63.16%) | `9/19` (47.37%) | `-15.79 pp` (`-3`) | `75.00%` | `8/4/1/6` | `0.3750` |
