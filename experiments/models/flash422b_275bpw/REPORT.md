# `eidonix/NemoChonk-Flash-422B-BVT-HYB-E4M3-2.75bpw` — Frozen `dev/v4` Tier-2 Report

**Date:** December 29, 2026  
**Tier:** `tier2_paper` (`eidonix-ai/bvt@dev/v4`, `eidonix-ai/flashinfer@dev/v4` `6a83e0cf`, `eidonix-ai/flare-recipes@dev/v4` `1a5613d`)  
**Base Model:** `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`rev 418b84aa0a1f4c912fe220f544f515a44b259389`, `36` MoE layers, `390.98B` routed expert params, `2.75 bpw` resident, `0` QAD / `ptq_step0`)  
**Calibration:** BOS-clean `EidoCal-PTQ v1.1.1+` (`44214fd`)  
**Hardware (Disclosed Power Cap):** `NVIDIA RTX PRO 6000 Blackwell` (`600 W` default TDP, power-capped to `300 W`; `nvml_mem_vf_offset = 0`, `nvml_gpc_vf_offset = 0`, `clocks_mem_max_mhz = 14,001`, `clocks_mem_active_mhz = 13,365`, `zero_offset_verified = true`, `driver = 595.71.05`, `CUDA 13.0`). Encode ran on 4 GPUs (`389.6 min`); Core F1 `TP=2` serving qual ran on 2 GPUs; Tier-2 reasoning ran across two independent `TP=2` instances on 4 GPUs.

---

## 1. Frozen `dev/v4` ABI Lock & Gate 0 Safety Proofs (`PASS`)

- **Codec & Layout:** `HYB-E4M3`, `tile_layout = "hyb_n32k64"`, `sign_xor_mode = "hash_msb_d2"` (`PRMT = 0`, `8 KiB` SMEM), `rate_ids = [0, 1, 3, 5, 6, 7]`, `rate_s_bits = [11, 11, 11, 10, 9, 8]`, canonical `P1_8K_D2` (`MUL_0xCB622CEC`) `sha256 = 40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49`.
- **Gate 0 Parity (`raw_l0_gate_receipt.json`):**
  - Circular bit-pack roundtrip error: **`0.0`** across all 6/6 rates (`w1_rt = 0.0`, `w2_rt = 0.0`).
  - Exact inhomogeneous `row_scale` `decw1` error: **`0.0`**; Split-K parity (`sk1` vs `sk2`/`sk4`): **`0.0`**.
  - Live Pure-CuTeDSL `Bvt33` ungated parity (`R0_M3 / R1_M32 / R2_M256`): **`cos = 0.999537 / 0.999463 / 0.999470`**.
  - Safety: `memcheck_errors = 0`, `max_local_bytes = 0`, `max_stl_ldl = 0`.

---

## 2. Live `flare 0.7.11` Core F1 `TP=2` Quality & Third-Party Reasoning

| Benchmark / Suite | Protocol & Decoding | Result | Notes |
|---|---|---:|---|
| **Official `AIME 24+25` (`n=60`)** | `T=0.7, top_p=0.95, top_k=20, 64K, seed=42` | **`60 / 60 (100.00%)`** | AIME 2024: `30/30` (`100%`), AIME 2025: `30/30` (`100%`); `0` errors, `0` length-capped (prior `16K` capped: `59/60`, `lcap=1`) |
| **Official `GPQA Diamond` (`n=198`)** | `T=0.7, top_p=0.95, top_k=20, 64K, seed=42` | **`180 / 198 (90.91%)`** | `0` errors, `2` length-capped (`+2.02 pp` vs prior `16K` capped `176/198`, `lcap=10`) |
| **Official `MATH-500` (`n=500`)** | `T=0.7, top_p=0.95, top_k=20, 64K, seed=42` | **`495 / 500 (99.00%)`** | `0` errors, `0` length-capped, SIGALRM-free `math_verify(parsing_timeout=None, timeout_seconds=None)` |
| **Long-Context Needles (`8K/32K/128K`)** | `T=0.0, max_tokens=1024` | **`3 / 3 PASS`** | Exact `FALCON-*` match at `7.4K`, `29.6K`, `118.0K` prompt tok |
| **Gate B & Tool-Call / Multi-Turn** | Live `MTP-5` serving | **`6/6 PASS` / `PASS (0 errors)`** | `get_gpu_telemetry(gpu_id=2)` + multi-turn `7500 ALBATROSS` |
| **Sealed `eval_confirm_1152` (Col B `KL_lumped`)** | `No-MTP` verified (`19,528` pos, `0` missing) | **`0.038492`** (`94.854%` T1) | `CI95 [0.036037, 0.041073]`, **`-7.10%`** vs legacy `LUT-E4M3 2.75bpw` (`0.041433`), `TV95 = 0.2056` |
| **`eval_dev_384` (Col B `KL_lumped`)** | `No-MTP` verified (`6,515` pos, `0` missing) | **`0.037876`** (`94.935%` T1) | `CI95 [0.032277, 0.044539]`, `TV95 = 0.2025` |

---

## 3. Pure-VRAM `TP=2` Serving Throughput (`2× RTX PRO 6000`, `300 W` Power Cap, Zero-Offset Stock)

- **VRAM Residency (`flare 0.7.11`, `0.0 GiB` host offload):** `85.88 GiB/rank` weights + **`1,687,552` pure-VRAM KV tokens (`1.69M`)** under `MTP-5` (`1,720,320` under `No-MTP`).
- **Cold Prefill (`2× 300 W`):** `8K = 5,209.4 tok/s` (`1.42 s`) | `32K = 6,068.4 tok/s` (`4.87 s`) | **`128K = 6,195.4 tok/s`** (`19.05 s`).
- **Sustained `MTP-5` Decode (`2× 300 W`):** **`C=1 = 110.9 tok/s`** | `C=4 = 292.4 tok/s` (`73.1/u`) | `C=8 = 439.3 tok/s` (`54.9/u`) | **`C=32 = 868.3 tok/s`** (`27.1/u`).
