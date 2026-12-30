# Ling-3.3-flash-BVT-HYB-E4M3-3.55bpw — Frozen BVT v4 Tier-2 Audit Report

- **Model:** `eidonix/Ling-3.3-flash-BVT-HYB-E4M3-3.55bpw` (base `inclusionAI/Ling-3.3-flash` @ `dc830a57e4d00d675978946b7a48f33115a6af6c`)
- **Quantization:** Frozen BVT v4 `HYB-E4M3`, `hyb_n32k64` tile layout, `P1_8K_D2` (`40a285275c549993...`), Flagship schedule `[11, 11, 11, 10, 9, 8]`, `3.55 bpw` resident, **Pure PTQ (`ptq_step0`, zero QAD)**, calibrated on `eidonix/eidocal-ptq@44214fd`
- **Serving Stack:** `flare 0.7.11` (`eidonix-ai/flashinfer@3ee42186` `v34` incl. `BVT4-008` Regime-0 FP32 FMA fix; `eidonix-ai/flare-recipes@fcb26b4`), `TP=4 / EP=4 / DCP=4`, `DSpark K=5`, `i8_ring` KV, `--lm-head-quantization bf16`, `0.0 GiB` host offload (**`17,966,080` KV tokens / `113.6 GiB` pure VRAM**)
- **Hardware:** `4× NVIDIA RTX PRO 6000 Blackwell Max-Q (300 W TDP)` — explicitly disclosed `300 W` Max-Q SKU, stock zero-offset clocks (`nvml_gpc_vf_offset = 0`, `nvml_mem_vf_offset = 0`, `0` non-idle throttle samples across `127,332` `1 Hz` samples)

## 1. Live No-MTP FP8-Teacher KLD (`spec_delta = 0.0`)

- **Rows / Positions:** `128` rows, `2,046 / 2,048` positions (`missing = 2`)
- **`KL_pos`:** **`0.035049`** (`95% CI [0.029011, 0.041639]`, `KL_row = 0.035043`, `median = 0.006639`, `p95 = 0.151336`, `p99 = 0.428769`)
- **Top-1 Match:** **`92.864%`** (`TV_mean = 0.058348`)

## 2. Live `flare 0.7.11` `DSpark K=5` Qualification & Throughput (`4× 300 W Max-Q`, `17.97M` VRAM KV)

- **Gate B:** **3/3 PASS** (`math 1.354 s`, `code 3.190 s`, `reasoning 1.425 s`)
- **Tool-Call & Multi-Turn:** **PASS** (`get_gpu_telemetry(gpu_id=2)` in `0.313 s`; `"7500 ALBATROSS"`)
- **Cold Prefill Needles (3/3 PASS, end-to-end incl. completion tokens):**
  - `8K` (`7,425` tok + `392` comp): **PASS** (`2.692 s`, `2,758.0 tok/s`, `"KESTREL-8K-7710"`)
  - `32K` (`29,566` tok + `130` comp): **PASS** (`3.770 s`, **`7,842.7 tok/s`**, `"KESTREL-32K-8821"`)
  - `128K` (`118,019` tok + `140` comp): **PASS** (`12.219 s`, **`9,658.9 tok/s`**, `"KESTREL-128K-9942"`)
- **`DSpark K=5` Decode (`512` tok/req):** **`186.2 tok/s (C=1)`** · `432.1 (C=4)` · `609.9 (C=8)` · `826.9 (C=16)` · **`1,057.6 tok/s (C=32)`**

## 3. Tier-2 Reasoning — Authoritative Clean `64K` (`max_new_tokens=65536`, `T=1.0, top_p=0.95, top_k=20, seed=42`, `0` errors)

| Benchmark | `64K` Authoritative | Prior `16K` Capped (disclosed) | Notes (`64K` run) |
|---|---:|---:|---|
| **AIME 24+25** | **57 / 60 (95.00%)** | 53 / 60 (88.33%) | **`+6.67 pp`** recovery; AIME 2024: `28/30` (`93.33%`), AIME 2025: `29/30` (`96.67%`); `0` errors, `3` length-capped |
| **GPQA Diamond** | **178 / 198 (89.90%)** | 155 / 198 (78.28%) | **`+11.62 pp`** recovery (`16K` had clipped `38` items mid-thought); `0` errors, `10` length-capped |
| **MATH-500** (`math_verify`) | **489 / 500 (97.80%)** | 484 / 500 (96.80%) | **`+1.00 pp`** recovery; `0` errors, `1` length-capped, SIGALRM-free `math_verify(parsing_timeout=None, timeout_seconds=None)` |
