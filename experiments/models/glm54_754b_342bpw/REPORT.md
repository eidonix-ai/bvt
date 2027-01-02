# GLM-5.4-BVT-HYB-E4M3-3.42bpw — Frozen BVT v4 Tier-2 Audit Report

- **Model:** `eidonix/GLM-5.4-BVT-HYB-E4M3-3.42bpw` (base `zai-org/GLM-5.4` @ `e123c583d8cea643b7fec941d9b4b925a4ca4c2b`)
- **Quantization:** Frozen BVT v4 `HYB-E4M3`, `hyb_n32k64` tile layout, `P1_8K_D2` (`40a285275c549993...`), Flagship schedule `[11, 11, 11, 10, 9, 8]`, `3.42 bpw` resident, **Pure PTQ (`ptq_step0`, zero QAD)**, calibrated on `eidonix/eidocal-ptq@44214fd`
- **Serving Stack:** `flare 0.7.11` (`eidonix-ai/flashinfer@3ee42186` `v34` incl. `BVT4-008` Regime-0 FP32 FMA fix; `eidonix-ai/flare-recipes@fcb26b4`), `TP=4 / DCP=4`, `MTP-5`, `0.0 GiB` host offload (`917,504` pure-VRAM KV tokens w/ MTP-5; `983,040` without MTP)
- **Hardware:** `4× NVIDIA RTX PRO 6000 Blackwell Max-Q (300 W TDP)` — explicitly disclosed `300 W` Max-Q SKU, stock zero-offset clocks (`nvml_gpc_vf_offset = 0`, `nvml_mem_vf_offset = 0`, `1 Hz` NVML logged across all stages)

## 1. Tier-2 No-MTP FP64 KLD (`speculative_rounds_delta = 0.0`, `0` missing tokens)

| Benchmark | Rows / Positions | `KL_pos` (95% CI) | `KL_row` | `KL_p99` | Top-1 (%) | `TV95` |
|---|---:|---:|---:|---:|---:|---:|
| **OOD-15** | 15 / 960 | **0.029159** `[0.022746, 0.036575]` | 0.029159 | 0.314018 | **94.375%** | 0.176053 |
| **EidoCat v2.2.0** | 178 / 2,847 | **0.554835** `[0.485666, 0.628991]` | 0.554916 | 8.878794 | **75.518%** | — |
| **`eval_dev_384`** | 384 / 6,510 | **0.075749** `[0.063344, 0.090372]` | 0.075845 | 1.278611 | **93.472%** | 0.291277 |
| **SEALED `eval_confirm_1152`** | 1,152 / 19,504 | **0.069521** `[0.063879, 0.075652]` | 0.069603 | 1.160849 | **93.663%** | 0.285698 |

## 2. Live `flare 0.7.11` MTP-5 Qualification & Throughput (`4× 300 W Max-Q`, `917,504` pure-VRAM KV)

- **Gate 5A (32-step teacher parity):** `mean_kl = 0.011501` (`median = 0.000207`, `max = 0.110509`, `Top-1 = 96.88%`) — **PASS**
- **Gate B:** **9/9 PASS** (`0` NaN/device errors)
- **Tool-Call & Multi-Turn:** **PASS** (`get_gpu_telemetry(gpu_id=2)` in `0.853 s`; `"7500 ALBATROSS"`)
- **128K Needle (`129,046` prompt tok + `75` comp tok):** **PASS** (`55.78 s`, `2,313.4 tok/s`, `"BVT-V4-GLM54-847291"`)
- **Cold Prefill:** `2,764.9 tok/s (2K)` · **`2,859.2 tok/s (8K)`** · `2,738.1 tok/s (32K)` · `2,313.4 tok/s (128K e2e)`
- **MTP-5 Decode (`384`-tok chat):** **`91.1 tok/s (C=1)`** · `172.7 (C=4)` · `221.2 (C=8)` · `288.2 (C=16)` · **`420.5 tok/s (C=32)`**

## 3. Tier-2 Reasoning — Authoritative Clean `64K` (`max_new_tokens=65536`, `T=1.0, top_p=0.95, top_k=-1, seed=42`, `0` errors)

| Benchmark | `64K` Authoritative | Prior `16K` Capped (disclosed) | Notes (`64K` run) |
|---|---:|---:|---|
| **AIME 24+25** | **57 / 60 (95.00%)** | 55 / 60 (91.67%) | **`+3.33 pp`** recovery; AIME 2024: `28/30` (`93.33%`), AIME 2025: `29/30` (`96.67%`); `0` errors, `3` length-capped (`57/57 = 100%` on finished items) |
| **GPQA Diamond** | **176 / 198 (88.89%)** | 163 / 198 (82.32%) | **`+6.57 pp`** recovery (`16K` had clipped `27` items mid-thought); `0` errors, `9` length-capped |
| **MATH-500** (`math_verify`) | **495 / 500 (99.00%)** | 493 / 500 (98.60%) | **`+0.40 pp`** recovery; `0` errors, `0` length-capped, SIGALRM-free `math_verify(parsing_timeout=None, timeout_seconds=None)` |
