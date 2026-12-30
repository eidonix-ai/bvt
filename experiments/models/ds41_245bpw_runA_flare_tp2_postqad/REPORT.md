# DeepSeek-V4.1-Flash-1214 BVT v4 Run A (Post-QAD s1024) — Live TP=2 FLARE & Full-Vocab Tier-2 Audit Report

## Specification and Environment

- **Checkpoint:** `voipmonitor/DeepSeek-V4.1-Flash-1214-BVT-HYB-E4M3-2.45bpw`
- **Pinned HF Revision:** `72e1dbcac5a9c68976410389f805433939f2395f` (staged pre-config-fix revision `2080c24ede476b1d0ddb20dc3452535009225dee` verified 100% byte-identical across all weight, manifest, and tokenizer files; the bumped revision adds only `weight_block_size: [32, 32]`, `scale_fmt: "ue8m0"`, and `activation_scheme: "dynamic"` to `config.json`).
- **Codec & Stage:** Frozen BVT v4 `HYB-E4M3` (`hyb_n32k64`, `hash_msb_d2`, `P1_8K_D2` SHA-256 `40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49`, `R200` floor / `0% R150`, `2.449994 bpw` resident), stage `qad_continuous_opd`, calibrated on `eidonix/eidocal-ptq@44214fd6f54c` (`compress_kv_grad: false`).
- **Pinned Serving Stack:** `flare 0.8.0` (`NVIDIA/hyperflare-inference@v0.8.0`, `73a95ac8`, including `#1507` `10f78b83` indexed overlay support), `eidonix-ai/flare-recipes@fcb26b4` with the disclosed 5-file patch [`flare_recipes_bvt_export_fixes.patch`](flare_recipes_bvt_export_fixes.patch) (zero-copy persistent BVT staging, `bvt_tp_degree` residency/ZRA/host-parked embed+vision+markov+engram wiring, `block_size=32` BVT loader guard, and `persistent_decode.py` early-return guard for frozen `fcb26b4`), and `eidonix-ai/flashinfer@9a8ce95d` (`BVT33_COMPILE_VERSION=35`, containing `BVT4-008` `3ee42186` Regime-0 FP32 FMA overflow protection).
- **Hardware & Clocks:** `2x NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`96 GiB` GDDR7 each, driver `610.57.04`, CUDA `13.3`), locked fail-closed to stock zero-offset `600.0 W / 14,001 MHz` (`nvml_mem_vf_offset=0`, `nvml_gpc_vf_offset=0`, `zero_offset_verified=true` across `710` 1 Hz samples over `717.4 s`).
- **Residency & Server Health:** `TP=2`, `DCP=1`, `MTP-7`, `concurrency=64`, `272` graphs uploaded (`136`/rank), `7,005,056` pure-VRAM KV tokens (`12.0 GiB`/rank, `1657` shared snapshot slots), `0` server errors.
- **NVML Thermal/Power Disclosure:** `hw_slowdown_ticks=0`, `hw_thermal_ticks=0` on both GPUs; GPU 1 max `70 C` (`sw_power_cap=0`, `sw_thermal=0`); GPU 4 max `90 C` (`sw_power_cap=43`, `sw_thermal=19`).

## 1. Live TP=2 FLARE Cold Prefill (`C=1`, Zero-Offset 600 W / 14,001 MHz)

| Context | Prompt Tokens | Client Prefill (tok/s) | Server Prefill (tok/s) | TTFT (s) |
|---:|---:|---:|---:|---:|
| 2K | 2,045 | 11,534.0 | 11,885.0 | 0.177 |
| 8K | 8,192 | 24,108.0 | 24,617.0 | 0.340 |
| 32K | 32,768 | 28,754.0 | 28,965.0 | 1.140 |
| 64K | 65,532 | 29,484.0 | 29,647.0 | 2.223 |
| 128K | 131,071 | 29,605.0 | 29,717.0 | 4.427 |

## 2. Live TP=2 FLARE Sustained Decode (`MTP-7`, `T=1.0`, Zero-Offset 600 W / 14,001 MHz)

| Cell | Aggregate (tok/s) | Per-User (tok/s) | Effective AL (`tau_eff`) | Total tok/graph | ms/graph | RC |
|---|---:|---:|---:|---:|---:|---:|
| `0k_c1` | 243.46 | 243.46 | 2.470 | 2.47 | 10.28 | 0 |
| `0k_c4` | 587.97 | 146.99 | 2.257 | 6.72 | 13.55 | 0 |
| `0k_c8` | 869.62 | 108.70 | 2.240 | 11.52 | 16.20 | 0 |
| `0k_c16` | 1,323.23 | 82.70 | 2.256 | 20.12 | 18.81 | 0 |
| `0k_c32` | 1,922.45 | 60.08 | 2.059 | 32.31 | 20.97 | 0 |
| `32k_c1` | 230.68 | 230.68 | 2.361 | 2.36 | 10.14 | 0 |
| `32k_c4` | 594.85 | 148.71 | 2.330 | 7.19 | 13.95 | 0 |
| `32k_c8` | 850.30 | 106.29 | 2.271 | 12.35 | 16.88 | 0 |
| `32k_c16` | 1,275.82 | 79.74 | 2.288 | 21.69 | 20.04 | 0 |
| `128k_c1` | 242.36 | 242.36 | 2.489 | 2.49 | 10.31 | 0 |
| `128k_c4` | 574.36 | 143.59 | 2.264 | 7.03 | 13.92 | 0 |
| `128k_c8` | 843.47 | 105.43 | 2.234 | 12.15 | 16.86 | 0 |
| `128k_c16` | 1,284.03 | 80.25 | 2.299 | 21.78 | 20.08 | 0 |

## 3. Functional, Needle, Vision, and Agentic Stress Gates

- **Math & Tool Sanity:** PASS (`math_sanity=true`, `tool_call_sanity=true`).
- **128K Needle Retrieval:** **PASS** (`137,341` prompt tokens, `4.677 s`, `29,366.0 tok/s` end-to-end, passkey `BVT-V4-DS41-RUNA-847291`).
- **Vision & OCR Gamut (`C=1` + `C=4`):** `11/13` passed (`0` server errors).
- **Agentic Tool-Call & Multi-Turn Stress (`C=30`):** `210/210` PASS across all 7 `flare 0.8.0`-compatible suites (`0` server errors). Case 8 (`edge cases (DSV4.1)`) returned HTTP 400 because the legacy v0.7 test script passes the deprecated `thinking` prompt option removed in `flare 0.8.0`.

## 4. Live FLARE Zero-Speculation FP64 KLD (Column B, `top128_lumped`, `no_mtp_verified=true`)

| Suite | Positions | `KL_lumped` (95% CI) | `KL_renorm` | Top-1 (%) | `TV95` | Student PPL | Teacher PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `OOD-15` (`ood_raw_text`) | 960 | 0.03401 `[0.02464, 0.04396]` | 0.03447 | 92.19% | 0.05413 | 3.834 | 3.876 |
| `ref_1214` `2k_prefill_s16` | 2,032 | 0.09617 `[0.05668, 0.14170]` | 0.10633 | 88.19% | 0.07587 | 5.494 | 6.134 |
| `ref_1214` `8k_prefill_s64` | 1,016 | 0.09277 `[0.03739, 0.15634]` | 0.09331 | 89.47% | 0.06914 | 4.160 | 4.739 |
| `ref_1214` `2k_decode1_exact` | 240 | 0.11149 `[0.05558, 0.17375]` | 0.10877 | 92.08% | 0.08789 | 4.501 | 4.768 |
| `ref_1214` `8k_decode1_exact` | 504 | 0.10215 `[0.02665, 0.21884]` | 0.10278 | 91.67% | 0.07716 | 3.815 | 4.129 |

## 5. Independent Full-129,280-Vocab IEEE-754 FP64 & Exact 8-Layer DSA Recall (Column A, Real SM120 `Bvt33Pair8kNativeTPMoE`)

- **Self-KL Verification:** `teacher_self_kl = 0.00e+00` (`0.0` exact identity), shift-1 alignment canary `> 10.4` PASS (`10.49` on OOD-15, `12.44` on LongCtx-32K), `max_cal_13gram_overlap = 0.0`.

| Sealed Suite | Windows / Pos | `KL_fwd` (BCa 95% CI) | `KL_rev` | Mean TV | FlipRegret | Top-1 (%) | `p99 KL` | Student / Teacher PPL | Router Top-6 Jaccard |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Sealed `OOD-15` (2K)** | 30 / 61,410 | **0.06014** `[0.05393, 0.06809]` | 0.06485 | 0.08451 | 0.05125 | 90.94% | 0.615 | 4.886 / 4.912 | 0.8265 |
| **Sealed `LongCtx-32K`** | 10 / 327,670 | **0.08806** `[0.07239, 0.10880]` | 0.10642 | 0.10258 | 0.08577 | 89.04% | 0.940 | 4.612 / 4.399 | 0.8246 |

### Exact 8-Layer DSA Top-512 Indexer Recall (`LongCtx-32K`, Mean `pos > 1024`: `0.8072`, Mean All: `0.8126`, Gate `> 0.95`: `False`)

| DSA Layer | L2 | L8 | L14 | L20 | L24 | L28 | L32 | L36 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Recall (`pos > 1024`) | 0.8997 | 0.8536 | 0.8409 | 0.7774 | 0.7345 | 0.7722 | 0.7813 | 0.7983 | **0.8072** |
| Recall (All Pos) | 0.9028 | 0.8582 | 0.8459 | 0.7833 | 0.7417 | 0.7783 | 0.7871 | 0.8036 | **0.8126** |
