# DeepSeek-V4.1-Flash-1214 BVT v4 Run A (Step-0 PTQ) — Live TP=2 FLARE & Full-Vocab Tier-2 Audit Report

## Specification and Environment

- **Checkpoint:** `voipmonitor/DeepSeek-V4.1-Flash-1214-BVT-HYB-E4M3-2.45bpw-Step0-PTQ`
- **Pinned HF Revision:** `a3b653400b6bd131d9a4ac80f8ab70dfda530e40` (staged pre-config-fix revision `3284f1b0731d164388c038fe1127030d03f19cb2` verified 100% byte-identical across all weight, manifest, and tokenizer files; the bumped revision adds only `weight_block_size: [32, 32]`, `scale_fmt: "ue8m0"`, and `activation_scheme: "dynamic"` to `config.json`).
- **Codec & Stage:** Frozen BVT v4 `HYB-E4M3` (`hyb_n32k64`, `hash_msb_d2`, `P1_8K_D2` SHA-256 `40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49`, `R200` floor / `0% R150`, `2.449994 bpw` resident), stage `ptq_step0`, calibrated on `eidonix/eidocal-ptq@44214fd6f54c` (`compress_kv_grad: false`).
- **Pinned Serving Stack:** `flare 0.8.0` (`NVIDIA/hyperflare-inference@v0.8.0`, `73a95ac8`, including `#1507` `10f78b83` indexed overlay support), `eidonix-ai/flare-recipes@fcb26b4` with the disclosed 5-file patch [`flare_recipes_bvt_export_fixes.patch`](flare_recipes_bvt_export_fixes.patch) (zero-copy persistent BVT staging, `bvt_tp_degree` residency/ZRA/host-parked embed+vision+markov+engram wiring, `block_size=32` BVT loader guard, and `persistent_decode.py` early-return guard for frozen `fcb26b4`), and `eidonix-ai/flashinfer@9a8ce95d` (`BVT33_COMPILE_VERSION=35`, containing `BVT4-008` `3ee42186` Regime-0 FP32 FMA overflow protection).
- **Hardware & Clocks:** `2x NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`96 GiB` GDDR7 each, driver `610.57.04`, CUDA `13.3`), locked fail-closed to stock zero-offset `600.0 W / 14,001 MHz` (`nvml_mem_vf_offset=0`, `nvml_gpc_vf_offset=0`, `zero_offset_verified=true` across `2023` 1 Hz samples over `2037.5 s`).
- **Residency & Server Health:** `TP=2`, `DCP=1`, `MTP-7`, `concurrency=64`, `272` graphs uploaded (`136`/rank), `7,179,776` pure-VRAM KV tokens (`12.3 GiB`/rank, `1698` shared snapshot slots), `0` server errors.
- **NVML Thermal/Power Disclosure:** `hw_slowdown_ticks=0`, `hw_thermal_ticks=0` on both GPUs; GPU 1 max `70 C` (`sw_power_cap=1`, `sw_thermal=0`); GPU 4 max `91 C` (`sw_power_cap=47`, `sw_thermal=18`).

## 1. Live TP=2 FLARE Cold Prefill (`C=1`, Zero-Offset 600 W / 14,001 MHz)

| Context | Prompt Tokens | Client Prefill (tok/s) | Server Prefill (tok/s) | TTFT (s) |
|---:|---:|---:|---:|---:|
| 2K | 2,046 | 11,517.0 | 11,868.0 | 0.178 |
| 8K | 8,192 | 24,032.0 | 24,551.0 | 0.341 |
| 32K | 32,767 | 28,691.0 | 28,905.0 | 1.142 |
| 64K | 65,533 | 29,398.0 | 29,548.0 | 2.229 |
| 128K | 131,068 | 29,500.0 | 29,608.0 | 4.443 |

## 2. Live TP=2 FLARE Sustained Decode (`MTP-7`, `T=1.0`, Zero-Offset 600 W / 14,001 MHz)

| Cell | Aggregate (tok/s) | Per-User (tok/s) | Effective AL (`tau_eff`) | Total tok/graph | ms/graph | RC |
|---|---:|---:|---:|---:|---:|---:|
| `0k_c1` | 239.10 | 239.10 | 2.380 | 2.38 | 10.11 | 0 |
| `0k_c4` | 587.14 | 146.78 | 2.263 | 6.69 | 13.53 | 0 |
| `0k_c8` | 859.34 | 107.42 | 2.216 | 11.30 | 16.07 | 0 |
| `0k_c16` | 1,292.07 | 80.75 | 2.239 | 19.79 | 18.84 | 0 |
| `0k_c32` | 1,911.93 | 59.75 | 2.021 | 31.51 | 20.63 | 0 |
| `32k_c1` | 251.50 | 251.50 | 2.552 | 2.55 | 10.32 | 0 |
| `32k_c4` | 576.65 | 144.16 | 2.257 | 7.01 | 13.76 | 0 |
| `32k_c8` | 851.38 | 106.42 | 2.244 | 12.24 | 16.75 | 0 |
| `32k_c16` | 1,284.43 | 80.28 | 2.302 | 21.76 | 19.97 | 0 |
| `128k_c1` | 243.66 | 243.66 | 2.481 | 2.48 | 10.21 | 0 |
| `128k_c4` | 605.73 | 151.43 | 2.425 | 7.46 | 14.16 | 0 |
| `128k_c8` | 845.35 | 105.67 | 2.231 | 12.03 | 16.70 | 0 |
| `128k_c16` | 1,277.73 | 79.86 | 2.320 | 21.96 | 20.24 | 0 |

## 3. Functional, Needle, Vision, and Agentic Stress Gates

- **Math & Tool Sanity:** PASS (`math_sanity=true`, `tool_call_sanity=true`).
- **128K Needle Retrieval:** **PASS** (`137,341` prompt tokens, `4.683 s`, `29,327.0 tok/s` end-to-end, passkey `BVT-V4-DS41-RUNA-847291`).
- **Vision & OCR Gamut (`C=1` + `C=4`):** `12/13` passed (`0` server errors).
- **Agentic Tool-Call & Multi-Turn Stress (`C=30`):** `210/210` PASS across all 7 `flare 0.8.0`-compatible suites (`0` server errors). Case 8 (`edge cases (DSV4.1)`) returned HTTP 400 because the legacy v0.7 test script passes the deprecated `thinking` prompt option removed in `flare 0.8.0`.

## 4. Live FLARE Zero-Speculation FP64 KLD (Column B, `top128_lumped`, `no_mtp_verified=true`)

| Suite | Positions | `KL_lumped` (95% CI) | `KL_renorm` | Top-1 (%) | `TV95` | Student PPL | Teacher PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `OOD-15` (`ood_raw_text`) | 960 | 0.04330 `[0.02950, 0.05982]` | 0.04384 | 91.46% | 0.06406 | 3.900 | 3.876 |
| `ref_1214` `2k_prefill_s16` | 2,032 | 0.11898 `[0.07472, 0.17053]` | 0.12509 | 86.61% | 0.08531 | 6.246 | 6.134 |
| `ref_1214` `8k_prefill_s64` | 1,016 | 0.12485 `[0.04647, 0.21674]` | 0.12793 | 88.19% | 0.07783 | 4.696 | 4.739 |
| `ref_1214` `2k_decode1_exact` | 240 | 0.14927 `[0.07257, 0.23327]` | 0.14483 | 88.75% | 0.10118 | 4.889 | 4.768 |
| `ref_1214` `8k_decode1_exact` | 504 | 0.12231 `[0.04034, 0.23264]` | 0.12426 | 92.06% | 0.08031 | 4.158 | 4.129 |

## 5. Independent Full-129,280-Vocab IEEE-754 FP64 & Exact 8-Layer DSA Recall (Column A, Real SM120 `Bvt33Pair8kNativeTPMoE`)

- **Self-KL Verification:** `teacher_self_kl = 0.00e+00` (`0.0` exact identity), shift-1 alignment canary `> 10.4` PASS (`10.63` on OOD-15, `13.03` on LongCtx-32K), `max_cal_13gram_overlap = 0.0`.

| Sealed Suite | Windows / Pos | `KL_fwd` (BCa 95% CI) | `KL_rev` | Mean TV | FlipRegret | Top-1 (%) | `p99 KL` | Student / Teacher PPL | Router Top-6 Jaccard |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Sealed `OOD-15` (2K)** | 30 / 61,410 | **0.07903** `[0.07103, 0.08976]` | 0.08252 | 0.09721 | 0.07009 | 89.29% | 0.810 | 5.082 / 4.912 | 0.8145 |
| **Sealed `LongCtx-32K`** | 10 / 327,670 | **0.11972** `[0.10017, 0.14724]` | 0.14454 | 0.12085 | 0.12163 | 87.01% | 1.263 | 4.719 / 4.399 | 0.8074 |

### Exact 8-Layer DSA Top-512 Indexer Recall (`LongCtx-32K`, Mean `pos > 1024`: `0.7867`, Mean All: `0.7926`, Gate `> 0.95`: `False`)

| DSA Layer | L2 | L8 | L14 | L20 | L24 | L28 | L32 | L36 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Recall (`pos > 1024`) | 0.8992 | 0.8420 | 0.8232 | 0.7470 | 0.7001 | 0.7432 | 0.7600 | 0.7788 | **0.7867** |
| Recall (All Pos) | 0.9023 | 0.8469 | 0.8287 | 0.7537 | 0.7082 | 0.7500 | 0.7664 | 0.7847 | **0.7926** |
