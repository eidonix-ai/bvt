# `eidonix/Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.00bpw` — Frozen `dev/v4` Paper-Grade Finalization

**Date:** December 28, 2026  
**Tier:** `tier2_paper` (`eidonix-ai/bvt@dev/v4`: ABI `79a056b`, Benchmark & Receipt Schema `313d22b`, Encoder `4989ee3`)  
**Hardware:** `1× NVIDIA DGX Spark (GB10)` (`sm_121a`, `128 GiB` unified LPDDR5X, driver `580.178.04`, CUDA `13.0` / PyTorch CUDA `13.2`, `nvmlDeviceGetGpcClkVfOffset = 0`, idle `5.24 W`)  
**Base Model:** `meta-models/Muse-Glimmer-1.5-30B` (`revision 4bc2b4050e6e`, `52` layers, `416` quantized text projections = `25,163,726,848` params; `1,020` bit-exact BF16 tensors preserved including all `806` vision tensors, `embed_tokens`, `lm_head`, and layernorms)  
**Calibration & Teacher Protocol:** `EidoCal-PTQ v1.1.1+` (`44214fd`, BOS-clean `mix_E`, `READY_BOSFIX.json`, `910` seqs / `1,043,476` tokens), `allow_bf16_reduced_precision_reduction = False`, `allow_tf32 = False`, `lm_head_sha256 = f2d3604e9fe6d0f681bfcc95cae3d632991e3c6a5cfbe4ba596ce524bad3efdc`, `parity_ref_max_err = 0.0`.  
**HF Upload Status:** **HELD** — both standalone packed HF VLM and streaming BF16-eval VLM copy preserved locally for immediate official `AIME 24+25 / GPQA Diamond / MATH-500` evaluation.

---

## 1. Frozen `dev/v4` ABI Lock, Safety Verification, & 52-Layer Encode (`PASS`)

- **Canonical Codec:** **`HYB-E4M3`** (`1` `mxf8f6f4` MMA pass, `0%` dual-plane prefill tax, `sfb = 127`)
  - **`tile_layout`:** `"hyb_n32k64"` (`FWHT128 -> K32_PERM -> [t4, ni, 8]`, warp-striped `(N32, K64)` `LDG.E.128` superblocks, `1,024 B/SB` at `R400`)
  - **`sign_xor_mode`:** `"hash_msb_d2"` (`PRMT = 0`, `8 KiB` SMEM = `4,096 × u16`)
  - **Canonical Resonance-Free LUT (`P1_8K_D2`, `MUL_0xCB622CEC`, `sigma = 16.00`):** `8,192 B`, `uniq = 1,812`, `rms = 15.998380`, `max = 64.0`, `0` NaNs, exact SHA-256:
    `40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49` (`lut_plane2_sha256 = null`, `vernier_delta = null`)
  - **Rate Schedule:** `rate_s_bits = [11, 11, 11, 10, 9, 8]`; `R400` uses `rate_id = 7` (index `5` in the 6-rate schedule, `k_step = 8`, `s_bits = 8`, `S = 256`, `L = 16`, `D = 64` circular ring).
  - **Resident Footprint:** `12,581,863,424 B` codes + `6,443,008 B` FP16 row scales = **`12.59 GB` linear** (**`effective_bpw = 4.002048`**, `0.50 bpw` smaller than Meta QAD `NVFP4 4.50`).
- **Gate 0 Safety & Parity (`gate0_verify.json`, `memcheck_bvt4_r400.log`, `PASS`):**
  - **`cuobjdump` / `ptxas`:** **`0 B` local, `0 B` stack, `0` `STL`, `0` `LDL`** across `bvt4_ultra_encoder.cu` (`<1,8,8,4>`), `hyb_wave2_d2_8k.cu` (`<64,8,8>`), `bvt4_hyb_n32k64_r400_unpack.cu`, and `sm120_bvt4_ldg128_abi.cu` (`<1,8,8>` Coop-BM128 GEMM & Split-K GEMV).
  - **`compute-sanitizer --tool memcheck`:** **`0 errors`** across all 4 kernels.
  - **`N(0,1)` `R400 (S=256)` (`seed = 20261227`):**
    - `16384 × 128` direct: `bvt4_ultra_encoder.cu` = **`23.1561 dB`** (`460.1 ms`, `ring_cpu_diff = 0.0`); specialized `S=256` FP32-WAVA (`hyb_wave2_d2_8k.cu <64,8,8>`, exact same ABI & LUT) = **`23.1593 dB`** (`NMSE = 0.0048314`, **`206.1 ms` [`2.23×` faster on GB10]**, `99.30%` direct close, `ring_cpu_diff = 0.0`, **`+0.0557 dB`** over pre-fix resonant control `23.1036 dB`).
    - `1024 × 2048` `hyb_n32k64` tiled (`sha256 = 818129a5419cf359...`): **`23.1374 dB`** (`NMSE = 0.0048558`, **`+0.0652 dB`** over pre-fix `23.0722 dB`, **`diff_cuda = 0.0`**, **`diff_cpu = 0.0`**, exact `pack_circular_ring_u32` match).
  - **Live `sm_121a` Inhomogeneous `row_scale` (`[0.02..2.50]`) `hyb_n32k64` Parity on Real `L00` Weights (`sm120_bvt4_ldg128_abi.cu`):**
    - `L00.k_proj (256×6656)`: `gemm_real = 6.3e-7`, `gemm_inhom = 9.2e-7`, `gemv_sk1/sk4 = 3.09e-4`
    - `L00.q_proj (4096×6656)`: `gemm_real = 7.6e-7`, `gemm_inhom = 9.5e-7`, `gemv_sk1/sk4 = 3.36e-4`
    - `L00.o_proj (6656×4096)`: `gemm_real = 4.0e-7`, `gemm_inhom = 7.3e-7`, `gemv_sk1/sk4 = 3.25e-4`
    - **Max inhomogeneous GEMM rel err = `9.5e-7` (`105×` below `< 1e-4` gate).**
- **Full 52-Layer BOS-Clean `mix_E` Encode (`scale_iters = 2, wava_revs = 2, top_k_fallback = 8, beta_fold = True`):**
  - **Total 52L Encode Time:** **`7,123.53 s` (`118.73 min` / `1.98 h`, mean `136.99 s/layer`)**; `L00` verified `134.65 s` (`mean_wnse_beta = 0.0000802`, `-1.35%` vs pre-fix `0.0000813`).
  - **Mean `wNSE_beta` (`416` projections):** **`0.0001604`** (**`-1.29%`** below pre-fix resonant control `0.0001625`, **`-1.90%`** below Track 3 `D=32` `0.0001635`!), mean direct WAVA closure **`99.25%`**.
  - **Bit-Exact Round-Trip (`L00 / L25 / L51`):** CUDA **`0.0`**, CPU NumPy **`0.0`**, `pack_circular_ring_u32` match **`True`**.

---

## 2. Independent Third-Party Benchmarks (`WikiText-2` & `OOD-15`)

### 2A. `WikiText-2` Test Split (`Salesforce/wikitext`, `wikitext-2-raw-v1`, `141 × 2048` BOS-Clean Chunks = `288,627` Scored Tokens, Exact FP64 PPL & `202,048`-Vocab FP64 KLD)

*(Frozen chunk tensor digest: `chunks_sha256 = f5bda4741ed9fb2fcc577bec80469f655414904f6e1b62591536502c577a29ac`; `parity_err = 0.000e+00`.)*

| Model (`Muse-Glimmer-1.5-30B`) | Regime | Eff. bpw | Linear Size | **WikiText-2 FP64 PPL** (95% CI, 10k) | **`ΔPPL` vs BF16** | **WikiText-2 FP64 KLD** (95% CI, 10k) | **Top-1** | **`TV95`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`BF16` Teacher** | Reference | `16.000` | `50.33 GB` | **`6.560493`** | `0.000000` | `0.000000` | `100.000%` | `0.0000` |
| **Meta QAD `NVFP4`** (`b12x` HW) | **QAD-trained** | `4.500` | `14.15 GB` | `6.772199` `[6.469, 7.098]` | `+0.211706` (`+3.23%`) | `0.050552` `[0.04898, 0.05226]` | `91.298%` | `0.2365` |
| **`HYB-E4M3 4.00`** *(Track 3 `D=32`, `HW`)* | **0-step PTQ** | `4.002` | `12.59 GB` | `6.694909` `[6.397, 7.015]` | `+0.134416` (`+2.05%`) | `0.027324` `[0.02636, 0.02840]` | `93.459%` | `0.1722` |
| **`HYB-E4M3 4.00`** *(Pre-fix resonant control, `HW`)* | **0-step PTQ** | `4.002` | `12.59 GB` | **`6.680378`** `[6.382, 7.000]` | **`+0.119885`** (`+1.83%`) | `0.027319` `[0.02640, 0.02837]` | `93.391%` | `0.1718` |
| **`HYB-E4M3 4.00`** *(Frozen `dev/v4`, `HW`)* | **0-step PTQ** | **`4.002`** | **`12.59 GB`** | `6.681979` `[6.384, 7.003]` | `+0.121486` (`+1.85%`) | **`0.026895`** `[0.02596, 0.02796]` | **`93.537%`** | **`0.1708`** |
| **`HYB-E4M3 4.00`** *(Frozen `dev/v4`, `A16` diag)* | **0-step PTQ** | `4.002` | `12.59 GB` | `6.668459` `[6.371, 6.988]` | `+0.107966` (`+1.65%`) | **`0.023593`** `[0.02274, 0.02455]` | **`93.955%`** | **`0.1596`** |

- **Headline `WikiText-2` Win:** Sets **new best `WikiText-2` KLD, Top-1, and `TV95` across all 4.00 bpw arms** — **`-46.8%` lower KLD (`1.88×`)**, **`-42.6%` lower PPL loss**, and **`+2.24 pp` Top-1** vs Meta QAD `NVFP4 4.50` (`0` QAD training, `0.50 bpw` smaller), while cutting KLD by **`-1.55%` (`HW`) / `-1.84%` (`A16`)** vs the pre-fix resonant control and **`-1.57%` (`HW`) / `-1.43%` (`A16`)** vs Track 3 `D=32`.

---

## 3. Exact `202,048`-Vocab FP64 KLD Scorecard (`OOD-15`, `eval_dev_384`, Sealed `eval_confirm_1152`)

| Model (`Muse-Glimmer-1.5-30B`, `HW` activations) | Regime | Eff. bpw | Linear Size | **`OOD-15`** KLD (Top-1 / `TV95`) | **`eval_dev_384`** KLD (Top-1 / `TV95`) | **SEALED `eval_confirm_1152`** KLD (Top-1 / `TV95`) |
|---|---|---:|---:|---:|---:|---:|
| **`BF16` Teacher** | Reference | `16.000` | `50.33 GB` | `0.000000` (`100.0%`) | `0.000000` (`100.0%`) | `0.000000` (`100.0%`) |
| **Meta QAD `NVFP4`** (`b12x` HW) | **QAD-trained** | `4.500` | `14.15 GB` | `0.065270` (`91.96%`) | `0.040756` (`94.00%`) | `0.041548` (`93.84%`) |
| **`LUT-E4M3 4.00`** *(1-plane `R400`)* | **0-step PTQ** | `4.002` | `12.59 GB` | `0.041241` (`93.38%`) | `0.029844` (`94.96%`) | `0.030362` (`94.78%` / `0.2154`) |
| **`HYB-E4M3 4.00`** *(Track 3 `D=32`)* | **0-step PTQ** | `4.002` | `12.59 GB` | **`0.036712`** (`93.99%` / `0.1878`) | `0.027140` (`95.01%` / `0.2003`) | **`0.027972`** (`94.87%` / `0.2076`) |
| **`HYB-E4M3 4.00`** *(Pre-fix resonant control)* | **0-step PTQ** | `4.002` | `12.59 GB` | `0.039585` (`93.85%` / `0.1951`) | **`0.026968`** (`95.10%` / `0.2007`) | `0.028110` (`94.87%` / `0.2080`) |
| **`HYB-E4M3 4.00`** *(Frozen `dev/v4` `hyb_n32k64`)* | **0-step PTQ** | **`4.002`** | **`12.59 GB`** | **`0.037915`** (`93.62%` / `0.1894`) | `0.027390` (**`95.11%`** / `0.2042`) | **`0.028010`** (**`94.95%`** / **`0.2056`**) |

- **`A16` BF16-act diagnostic on `OOD-15`:** **`0.033986`** (`CI95_10k [0.019535, 0.051606]`, `94.088%` Top-1, `TV95 = 0.1778`, `A8_hw_delta = +0.003929`; **`-3.31%`** better than pre-fix `0.035151`).
- **`10,000`-Draw Bootstrap 95% CIs (`HW H128+E4M3`, `parity_ref_max_err = 0.0` across all 3 suites):**
  - `OOD-15`: `KL = 0.037915` (`CI95 [0.021961, 0.057551]`, `Top-1 = 93.621% [92.428%, 94.810%]`) — **`-4.22%` better than pre-fix resonant control (`0.039585`), `-41.9%` vs Meta QAD `NVFP4`, `-8.06%` vs `LUT-E4M3 4.00`**.
  - `eval_dev_384`: `KL = 0.027390` (`CI95 [0.025451, 0.029382]`, **`Top-1 = 95.113% [94.771%, 95.450%]`** — new best Top-1!).
  - **Sealed `eval_confirm_1152`:** **`KL = 0.028010`** (`CI95 [0.026785, 0.029326]`, **`Top-1 = 94.948% [94.749%, 95.141%]`**, **`TV95 = 0.2056`** — **`-32.6%` vs Meta QAD `NVFP4 4.50`**, **`-7.75%` vs `LUT-E4M3 4.00`**, beats pre-fix resonant control on KLD, Top-1, and `TV95`, and sets new best Top-1 & `TV95` across all 4.00 bpw arms!).
- **Beta-fold A/B on `OOD-15`:** `beta = 0.037915` vs `raw = 0.037915` (`delta = 0.000000`, FP16 guard preserved exact optimality).

### Sealed `eval_confirm_1152` 3-Style & 8-Domain Breakdown (`Frozen dev/v4 HYB-E4M3` vs `Meta QAD NVFP4` & Pre-Fix Control)

| Slice | `Meta QAD NVFP4` (`4.50`) | Pre-Fix Resonant Control | **Frozen `dev/v4` `HYB-E4M3`** | `Δ` vs `NVFP4` | `Δ` vs Pre-Fix |
|---|---:|---:|---:|---:|---:|
| **Style: `agentic_reasoning`** (`23,778` pos) | `0.038078` | `0.030579` (`94.76%`) | **`0.030053`** (`94.83%`) | **`-21.1%`** | **`-1.7%`** |
| **Style: `assistant`** (`24,562` pos) | `0.040969` | `0.032293` (`94.65%`) | **`0.032088`** (`94.85%`) | **`-21.7%`** | **`-0.6%`** |
| **Style: `raw_text`** (`24,576` pos) | `0.045484` | `0.021540` (`95.20%`) | `0.021958` (`95.15%`) | **`-51.7%`** | `+1.9%` |
| **Domain: `code`** | `0.026584` | `0.017139` (`96.47%`) | `0.017303` (`96.47%`) | **`-34.9%`** | `+1.0%` |
| **Domain: `general_prose`** | `0.070682` | `0.045258` (`92.53%`) | `0.045266` (`92.86%`) | **`-36.0%`** | `+0.0%` |
| **Domain: `grounded_chat`** | `0.037395` | `0.025705` (`95.23%`) | `0.026010` (`95.57%`) | **`-30.4%`** | `+1.2%` |
| **Domain: `legal`** | `0.052113` | `0.035471` (`93.67%`) | **`0.035151`** (`93.70%`) | **`-32.5%`** | **`-0.9%`** |
| **Domain: `math`** | `0.025606` | `0.019066` (`95.96%`) | **`0.018947`** (`95.55%`) | **`-26.0%`** | **`-0.6%`** |
| **Domain: `science`** | `0.033496` | `0.027074` (`94.67%`) | **`0.026530`** (`95.03%`) | **`-20.8%`** | **`-2.0%`** |
| **Domain: `structured_tools`** | `0.032708` | `0.019194` (`96.59%`) | **`0.018788`** (`96.50%`) | **`-42.6%`** | **`-2.1%`** |
| **Domain: `tech_docs`** | `0.052839` | `0.035250` (`93.92%`) | `0.035383` (`94.01%`) | **`-33.0%`** | `+0.4%` |

*(Beats Meta QAD `NVFP4 4.50` on **`3/3` styles and `8/8` domains**; improves over pre-fix resonant control on `agentic_reasoning`, `assistant`, `legal`, `math`, `science`, and `structured_tools`!)*

---

## 4. Official Reasoning Evaluation (`AIME 24+25` & `GPQA Diamond`, `HW H128+E4M3`, `T=0.0, xhigh, 16K`)

Pinned identical decoding settings (`temperature = 0.0`, `max_new_tokens = 16384`, `reasoning_effort = "xhigh"`, `seed = 20261228`, `current_date = "2026-12-28"`, `batch_size = 32`) matched to `experiments/models/muse_glimmer_30b_reasoning_baselines/`:

| Benchmark | `BF16` (`16.0`) | `HW MXFP8` (`8.25`) | Meta QAD `NVFP4` (`4.50`) | **Frozen `HYB-E4M3 4.00` (0 QAD)** | Non-Truncated (`HYB 4.00` vs `BF16`) | Exact McNemar vs `BF16` |
|---|---:|---:|---:|---:|---:|---:|
| **`AIME 24+25`** (`60`) | `56/60` (`93.33%`) | `54/60` (`90.00%`) | `53/60` (`88.33%`) | **`54/60` (`90.00%`, CI `[79.85, 95.34]`)** | **`53/54` (`98.15%`)** vs `55/56` (`98.21%`) | `p = 0.5000` (`0:0` on 54 mutual NT, `p = 1.0`) |
| **`GPQA Diamond`** (`198`) | `164/198` (`82.83%`) | `168/198` (`84.85%`) | `163/198` (`82.32%`) | **`158/198` (`79.80%`, CI `[73.66, 84.80]`)** | **`157/170` (`92.35%`)** vs `161/174` (`92.53%`) | `p = 0.1460` (`2:3` on 166 mutual NT, `p = 1.0`) |
| **`MATH-500` (`8ef59a64` / Sym)** (`500`) | `478` / `497` (`99.4%`) | `480` / `498` (`99.6%`) | `479` / `498` (`99.6%`) | **`478/500 (95.6%)` / `498/500 (99.6%)`** | `tr = 2`, `lp = 0`, `0` NT parse fails | `p = 1.0000` (`+1` Sym vs `BF16`, ties `MXFP8` & `NVFP4`) |

- **`AIME 24+25` (`27/30 + 27/30`, `tr = 6`, `lp = 0`, `0` non-truncated parse fails):** Frozen single-plane `4.00 bpw` `HYB-E4M3` (`0` QAD) beats `4.50 bpw` Meta QAD `NVFP4` (`53/60`) and ties `8.25 bpw` `HW MXFP8` (`54/60`), with **`0:0` disagreements vs `BF16` across all 54 mutually non-truncated items (`p = 1.0`)**.
- **`GPQA Diamond` (`Biology 10/19`, `Chemistry 68/93`, `Physics 80/86`, `tr = 28`, `lp = 1`, `0` non-truncated parse fails):** `92.35%` (`157/170`) non-truncated accuracy matches `BF16` (`92.53%`, `161/174`, `p = 1.0` on `166` mutually non-truncated items); `5/6` of the raw-score gap vs `BF16` (`-6` items, `p = 0.1460`; `p = 0.2668` vs `NVFP4`) is `16K` reasoning-length truncation (`28` vs `24`).

---

## 5. Preserved Checkpoints, Schema Validation, & Clean GPU Release

- **Standalone Packed HF VLM Checkpoint (HELD locally — NOT uploaded to HF):** `hf_muse_glimmer_bvt_hyb_e4m3_400bpw/` (`6` shards, `20.32 GiB` / `21,814,114,304 B`, `eff_bpw = 4.002048`, `416` BVT projections + `1,020` bit-exact BF16 tensors [incl. `806` vision tensors, `embed_tokens`, `lm_head`], `codebook_lut_u16` SHA-256 `40a28527...`, canonical `bvt_manifest.json` [`HYB-E4M3`, `hyb_n32k64`, `hash_msb_d2`, `rate_ids=[7]`, `rate_s_bits=[11,11,11,10,9,8]`], `roundtrip = 0.0`, `HYGIENE_PASS_ZERO_LEAKS`, **`16/16` `SHA256SUMS.txt` OK**).
- **Streaming BF16-Eval VLM Copy:** `hf_muse_glimmer_bvt_hyb_e4m3_400bpw_bf16eval/` (`12` shards, `55.46 GiB` / `59,553,253,376 B`), ready immediately for official `AIME 24+25 / GPQA Diamond / MATH-500`.
- **Tier-2 `receipt.json`:** Programmatically validated against `spec/receipt.schema.json` (`313d22b`) via `jsonschema` (`PASS`), zero private hostnames/paths/IPs.
- **GPU Release:** Verified `0%` util, `P8`, `5.27 W`, `COMPUTE_APPS=0`, `USER_PYTHON_PROCS=0`, scratch cleaned, prior checkpoints untouched (`gpu_release.txt`).
