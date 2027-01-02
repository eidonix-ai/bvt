# `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-6.00bpw` — Frozen BVT v4 (`dev/v4`) Tier-2 Finalization Report

**Date:** December 29, 2026  
**Target Model:** `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-6.00bpw` (base `meta-models/Muse-Glimmer-1.5-30B`, rev `4bc2b4050e6e`, `52` LM layers × `8` projections = `416` quantized matrices, `25,163,726,848` linear params, `202,048`-token vocab; `lm_head_sha256 = f2d3604e9fe6d0f681bfcc95cae3d632991e3c6a5cfbe4ba596ce524bad3efdc`)  
**Calibration:** BOS-clean `EidoCal-PTQ v1.1.1+` (`44214fd`, `READY_BOSFIX.json`, `52/52` FP32 `mix_E` Hessians, `qad_stage = "ptq_step0"`, `teacher_engine = "same_engine_bf16"`)  
**Hardware:** `1× NVIDIA DGX Spark GB10` (`sm_121a`, `48` SMs, `128 GiB` unified LPDDR5X, Driver `580.178.04`, CUDA `13.2`, `nvml_gpc_vf_offset = 0`, `memory_architecture = "unified_lpddr5x"`)

---

## 1. Frozen BVT v4 ABI Contract & Gate 0 Safety Proofs

- **Codec & Layout:** `codec.token = "HYB-E4M3"`, `tile_layout = "hyb_n32k64"`, `sign_xor_mode = "pair_msb_swap"`, `4 + 4 = 8 KiB` total SMEM (`2 CTAs/SM`), `blk_K = 32`, `D = 64` circular rings (`4 rows × K=32`), coordinate transform `FWHT128 -> K32_PERM -> [t4, ni, 8]` across rows `(r, r+8, r+16, r+24)`.
- **Dual-Plane `UE8M0` Vernier (`3.0 + 3.0 bpw`, `vernier_delta = 3`, `sfb = 127 | ((127 - 3) << 8) = 0x7C7F`, `0` extra scale bytes):**
  - **Plane 1 `P1_4K_D4` (`rate_id = 5`, `k_step = 6`, `s_bits = 10`, `S = 1024`, `sigma = 16.00`, `MUL_0xCB622CEC`):**
    `sha256 = 89f771da9c057f05b4fc1fd51ef0327caac5baf1d6a39e3d2789d0491471be62` (`4,096 B`, `uniq = 923`, `rms = 16.010150`, `0` NaNs).
  - **Plane 2 `P2_4K_D4` (`rate_id = 5`, `k_step = 6`, `s_bits = 10`, `S = 1024`, `delta = 3`, `sigma = 17.12`, `MUL_0xCB622CEC`):**
    `sha256 = 2ec820ec4ae21ffd6eaf35b538dfb589439a5ac2c83f9a317ebc5fdb1c9e7bb4` (`4,096 B`, `uniq = 935`, `rms = 17.120454`, `0` NaNs).
- **Rate State Schedule & Encoder Selection (`rate_s_bits = [11, 11, 10, 10, 9, 8]`):**
  - Locked Fast schedule (`R1=3.0 S=1024` + `R2=3.0 S=1024`) using the 100% SMEM-backed FP32-DP WAVA encoder (`hyb_wava_d4_fast.cu`, exact frozen `dev/v4` ABI): `23.31s` on `L00.q_proj` (`53.568 dB`, projected `5.98h` for 52L on 48-SM GB10) vs `bvt4_ultra_encoder.cu` (`32.47s`, `53.550 dB`, projected `8.33h`) — **`1.39×` faster** with strictly better `wNSE_beta` (`4.398e-6` vs `4.416e-6`) and `0.0e+00` bit-exact ABI parity.
- **Gate 0 `vernier_delta = 3` (`0x7C7F`) vs `vernier_delta = 2` (`0x7D7F`) Sanity Proof (`delta = 3` LOCKED):**
  - **Locked `N(0,1)` (`seed = 20261227`, `1024 × 2048`, `sha256 = 818129a5419cf359...`):** `delta = 3` achieves **`34.8508 dB`** (`MSE = 0.0003273`, `+2.900 dB` over `5.50 bpw` `31.9506 dB`) vs `delta = 2` **`32.4386 dB`** (`MSE = 0.0005703`) — **`+2.412 dB` advantage for `delta = 3`**! (`bvt4_ultra_encoder.cu` ref at `delta = 3`: `34.8239 dB`, `0.0e+00` rt.)
  - **Real `L00` Hessian (`mix_E`):** `L00.q_proj` `delta = 3` = **`4.398e-6` (`53.568 dB`)** vs `delta = 2` `7.364e-6` (`51.329 dB`, **`-40.3%` wNSE / `+2.239 dB`**); `L00.k_proj` `delta = 3` = **`2.739e-6` (`55.623 dB`)** vs `delta = 2` `4.558e-6` (`53.412 dB`, **`-39.9%` wNSE / `+2.211 dB`**).
- **Gate 0 Safety & Parity Summary (`PASS`):**
  - **`cuobjdump` (`sm_121a`, all 4 `.so` libraries, `95` kernels):** **`0 B` local, `0 B` stack, `0` spills, `0` SASS `STL`/`LDL`** across `bvt4_ultra_encoder.cu`, `hyb_wava_d4_fast.cu`, `bvt4_v4_600_ops.cu`, and `sm120_bvt4_ldg128_abi_v600.cu` (sequential Plane-1 decode+MMA then Plane-2 decode+MMA reuses the 8 weight fragment registers cleanly to hold `2 CTAs/SM` with zero spills).
  - **`compute-sanitizer --tool memcheck`:** **`0 errors`** across encoder (`ultra` + `smem_fast`), packer, unpacker, and live SM121a hardware Vernier MMA (`<6,10,6,10>`, `sfb = 0x7C7F`) kernels.
  - **Circular Bit-Pack Roundtrip:** **`0.0e+00`** max abs diff across single-plane and dual-plane unpackers (CUDA & independent pure-CPU NumPy oracle) for all configs.
  - **Real `L00` Packed `(N32, K64)` SM121a Blackwell MMA Dual-Plane `6.00 bpw` Inhomogeneous `row_scale` (`[0.02..2.50]` & real beta-folded `row_scale`) Parity:** `L00.q_proj` **`1.803e-06`** (`real_rs: 1.832e-06`), `L00.k_proj` **`1.795e-06`** (`real_rs: 1.827e-06`) — **PASS `< 1e-4`**.

---

## 2. Full 52-Layer Encode & Resident Bitrate Ledger

- **Coupled Per-Block `(N32, K64)` Vernier LDLQ (`scale_iters = 2`, `wava_revs = 2`, `top_k_fallback = 8`, `beta_fold = True`):** Coupled BOTH `scale_iter 0` and `scale_iter 1` with per-row `row_scale^2 * h_diag` ring weighting.
- **Wall-Clock Encode Time (`1× DGX Spark GB10`):** **`21,787.07s`** (`363.12 min` / **`6.052h`**, mean **`418.98 s/layer`**; `wall_52l_encode_s = 21,793.19s`).
- **Closure & Bit-Exactness:** Mean direct WAVA closure `94.09%` (Plane 1) / `93.60%` (Plane 2), `100.0%` circularly closed rings; **`0.0` CUDA & CPU roundtrip** verified across `L00`, `L25`, and `L51`.
- **Exact Resident Bitrate Ledger (`416` projections, `25,163,726,848` params):**
  - Trellis code payload (`6.00 bpw`): `18,872,795,136 B` (`18.87 GB`)
  - Continuous `FP16` per-row scale (`s0_only`, `sfb = 127 | (124 << 8) = 0x7C7F`, `0 B` weight microscales): `6,443,008 B` (`0.002048 bpw`)
  - **Effective Resident Bitrate:** **`6.002048 bpw`** (`18.88 GB` linear = **`72.8%`** of `8.25 bpw` MXFP8 `25.95 GB`, **`37.5%`** of `16.0 bpw` BF16 `50.33 GB`).
- **Mean 52-Layer Hessian-Weighted NSE (`wNSE_beta`, slashing `5.50 bpw` `wNSE` by `-24.5%` to `-48.3%` across 8/8 projections):**
  - `q_proj`: `4.076e-6` (`53.897 dB`, **`-48.0%`** vs `5.50 bpw`) | `k_proj`: `3.651e-6` (`54.376 dB`, **`-46.8%`**)
  - `v_proj`: `1.584e-5` (`48.003 dB`, **`-44.5%`**) | `gate_attn`: `1.861e-6` (`57.303 dB`, **`-47.8%`**)
  - `o_proj`: `3.832e-5` (`44.166 dB`, **`-24.5%`**) | `gate_mlp`: `1.351e-5` (`48.693 dB`, **`-48.2%`**)
  - `up_mlp`: `3.076e-5` (`45.120 dB`, **`-48.3%`**) | `down_mlp`: `6.002e-6` (`52.217 dB`, **`-45.7%`**)

---

## 3. Exact `202,048`-Vocab FP64 Quality Results (`BF16` Native Teacher, `FP64` KL Accumulation)

### 3A. Complete 5-Point Dense Vernier Rate–Distortion Ladder (`4.00 → 6.00 bpw`, Independent Third-Party Benchmarks)

- **`WikiText-2` Test (`Salesforce/wikitext:wikitext-2-raw-v1:test`):** `141` non-overlapping `2048`-tok BOS-prefixed chunks (`288,627` scored positions, `chunks_sha256 = f5bda4741ed9fb2f...`, `allow_bf16_reduced_precision_reduction = False`).
- **`OOD-15`:** `15` docs (`29,127` scored positions, full `202,048`-vocab FP64 Col A).

| Arm (`Muse-Glimmer-1.5-30B`, `HW` acts unless noted) | Eff. bpw | 52L Linear Size | `WikiText-2` PPL (`ΔPPL`) | `WikiText-2` KLD (`Top-1` / `TV95`) | `OOD-15` KLD (`Top-1` / `TV95`) |
|---|---:|---:|---:|---:|---:|
| **`BF16` Native Teacher** | `16.000` | `50.33 GB` | **`6.560333`** (`+0.0000`) | `0.000000` (`100.00%` / `0.0000`) | `0.000000` (`100.00%` / `0.0000`) |
| **`HW MXFP8 W8A8`** *(b12x baseline)* | `8.250` | `25.95 GB` | `6.581299` (`+0.0210`) | `0.007268` (`96.571%` / `0.0885`) | `0.011474` (`96.574%` / `0.1055`) |
| **`LUT-E4M3` `6.00 bpw`** *(direct-LUT, `HW`)* | `6.002` | `18.88 GB` | — | — | `0.013463` (`96.337%`) |
| **Frozen v4 `HYB-E4M3` `4.00 bpw`** *(single-plane, `HW`)* | `4.002` | `12.59 GB` | `6.681979` (`+0.1215`) | `0.026895` (`93.537%` / `0.1708`) | `0.037915` (`93.621%` / `0.1894`) |
| **Frozen v4 `HYB-E4M3` `4.50 bpw`** *(`2.5+2.0, δ=2, HW`)* | `4.502` | `14.16 GB` | `6.635443` (`+0.0751`) | `0.017896` (`94.680%` / `0.1392`) | `0.026839` (`94.771%` / `0.1555`) |
| **Frozen v4 `HYB-E4M3` `5.00 bpw`** *(`2.5+2.5, δ=2, HW`)* | `5.002` | `15.73 GB` | `6.616023` (`+0.0557`) | `0.011466` (`95.749%` / `0.1111`) | `0.017003` (`95.678%` / `0.1268`) |
| **Frozen v4 `HYB-E4M3` `5.50 bpw`** *(`3.0+2.5, δ=3, HW`)* | `5.502` | `17.31 GB` | `6.606798` (`+0.0465`) | `0.007995` (`96.420%` / `0.0925`) | `0.013241` (`96.416%` / `0.1091`) |
| **Frozen v4 `HYB-E4M3` `6.00 bpw` (`HW`, THIS RUN)** | **`6.002`** | **`18.88 GB`** | **`6.598380`** (`+0.0380`) | **`0.006569`** (`96.784%` / `0.0837`) | **`0.011005`** (`96.766%` / `0.1018`) |
| **Frozen v4 `HYB-E4M3` `5.50 bpw`** *(`A16` Weight-Only)* | `5.502` | `17.31 GB` | `6.595087` (`+0.0348`) | `0.004508` (`97.311%` / `0.0694`) | `0.007472` (`97.247%` / `0.0830`) |
| **Frozen v4 `HYB-E4M3` `6.00 bpw` (`A16`, THIS RUN)** | **`6.002`** | **`18.88 GB`** | **`6.587220`** (`+0.0269`) | **`0.003004`** (`97.812%` / `0.0564`) | **`0.005097`** (`97.693%` / `0.0692`) |

### 3B. Internal Diagnostics (`HW H128+E4M3`, `10,000`-Draw Paired Bootstrap 95% CIs)

| Arm (`Muse-Glimmer-1.5-30B`, `HW` acts) | Eff. bpw | `eval_dev_384` KLD (`24,249` pos) | `eval_dev_384` `Top-1` / `TV95` | **SEALED `eval_confirm_1152` KLD (`72,916` pos)** | `confirm_1152` 95% CI | `confirm_1152` `Top-1` / `TV95` |
|---|---:|---:|---:|---:|---|---:|
| **`HW MXFP8 W8A8`** | `8.250` | `0.007842` | `97.31%` | `0.008233` | — | `97.33%` |
| **`LUT-E4M3` `6.00 bpw`** *(direct-LUT)* | `6.002` | `0.008545` | `97.216%` | `0.008848` | — | `97.230%` / `0.1142` |
| **Meta QAD `NVFP4` `4.50 bpw`** | `4.500` | — | — | `0.041548` | — | — |
| **Frozen v4 `HYB-E4M3` `4.00 bpw`** | `4.002` | `0.027390` | `95.113%` / `0.2056` | `0.028010` | `[0.026785, 0.029326]` | `94.948%` / `0.2056` |
| **Frozen v4 `HYB-E4M3` `4.50 bpw`** | `4.502` | `0.018381` | `95.909%` / `0.1672` | `0.018661` | `[0.017771, 0.019646]` | `95.894%` / `0.1682` |
| **Frozen v4 `HYB-E4M3` `5.00 bpw`** | `5.002` | `0.012164` | `96.746%` / `0.1350` | `0.012281` | `[0.011711, 0.012918]` | `96.684%` / `0.1364` |
| **Frozen v4 `HYB-E4M3` `5.50 bpw`** | `5.502` | `0.008239` | `97.221%` / `0.1118` | `0.008761` | `[0.008342, 0.009230]` | `97.165%` / `0.1151` |
| **Frozen v4 `HYB-E4M3` `6.00 bpw` (THIS RUN)** | **`6.002`** | **`0.007133`** | **`97.431%` / `0.1026`** | **`0.007360`** | **`[0.007039, 0.007704]`** | **`97.363%` / `0.1040`** |

### 3C. Sealed `eval_confirm_1152` Breakdown (`HW H128+E4M3`, `10,000`-Draw 95% CI)

- **By Style (`3/3` improved `-14.0%` to `-17.5%` over `5.50 bpw`):**
  - `raw_text` (`384` rows, `24,576` pos): `KL = 0.005696` (`CI95 [0.005121, 0.006329]`, `Top-1 = 97.514%`, `TV95 = 0.0752`)
  - `agentic_reasoning` (`384` rows, `23,778` pos): `KL = 0.008186` (`CI95 [0.007643, 0.008742]`, `Top-1 = 97.157%`, `TV95 = 0.1138`)
  - `assistant` (`384` rows, `24,562` pos): `KL = 0.008226` (`CI95 [0.007703, 0.008759]`, `Top-1 = 97.411%`, `TV95 = 0.1179`)
- **By 8 Domains (`144` rows each, `8/8` improved over `5.50 bpw`):**
  - `code`: `0.004864` (`[0.004221, 0.005678]`, `98.063%` T1, `0.0849` TV95)
  - `math`: `0.005018` (`[0.004601, 0.005462]`, `97.786%` T1, `0.0862` TV95)
  - `structured_tools`: `0.005246` (`[0.004585, 0.006016]`, `97.982%` T1, `0.0907` TV95)
  - `science`: `0.007028` (`[0.006363, 0.007736]`, `97.602%` T1, `0.0989` TV95)
  - `grounded_chat`: `0.007381` (`[0.006548, 0.008292]`, `97.190%` T1, `0.1008` TV95)
  - `legal`: `0.009076` (`[0.008314, 0.009886]`, `96.940%` T1, `0.1158` TV95)
  - `tech_docs`: `0.009208` (`[0.008226, 0.010220]`, `96.939%` T1, `0.1183` TV95)
  - `general_prose`: `0.010896` (`[0.009540, 0.012365]`, `96.446%` T1, `0.1275` TV95)

---

## 4. Key Scientific Findings

1. **4/4 Clean Sweep Below `8.25 bpw HW MXFP8 W8A8` at `72.8%` Size & Zero QAD:**
   - Frozen `dev/v4` `HYB-E4M3` `6.00 bpw` (`6.002048 bpw`, `18.88 GB`, zero QAD) strictly beats `8.25 bpw HW MXFP8 W8A8` (`25.95 GB`, saving **`7.07 GB` / `-27.2%` linear memory**) on **every single one** of the four exact `202,048`-vocab FP64 suites:
     - **`WikiText-2` (`HW`):** `0.006569` vs `0.007268` (**`-9.62%` KLD**, `+0.213 pp` Top-1, `-5.42%` TV95)
     - **`OOD-15` (`HW`):** `0.011005` vs `0.011474` (**`-4.09%` KLD**, `+0.192 pp` Top-1, `-3.51%` TV95)
     - **`eval_dev_384` (`HW`):** `0.007133` (`CI95 [0.006636, 0.007642]`) vs `0.007842` (**`-9.04%` KLD**, entire 95% CI strictly below MXFP8, `+0.121 pp` Top-1)
     - **SEALED `eval_confirm_1152` (`HW`):** `0.007360` (`CI95 [0.007039, 0.007704]`) vs `0.008233` (**`-10.60%` KLD**, entire 95% CI strictly below MXFP8, `+0.033 pp` Top-1)
2. **Iso-Bitrate Dominance vs. Legacy `6.00 bpw` Direct-LUT (`LUT-E4M3`) & Clean `5.50 → 6.00 bpw` Scaling:**
   - At exact iso-bitrate (`6.002 bpw`, `18.88 GB`), coupled per-block `(N32, K64)` Vernier `HYB-E4M3` cuts `LUT-E4M3` KLD by **`-18.26%`** on `OOD-15` (`0.013463 → 0.011005`), **`-16.52%`** on `eval_dev_384` (`0.008545 → 0.007133`), and **`-16.82%`** on sealed `eval_confirm_1152` (`0.008848 → 0.007360`).
   - Stepping from `5.50 bpw` (`3.0+2.5`) to `6.00 bpw` (`3.0+3.0`) yields **`+2.900 dB`** on `N(0,1)` (`31.9506 → 34.8508 dB`, nearly the full `3.01 dB` theoretical half-bit gain), cuts 52-layer `wNSE_beta` by **`-24.5%` to `-48.3%`**, cuts `A16` weight-only KLD by **`-33.36%`** on `WikiText-2` (`0.004508 → 0.003004`, `97.812%` Top-1) and **`-31.79%`** on `OOD-15` (`0.007472 → 0.005097`, `97.693%` Top-1), and cuts `HW` KLD by **`-13.42%` to `-17.84%`** across all four suites.
   - Weight-only (`A16`) KLD (`0.003004` on `WikiText-2`, `0.005097` on `OOD-15`) is **`-55.6%` to `-58.7%` lower** than `8.25 bpw HW MXFP8 W8A8`, showing that over half of the remaining `6.00 bpw HW` KLD (`+0.00357` nats on `WikiText-2`, `+0.00591` nats on `OOD-15`) is the `H128+E4M3` activation floor.
3. **Preserved Standalone Checkpoints Ready for Downstream Reasoning Eval (`AIME 24+25`, `GPQA Diamond`, `MATH-500`):**
   - **Standalone Packed HF VLM (`Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-6.00bpw`):** `8` shards, `26.17 GiB`, `416` BVT projections + `1,020` bit-exact BF16 tensors (including `806` `vision_tower` + `3` `multi_modal_projector` = `809` multimodal tensors, `embed_tokens`, `lm_head`, layernorms), full `bvt_manifest.json` per `BVT_V4_ABI.md`, `18/18` `SHA256SUMS.txt` OK, `roundtrip = 0.0`, `HYGIENE_PASS`.
   - **Drop-In Streaming BF16-Emulated VLM (`Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-6.00bpw-bf16eval`):** `13` shards, `55.46 GiB`, `416` unpacked + `1,020` preserved BF16 tensors, `HYGIENE_PASS`.
