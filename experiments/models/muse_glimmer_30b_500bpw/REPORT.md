# `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.00bpw` — Frozen BVT v4 (`dev/v4`) Tier-2 Finalization Report

**Date:** December 29, 2026  
**Target Model:** `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.00bpw` (base `meta-models/Muse-Glimmer-1.5-30B`, rev `4bc2b4050e6e`, `52` LM layers × `8` projections = `416` quantized matrices, `25,163,726,848` linear params, `202,048`-token vocab; `lm_head_sha256 = f2d3604e9fe6d0f681bfcc95cae3d632991e3c6a5cfbe4ba596ce524bad3efdc`)  
**Calibration:** BOS-clean `EidoCal-PTQ v1.1.1+` (`44214fd`, `READY_BOSFIX.json`, `52/52` FP32 `mix_E` Hessians, `qad_stage = "ptq_step0"`, `teacher_engine = "same_engine_bf16"`)  
**Hardware:** `1× NVIDIA DGX Spark GB10` (`sm_121a`, `48` SMs, `128 GiB` unified LPDDR5X, Driver `580.178.04`, CUDA `13.2`, `nvml_gpc_vf_offset = 0`)

---

## 1. Frozen BVT v4 ABI Contract, `vernier_delta` Proof & Gate 0 Safety Proofs

- **Codec & Layout:** `codec.token = "HYB-E4M3"`, `tile_layout = "hyb_n32k64"`, `sign_xor_mode = "pair_msb_swap"`, `4 + 4 = 8 KiB` total SMEM (`2 CTAs/SM`), `blk_K = 32`, `D = 64` circular rings (`4 rows × K=32`), coordinate transform `FWHT128 -> K32_PERM -> [t4, ni, 8]` across rows `(r, r+8, r+16, r+24)`.
- **Dual-Plane `UE8M0` Vernier (`2.5 + 2.5 bpw`, `vernier_delta = 2`, `sfb = 127 | ((127 - 2) << 8) = 0x7D7F`, `0` extra scale bytes):**
  - **Plane 1 `P1_4K_D4` (`rate_id = 3`, `k_step = 5`, `s_bits = 10`, `S = 1024`, `sigma = 16.00`, `MUL_0xCB622CEC`):**
    `sha256 = 89f771da9c057f05b4fc1fd51ef0327caac5baf1d6a39e3d2789d0491471be62` (`4,096 B`, `uniq = 923`, `rms = 16.010150`, `0` NaNs).
  - **Plane 2 `P2_4K_D4` (`rate_id = 3`, `k_step = 5`, `s_bits = 10`, `S = 1024`, `delta = 2`, `sigma = 17.12`, `MUL_0xCB622CEC`):**
    `sha256 = 2ec820ec4ae21ffd6eaf35b538dfb589439a5ac2c83f9a317ebc5fdb1c9e7bb4` (`4,096 B`, `uniq = 935`, `rms = 17.120454`, `0` NaNs).
- **Decisive `vernier_delta` Proof (`2` [`4×`] vs `3` [`8×`], valid ABI header/manifest integer per `BVT_V4_ABI.md`):**
  - Because `R1 = 2.5 bpw` has Plane-1 residual RMS `~0.193 × 16.0 = 3.09`, `vernier_delta = 2` (`4×`, `sfb_p2 = 125`) scales the residual to `~12.4` inside `P2`'s `sigma = 17.12` dynamic range, whereas `vernier_delta = 3` (`8×`, optimal for `R1 = 3.0 bpw` at `5.50 bpw`) over-scales it to `~24.7`.
  - **Locked `N(0,1)` (`seed = 20261227`, `1024 × 2048`, `sha256 = 818129a5419cf359...`):**
    - `vernier_delta = 2` (`hyb_wava_d4_fast.cu`, `S = 1024+1024`): **`28.3287 dB`** (`MSE = 0.0014694`, `1,543.5 ms`, `92.30% / 86.08%` direct close, `0.0` rt; `bvt4_ultra` ref: `S=1024+1024` `28.2905 dB`, `S=2048+1024` `28.3199 dB`, `S=2048+2048` `28.3434 dB`).
    - `vernier_delta = 3` (`hyb_wava_d4_fast.cu`, `S = 1024+1024`): `27.4961 dB` (`MSE = 0.0017799`; `bvt4_ultra` ref: `27.4677 / 27.5914 / 27.6862 dB`).
    - **Winner:** **`vernier_delta = 2`** by **`+0.8326 dB`** (`-17.4%` MSE) on `N(0,1)`!
  - **Real `Muse-Glimmer-1.5-30B` `L00` BOS-Clean Hessian `wNSE_beta` (`4/4` wins for `vernier_delta = 2`, `-25.1%` lower mean wNSE):**
    - `L00.q_proj`: `delta=2` **`1.9132e-5` (`47.182 dB`)** vs `delta=3` `2.4355e-5` (`46.134 dB`, **`-21.4%`**)
    - `L00.k_proj`: `delta=2` **`1.1803e-5` (`49.280 dB`)** vs `delta=3` `1.5294e-5` (`48.155 dB`, **`-22.8%`**)
    - `L00.v_proj`: `delta=2` **`7.0416e-5` (`41.523 dB`)** vs `delta=3` `8.9221e-5` (`40.495 dB`, **`-21.1%`**)
    - `L00.o_proj`: `delta=2` **`3.7071e-5` (`44.310 dB`)** vs `delta=3` `5.5827e-5` (`42.532 dB`, **`-33.6%`**)
    - **Locked:** **`vernier_delta = 2`** (`sfb_packed = 32127 = 0x7D7F`).
- **Rate State Schedule (`rate_s_bits` Decision at Locked `vernier_delta = 2`):**
  - On `L00.q_proj` (`4096 × 6656`), `bvt4_ultra_encoder.cu` `S=2048+2048` took `41.62s` (projecting **`10.67h`**) and `S=2048+1024` took `28.91s` (projecting **`7.41h`**) — both far above the `3.5h` GB10 Spark cutoff.
  - Locked Fast default **`rate_s_bits = [11, 11, 10, 10, 9, 8]`** (`R1=2.5 S=1024` + `R2=2.5 S=1024`) via `hyb_wava_d4_fast.cu`: `14.71s` on `L00.q_proj` (projecting **`3.77h`**), achieving **`47.182 dB`** H-SQNR (beating `bvt4_ultra` `S=1024+1024` `47.147 dB` and `S=2048+1024` `47.170 dB`, and within `0.017 dB` of `S=2048+2048` `47.199 dB`!).
- **Gate 0 Safety & Parity Summary (`PASS`):**
  - **`cuobjdump` (`sm_121a`):** **`0 B` local, `0 B` stack, `0` `STL/LDL` spills** across all `bvt4_ultra_encoder.cu` (`22/22`), `hyb_wava_d4_fast.cu` (`2/2`), `bvt4_v4_500_ops.cu` (`7/7`), and `coop_bm128_vernier_ldg128_kernel` (`5/5` Vernier MMA kernels in `sm120_bvt4_ldg128_abi_v500.cu`, after register-lifetime split of Plane 1 / Plane 2 weight decode).
  - **`compute-sanitizer --tool memcheck`:** **`0 errors`** across encoder, packer, unpacker, and SM121a hardware Vernier MMA kernels (`delta in {2, 3}`, `(sb1, sb2) in {(10,10), (11,10), (11,11)}`).
  - **Circular Bit-Pack Roundtrip:** **`0.0e+00`** max abs diff across both `P1_R250` and `P2_R250` planes (CUDA unpacker vs independent pure-CPU NumPy oracle).
  - **Real `L00` Packed `(N32, K64)` SM121a Blackwell MMA Dual-Plane Vernier Inhomogeneous `row_scale` (`[0.02..2.50]`) Parity:**
    - `L00.q_proj` (`delta=2`, `S=1024+1024`): **`1.520e-06`** (real `L00` `row_scale`: **`1.536e-06`**) — **PASS `< 1e-4`**.
    - `L00.k_proj` (`delta=2`, `S=1024+1024`): **`1.530e-06`** (real `L00` `row_scale`: **`1.566e-06`**) — **PASS `< 1e-4`**.
    - `L00.k_proj` (`delta=2`, `S=2048+2048`): **`1.537e-06`** — **PASS `< 1e-4`**.
    - Worst across all tested cases (incl. `delta=3`): **`1.626e-06`** — **PASS `< 1e-4`**.

---

## 2. Full 52-Layer Encode & Resident Bitrate Ledger

- **Coupled Per-Block `(N32, K64)` Vernier LDLQ (`scale_iters = 2`, `wava_revs = 2`, `top_k_fallback = 8`, `beta_fold = True`):** Coupled BOTH `scale_iter 0` and `scale_iter 1` with per-row `row_scale^2 * h_diag` ring weighting.
- **Wall-Clock Encode Time (`1× DGX Spark GB10`):** **`13,938.32s`** (`232.31 min` / **`3.872h`**, mean **`268.04 s/layer`**; `wall_52l_encode_s = 13,944.79s`).
- **Closure & Bit-Exactness:** Mean direct WAVA closure `92.71%` (Plane 1) / `86.69%` (Plane 2), `100.0%` circularly closed rings; **`0.0` CUDA & pure-CPU roundtrip** verified across `L00`, `L25`, and `L51`.
- **Exact Resident Bitrate Ledger (`416` projections, `25,163,726,848` params):**
  - Trellis code payload (`5.00 bpw`): `15,727,329,280 B` (`15.73 GB`)
  - Continuous `FP16` per-row scale (`s0_only`, `sfb = 127 | (125 << 8)`, `0 B` weight microscales): `6,443,008 B` (`0.002048 bpw`)
  - **Effective Resident Bitrate:** **`5.002048 bpw`** (`15.73 GB` linear = **`60.63%`** of `8.25 bpw` MXFP8, **`31.26%`** of `16.0 bpw` BF16).
- **Mean 52-Layer Hessian-Weighted NSE (`wNSE_beta`, unweighted mean `4.861e-5` = `-16.2%` below legacy `5.00 bpw LUT-E4M3` `5.8e-5`):**
  - `q_proj`: `1.758e-5` (`47.550 dB`) | `k_proj`: `1.493e-5` (`48.259 dB`)
  - `v_proj`: `6.001e-5` (`42.218 dB`) | `gate_attn`: `7.991e-6` (`50.974 dB`)
  - `o_proj`: `7.010e-5` (`41.543 dB`) | `gate_mlp`: `5.905e-5` (`42.288 dB`)
  - `up_mlp`: `1.351e-4` (`38.693 dB`) | `down_mlp`: `2.413e-5` (`46.175 dB`)

---

## 3. Exact `202,048`-Vocab FP64 Quality Results (`BF16` Native Teacher, `FP64` KL Accumulation)

### 3A. Independent Third-Party Benchmarks — Complete `4.00 -> 5.00 -> 5.50 bpw` Dense Vernier Pareto Curve

- **`WikiText-2` Test (`Salesforce/wikitext:wikitext-2-raw-v1:test`):** `141` non-overlapping `2048`-tok BOS-prefixed chunks (`288,627` scored positions, `chunks_sha256 = f5bda4741ed9fb2f...`, `allow_bf16_reduced_precision_reduction = False`).
- **`OOD-15`:** `15` docs (`29,127` scored positions, full `202,048`-vocab FP64 Col A).

| Arm (`Muse-Glimmer-1.5-30B`) | Eff. bpw | 52L Linear Size | `WikiText-2` PPL (`ΔPPL`) | `WikiText-2` KLD (`Top-1` / `TV95`) | `OOD-15` KLD (`Top-1` / `TV95`) |
|---|---:|---:|---:|---:|---:|
| **`BF16` Native Teacher** | `16.000` | `50.33 GB` | **`6.560333`** (`+0.0000`) | `0.000000` (`100.00%` / `0.0000`) | `0.000000` (`100.00%` / `0.0000`) |
| **`HW MXFP8 W8A8`** *(b12x baseline)* | `8.250` | `25.95 GB` | **`6.581299`** (`+0.0210`) | **`0.007268`** (`96.571%` / `0.0885`) | **`0.011474`** (`96.574%` / `0.1055`) |
| **Frozen v4 `HYB-E4M3` `5.50 bpw` (`HW`)** *(0 QAD)* | `5.502` | `17.31 GB` | `6.606798` (`+0.0465`) | `0.007995` (`96.420%` / `0.0925`) | `0.013241` (`96.416%` / `0.1091`) |
| **Frozen v4 `HYB-E4M3` `5.00 bpw` (`HW H128+E4M3`, THIS RUN)** | **`5.002`** | **`15.73 GB`** | **`6.616023`** (`+0.0557`) | **`0.011466`** (`95.749%` / `0.1111`) | **`0.017003`** (`95.678%` / `0.1268`) |
| **Legacy `LUT-E4M3` `5.00 bpw`** *(direct-LUT, `HW`)* | `5.002` | `15.73 GB` | — | — | `0.017959` (`95.55%`) |
| **Meta QAD `NVFP4` `4.50 bpw`** *(QAD-trained)* | `4.500` | `14.15 GB` | `6.772199` (`+0.2119`) | `0.050552` (`91.298%`) | `0.065270` (`91.32%`) |
| **Frozen v4 `HYB-E4M3` `4.00 bpw` (`HW`)** *(0 QAD)* | `4.002` | `12.59 GB` | `6.681979` (`+0.1215`) | `0.026895` (`93.537%` / `0.1708`) | `0.037915` (`93.621%` / `0.1894`) |
| **Frozen v4 `HYB-E4M3` `5.00 bpw` (`A16` Weight-Only Diag.)** | **`5.002`** | **`15.73 GB`** | **`6.600552`** (`+0.0402`) | **`0.008010`** (`96.393%` / `0.0928`) | **`0.011855`** (`96.388%` / `0.1043`) |

### 3B. Internal Diagnostics (`HW H128+E4M3`, `10,000`-Draw Paired Bootstrap 95% CIs)

| Arm (`Muse-Glimmer-1.5-30B`, `HW` acts) | Eff. bpw | 52L Linear Size | `eval_dev_384` KLD (`24,249` pos) | `eval_dev_384` `Top-1` / `TV95` | **SEALED `eval_confirm_1152` KLD (`72,916` pos)** | `confirm_1152` 95% CI | `confirm_1152` `Top-1` / `TV95` |
|---|---:|---:|---:|---:|---:|---|---:|
| **`HW MXFP8 W8A8`** | `8.250` | `25.95 GB` | `0.007842` | `97.31%` | `0.008233` | — | `97.33%` |
| **Frozen v4 `HYB-E4M3` `5.50 bpw`** | `5.502` | `17.31 GB` | `0.008239` | `97.221%` / `0.1118` | `0.008761` | `[0.008342, 0.009230]` | `97.165%` / `0.1151` |
| **Frozen v4 `HYB-E4M3` `5.00 bpw` (THIS RUN)** | **`5.002`** | **`15.73 GB`** | **`0.012164`** | **`96.746%` / `0.1350`** | **`0.012281`** | **`[0.011711, 0.012918]`** | **`96.684%` / `0.1364`** |
| **Legacy `LUT-E4M3` `5.00 bpw`** *(direct-LUT)* | `5.002` | `15.73 GB` | `0.013311` | `96.58%` | `0.013954` | — | `96.364%` / `0.1448` |
| **Frozen v4 `HYB-E4M3` `4.00 bpw`** | `4.002` | `12.59 GB` | `0.027390` | `95.113%` | `0.028010` | `[0.026785, 0.029326]` | `94.948%` / `0.2056` |
| **Meta QAD `NVFP4` `4.50 bpw`** *(QAD-trained)* | `4.500` | `14.15 GB` | `0.040736` | `94.08%` | `0.041548` | — | `93.84%` |

### 3C. Sealed `eval_confirm_1152` Breakdown (`HW H128+E4M3`, `10,000`-Draw 95% CI)

- **By Style:**
  - `raw_text` (`384` rows, `24,576` pos): `KL = 0.009672` (`CI95 [0.008614, 0.010983]`, `Top-1 = 96.729%`, `TV95 = 0.0982`)
  - `agentic_reasoning` (`384` rows, `23,778` pos): `KL = 0.013312` (`CI95 [0.012436, 0.014206]`, `Top-1 = 96.728%`, `TV95 = 0.1486`)
  - `assistant` (`384` rows, `24,562` pos): `KL = 0.013894` (`CI95 [0.012939, 0.014926]`, `Top-1 = 96.596%`, `TV95 = 0.1543`)
- **By 8 Domains (`144` rows each):**
  - `code`: `0.007831` (`[0.006814, 0.008992]`, `97.782%` T1)
  - `structured_tools`: `0.008241` (`[0.007182, 0.009395]`, `97.656%` T1)
  - `math`: `0.008425` (`[0.007693, 0.009230]`, `97.298%` T1)
  - `science`: `0.011001` (`[0.010070, 0.011958]`, `96.897%` T1)
  - `grounded_chat`: `0.011842` (`[0.010514, 0.013190]`, `96.875%` T1)
  - `legal`: `0.015322` (`[0.014029, 0.016653]`, `95.888%` T1)
  - `tech_docs`: `0.015404` (`[0.013661, 0.017198]`, `95.853%` T1)
  - `general_prose`: `0.019891` (`[0.017229, 0.023256]`, `95.295%` T1)

---

## 4. Key Scientific Findings & Completed Dense Vernier Pareto Curve

1. **Optimal Integer `vernier_delta` Scales with Plane-1 Bitrate (`delta = 2` for `2.5+2.5`, `delta = 3` for `3.0+2.5`):**
   - At `2.5+2.5 bpw`, `vernier_delta = 2` (`4×`, `sfb = 0x7D7F`, `0` extra scale bytes) beats `vernier_delta = 3` (`8×`) by **`+0.833 dB` on `N(0,1)`** and **`-21.1%` to `-33.6%` (`-25.1%` mean)** Hessian `wNSE_beta` across `4/4` real `L00` projections, cleanly demonstrating the value of header-declared integer `vernier_delta` in the frozen `dev/v4` ABI.
2. **Decisive Gain Over Legacy `5.00 bpw` `LUT-E4M3` at Identical Footprint (`15.73 GB`):**
   - At exact `5.002048 bpw`, frozen `dev/v4` `HYB-E4M3` cuts sealed `eval_confirm_1152` KLD by **`-11.99%`** (`0.013954 -> 0.012281`, `+0.320 pp` Top-1, `TV95 0.1448 -> 0.1364`), `eval_dev_384` KLD by **`-8.62%`** (`0.013311 -> 0.012164`), and `OOD-15` KLD by **`-5.32%`** (`0.017959 -> 0.017003`).
3. **Complete Razor-Smooth `4.00 -> 5.00 -> 5.50 bpw` Pareto Curve Dominating Meta QAD `NVFP4` & Approaching `8.25 bpw` `MXFP8`:**
   - Moving from `4.002 -> 5.002 -> 5.502 bpw` (`12.59 -> 15.73 -> 17.31 GB`) cuts `WikiText-2` HW KLD `0.026895 -> 0.011466 (-57.4%) -> 0.007995 (-30.3%)`, `OOD-15` HW KLD `0.037915 -> 0.017003 (-55.2%) -> 0.013241 (-22.1%)`, and sealed `eval_confirm_1152` KLD `0.028010 -> 0.012281 (-56.2%) -> 0.008761 (-28.7%)`.
   - At `5.002 bpw` (`60.6%` of `MXFP8`, `0` QAD), frozen `dev/v4` `HYB-E4M3` delivers **`4.41×` lower `WikiText-2` KLD**, **`3.84×` lower `OOD-15` KLD**, and **`3.38×` lower sealed `eval_confirm_1152` KLD** than `4.50 bpw` Meta QAD `NVFP4`, while its weight-only `A16` quality (`WikiText-2 KL = 0.008010`, `OOD-15 KL = 0.011855`) already closely matches `8.25 bpw HW MXFP8 W8A8` (`0.007268` / `0.011474`).
4. **Preserved Checkpoints Ready for Optional Downstream Reasoning Eval (`AIME 24+25`, `GPQA Diamond`, `MATH-500`):**
   - **Standalone Packed HF VLM (`Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.00bpw`):** `7` shards, `23.25 GiB`, `416` BVT projections + `1,020` bit-exact BF16 tensors (including `809` multimodal tensors, `embed_tokens`, `lm_head`, layernorms), full `bvt_manifest.json` per `BVT_V4_ABI.md`, `17/17` `SHA256SUMS.txt` OK, `roundtrip = 0.0`, `HYGIENE_PASS`.
   - **Drop-In Streaming BF16-Emulated VLM (`Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.00bpw-bf16eval`):** `13` shards, `55.46 GiB`, `416` unpacked + `1,020` preserved BF16 tensors, `HYGIENE_PASS`.
