# `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.50bpw` — Frozen BVT v4 (`dev/v4`) Tier-2 Finalization Report

**Date:** December 29, 2026  
**Target Model:** `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.50bpw` (base `meta-models/Muse-Glimmer-1.5-30B`, rev `4bc2b4050e6e`, `52` LM layers × `8` projections = `416` quantized matrices, `25,163,726,848` linear params, `202,048`-token vocab; `lm_head_sha256 = f2d3604e9fe6d0f681bfcc95cae3d632991e3c6a5cfbe4ba596ce524bad3efdc`)  
**Calibration:** BOS-clean `EidoCal-PTQ v1.1.1+` (`44214fd`, `READY_BOSFIX.json`, `52/52` FP32 `mix_E` Hessians, `qad_stage = "ptq_step0"`, `teacher_engine = "same_engine_bf16"`)  
**Hardware:** `1× NVIDIA DGX Spark GB10` (`sm_121a`, `48` SMs, `128 GiB` unified LPDDR5X, Driver `580.178.04`, CUDA `13.2`, `nvml_gpc_vf_offset = 0`)

---

## 1. Frozen BVT v4 ABI Contract & Gate 0 Safety / `vernier_delta` Proofs

- **Codec & Layout:** `codec.token = "HYB-E4M3"`, `tile_layout = "hyb_n32k64"`, `sign_xor_mode = "pair_msb_swap"`, `4 + 4 = 8 KiB` total SMEM (`2 CTAs/SM`), `blk_K = 32`, `D = 64` circular rings (`4 rows × K=32`), coordinate transform `FWHT128 -> K32_PERM -> [t4, ni, 8]` across rows `(r, r+8, r+16, r+24)`.
- **Dual-Plane `UE8M0` Vernier (`2.5 + 2.0 bpw`, `vernier_delta = 2`, `sfb = 127 | ((127 - 2) << 8) = 0x7D7F`, `0` extra scale bytes):**
  - **Plane 1 `P1_4K_D4` (`R250`, `rate_id = 3`, `k_step = 5`, `s_bits = 10`, `S = 1024`, `sigma = 16.00`, `MUL_0xCB622CEC`):**  
    `sha256 = 89f771da9c057f05b4fc1fd51ef0327caac5baf1d6a39e3d2789d0491471be62` (`4,096 B`, `uniq = 923`, `rms = 16.010150`, `0` NaNs).
  - **Plane 2 `P2_4K_D4` (`R200`, `rate_id = 1`, `k_step = 4`, `s_bits = 11`, `S = 2048`, `delta = 2`, `sigma = 17.12`, `MUL_0xCB622CEC`):**  
    `sha256 = 2ec820ec4ae21ffd6eaf35b538dfb589439a5ac2c83f9a317ebc5fdb1c9e7bb4` (`4,096 B`, `uniq = 935`, `rms = 17.120454`, `0` NaNs).
- **Exact Canonical Fast State Schedule (`rate_s_bits = [11, 11, 10, 10, 9, 8]`):**
  - Because `R200` (`k_step = 4`) has only `2^4 = 16` branches/state (half of `R250`'s `32`), full **`S2 = 2048` (`s_bits = 11`)** on Plane 2 has identical `S * 2^k = 32,768` work to `R250 S1 = 1024`.
  - Using the 100% SMEM-backed FP32-DP WAVA encoder (`hyb_wava_d4_fast_450.cu`, race-free 4-bit nibble-packed `64 KiB` `s_bp` + `8 KiB` `half2` LUT -> `89.3 KiB <= 99 KiB` SMEM, exact frozen `dev/v4` ABI), `L00.q_proj` (`4096 × 6656`) timed `17.96s` (projecting `4.60h` for 52L) while outperforming both `S2 = 1024` (`25.3278` vs `25.2978 dB` on `N(0,1)`, `44.178` vs `44.146 dB` on `L00.q_proj`) and `bvt4_ultra_encoder.cu` (`25.2754 dB`, `44.127 dB`, `18.83s`).
- **Gate 0 Optimal `vernier_delta` Shootout (`vernier_delta = 2` vs `vernier_delta = 3`, `spec/BVT_V4_ABI.md` Section 4):**
  - `spec/BVT_V4_ABI.md` Section 4 parameterizes dual-plane `UE8M0` Vernier with arbitrary integer `delta` (`Q = row_scale * (Q1 + 2^(-delta) * Q2)`, `sfb = 127 | ((127 - delta) << 8)`). Whereas `3.0 bpw` Plane 1 (`5.50 bpw`) leaves a `~0.136`-RMS residual matched by `delta = 3` (`2^-3 = 0.125`), `2.5 bpw` Plane 1 (`R250`) leaves a `~0.193`-RMS residual cleanly matched by **`delta = 2` (`2^-2 = 0.25`)**.
  - **`vernier_delta = 2` strictly beats `vernier_delta = 3` on `6/6` Gate 0 probes:**
    - Locked `N(0,1)` (`seed = 20261227`, `1024 × 2048`, `sha256 = 818129a5419cf359...`): **`25.3278 dB`** (`MSE = 0.0029324`) vs `25.0959 dB` (`MSE = 0.0030932`) — **`+0.2319 dB`** (`-5.20%` MSE; also `+0.2908 dB` at `S2 = 1024` and `+0.2150 dB` via `bvt4_ultra_encoder.cu`).
    - Real `L00` BOS-clean `mix_E` Hessians (`5/5` projections won, **`-11.7%`** mean `wNSE_beta`): `q_proj` `3.82e-5` (`44.178 dB`) vs `4.18e-5` (`43.786 dB`); `k_proj` `2.35e-5` (`46.281 dB`) vs `2.61e-5` (`45.832 dB`); `v_proj` `1.403e-4` (`38.529 dB`) vs `1.541e-4` (`38.122 dB`); `o_proj` `6.69e-5` (`41.744 dB`) vs `8.35e-5` (`40.781 dB`, `-19.9%`); `down_mlp` `4.06e-5` (`43.917 dB`) vs `4.47e-5` (`43.498 dB`); mean `0.0000619` vs `0.0000701`.
  - **Locked:** **`vernier_delta = 2`** (`sfb_packed = 0x7D7F = 32127`).
- **Gate 0 Safety & Parity Summary (`PASS`):**
  - **`cuobjdump` (`sm_121a`):** **`0 B` local, `0 B` stack, `0` `STL/LDL` spills** across ALL 4 compiled CUDA libraries (`bvt4_ultra_encoder.cu`, `hyb_wava_d4_fast_450.cu`, `bvt4_v4_450_ops.cu`, and `sm120_bvt4_ldg128_abi_v450.cu`).
  - **`compute-sanitizer --tool memcheck`:** **`0 errors`** across encoder, packer, unpacker, and `sm_121a` hardware Vernier MMA kernels (`delta in {2, 3}`, `S2 in {1024, 2048}`).
  - **Circular Bit-Pack Roundtrip:** **`0.0e+00`** max abs diff across all 6 plane/encoder/delta combos (CUDA unpacker & independent pure-CPU NumPy oracle).
  - **Real `L00` Packed `(N32, K64)` `sm_121a` Blackwell MMA Dual-Plane Vernier Inhomogeneous `row_scale` (`[0.02..2.50]` & real `L00` scale) Parity:** `L00.q_proj` **`1.514e-06`** (`real_rs = 1.543e-06`), `L00.k_proj` **`1.516e-06`** (`real_rs = 1.535e-06`), worst across all cases **`1.616e-06`** — **PASS `< 1e-4`**.

---

## 2. Full 52-Layer Encode & Resident Bitrate Ledger

- **Coupled Per-Block `(N32, K64)` Vernier LDLQ (`scale_iters = 2`, `wava_revs = 2`, `top_k_fallback = 8`, `beta_fold = True`):** Coupled BOTH `scale_iter 0` and `scale_iter 1` with per-row `row_scale^2 * h_diag` ring weighting.
- **Wall-Clock Encode Time (`1× DGX Spark GB10`):** **`16,859.92s`** (`281.00 min` / **`4.68h`**, mean **`324.23 s/layer`**; `wall_52l_encode_s = 16,866.45s`).
- **Closure & Bit-Exactness:** Mean direct WAVA closure `92.72%` (Plane 1) / `80.71%` (Plane 2), `100.0%` circularly closed rings; **`0.0` CUDA & pure-CPU NumPy roundtrip** verified across `L00`, `L25`, and `L51`.
- **Exact Resident Bitrate Ledger (`416` projections, `25,163,726,848` params):**
  - Trellis code payload (`4.50 bpw` = `2.5 + 2.0`): `14,154,596,352 B` (`14.15 GB`)
  - Continuous `FP16` per-row scale (`s0_only`, `sfb = 127 | (125 << 8)`, `0 B` weight microscales): `6,443,008 B` (`0.002048 bpw`)
  - **Effective Resident Bitrate:** **`4.502048 bpw`** (`14.16 GB` linear = **`54.6%`** of `8.25 bpw` MXFP8, **exact iso-bitrate vs `4.500 bpw` Meta QAD `NVFP4` [`14.15 GB`]**).
- **Mean 52-Layer Hessian-Weighted NSE (`wNSE_beta`):**
  - `q_proj`: `3.503e-5` (`44.555 dB`) | `k_proj`: `2.969e-5` (`45.274 dB`)
  - `v_proj`: `1.185e-4` (`39.262 dB`) | `gate_attn`: `1.590e-5` (`47.985 dB`)
  - `o_proj`: `1.238e-4` (`39.073 dB`) | `gate_mlp`: `1.178e-4` (`39.289 dB`)
  - `up_mlp`: `2.696e-4` (`35.693 dB`) | `down_mlp`: `4.770e-5` (`43.215 dB`)

---

## 3. Exact `202,048`-Vocab FP64 Quality Results (`BF16` Native Teacher, `FP64` KL Accumulation)

### 3A. Independent Third-Party Benchmarks (Primary Paper Table — Iso-Bitrate & Dense Vernier Pareto Curve)

- **`WikiText-2` Test (`Salesforce/wikitext:wikitext-2-raw-v1:test`):** `141` non-overlapping `2048`-tok BOS-prefixed chunks (`288,627` scored positions, `chunks_sha256 = f5bda4741ed9fb2f...`, `allow_bf16_reduced_precision_reduction = False`).
- **`OOD-15`:** `15` docs (`29,127` scored positions, full `202,048`-vocab FP64).

| Arm (`Muse-Glimmer-1.5-30B`) | Regime | Eff. bpw | 52L Linear Size | `WikiText-2` PPL (`ΔPPL`) | `WikiText-2` KLD (`Top-1` / `TV95`) | `OOD-15` KLD (`Top-1` / `TV95`) |
|---|---|---:|---:|---:|---:|---:|
| **`BF16` Native Teacher** | Reference | `16.000` | `50.33 GB` | **`6.560333`** (`+0.0000`) | `0.000000` (`100.00%` / `0.0000`) | `0.000000` (`100.00%` / `0.0000`) |
| **`HW MXFP8 W8A8`** *(FP8 baseline)* | Baseline | `8.250` | `25.95 GB` | `6.581299` (`+0.0210`) | `0.007268` (`96.571%` / `0.0885`) | `0.011474` (`96.574%` / `0.1055`) |
| **Frozen v4 `HYB-E4M3` `5.50 bpw`** (`HW`) | 0-QAD PTQ | `5.502` | `17.31 GB` | `6.606798` (`+0.0465`) | `0.007995` (`96.420%` / `0.0925`) | `0.013241` (`96.416%` / `0.1091`) |
| **Frozen v4 `HYB-E4M3` `5.00 bpw`** (`HW`) | 0-QAD PTQ | `5.002` | `15.73 GB` | `6.616023` (`+0.0557`) | `0.011466` (`95.749%` / `0.1111`) | `0.017003` (`95.678%` / `0.1268`) |
| **Meta QAD `NVFP4`** *(iso-bitrate baseline)* | **QAD-trained** | **`4.500`** | **`14.15 GB`** | `6.772199` (`+0.2119`) | `0.050552` (`91.298%`) | `0.065270` (`91.96%`) |
| **Legacy `LUT-E4M3` `4.50 bpw`** *(DP, `HW`)* | 0-QAD PTQ | `4.501` | `14.16 GB` | — | — | `0.032599` (`94.20%`) |
| **Frozen v4 `HYB-E4M3` `4.00 bpw`** (`HW`) | 0-QAD PTQ | `4.002` | `12.59 GB` | `6.681979` (`+0.1215`) | `0.026895` (`93.537%` / `0.1708`) | `0.037915` (`93.621%` / `0.1894`) |
| **Frozen v4 `HYB-E4M3` `4.50 bpw` (`HW H128+E4M3`, THIS RUN)** | **0-QAD PTQ** | **`4.502`** | **`14.16 GB`** | **`6.635443`** (`+0.0751`) | **`0.017896`** (`94.680%` / `0.1392`) | **`0.026839`** (`94.771%` / `0.1555`) |
| **Frozen v4 `HYB-E4M3` `4.50 bpw` (`A16` Weight-Only Diag.)** | **0-QAD PTQ** | **`4.502`** | **`14.16 GB`** | **`6.624611`** (`+0.0643`) | **`0.014543`** (`95.240%` / `0.1257`) | **`0.021811`** (`95.245%` / `0.1405`) |

### 3B. Internal Diagnostics (`HW H128+E4M3`, `10,000`-Draw Paired Bootstrap 95% CIs)

| Arm (`Muse-Glimmer-1.5-30B`, `HW` acts) | Regime | Eff. bpw | `eval_dev_384` KLD (`24,249` pos) | `eval_dev_384` `Top-1` / `TV95` | **SEALED `eval_confirm_1152` KLD (`72,916` pos)** | `confirm_1152` 95% CI | `confirm_1152` `Top-1` / `TV95` |
|---|---|---:|---:|---:|---:|---|---:|
| **`HW MXFP8 W8A8`** | Baseline | `8.250` | `0.007842` | `97.31%` | `0.008233` | — | `97.33%` |
| **Frozen v4 `HYB-E4M3` `5.50 bpw`** | 0-QAD PTQ | `5.502` | `0.008239` | `97.221%` / `0.1118` | `0.008761` | `[0.008342, 0.009230]` | `97.165%` / `0.1151` |
| **Frozen v4 `HYB-E4M3` `5.00 bpw`** | 0-QAD PTQ | `5.002` | `0.012164` | `96.746%` / `0.1350` | `0.012281` | `[0.011711, 0.012918]` | `96.684%` / `0.1364` |
| **Meta QAD `NVFP4`** *(iso-bitrate)* | **QAD-trained** | **`4.500`** | `0.040756` | `94.00%` | `0.041548` | — | `93.84%` |
| **Legacy `LUT-E4M3` `4.50 bpw`** *(DP)* | 0-QAD PTQ | `4.501` | `0.022509` | `95.51%` | `0.023398` | — | `95.45%` / `0.1893` |
| **Frozen v4 `HYB-E4M3` `4.00 bpw`** | 0-QAD PTQ | `4.002` | `0.027390` | `95.113%` / `0.2042` | `0.028010` | `[0.026785, 0.029326]` | `94.948%` / `0.2056` |
| **Frozen v4 `HYB-E4M3` `4.50 bpw` (THIS RUN)** | **0-QAD PTQ** | **`4.502`** | **`0.018381`** | **`95.909%` / `0.1672`** | **`0.018661`** | **`[0.017771, 0.019646]`** | **`95.894%` / `0.1682`** |

### 3C. Sealed `eval_confirm_1152` Breakdown (`HW H128+E4M3`, `10,000`-Draw 95% CI, vs Iso-Bitrate Meta QAD `NVFP4`)

- **By Style (`3/3` styles cut KLD by `-47.7%` to `-66.9%` vs iso-bitrate `4.50 bpw` Meta QAD `NVFP4`):**
  - `raw_text` (`384` rows, `24,576` pos): **`KL = 0.015041`** (`CI95 [0.013288, 0.017073]`, `Top-1 = 96.114%`, `TV95 = 0.1233`) vs `NVFP4` `0.045484` (**`-66.93%` / `3.02×` lower!**)
  - `agentic_reasoning` (`384` rows, `23,778` pos): **`KL = 0.019907`** (`CI95 [0.018585, 0.021278]`, `Top-1 = 95.710%`, `TV95 = 0.1858`) vs `NVFP4` `0.038078` (**`-47.72%`**)
  - `assistant` (`384` rows, `24,562` pos): **`KL = 0.021076`** (`CI95 [0.019657, 0.022555]`, `Top-1 = 95.851%`, `TV95 = 0.1892`) vs `NVFP4` `0.040969` (**`-48.56%`**)
- **By 8 Domains (`144` rows each — `8/8` domains cut KLD by `-49.5%` to `-60.5%` vs `NVFP4`):**
  - `code`: **`0.011920`** (`[0.010384, 0.013805]`, `96.737%` T1) vs `NVFP4` `0.026584` (`-55.16%`)
  - `structured_tools`: **`0.012911`** (`[0.011043, 0.015116]`, `96.940%` T1) vs `NVFP4` `0.032708` (`-60.53%`)
  - `math`: **`0.012921`** (`[0.011897, 0.013984]`, `96.560%` T1) vs `NVFP4` `0.025606` (`-49.54%`)
  - `science`: **`0.016475`** (`[0.015142, 0.017886]`, `96.300%` T1) vs `NVFP4` `0.033496` (`-50.81%`)
  - `grounded_chat`: **`0.016841`** (`[0.015093, 0.018626]`, `96.105%` T1) vs `NVFP4` `0.037395` (`-54.96%`)
  - `legal`: **`0.022925`** (`[0.020970, 0.024949]`, `95.388%` T1) vs `NVFP4` `0.052113` (`-56.01%`)
  - `tech_docs`: **`0.024300`** (`[0.021614, 0.027181]`, `94.975%` T1) vs `NVFP4` `0.052839` (`-54.01%`)
  - `general_prose`: **`0.030564`** (`[0.026385, 0.035633]`, `94.197%` T1) vs `NVFP4` `0.070682` (`-56.76%`)

---

## 4. Key Scientific Findings

1. **Decisive Exact Iso-Bitrate Victory Over Meta QAD `NVFP4` (`4.50 bpw`, ZERO QAD):**
   - At identical `4.50 bpw` linear memory (`14.16 GB` vs `14.15 GB`) with **zero QAD training** (`ptq_step0`), frozen `dev/v4` `HYB-E4M3` `4.50 bpw` cuts KLD by **`2.82×` (`-64.60%`) on `WikiText-2`** (`0.017896` vs `0.050552`, `ΔPPL +0.0751` vs `+0.2119`, `+3.38 pp` Top-1), **`2.43×` (`-58.88%`) on `OOD-15`** (`0.026839` vs `0.065270`, `+2.81 pp` Top-1), **`2.22×` (`-54.90%`) on `eval_dev_384`** (`0.018381` vs `0.040756`), and **`2.23×` (`-55.09%`) on sealed `eval_confirm_1152`** (`0.018661` vs `0.041548`, `+2.05 pp` Top-1, dominating `3/3` styles and `8/8` domains).
2. **Large Uniform Gain Over Legacy `4.50 bpw` `LUT-E4M3` & Clean Monotonic Pareto Scaling:**
   - At exact iso-bitrate against legacy `4.50 bpw` `LUT-E4M3` (`4.501 bpw`, mixed-rate `R400 + R500_DUAL2` DP), frozen `dev/v4` uniform `2.5 + 2.0` Coupled Vernier (`delta = 2`, `S1 = 1024`, `S2 = 2048`) cuts KLD by **`-17.67%` on `OOD-15`** (`0.026839` vs `0.032599`), **`-18.34%` on `eval_dev_384`** (`0.018381` vs `0.022509`), and **`-20.25%` on sealed `eval_confirm_1152`** (`0.018661` vs `0.023398`, `+0.44 pp` Top-1, `-11.1%` `TV95`).
   - Across the complete frozen `dev/v4` `HYB-E4M3` dense Pareto curve (`4.00 -> 4.50 -> 5.00 -> 5.50 bpw`), stepping from single-plane `4.00 bpw` to dual-plane `4.50 bpw` (`+0.50 bpw`) reduces KLD uniformly by **`-33.5%` on `WikiText-2`** (`0.026895 -> 0.017896 -> 0.011466 -> 0.007995`), **`-29.2%` on `OOD-15`** (`0.037915 -> 0.026839 -> 0.017003 -> 0.013241`), and **`-33.4%` on sealed `eval_confirm_1152`** (`0.028010 -> 0.018661 -> 0.012281 -> 0.008761`).
3. **Activation vs. Weight Error Decomposition:**
   - Weight-only (`A16`) KLD is `0.014543` (`WikiText-2`, `PPL = 6.624611`, `Top-1 = 95.240%`) and `0.021811` (`OOD-15`, `Top-1 = 95.245%`), confirming `H128+E4M3` activation quantization accounts for `+0.00335` nats (`18.7%`) on `WikiText-2` and `+0.00503` nats (`18.7%`) on `OOD-15`.
4. **Preserved Checkpoints Ready for Downstream Reasoning Eval (`AIME 24+25`, `GPQA Diamond`, `MATH-500`):**
   - **Standalone Packed HF VLM (`Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.50bpw`):** `6` shards, `21.78 GiB`, `416` BVT projections + `1,020` bit-exact BF16 tensors (`809` multimodal tensors, `embed_tokens`, `lm_head`, layernorms), full `bvt_manifest.json` per `BVT_V4_ABI.md`, `16/16` `SHA256SUMS.txt` OK, `roundtrip = 0.0`, `HYGIENE_PASS`.
   - **Drop-In Streaming BF16-Emulated VLM (`Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.50bpw-bf16eval`):** `13` shards, `55.46 GiB`, `416` unpacked + `1,020` preserved BF16 tensors, `HYGIENE_PASS`.
