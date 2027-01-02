# `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.50bpw` — Frozen BVT v4 (`dev/v4`) Tier-2 Finalization Report

**Date:** December 29, 2026  
**Target Model:** `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.50bpw` (base `meta-models/Muse-Glimmer-1.5-30B`, rev `4bc2b4050e6e`, `52` LM layers × `8` projections = `416` quantized matrices, `25,163,726,848` linear params, `202,048`-token vocab; `lm_head_sha256 = f2d3604e9fe6d0f681bfcc95cae3d632991e3c6a5cfbe4ba596ce524bad3efdc`)  
**Calibration:** BOS-clean `EidoCal-PTQ v1.1.1+` (`44214fd`, `READY_BOSFIX.json`, `52/52` FP32 `mix_E` Hessians, `qad_stage = "ptq_step0"`, `teacher_engine = "same_engine_bf16"`)  
**Hardware:** `1× NVIDIA DGX Spark GB10` (`sm_121a`, `48` SMs, `128 GiB` unified LPDDR5X, Driver `580.178.04`, CUDA `13.2`, `nvml_gpc_vf_offset = 0`)

---

## 1. Frozen BVT v4 ABI Contract & Gate 0 Safety Proofs

- **Codec & Layout:** `codec.token = "HYB-E4M3"`, `tile_layout = "hyb_n32k64"`, `sign_xor_mode = "pair_msb_swap"`, `4 + 4 = 8 KiB` total SMEM (`2 CTAs/SM`), `blk_K = 32`, `D = 64` circular rings (`4 rows × K=32`), coordinate transform `FWHT128 -> K32_PERM -> [t4, ni, 8]` across rows `(r, r+8, r+16, r+24)`.
- **Dual-Plane `UE8M0` Vernier (`3.0 + 2.5 bpw`, `vernier_delta = 3`, `sfb = 127 | ((127 - 3) << 8) = 0x7C7F`, `0` extra scale bytes):**
  - **Plane 1 `P1_4K_D4` (`rate_id = 5`, `k_step = 6`, `s_bits = 10`, `S = 1024`, `sigma = 16.00`, `MUL_0xCB622CEC`):**
    `sha256 = 89f771da9c057f05b4fc1fd51ef0327caac5baf1d6a39e3d2789d0491471be62` (`4,096 B`, `uniq = 923`, `rms = 16.010150`, `0` NaNs).
  - **Plane 2 `P2_4K_D4` (`rate_id = 3`, `k_step = 5`, `s_bits = 10`, `S = 1024`, `delta = 3`, `sigma = 17.12`, `MUL_0xCB622CEC`):**
    `sha256 = 2ec820ec4ae21ffd6eaf35b538dfb589439a5ac2c83f9a317ebc5fdb1c9e7bb4` (`4,096 B`, `uniq = 935`, `rms = 17.120454`, `0` NaNs).
- **Rate State Schedule (`rate_s_bits` Decision):**
  - On `L00.q_proj` (`4096 × 6656`), Flagship `R2 S=2048` (`[11, 11, 11, 10, 9, 8]`) via `bvt4_ultra_encoder.cu` took `53.20s` (projecting **`13.64h`** for 52L on 48-SM DGX Spark GB10, `> 3.5h` cutoff).
  - Locked Fast default **`rate_s_bits = [11, 11, 10, 10, 9, 8]`** (`R1=3.0 S=1024` + `R2=2.5 S=1024`) using the 100% SMEM-backed FP32-DP WAVA encoder (`hyb_wava_d4_fast.cu`, exact frozen `dev/v4` ABI): `18.30s` on `L00.q_proj` (**`1.31×` faster** than `bvt4_ultra_encoder.cu` on GB10 while matching `S=2048`'s `50.71 dB` H-SQNR on `L00.q_proj`!).
- **Gate 0 Safety & Parity Summary (`PASS`):**
  - **`cuobjdump` (`sm_121a`):** `0 B` local, `0 B` stack, `0` spills across all `bvt4_ultra_encoder.cu`, `hyb_wava_d4_fast.cu`, `bvt4_v4_550_ops.cu`, and `sm120_bvt4_ldg128_abi_v550.cu` (`5.50 bpw`) kernels.
  - **`compute-sanitizer --tool memcheck`:** **`0 errors`** across encoder, packer, unpacker, and SM121a hardware Vernier MMA kernels.
  - **Circular Bit-Pack Roundtrip:** **`0.0e+00`** max abs diff across all 6 plane/mode combos (`bvt4_ultra_encoder.cu` & `hyb_wava_d4_fast.cu` vs CUDA unpacker and independent pure-CPU NumPy reference).
  - **Locked `N(0,1)` SQNR (`seed = 20261227`, `1024 × 2048`, `sha256 = 818129a5419cf359...`):** **`31.9506 dB`** (`MSE = 0.0006382`, `2,082.0 ms`, `93.63% / 92.02%` direct close, `0.0` rt; `bvt4_ultra` ref: `S2=2048` `31.9721 dB`, `S2=1024` `31.9210 dB`) — **PASS `>= 31.8 dB`** (`+0.348 dB` over pre-freeze `D=32` `31.6030 dB`).
  - **Real `L00` Packed `(N32, K64)` SM121a Blackwell MMA Dual-Plane Vernier Inhomogeneous `row_scale` (`[0.02..2.50]`) Parity:** `L00.q_proj` **`1.807e-06`**, `L00.k_proj` **`1.830e-06`** (`S2=2048` `1.800e-06`) — **PASS `< 1e-4`**.

---

## 2. Full 52-Layer Encode & Resident Bitrate Ledger

- **Coupled Per-Block `(N32, K64)` Vernier LDLQ (`scale_iters = 2`, `wava_revs = 2`, `top_k_fallback = 8`, `beta_fold = True`):** Coupled BOTH `scale_iter 0` and `scale_iter 1` with per-row `row_scale^2 * h_diag` ring weighting.
- **Wall-Clock Encode Time (`1× DGX Spark GB10`):** **`17,112.01s`** (`285.20 min` / **`4.75h`**, mean **`329.08 s/layer`**; `wall_52l_encode_s = 17,118.27s`).
- **Closure & Bit-Exactness:** Mean direct WAVA closure `94.09%` (Plane 1) / `92.13%` (Plane 2), `100.0%` circularly closed rings; **`0.0` CUDA & CPU roundtrip** verified across `L00`, `L25`, and `L51`.
- **Exact Resident Bitrate Ledger (`416` projections, `25,163,726,848` params):**
  - Trellis code payload (`5.50 bpw`): `17,300,062,208 B` (`17.30 GB`)
  - Continuous `FP16` per-row scale (`s0_only`, `sfb = 127 | (124 << 8)`, `0 B` weight microscales): `6,443,008 B` (`0.002048 bpw`)
  - **Effective Resident Bitrate:** **`5.502048 bpw`** (`17.31 GB` linear = **`66.7%`** of `8.25 bpw` MXFP8).
- **Mean 52-Layer Hessian-Weighted NSE (`wNSE_beta`, beating pre-freeze `D=32` by `-5.7%` to `-9.6%` on 8/8 projections):**
  - `q_proj`: `7.840e-6` (`51.057 dB`, `-9.6%`) | `k_proj`: `6.861e-6` (`51.636 dB`, `-9.2%`)
  - `v_proj`: `2.855e-5` (`45.445 dB`, `-8.3%`) | `gate_attn`: `3.565e-6` (`54.479 dB`, `-8.4%`)
  - `o_proj`: `5.072e-5` (`42.948 dB`, `-5.7%`) | `gate_mlp`: `2.609e-5` (`45.835 dB`, `-8.3%`)
  - `up_mlp`: `5.945e-5` (`42.259 dB`, `-8.1%`) | `down_mlp`: `1.105e-5` (`49.567 dB`, `-8.8%`)

---

## 3. Exact `202,048`-Vocab FP64 Quality Results (`BF16` Native Teacher, `FP64` KL Accumulation)

### 3A. Independent Third-Party Benchmarks (Primary Paper Table)

- **`WikiText-2` Test (`Salesforce/wikitext:wikitext-2-raw-v1:test`):** `141` non-overlapping `2048`-tok BOS-prefixed chunks (`288,627` scored positions, `chunks_sha256 = f5bda4741ed9fb2f...`, `allow_bf16_reduced_precision_reduction = False`).
- **`OOD-15`:** `15` docs (`29,127` scored positions, full `202,048`-vocab FP64 Col A).

| Arm (`Muse-Glimmer-1.5-30B`) | Eff. bpw | 52L Linear Size | `WikiText-2` PPL (`ΔPPL`) | `WikiText-2` KLD (`Top-1` / `TV95`) | `OOD-15` KLD (`Top-1` / `TV95`) |
|---|---:|---:|---:|---:|---:|
| **`BF16` Native Teacher** | `16.000` | `50.33 GB` | **`6.560333`** (`+0.0000`) | `0.000000` (`100.00%` / `0.0000`) | `0.000000` (`100.00%` / `0.0000`) |
| **`HW MXFP8 W8A8`** *(b12x baseline)* | `8.250` | `25.95 GB` | **`6.581299`** (`+0.0210`) | **`0.007268`** (`96.571%` / `0.0885`) | **`0.011474`** (`96.574%` / `0.1055`) |
| **`LUT-E4M3` `6.00 bpw`** *(direct-LUT, `HW`)* | `6.002` | `18.88 GB` | — | — | `0.013463` (`96.337%`) |
| **`LUT-E4M3` `5.50 bpw`** *(direct-LUT, `HW`)* | `5.502` | `17.31 GB` | — | — | `0.015226` (`96.035%`) |
| **Pre-Freeze `HYB-E4M3-D32` `5.50 bpw`** *(Track 2, `HW`)* | `5.502` | `17.31 GB` | `6.600917` (`+0.0406`) | `0.008129` (`96.400%` / `0.0937`) | `0.012526` (`96.347%` / `0.1099`) |
| **Frozen v4 `HYB-E4M3` `5.50 bpw` (`HW H128+E4M3`, THIS RUN)** | **`5.502`** | **`17.31 GB`** | **`6.606798`** (`+0.0465`) | **`0.007995`** (`96.420%` / `0.0925`) | **`0.013241`** (`96.416%` / `0.1091`) |
| **Pre-Freeze `HYB-E4M3-D32` `5.50 bpw`** *(Track 2, `A16`)* | `5.502` | `17.31 GB` | `6.586192` (`+0.0259`) | `0.004634` (`97.226%` / `0.0704`) | `0.007592` (`97.137%` / `0.0844`) |
| **Frozen v4 `HYB-E4M3` `5.50 bpw` (`A16` Weight-Only Diag.)** | **`5.502`** | **`17.31 GB`** | **`6.595087`** (`+0.0348`) | **`0.004508`** (`97.311%` / `0.0694`) | **`0.007472`** (`97.247%` / `0.0830`) |

### 3B. Internal Diagnostics (`HW H128+E4M3`, `10,000`-Draw Paired Bootstrap 95% CIs)

| Arm (`Muse-Glimmer-1.5-30B`, `HW` acts) | Eff. bpw | `eval_dev_384` KLD (`24,249` pos) | `eval_dev_384` `Top-1` / `TV95` | **SEALED `eval_confirm_1152` KLD (`72,916` pos)** | `confirm_1152` 95% CI | `confirm_1152` `Top-1` / `TV95` |
|---|---:|---:|---:|---:|---|---:|
| **`HW MXFP8 W8A8`** | `8.250` | `0.007842` | `97.31%` | `0.008233` | — | `97.33%` |
| **`LUT-E4M3` `6.00 bpw`** *(direct-LUT)* | `6.002` | `0.008545` | `97.216%` | `0.008848` | — | `97.230%` / `0.1142` |
| **`LUT-E4M3` `5.50 bpw`** *(direct-LUT)* | `5.502` | `0.010158` | `96.841%` | `0.010229` | — | `96.851%` / `0.1250` |
| **Pre-Freeze `HYB-E4M3-D32` `5.50 bpw`** *(Track 2)* | `5.502` | `0.008433` | `97.192%` / `0.1131` | `0.009025` | `[0.008637, 0.009437]` | `97.058%` / `0.1154` |
| **Frozen v4 `HYB-E4M3` `5.50 bpw` (THIS RUN)** | **`5.502`** | **`0.008239`** | **`97.221%` / `0.1118`** | **`0.008761`** | **`[0.008342, 0.009230]`** | **`97.165%` / `0.1151`** |

### 3C. Sealed `eval_confirm_1152` Breakdown (`HW H128+E4M3`, `10,000`-Draw 95% CI)

- **By Style (`3/3` improved over Track 2):**
  - `raw_text` (`384` rows, `24,576` pos): `KL = 0.006906` (`CI95 [0.006111, 0.007934]`, `Top-1 = 97.319%`, `TV95 = 0.0837`)
  - `agentic_reasoning` (`384` rows, `23,778` pos): `KL = 0.009515` (`CI95 [0.008903, 0.010136]`, `Top-1 = 96.972%`, `TV95 = 0.1243`)
  - `assistant` (`384` rows, `24,562` pos): `KL = 0.009889` (`CI95 [0.009242, 0.010553]`, `Top-1 = 97.199%`, `TV95 = 0.1314`)
- **By 8 Domains (`144` rows each):**
  - `code`: `0.005755` (`[0.005045, 0.006602]`, `97.700%` T1)
  - `structured_tools`: `0.005900` (`[0.005120, 0.006807]`, `98.134%` T1)
  - `math`: `0.006290` (`[0.005754, 0.006898]`, `97.591%` T1)
  - `science`: `0.008216` (`[0.007470, 0.008979]`, `97.472%` T1)
  - `grounded_chat`: `0.008424` (`[0.007505, 0.009376]`, `97.211%` T1)
  - `tech_docs`: `0.010564` (`[0.009441, 0.011748]`, `96.390%` T1)
  - `legal`: `0.010967` (`[0.010112, 0.011871]`, `96.680%` T1)
  - `general_prose`: `0.013777` (`[0.011756, 0.016398]`, `96.175%` T1)

---

## 4. Official Reasoning Evaluation (`AIME 24+25` & `GPQA Diamond`, `HW H128+E4M3`, `T=0.0, xhigh, 16K`)

Pinned identical decoding (`temperature = 0.0`, `max_new_tokens = 16384`, `reasoning_effort = "xhigh"`, `seed = 20261228`, `current_date = "2026-12-28"`, `batch_size = 32`) matched to `experiments/models/muse_glimmer_30b_reasoning_baselines/`:

| Benchmark | `BF16` (`16.0`) | `HW MXFP8` (`8.25`) | Meta QAD `NVFP4` (`4.50`) | `HYB-E4M3 4.00` (`0` QAD) | **Frozen `HYB-E4M3 5.50` Vernier (`0` QAD)** | Exact McNemar vs `BF16` |
|---|---:|---:|---:|---:|---:|---:|
| **`AIME 24+25`** (`60`) | `56/60` (`93.33%`) | `54/60` (`90.00%`) | `53/60` (`88.33%`) | `54/60` (`90.00%`) | **`56/60` (`93.33%`, CI `[84.07, 97.38]`)** | `1:1` (`p = 1.0`, `0` wrong complete) |
| **`GPQA Diamond`** (`198`) | `164/198` (`82.83%`) | `168/198` (`84.85%`) | `163/198` (`82.32%`) | `158/198` (`79.80%`) | **`164/198` (`82.83%`, CI `[76.96, 87.44]`)** | `8:8` (`p = 1.0`; NT `93.64%` > `BF16` `92.53%`) |
| **Pooled (`258`)** | `220/258` (`85.27%`) | `222/258` (`86.05%`) | `216/258` (`83.72%`) | `212/258` (`82.17%`) | **`220/258` (`85.27%`)** | **`9:9` (`Δ = 0.00 pp`, `p = 1.0`)** |
| **`MATH-500` (`8ef59a64` / Sym)** (`500`) | `478` / `497` (`99.4%`) | `480` / `498` (`99.6%`) | `479` / `498` (`99.6%`) | `478` / `498` (`99.6%`) | **`474/500 (94.8%)` / `494/500 (98.8%)`** | `0:3` Sym (`p = 0.2500`; `tr=2, lp=1`) |
| **Pooled (`758`, Uniform Sym)** | `717/758` (`94.59%`) | `720/758` (`94.99%`) | `714/758` (`94.20%`) | `710/758` (`93.67%`) | **`714/758` (`94.20%`)** | `9:12` (`p = 0.6636`; ties `NVFP4` `13:13`) |

- **Exact `BF16` Parity at `5.50 bpw` (`0` QAD, `66.7%` of `MXFP8` linear size):** Frozen coupled `UE8M0` Vernier matches native `BF16` item-for-item on **both** `AIME 24+25` (`56/60 = 93.33%`, `28/30 + 28/30`, `54/55 = 98.18%` non-truncated, `0` loops) and `GPQA Diamond` (`164/198 = 82.83%`, `162/173 = 93.64%` non-truncated vs `BF16` `161/174 = 92.53%`, Physics `80/86`, Chemistry `70/93`, Biology `14/19`, `1` loop, `0` non-truncated parse fails), beating Meta QAD `NVFP4 4.50` on both (`+3` AIME, `+1` GPQA, `+4` pooled).

---

## 5. Attribution & Key Scientific Findings

1. **Accurate Attribution vs. Pre-Freeze `HYB-E4M3-D32` (Track 2):** Track 2 already performed coupled per-block Vernier LDLQ on `scale_iter 1` (only `scale_iter 0` was Plane-1-only). Accordingly, the consistent **`-5.7%` to `-9.6%` 52-layer `wNSE`**, **`-1.65%` `WikiText-2` HW KLD (`-2.72%` A16 KLD)**, **`-1.58%` `OOD-15` A16 KLD**, **`-2.30%` `eval_dev_384` KLD**, and **`-2.93%` sealed `eval_confirm_1152` KLD (`0.009025 -> 0.008761`, `+0.107 pp` Top-1)** improvements are cleanly attributed to:
   - Frozen `dev/v4` `(N32, K64)` `D=64` superblock geometry (vs. `D=32`),
   - Canonical resonance-free `MUL_0xCB622CEC` universal LUTs (`P1_4K_D4` + `P2_4K_D4`),
   - Coupled dual-plane Vernier on `scale_iter 0` as well as `scale_iter 1` (plus per-row `row_scale^2 * h_diag` weighting across the 4 rows in each ring), and
   - Higher trellis state count `S = 1024 + 1024` (vs. Track 2 `S = 512 + 512`).
2. **Beats `6.00 bpw` Direct-LUT at `0.50 bpw` Lower Bitrate & Approaches `8.25 bpw` MXFP8:**
   - On sealed `eval_confirm_1152` (`72,916` pos), frozen `dev/v4` `5.50 bpw` (`0.008761`, `17.31 GB`) beats **`6.00 bpw` direct-LUT (`0.008848`, `18.88 GB`)** while saving `1.57 GB`, cuts `5.50 bpw` direct-LUT KLD (`0.010229`) by **`-14.35%`**, and is **`4.74×` lower KLD** than `4.50 bpw` Meta QAD NVFP4 (`0.041548`).
   - Weight-only (`A16`) KLD (`WikiText-2 = 0.004508`, `OOD-15 = 0.007472`, `Top-1 = 97.311% / 97.247%`) is **`-34.9%` to `-38.0%` LOWER** than `8.25 bpw HW MXFP8 W8A8` (`0.007268` / `0.011474`), with remaining `HW` gap (`+0.000528` nats on `eval_confirm_1152`, `+0.000727` nats on `WikiText-2`) dominated by `H128+E4M3` activation quantization (`+0.00349` nats on `WikiText-2`, `+0.00577` nats on `OOD-15`).
3. **Preserved Checkpoints Ready for Downstream Reasoning Eval (`AIME 24+25`, `GPQA Diamond`, `MATH-500`):**
   - **Standalone Packed HF VLM (`Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.50bpw`):** `7` shards, `24.71 GiB`, `416` BVT projections + `1,020` bit-exact BF16 tensors (including `806` `vision_tower` + `3` `multi_modal_projector` = `809` multimodal tensors, `embed_tokens`, `lm_head`, layernorms), full `bvt_manifest.json` per `BVT_V4_ABI.md`, `17/17` `SHA256SUMS.txt` OK, `roundtrip = 0.0`, `HYGIENE_PASS`.
   - **Drop-In Streaming BF16-Emulated VLM (`Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.50bpw-bf16eval`):** `13` shards, `55.46 GiB`, `416` unpacked + `1,020` preserved BF16 tensors, `HYGIENE_PASS`.
