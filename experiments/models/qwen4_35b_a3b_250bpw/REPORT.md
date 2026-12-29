# Qwen4-35B-A3B-BVT-HYB-E4M3-2.50bpw — Frozen BVT v4 ABI (`dev/v4`) Tier-2 Report

**Date:** December 28, 2026  
**Tier:** `tier2_paper` (`spec/receipt.schema.json` @ `e512e56`, `HYGIENE_PASS`)  
**Model:** `Qwen4-35B-A3B-BVT-HYB-E4M3-2.50bpw` (`Qwen/Qwen4-35B-A3B`, `qad_stage="ptq_step0"`, `teacher_engine="same_engine_bf16"`)  
**Hardware:** `1× NVIDIA DGX Spark GB10` (`sm_121a`, `48` SMs, `128 GiB` unified LPDDR5X, Driver `580.178.04`, CUDA `13.0`, `nvml_gpc_vf_offset=0`, `nvml_mem_vf_offset=null` [`NVML_ERROR_NOT_SUPPORTED` on unified LPDDR5X SoC], `zero_offset_verified=true`)

---

## 1. Frozen ABI, LUT & Bitrate Ledger

| Field | Locked Value |
|---|---|
| `codec.token` | **`HYB-E4M3`** |
| `tile_layout` | **`hyb_n32k64`** (`FWHT128 -> single K32_PERM -> [t4, ni, 8]` across rows `(r, r+8, r+16, r+24)`, `D=64`, `blk_K=32` Cholesky LDLQ) |
| `sign_xor_mode` | **`hash_msb_d2`** (`8 KiB` SMEM, `4,096 × u16`, `PRMT = 0`) |
| Hash constants | `HYB_HMUL = 0x61C86A4D`, `HYB_HADD = 0x85EBCA6B` |
| Canonical LUT (`P1_8K_D2`, `MUL_0xCB622CEC`, `sigma=16.00`) | **`40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49`** (`uniq=1812`, `rms=15.998380`, `0` NaNs) |
| `rate_ids` / `rate_k_step` | `[0, 1, 3, 5, 6, 7]` / `[3, 4, 5, 6, 7, 8]` (`R150..R400`) |
| `rate_s_bits` (Locked Fast PTQ Default) | **`[11, 11, 10, 10, 9, 8]`** (`S=[2048, 2048, 1024, 1024, 512, 256]`) — Flagship `[11,11,11,10,9,8]` timed `L00=410.34 s` (`3.62 h` scaled / `4.56 h` conservative `> 3.50 h` budget), so spec Fast PTQ default was cleanly locked (`L00 E2E-NSE 0.005120 vs 0.005100`) |
| PTQ settings | `scale_iters = 2`, `beta_fold = True`, `mode_halo = 0` (2-rev WAVA), `damp = 0.03`, Uncoupled `H_mid(A_q)`, `EidoCal-PTQ v1.1.1+` (`44214fd` BOS-clean `mix_B` 50/25/25) |
| Resident bitrate ledger | **`2.499997 bpw`** (`code_bpw = 2.484326`, `total_routed_bytes = 10,066,317,312 B`, `sfb = 127` [`0 B` weight microscales], `FP16` per-row scales) |
| Full 40L encode wall time | **`12,746.48 s`** (`212.44 min = 3.54 h` on `1× DGX Spark GB10`, `mean = 318.66 s/layer`, `max_circular_roundtrip_err = 0.0`) |

---

## 2. Gate 0 Safety, Hardware Parity & 4-Layer Real-Hessian Verification

- **Compiler & SASS verification (`sm_121a`):**
  - `bvt4_ultra_encoder.cu`: **`22/22` kernels `0 B` stack frame, `0 B` local memory, `0` spill stores/loads, `0` `STL/LDL`**.
  - `sm120_bvt4_ldg128_abi.cu`: **`66/66` single-plane `coop_bm128` + `gemv_splitk` kernels `0 B` stack, `0` spills, `0` `STL/LDL`**.
- **`compute-sanitizer --tool memcheck`:** **`0 errors`** across all 7 `(k_step, s_bits)` configurations covering `bvt4_ultra_encode_cuda`, `launch_bvt4_coop_prefill`, and `launch_bvt4_gemv_splitk` (`SK=1, 4`).
- **Bit-exact circular roundtrip:** **`0.0e+00`** across all 6 rates (`R150..R400`) for both Flagship and Fast schedules, and across 40L encode checkpoints (`L00, L19, L39`).
- **Inhomogeneous `row_scale` (`[0.02..2.50]`) & Real `L00` `(N32, K64)` Superblock Parity (`sm120_bvt4_ldg128_abi.cu`):**
  - Synthetic all 7 `(k_step, s_bits)` configs: **`max_gemm_rel = 7.00e-07`** (`< 1e-4`), **`max_gemv_rel = 4.21e-04`** (`< 2e-3`, `SK=1` & `SK=4`).
  - Real `L00_e0 W1 [1024×2048] R250 S=2048`: `e2e_single_k32perm_vs_What_rel_err = 7.0e-07`, `inhomog_row_scale = 4.1e-07`, `rt_err = 0.0`.
  - Real `L00_e0 W2 [2048×512] R300 S=1024`: `e2e_single_k32perm_vs_What_rel_err = 3.0e-07`, `inhomog_row_scale = 2.0e-07`, `rt_err = 0.0`.

### 4-Layer Real-Hessian Pre-Gate (`L00/02/18/36`, `15,501` held-out tokens, Uniform `W4A8`)

| Target `bpw` | Codec | `W1` H-SQNR (dB) | `W2` H-SQNR (dB) | Held-Out `E2E-NSE` | `E2E-SQNR` (dB) | Delta vs Ref |
|---:|---|---:|---:|---:|---:|---|
| `2.500` | `LUT-E4M3` (Track 1B) | `19.696` | `17.115` | `0.040395` | `13.937` | baseline |
| `2.500` | `HYB-E4M3` (`D=32`) (`S=512`, Track 1B) | `19.871` | `17.137` | `0.039349` | `14.051` | `-2.59%` |
| `2.500` | Pre-fix Resonant `HYB-E4M3` (`P1_8K_D2`) (`S=1024`) | `20.080` | `17.528` | `0.036829` | `14.338` | `-8.83%` |
| **`2.500`** | **Frozen `dev/v4` `HYB-E4M3` (`P1_8K_D2`, `[11,11,10,10,9,8]`)** | **`20.104`** | **`17.601`** | **`0.036514`** | **`14.375`** | **`-9.61%` vs `LUT-E4M3`, `-0.86%` vs pre-fix** |
| `2.450` | `LUT-E4M3` (Stage 2) | `19.366` | `16.790` | `0.042958` | `13.670` | baseline |
| `2.450` | Pre-fix Resonant `HYB-E4M3` (`P1_8K_D2`) (`S=1024`) | `19.758` | `17.184` | `0.039328` | `14.053` | `-8.45%` |
| `2.450` | `1MAD-E4M3` (`U=4096`, Stage 2) | `19.827` | `17.199` | `0.039115` | `14.077` | `-8.95%` |
| **`2.450`** | **Frozen `dev/v4` `HYB-E4M3` (`P1_8K_D2`, `[11,11,10,10,9,8]`)** | **`19.806`** | **`17.261`** | **`0.038809`** | **`14.111`** | **`-9.66%` vs `LUT-E4M3`, `-1.32%` vs pre-fix, `-0.78%` vs `1MAD-E4M3`!** |

---

## 3. Full 40-Layer Quality Results (Exact `248,320`-Vocab FP64 vs Frozen BF16 Teacher)

All evaluations ran under Uniform `W4A8` activations (`FWHT128 -> single K32_PERM -> k32 UE8M0 MXFP8` on `W1` & `W2`), `no_mtp_verified = True`, `missing_tokens = 0`, `self-KL = 0.000000000`.

### Independent Third-Party Benchmarks (Primary)

| Benchmark (Positions) | Metric | BF16 Teacher | `LUT-E4M3`  | `HYB-E4M3` (`D=32`) (Track 1B) | **Frozen `dev/v4` `HYB-E4M3`** | 10K Paired Bootstrap vs `LUT-E4M3` |
|---|---|---:|---:|---:|---:|---|
| **`WikiText-2`** (`145 × 2048 = 296,815`) | PPL / KL / T1 / TV95 | `7.2891` / `0` / `100%` / `0` | `7.7180` / `0.239414` / `81.463%` / `0.5108` | `7.7149` / `0.228957` / `81.797%` / `0.4964` | **`7.7047`** (`+5.70%`) / **`0.228699`** `[0.222733, 0.234731]` / **`81.934%`** / `0.4978` | **`-4.48%` KLD** (`CI [-0.012922, -0.008538]`, **`P = 1.0000`**) |
| **`OOD-15` (Col A Full-Vocab)** (`15` docs, `30,530`) | KL / T1 / TV95 / PPL | `0` / `100%` / `0` / `3.7369` | `0.153377` / `88.441%` / `0.3889` / `3.9795` | `0.145671` / `88.605%` / `0.3801` / `3.9613` | **`0.143070`** `[0.099474, 0.195541]` / **`88.778%`** / **`0.3740`** / **`3.9489`** | **`-6.72%` KLD** (`CI [-0.015592, -0.005535]`, **`P = 1.0000`**); `-1.79%` vs `HYB-E4M3` (`D=32`) |
| **`panel-v1`** (`12 × 1024 = 12,276`) | Live KL / Arch KL / T1 / TV95 | `0` / — / `100%` / `0` | `0.105105` / `0.102972` / `88.789%` / `0.3547` | `0.096595` / `0.095455` / `89.174%` / `0.3447` | **`0.098024`** / `0.098371` / **`89.418%`** / `0.3448` | **`-6.74%` live KLD**, `+0.629 pp` T1 |

### Internal Diagnostic (`eval_dev_384`, Matched `321` Rows: `332,939` All / `281,806` Completion Tokens)

| Arm (`2.499997 bpw`, `10,066,317,312 B`) | `ALL` KL (`CI95`) | `ALL` T1 | `COMPL` KL | `COMPL` T1 | 10K Paired Bootstrap (`HYB-E4M3` vs Arm) |
|---|---:|---:|---:|---:|---|
| `LUT-E4M3` (Stage 3, `v1.1.0` diag.) | `0.206051` | `86.787%` | `0.140092` | `88.817%` | **`-4.99%` ALL (`P=1.0000`) / `-4.97%` COMPL (`P=1.0000`)** |
| `HYB-E4M3` legacy `D=32` (Stage 3, `v1.1.0` diag.) | `0.202412` | `86.953%` | `0.137348` | `88.972%` | **`-3.28%` ALL (`P=1.0000`) / `-3.07%` COMPL (`P=1.0000`)** |
| `HYB-E4M3` (`D=32`) (`S=512`, Track 1B) | `0.200669` | `86.986%` | `0.135520` | `89.041%` | **`-2.44%` ALL (`P=1.0000`) / `-1.76%` COMPL (`P=0.9996`)** |
| `1MAD-E4M3` (`U=4096`, Stage 3, `v1.1.0` diag.) | `0.196201` | `87.152%` | `0.132093` | `89.180%` | **`-0.22%` ALL (`CI [-0.002573, +0.001709]`, `P=0.6564`)** / `+0.79%` COMPL (`P=0.1190`) |
| **Frozen `dev/v4` `HYB-E4M3` (`P1_8K_D2`)** | **`0.195763`** (`[0.174420, 0.218531]`) | **`87.076%`** | **`0.133134`** | **`89.128%`** | **Best ALL-token KLD across every 2.50 bpw codec (beats `1MAD-E4M3` `U=4096` point estimate!)** |

---

## 4. Official Reasoning Evaluation (`AIME 24+25` & `GPQA Diamond`, `16K` Cap)

Pinned Qwen4 decoding (`temperature = 0.7`, `top_p = 0.95`, `top_k = 20`, `max_new_tokens = 16384`, `reasoning_effort = "high"`, `seed = 42 + item_index`) on `Qwen4FastEngine` (`W_q_bf16_emul + A16`, BF16-dequantized frozen `HYB-E4M3 2.50bpw` routed experts + BF16 activations, FP32 DeltaNet state, FP32 softmax/sampling, `allow_tf32 = False`, `allow_bf16_reduced_precision_reduction = False`):

| Benchmark | Overall Accuracy (`CI95`) | Non-Truncated Accuracy | Truncated (`16K`) | Non-Trunc Parse Fail | Loops | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| **`AIME 24+25` (`16K` cap)** (`60`) | **`46/60` (`76.67%`)** `[64.56, 85.56]` | **`46/50` (`92.00%`)** | `10` (`16.7%`) | `0` | `0` | `55.04 tok/s` |
| **`AIME 24+25` (`32K` ext. merged)** (`60`) | **`51/60` (`85.00%`)** `[73.89, 91.90]` | **`51/55` (`92.73%`)** | `5` (`8.3%`) | `0` | `0` | `33.76 tok/s` (`B=10` ext.) |
| **`GPQA Diamond` (`16K` cap)** (`198`) | **`149/198` (`75.25%`)** `[68.80, 80.74]` | **`149/168` (`88.69%`)** | `30` (`15.2%`) | `0` | `3` | `58.35 tok/s` |

- **Subsets:** `AIME 24 (16K -> 32K)`: `24/30 -> 26/30 (86.67%)`, `AIME 25 (16K -> 32K)`: `22/30 -> 25/30 (83.33%)`. On the `10` items truncated at `16K`, extending the cap to `32,768` tokens (`B=10`, identical per-item seeds `42 + item_index`) yielded **`5/5 (100.0%)`** on every item that finished (`5` remaining hit `32K`, `0` loops). `GPQA Physics`: `80/86 (93.02%, 0 loops)`, `Chemistry`: `60/93 (64.52%, 1 loop)`, `Biology`: `9/19 (47.37%, 2 loops)`.
- **Matched-Control & Batching Disclosure:** The frozen `16K` (`B=60`) receipt is preserved untouched alongside the `32K` (`B=10` on the `10` truncated items) extension; a full matched `BF16` baseline (`16K` -> `32K` -> `GPQA`) on the identical `Qwen4FastEngine` harness is running for paired comparison.

---

## 5. Standalone HF Checkpoint & Verification

- **Checkpoint Artifact:** `Qwen4-35B-A3B-BVT-HYB-E4M3-2.50bpw` (`105.85 GiB`, `80` routed expert tensors replaced across `21` rewritten + `12` copied shards, drop-in BF16-eval safetensors, `p1_8k_d2_u16.npz`, sanitized `bvt_manifest.json` [`HYGIENE_PASS`], **`53/53 SHA256SUMS.txt OK`**; held locally without HF upload).
- **Archive Integrity:** All sanitized receipts, logs, scripts, CUDA sources, LUT `.npz`, `row_arrays.npz`, `receipt.json`, `REPORT.md`, and `gpu_release.txt` are covered by `SHA256SUMS.txt`.

> **Anti-Confounder Disclosure:** Third-party `WikiText-2`, `OOD-15`, and `panel-v1` comparisons against `LUT-E4M3` and `HYB-E4M3 (D=32)` are strictly matched on identical BOS-clean `EidoCal-PTQ v1.1.1+` inputs and the same frozen BF16 teacher (`self-KL = 0.0`). Archived internal `eval_dev_384` Stage 3 references (`LUT-E4M3`, `1MAD-E4M3`) were calibrated on `v1.1.0` and are kept strictly in the internal diagnostic table (never mixed into headline third-party paper tables).
