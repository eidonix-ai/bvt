# Qwen4-35B-A3B-BVT-HYB-E4M3-3.00bpw — Frozen BVT v4 ABI (`dev/v4`) Tier-2 Report

**Date:** December 29, 2026  
**Tier:** `tier2_paper` (`spec/receipt.schema.json` @ `e512e56`, `HYGIENE_PASS`)  
**Model:** `Qwen4-35B-A3B-BVT-HYB-E4M3-3.00bpw` (`Qwen/Qwen4-35B-A3B`, `qad_stage="ptq_step0"`, `teacher_engine="same_engine_bf16"`)  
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
| `rate_ids` / active rate | **`[5]`** (Uniform **`R300`**: `W1` + `W2` both `R300`, `k_step = 6`, `S = 1024`, `L = 16` across all `10,240` experts) |
| `rate_s_bits` | **`[11, 11, 10, 10, 9, 8]`** (`R300` has `S = 1024` in BOTH Flagship `[11,11,11,10,9,8]` and Fast `[11,11,10,10,9,8]`, so `3.00 bpw` is **100% Flagship-identical**) |
| PTQ settings | `scale_iters = 2`, `beta_fold = True`, `mode_halo = 0` (2-rev WAVA), `damp = 0.03`, Uncoupled `H_mid(A_q)`, `EidoCal-PTQ v1.1.1+` (`44214fd` BOS-clean `mix_B` 50/25/25), `0` QAD |
| Resident bitrate ledger | **`code_bpw = 3.000000`**, `row_scale_bpw = 0.015625` (`FP16` per-row scales, `sfb = 127` [`0 B` weight microscales]), **`effective_bpw = 3.015671`** (`total_routed_bytes = 12,142,694,400 B` under identical `6,162 B/expert` ledger as `Qwen4 2.50bpw`; `5.31×` compression vs `16.0 bpw` BF16) |
| Full 40L encode wall time | **`17,603.31 s`** (`293.39 min = 4.89 h` on `1× DGX Spark GB10`, `mean = 425.87 s/layer`, `mean_w1_hnse = 0.002608` [`-58.8%` vs `2.50bpw`], `mean_w2_hnse = 0.008759` [`-47.8%` vs `2.50bpw`], `mean_beta = 1.00296`, `mean_close = 11.69%`, `max_circular_roundtrip_err = 0.0`) |

---

## 2. Gate 0 Safety, Hardware Parity & 4-Layer Real-Hessian Verification

- **Compiler & SASS verification (`sm_121a`):**
  - `bvt4_ultra_encoder.cu`: **`22/22` kernels `0 B` stack frame, `0 B` local memory, `0` spill stores/loads, `0` `STL/LDL`**.
  - `sm120_bvt4_ldg128_abi.cu`: **`66/66` single-plane `coop_bm128` + `gemv_m1_splitk` kernels `0 B` stack, `0` spills, `0` `STL/LDL`**.
- **`compute-sanitizer --tool memcheck`:** **`0 errors`** across all 7 `(k_step, s_bits)` configurations covering `bvt4_ultra_encode_cuda`, `launch_bvt4_coop_prefill`, and `launch_bvt4_gemv_splitk` (`SK=1, 4`).
- **Bit-exact circular roundtrip:** **`0.0e+00`** across all 6 rates (`R150..R400`, including `R300` `k_step=6, S=1024`), on real `L00` superblocks, and across 40L encode checkpoints (`L00, L19, L39`).
- **Inhomogeneous `row_scale` (`[0.02..2.50]`) & Real `L00` `(N32, K64)` Superblock Parity (`sm120_bvt4_ldg128_abi.cu`):**
  - Synthetic all 7 `(k_step, s_bits)` configs: **`max_gemm_rel = 4.80e-07`** (`< 1e-4`), **`max_gemv_rel = 4.21e-04`** (`< 2e-3`, `SK=1` & `SK=4`).
  - Real `L00_e0 W1 [1024×2048] R300 S=1024`: `e2e_single_k32perm_vs_What_rel_err = 4.8e-07`, `k32_ref = 4.0e-07`, `inhomog_row_scale = 3.6e-07`, `rt_err = 0.0`.
  - Real `L00_e0 W2 [2048×512] R300 S=1024`: `e2e_single_k32perm_vs_What_rel_err = 3.0e-07`, `k32_ref = 8.0e-08`, `inhomog_row_scale = 2.0e-07`, `rt_err = 0.0`.

### 4-Layer Real-Hessian Pre-Gate (`L00/02/18/36`, `15,501` held-out tokens, Uniform `W4A8`)

| Target `bpw` | Codec | `W1` H-SQNR (dB) | `W2` H-SQNR (dB) | Held-Out `E2E-NSE` | `E2E-SQNR` (dB) | Delta vs `2.50bpw` Ref |
|---:|---|---:|---:|---:|---:|---|
| `2.500` | `LUT-E4M3` (Track 1B) | `19.696` | `17.115` | `0.040395` | `13.937` | baseline (`2.50`) |
| `2.500` | Frozen `dev/v4` `HYB-E4M3` (`P1_8K_D2`) | `20.104` | `17.601` | `0.036514` | `14.375` | `-9.61%` vs `LUT-E4M3` |
| **`3.000`** | **Frozen `dev/v4` `HYB-E4M3` (`Uniform R300`, `S=1024`)** | **`22.568`** (`+2.46 dB`) | **`18.666`** (`+1.06 dB`) | **`0.018410`** | **`17.350`** (`+2.97 dB`) | **`-49.58%` vs `v4 2.50bpw`, `-54.43%` vs `LUT-E4M3`** |

---

## 3. Full 40-Layer Quality Results — Sub-4-Bit Sparse-MoE Pareto Ladder (`2.50 -> 3.00 -> BF16`)

All evaluations ran under Uniform `W4A8` activations (`FWHT128 -> single K32_PERM -> k32 UE8M0 MXFP8` on `W1` & `W2`), exact `248,320`-vocab FP64 vs frozen BF16 teacher (`no_mtp_verified = True`, `missing_tokens = 0`, `self-KL = 0.000000000`).

### Independent Third-Party Benchmarks (Primary)

| Benchmark (Positions) | Metric | BF16 Teacher | `LUT-E4M3` (`2.50`) | Frozen `dev/v4` `HYB-E4M3` (`2.50`) | **Frozen `dev/v4` `HYB-E4M3` (`3.00` Uniform `R300`)** | 10K Paired Bootstrap (`3.00` vs `2.50` / `LUT-E4M3`) |
|---|---|---:|---:|---:|---:|---|
| **`WikiText-2`** (`145 × 2048 = 296,815`) | PPL / KL / T1 / TV95 | `7.2891` / `0` / `100%` / `0` | `7.7180` / `0.239414` / `81.463%` / `0.5108` | `7.7047` (`+5.70%`) / `0.228699` / `81.934%` / `0.4978` | **`7.3766` (`+1.20%`) / `0.113026`** `[0.110330, 0.115808]` / **`86.988%`** / **`0.3533`** | **`-50.58%` KLD vs `2.50`** (`CI [-0.119530, -0.111879]`, **`P = 1.0000`**); **`-52.79%` vs `LUT-E4M3`** (`P = 1.0000`) |
| **`OOD-15` (Col A Full-Vocab)** (`15` docs, `30,530`) | KL / T1 / TV95 / PPL | `0` / `100%` / `0` / `3.7369` | `0.153377` / `88.441%` / `0.3889` / `3.9795` | `0.143070` / `88.778%` / `0.3740` / `3.9489` | **`0.082735`** `[0.057576, 0.113189]` / **`91.422%`** / **`0.2859`** / **`3.8037`** (`+1.79%`) | **`-42.17%` KLD vs `2.50`** (`CI [-0.083060, -0.041076]`, **`P = 1.0000`**); **`-46.06%` vs `LUT-E4M3`** (`P = 1.0000`) |
| **`panel-v1`** (`12 × 1024 = 12,276`) | Live KL / Arch KL / T1 / TV95 | `0` / — / `100%` / `0` | `0.105105` / `0.102972` / `88.789%` / `0.3547` | `0.098024` / `0.098371` / `89.418%` / `0.3448` | **`0.059981`** / **`0.058967`** / **`91.634%`** / **`0.2723`** | **`-38.81%` live KLD vs `2.50`** (`+2.216 pp` T1); **`-42.93%` vs `LUT-E4M3`** |

### Internal Diagnostic (`eval_dev_384`, Matched `321` Rows: `332,939` All / `281,806` Completion Tokens)

| Arm | `ALL` KL (`CI95`) | `ALL` T1 | `COMPL` KL (`CI95`) | `COMPL` T1 | 10K Paired Bootstrap (`3.00bpw` vs Arm) |
|---|---:|---:|---:|---:|---|
| `LUT-E4M3` (`2.500 bpw`) | `0.206051` | `86.787%` | `0.140092` | `88.817%` | **`-33.66%` ALL (`P=1.0000`) / `-45.94%` COMPL (`P=1.0000`)** |
| `HYB-4K-D4 D=32` (`S=512`, `2.500 bpw`) | `0.200669` | `86.986%` | `0.135520` | `89.041%` | **`-31.88%` ALL (`P=1.0000`) / `-44.12%` COMPL (`P=1.0000`)** |
| `1MAD-E4M3` (`2.500 bpw`) | `0.196201` | `87.152%` | `0.132093` | `89.180%` | **`-30.33%` ALL (`P=1.0000`) / `-42.67%` COMPL (`P=1.0000`)** |
| Frozen `dev/v4` `HYB-E4M3` (`2.500 bpw`) | `0.195763` (`[0.174420, 0.218531]`) | `87.076%` | `0.133134` (`[0.117940, 0.148827]`) | `89.128%` | **`-30.18%` ALL (`CI [-0.066134, -0.052319]`, `P=1.0000`) / `-43.11%` COMPL (`CI [-0.065175, -0.050093]`, `P=1.0000`)** |
| **Frozen `dev/v4` `HYB-E4M3` (`3.000 bpw` Uniform `R300`)** | **`0.136690`** (`[0.119238, 0.156432]`) | **`89.593%`** | **`0.075735`** (`[0.067683, 0.084033]`) | **`91.677%`** | **Cuts completion KLD by `-43.11%` (`-45.94%` vs `LUT-E4M3`) and `raw_text` KLD to `0.059791` (`91.831%` T1)** |

---

## 4. Standalone HF Checkpoint & Verification

- **Checkpoint Artifact:** `Qwen4-35B-A3B-BVT-HYB-E4M3-3.00bpw` (`105.85 GiB`, `80` routed expert tensors replaced across `21` rewritten + `12` copied shards, drop-in BF16-eval safetensors, `p1_8k_d2_u16.npz`, sanitized `bvt_manifest.json` [`8ccef445...`, `HYGIENE_PASS`], **`53/53 SHA256SUMS.txt OK`**; held locally without HF upload).
- **Archive Integrity:** All sanitized receipts, logs, scripts, CUDA sources, LUT `.npz`, `row_arrays.npz`, `receipt.json`, `REPORT.md`, and `ckpt_SHA256SUMS.txt` are covered by `SHA256SUMS.txt`.
