# Qwen4-35B-A3B-BVT-HYB-E4M3-3.50bpw — Frozen BVT v4 Tier-2 KLD Audit Report

- **Model:** `Qwen4-35B-A3B-BVT-HYB-E4M3-3.50bpw` (base `Qwen/Qwen4-35B-A3B`)
- **Quantization:** Frozen BVT v4 `HYB-E4M3`, Uniform `R350` (`rate_id=6, k_step=7, s_bits=9 [S=512, L=16]`), `hyb_n32k64` tile layout, `hash_msb_d2`, `P1_8K_D2` (`40a285275c549993...`), `3.515671 bpw` resident, **Pure PTQ (`ptq_step0`, zero QAD)**, calibrated on BOS-clean `EidoCal-PTQ v1.1.1+` (`44214fd`)
- **Hardware:** `1× NVIDIA DGX Spark GB10` (`sm_121a`, `128 GiB` unified LPDDR5X, `nvml_gpc_vf_offset = 0`, `zero_offset_verified = true`)
- **Safety & Gate A:** `0 B` local/stack spills, `0` `compute-sanitizer --tool memcheck` errors, `18/18` shard unpack checks `CUDA == CPU max_abs = 0.0e+00`, `L00 HW GEMM max_rel = 2.290e-07`, `L00 HW GEMV max_rel = 2.235e-04`

## Exact `248,320`-Vocab FP64 KLD Directly from Written Native Shards (Uniform `W4A8`)

| Benchmark (Col A Full-Vocab FP64) | `2.50 bpw` | `3.02 bpw` | **`3.52 bpw` (`R350`)** | Δ vs `3.02 bpw` | Δ vs `2.50 bpw` |
|---|---:|---:|---:|---:|---:|
| **`WikiText-2` PPL** (`BF16 = 7.2891`) | 7.7047 | 7.3766 | **7.3463 (`+0.79%`)** | `-0.0303` | `-0.3584` |
| **`WikiText-2` KL** (`296,815` pos) | 0.22870 | 0.11303 | **0.07614** `[0.07420, 0.07817]` | **`-32.64%`** | **`-66.71%` (`3.00×`)** |
| **`WikiText-2` Top-1** | 81.91% | 87.21% | **89.21%** | `+2.00 pp` | `+7.30 pp` |
| **`OOD-15` KL** (`30,530` pos) | 0.14307 | 0.08274 | **0.05573** `[0.04048, 0.07370]` | **`-32.65%`** | **`-61.05%` (`2.57×`)** |
| **`OOD-15` Top-1 / PPL** (`BF16 = 3.7369`) | 88.78% | 91.42% | **93.02% / 3.7659 (`+0.78%`)** | `+1.60 pp` | `+4.24 pp` |
| **`panel-v1` Live KL** (`12,276` pos) | 0.09739 | 0.06040 | **0.04306** (`92.61%` T1) | `-28.7%` | `-55.8%` |
| **`eval_dev_384` ALL KL** (`332,939` pos) | 0.19576 | 0.13669 | **0.10667** (`91.04%` T1) | **`-21.96%`** | **`-45.51%`** |
| **`eval_dev_384` COMPL KL** (`281,806` pos) | 0.13313 | 0.07574 | **0.05246** (`93.05%` T1) | **`-30.74%`** | **`-60.60%`** |
