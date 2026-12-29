# Independent Adversarial Audit: `sm120_carryfree_int8_vernier_dense`

**Audit Date:** December 29, 2026 (`05:03 UTC`)  
**Target Directory:** `experiments/silicon_sm120/sm120_carryfree_int8_vernier_dense/`  
**Schema Spec:** `spec/receipt.schema.json` (JSON Schema Draft 2020-12, `564a1477`)  
**Verdict:** **PASS**

---

## 1. Raw Artifact & Checksum Integrity

- Audited artifacts verified **8/8 OK** against `SHA256SUMS.txt` prior to staging `AUDIT_VERIFICATION.md` (`REPORT.md`, `receipt.json`, `cuobjdump_audit.json`, `memcheck.log`, `nvml_telemetry.json`, `parity_int32.json`, `silicon_dense_cold256m.json`, `quality_dense_vernier.json`). Final published directory `SHA256SUMS.txt` and `receipt.json["artifacts"]` cover all 9 files including `AUDIT_VERIFICATION.md`.
- **LUT Digest & Schema Enum Disclosure Verified:** Both `receipt.json` and `REPORT.md` explicitly disclose that `codec.token = "HYB-E4M3"` satisfies the current 4-value `receipt.schema.json` enum while `lut_plane1_sha256` (`4efc8db4776d2c75401c7a7e711ccc40b289cdef00550ea83594d6a6787a25c9`, `sigma = 10.5`) and `lut_plane2_sha256` (`146cbf180b2385a4b7f8eca70749a64d82da42550fdfa5866071d0aa9630f237`, `sigma = 9.5`) identify the carry-free `u6` INT8 octant LUTs, whereas the interleaved `HYB-E4M3 Dual-MMA` and `HYB-E4M3 R400 1-MMA` baselines use the canonical `spec/BVT_V4_ABI.md` `E4M3` LUTs (`0 B` local / `0` `STL/LDL`, audited in `sm120_pareto_hyb_1mad_lut_cold256m/cuobjdump_audit.json`).
- All JSON artifacts parse strictly with zero `NaN` or `Inf` values.

## 2. Numerical Cross-Verification (`receipt.json` & `REPORT.md` vs. Raw Source Files)

| Check | `receipt.json` / `REPORT.md` | Raw Source Artifact | Status |
|---|---|---|---|
| `safety.inhomog_row_scale_rel_err` | `3.589151773893614e-08` (`3.589e-08`) | `3.589151773893614e-08` (`parity_int32.json`) | **EXACT MATCH** |
| Bit-exact INT32 accumulator parity (`10/10` configs) | `0.0` | `max_int32_abs_err = 0.0` (`parity_int32.json`) | **EXACT MATCH** |
| `compute-sanitizer --tool memcheck` | `0 errors` | `ERROR SUMMARY: 0 errors` (`memcheck.log`) | **EXACT MATCH** |
| `ptxas`/`cuobjdump` spills (`10/10` carry-free INT8 kernels) | `0 B` local / `0` `STL/LDL` | `stack=0`, `spill_st=0`, `spill_ld=0`, `STL_LDL=0` (`cuobjdump_audit.json`) | **EXACT MATCH** |
| `receipt.json` `metrics.silicon` (`6` values incl. `kernels_audited=10`) | exact | `silicon_dense_cold256m.json`, `parity_int32.json`, `cuobjdump_audit.json` | **EXACT MATCH** |
| `receipt.json` `metrics.quality` (`5` SQNR values) | exact | `quality_dense_vernier.json` | **EXACT MATCH** |
| `REPORT.md` Dense Prefill table (`64` rows, `192` TFLOP/s + `128` speedups) | exact | `silicon_dense_cold256m.json` (`2MNK/t` & ratio verified) | **EXACT MATCH** |
| `REPORT.md` Interleaved `HYB-E4M3 R400 1-MMA` table (`16/16` rows, `64` cells) | exact | `silicon_dense_cold256m.json` | **EXACT MATCH** |
| `REPORT.md` Activation Quantization table (`3` rows, `9` cells) | exact | `quality_dense_vernier.json` | **EXACT MATCH** |
| `REPORT.md` Coupled Vernier GPTQ table (`8` rows, `24` cells) | exact (`:.3f`) | `quality_dense_vernier.json` | **EXACT MATCH** |
| Rule #5 scale & bitrate ledger (`0 B` microscales, FP16 `row_scale`) | `5.5024` resident (`K=6656`) | `5.50 + 16/6656 = 5.502404` (`K=5120`: `0.003125`, `K=4096`: `0.003906`) | **EXACT MATCH** |

## 3. Schema, Hardware, Clock & Hygiene Checks

1. **Schema Validation:** `receipt.json` validates with **0 errors** under `jsonschema.Draft202012Validator` against `spec/receipt.schema.json`, satisfying all `tier == "tier2_paper"` and `zero_offset_verified == true` `allOf` constraints.
2. **Hardware & Clock Integrity (`nvml_telemetry.json`, 7 samples at 1 Hz):** Every sample confirms `nvml_mem_vf_offset == 0`, `nvml_gpc_vf_offset == 0`, `clocks_mem_max_mhz == 14001`, `clocks_mem_active_mhz == 13365`, `power_limit_w == 600.0 W`, and `power_default_limit_w == 600.0 W`, with peak draw `601.9 W`, mean `475.95 W`, max temp `55 C`, and `sw_power_cap_ticks == 1` (`0x4`, sample 5 reaching the stock `600.0 W` SKU TDP ceiling, graphics clock `2415..2752 MHz`). Qualifies as a stock `14,001 MHz / 600 W` zero-offset Tier-2 silicon headline run (`spec/BENCHMARK_STANDARD.md` Rule #2).
3. **Calibration Scope (`spec/BENCHMARK_STANDARD.md` Rule #5):** Both `receipt.json` and `REPORT.md` scope the activation/GPTQ tables to archived Layer-0 token activations (non-checkpoint Hessian probe) and include the explicit `0 B` microscale / FP16 `row_scale` bitrate ledger.
4. **Public & Naming Hygiene (`spec/BENCHMARK_STANDARD.md` Rule #6 & `spec/NAMING_STANDARD.md`):** Zero occurrences of private usernames, hostnames, local absolute paths, IPv4 addresses, credentials, or retired internal codec tokens across all published files.
