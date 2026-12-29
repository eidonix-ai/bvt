# Independent Adversarial Audit: `sm120_pareto_hyb_1mad_lut_cold256m`

**Audit Date:** December 29, 2026 (`05:03 UTC`)  
**Target Directory:** `experiments/silicon_sm120/sm120_pareto_hyb_1mad_lut_cold256m/`  
**Schema Spec:** `spec/receipt.schema.json` (JSON Schema Draft 2020-12, `564a1477`)  
**Verdict:** **PASS**

---

## 1. Raw Artifact & Checksum Integrity

- Audited artifacts verified **8/8 OK** against `SHA256SUMS.txt` prior to staging `AUDIT_VERIFICATION.md` (`REPORT.md`, `receipt.json`, `cuobjdump_audit.json`, `memcheck.log`, `nvml_telemetry.json`, `parity_roundtrip.json`, `silicon_cold256m.json`, `quality_real_ds41.json`). Final published directory `SHA256SUMS.txt` and `receipt.json["artifacts"]` cover all 9 files including `AUDIT_VERIFICATION.md`.
- Canonical `MUL_0xCB622CEC` LUT digests in `receipt.json` match `spec/BVT_V4_ABI.md`:
  - `P1_8K_D2` (`hash_msb_d2`, `sigma = 16.00`): `40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49`
  - `P2_4K_D4` (`pair_msb_swap`, `sigma = 17.12`): `2ec820ec4ae21ffd6eaf35b538dfb589439a5ac2c83f9a317ebc5fdb1c9e7bb4`
- All JSON artifacts parse strictly with zero `NaN` or `Inf` values.

## 2. Numerical Cross-Verification (`receipt.json` & `REPORT.md` vs. Raw Source Files)

| Check | `receipt.json` / `REPORT.md` | Raw Source Artifact | Status |
|---|---|---|---|
| `safety.inhomog_row_scale_rel_err` | `9.649123213892126e-08` (`9.649e-08`) | `9.649123213892126e-08` (`parity_roundtrip.json`) | **EXACT MATCH** |
| Circular roundtrip (`R200/R250/R300/R400`) | `0.0` | `max_abs_err = 0.0` (`parity_roundtrip.json`) | **EXACT MATCH** |
| `compute-sanitizer --tool memcheck` | `0 errors` | `ERROR SUMMARY: 0 errors` (`memcheck.log`) | **EXACT MATCH** |
| `ptxas`/`cuobjdump` spills (`29/29` kernels) | `0 B` local / `0` `STL/LDL` | `stack=0`, `spill_st=0`, `spill_ld=0`, `STL_LDL=0` (`cuobjdump_audit.json`) | **EXACT MATCH** |
| `receipt.json` `metrics.silicon` (`30` values + `kernels_audited=29`) | exact | `silicon_cold256m.json`, `cuobjdump_audit.json` | **EXACT MATCH** |
| `receipt.json` `metrics.quality` (`8` SQNR values) | exact | `quality_real_ds41.json` | **EXACT MATCH** |
| `REPORT.md` Prefill `Coop-BM128` (`24` rows, `96` cells) | exact | `silicon_cold256m.json` (`2MNK/t` verified) | **EXACT MATCH** |
| `REPORT.md` Vernier `Coop-BM128` (`4` rows, `16` cells) | exact | `silicon_cold256m.json` | **EXACT MATCH** |
| `REPORT.md` Sat & `C=1` Decode (`12` rows, `36` `us / GB/s` pairs) | exact (`:.2f` / `:.1f`) | `silicon_cold256m.json` (`(w+2N+2K)/t` verified) | **EXACT MATCH** |
| `REPORT.md` Zipf-384 MoE Layer (`2` rows, `6` `ms` values) | exact | `silicon_cold256m.json` | **EXACT MATCH** |
| `REPORT.md` Locked `N(0,1)` & Heavy-Tail (`20` rows, `140` cells) | exact (`:.3f` / `:.1f` / `:.2f`) | `quality_real_ds41.json` (symmetric `[0.35..1.05]` sweep) | **EXACT MATCH** |
| `REPORT.md` Real DS41 Layer-0 GPTQ (`22` rows, `88` cells) | exact (`:.3f` / `:.2f`) | `quality_real_ds41.json` | **EXACT MATCH** |
| `PAL_HB16` parameters (`RMS`, `max/RMS`, `r40` gain/tail) | `0.06703` / `2.5642` / `18.326 -> 3.1498` | `quality_real_ds41.json` (`0.171875 / 0.06703`, `0.171875 * 18.326`) | **EXACT MATCH** |
| Rule #5 scale & bitrate ledger (`sfb=127`, FP16 `row_scale`) | `2.4505` code / `2.4572` resident | `(64*3+218*2.5+102*2)/384 + 0.006713 = 2.457234` | **EXACT MATCH** |

## 3. Schema, Hardware, Clock & Hygiene Checks

1. **Schema Validation:** `receipt.json` validates with **0 errors** under `jsonschema.Draft202012Validator` against `spec/receipt.schema.json`, satisfying all `tier == "tier2_paper"` and `zero_offset_verified == true` `allOf` constraints.
2. **Hardware & Clock Integrity (`nvml_telemetry.json`, 7 samples at 1 Hz):** Every sample confirms `nvml_mem_vf_offset == 0`, `nvml_gpc_vf_offset == 0`, `clocks_mem_max_mhz == 14001`, `clocks_mem_active_mhz == 13365`, `power_limit_w == 600.0 W`, and `power_default_limit_w == 600.0 W`, with peak draw `541.93 W`, mean `355.34 W`, max temp `47 C`, and `sw_power_cap_ticks == 0` (`0x0` unthrottled across all 7 samples, graphics clock `2617..2865 MHz`). Qualifies as a stock `14,001 MHz / 600 W` zero-offset Tier-2 silicon headline run (`spec/BENCHMARK_STANDARD.md` Rule #2).
3. **Calibration Scope (`spec/BENCHMARK_STANDARD.md` Rule #5):** Both `receipt.json` and `REPORT.md` scope the Layer-0 GPTQ table to archived Layer-0 calibration/held-out token activations (non-checkpoint Hessian probe) and include the explicit `sfb = 127` / FP16 `row_scale` bitrate ledger.
4. **Public & Naming Hygiene (`spec/BENCHMARK_STANDARD.md` Rule #6 & `spec/NAMING_STANDARD.md`):** Zero occurrences of private usernames, hostnames, local absolute paths, IPv4 addresses, credentials, or retired internal codec tokens across all published files.
