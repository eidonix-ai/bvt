# Independent Adversarial Audit — `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.50bpw`

**Audit Date:** December 29, 2026 (`19:35 UTC`)  
**Target Directory:** `experiments/models/muse_glimmer_30b_450bpw/`  
**Schema Spec:** `spec/receipt.schema.json` (`e512e56`, JSON Schema Draft 2020-12)  
**Verdict:** **PASS**

---

## 1. Raw Artifact & Checksum Integrity

- Source build archive `SHA256SUMS.txt` verified **25/25 OK** prior to staging sanitized public files.
- Published directory `SHA256SUMS.txt` covers all 9 files (`receipt.json`, `REPORT.md`, `AUDIT_VERIFICATION.md`, `raw_bvt_v4_muse450_results.json`, `raw_gate0_results.json`, `bvt_manifest.json`, `hw_telemetry.json`, `memcheck.log`, `cuobjdump_resource_usage.txt`).
- Canonical `MUL_0xCB622CEC` dual-plane Vernier LUTs verified fail-closed:
  - `P1_4K_D4` (`sigma = 16.00`, `rms = 16.01015`, `0` NaNs): `89f771da9c057f05b4fc1fd51ef0327caac5baf1d6a39e3d2789d0491471be62`
  - `P2_4K_D4` (`sigma = 17.12`, `rms = 17.120454`, `0` NaNs): `2ec820ec4ae21ffd6eaf35b538dfb589439a5ac2c83f9a317ebc5fdb1c9e7bb4`
  - Coupled `UE8M0` Vernier `2.5 + 2.0 bpw`, `vernier_delta = 2` (`sfb_packed = 0x7D7F`, `4×`), `tile_layout = "hyb_n32k64"`, `sign_xor_mode = "pair_msb_swap"`, `rate_s_bits = [11, 11, 10, 10, 9, 8]`.

## 2. Numerical Cross-Verification (`receipt.json` vs. Raw JSONs)

| Metric | `receipt.json` | Raw Source JSON | Status |
|---|---:|---:|---|
| Effective resident `bpw` | `4.502048` | `4.502048` (`14.16 GB` linear, iso-bitrate vs `4.50 bpw` NVFP4) | **EXACT MATCH** |
| 52L encode time (`s`) | `16859.92` (`4.683 h`) | `16859.92` | **EXACT MATCH** |
| Roundtrip max error (`L00/L25/L51`) | `0.0` (CUDA & CPU) | `0.0` (CUDA & CPU) | **EXACT MATCH** |
| `N(0,1)` locked `1024×2048` `delta=2` vs `delta=3` (dB) | `25.3278` vs `25.0959` | `25.3278` vs `25.0959` (`+0.232 dB`, `6/6` probes won) | **EXACT MATCH** |
| `WikiText-2` (`288,627` pos, HW) PPL / KL / T1 | `6.635443` / `0.017896` / `94.680%` | `6.635443` / `0.017896` / `94.680%` (`2.82×` lower vs NVFP4) | **EXACT MATCH** |
| `WikiText-2` (`288,627` pos, A16) PPL / KL / T1 | `6.620390` / `0.014543` / `95.240%` | `6.620390` / `0.014543` / `95.240%` | **EXACT MATCH** |
| `OOD-15` (`29,127` pos, HW) KL / T1 | `0.026839` / `94.771%` | `0.026839` / `94.771%` (`2.43×` lower vs NVFP4) | **EXACT MATCH** |
| `OOD-15` (`29,127` pos, A16) KL / T1 | `0.021811` / `95.259%` | `0.021811` / `95.259%` | **EXACT MATCH** |
| `eval_dev_384` (`24,249` pos, HW) KL / T1 | `0.018381` / `95.909%` | `0.018381` / `95.909%` | **EXACT MATCH** |
| Sealed `eval_confirm_1152` (`72,916` pos, HW) KL / T1 | `0.018661` / `95.894%` | `0.018661` / `95.894%` (`2.23×` lower vs NVFP4) | **EXACT MATCH** |
| `sm_121a` inhomogeneous `row_scale` MMA max err | `1.616e-06` (`1.514e-06` on `delta=2`) | `1.616e-06` (`< 1e-4` gate) | **EXACT MATCH** |
| `compute-sanitizer --tool memcheck` errors | `0` | `0` (`memcheck.log`) | **EXACT MATCH** |
| `cuobjdump` / `ptxas` local / stack / `STL/LDL` | `0 B` / `0 B` / `0` | `0` nonzero `STACK:`/`LOCAL:` lines across entire dump | **EXACT MATCH** |

## 3. Anti-Confounder & Hygiene Checks

1. **Schema Validation:** `receipt.json` validates with 0 errors under `Draft202012Validator` against `spec/receipt.schema.json` (`e512e56`), including `memory_architecture = "unified_lpddr5x"`, `nvml_gpc_vf_offset = 0`, `qad_stage = "ptq_step0"`, and `teacher_engine = "same_engine_bf16"`.
2. **Hardware Scope:** Run on `1× NVIDIA DGX Spark GB10` (`sm_121a`, `128 GiB` unified LPDDR5X); explicitly scoped to offline PTQ encode, safety/parity proofs, `vernier_delta=2` vs `3` ablation, and exact `202,048`-vocab FP64 iso-bitrate quality (no discrete `14,001 MHz / 600 W` silicon latency claims).
3. **Calibration & Teacher Lock:** Calibrated strictly on BOS-clean `EidoCal-PTQ v1.1.1+` (`44214fd`); evaluated against native BF16 teacher (`lm_head_sha256 = f2d3604e...`, `allow_bf16_reduced_precision_reduction = false`, `missing_tokens = 0`, `no_mtp_verified = true`).
4. **IP & Naming Hygiene:** Zero private hostnames, private paths, IPv4 addresses, or retired codec tokens across all 9 published files (`./.git/hooks/pre-push` PASS).
