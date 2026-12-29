# Independent Adversarial Audit — `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.50bpw`

**Audit Date:** December 29, 2026 (`01:25 UTC`)  
**Target Directory:** `experiments/models/muse_glimmer_30b_550bpw/`  
**Schema Spec:** `spec/receipt.schema.json` (`e512e56`, JSON Schema Draft 2020-12)  
**Verdict:** **PASS**

---

## 1. Raw Artifact & Checksum Integrity

- Source archive `SHA256SUMS.txt` verified **27/27 OK** prior to staging sanitized public files.
- Published directory `SHA256SUMS.txt` covers all 8 files (`receipt.json`, `REPORT.md`, `AUDIT_VERIFICATION.md`, `raw_bvt_v4_muse550_results.json`, `raw_gate0_results.json`, `bvt_manifest.json`, `hw_telemetry.json`, `memcheck.log`).
- Both canonical resonance-free coupled Vernier LUTs verified fail-closed (`vernier_delta = 3`, `sfb = 0x7C7F`):
  - Plane 1 `P1_4K_D4` (`sigma=16.00`, `rms=16.010150`, `0` NaNs): `89f771da9c057f05b4fc1fd51ef0327caac5baf1d6a39e3d2789d0491471be62`
  - Plane 2 `P2_4K_D4` (`sigma=17.12`, `rms=17.120454`, `0` NaNs): `2ec820ec4ae21ffd6eaf35b538dfb589439a5ac2c83f9a317ebc5fdb1c9e7bb4`

## 2. Numerical Cross-Verification (`receipt.json` vs. Raw JSONs)

| Metric | `receipt.json` | Raw Source JSON | Status |
|---|---:|---:|---|
| Effective resident `bpw` | `5.502048` | `5.502048` (`17.31 GB` linear) | **EXACT MATCH** |
| 52L encode time (`s`) | `17112.01` (`285.20 min`) | `17112.01` | **EXACT MATCH** |
| `L00 / L25 / L51` max roundtrip error | `0.0` | `0.0` (CUDA & CPU) | **EXACT MATCH** |
| `WikiText-2` HW (`288,627` pos) PPL / KL / T1 | `6.606798` / `0.007995` / `96.420%` | `6.606798` / `0.007995` / `96.420%` | **EXACT MATCH** |
| `WikiText-2` A16 diag KL / T1 | `0.004508` / `97.311%` | `0.004508` / `97.311%` | **EXACT MATCH** |
| `OOD-15` HW (`29,127` pos) KL / T1 | `0.013241` / `96.416%` | `0.013241` / `96.416%` | **EXACT MATCH** |
| `OOD-15` A16 diag KL / T1 | `0.007472` / `97.247%` | `0.007472` / `97.247%` | **EXACT MATCH** |
| `eval_dev_384` HW (`24,249` pos) KL / T1 | `0.008239` / `97.221%` | `0.008239` / `97.221%` | **EXACT MATCH** |
| Sealed `eval_confirm_1152` HW (`72,916` pos) KL / T1 | `0.008761` / `97.165%` | `0.008761` / `97.165%` | **EXACT MATCH** |
| `sm_121a` live `L00` inhomog `row_scale` MMA err | `1.83e-06` | `1.83e-06` (`< 1e-4`) | **EXACT MATCH** |
| `compute-sanitizer --tool memcheck` errors | `0` | `0` (`memcheck.log`) | **EXACT MATCH** |

## 3. Anti-Confounder & Hygiene Checks

1. **Schema Validation:** `receipt.json` validates with 0 errors under `Draft202012Validator` against `spec/receipt.schema.json` (`e512e56`), upgraded cleanly to `memory_architecture = "unified_lpddr5x"` with `nvml_gpc_vf_offset = 0`, `qad_stage = "ptq_step0"`, and `teacher_engine = "same_engine_bf16"`.
2. **Same-Chunk Parity & Activation Decomposition:** Identical `chunks_sha256 = f5bda474...` (`288,627` scored tokens, exact `202,048`-vocab FP64 KL accumulation) across `BF16`, `HW MXFP8`, and frozen `dev/v4` `HYB-E4M3`. Weight-only (`A16`) KLD (`0.004508` WikiText-2 / `0.007472` OOD-15) is `-34.9%` to `-38.0%` below `8.25 bpw HW MXFP8`; remaining `+0.00073` nats (`WikiText-2`) / `+0.00053` nats (`confirm_1152`) gap to `HW MXFP8` is dominated by online `H128+E4M3` activation quantization.
3. **IP & Naming Hygiene:** Zero private hostnames, private paths, or retired internal tokens (`./.git/hooks/pre-push` PASS).
