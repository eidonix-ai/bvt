# Independent Read-Only Adversarial Audit — `Qwen4-35B-A3B-BVT-HYB-E4M3-2.50bpw`

**Audit Date:** December 28, 2026  
**Target Package:** `experiments/models/qwen4_35b_a3b_250bpw/`  
**Spec Reference:** `eidonix-ai/bvt@dev/v4` (`e512e56`: `spec/BVT_V4_ABI.md`, `spec/BENCHMARK_STANDARD.md`, `spec/NAMING_STANDARD.md`, `spec/receipt.schema.json`)  
**Verdict:** **PASS**

---

## 1. Cryptographic Integrity & Schema Compliance

- **Archive Checksums:** Verified `21/21 OK` on upstream source archive prior to sanitizing public package; regenerated and verified `SHA256SUMS.txt` over all 7 public artifacts (`receipt.json`, `REPORT.md`, `AUDIT_VERIFICATION.md`, `raw_40L_kld_results.json`, `raw_gate0_results.json`, `nvml_telemetry.json`, `memcheck_probe.log`).
- **JSON Schema (`Draft202012Validator`):** `receipt.json` passes `spec/receipt.schema.json` (`e512e56`) with `0` errors under `tier: "tier2_paper"`, `model.qad_stage: "ptq_step0"`, `model.teacher_engine: "same_engine_bf16"`, and `hardware.memory_architecture: "unified_lpddr5x"`.
- **Canonical ABI & LUT Verification:**
  - `codec.token = "HYB-E4M3"`, `tile_layout = "hyb_n32k64"`, `sign_xor_mode = "hash_msb_d2"`, `rate_ids = [0, 1, 3, 5, 6, 7]`, `rate_s_bits = [11, 11, 10, 10, 9, 8]` (Fast PTQ default, `L <= 16`).
  - `lut_plane1_sha256 = 40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49` (matches frozen `P1_8K_D2` canonical `MUL_0xCB622CEC` digest, `rms = 15.99838`, `n_nans = 0`).
  - Bitrate ledger: `effective_bpw = 2.499997 <= 2.500000`, `code_bpw = 2.484326`, `total_routed_bytes = 10,066,317,312 B`, `sfb = 127` (`0 B` weight microscales), `FP16` per-row scales.

---

## 2. Raw-JSON Numerical Cross-Check

All headline figures in `receipt.json` and `REPORT.md` were independently cross-checked against `raw_40L_kld_results.json` and `raw_gate0_results.json`:

| Metric | Raw JSON Value | `receipt.json` Value | Match |
|---|---:|---:|:---:|
| Teacher `self-KL` sanity gate | `0.0` (`100.0%` T1) | `0.0` | EXACT |
| `WikiText-2` (`145×2048 = 296,815` pos, `BF16 PPL = 7.289109`) | `PPL = 7.704683`, `KL = 0.228699`, `T1 = 81.934%` | `7.704683` / `0.228699` / `81.934%` | EXACT |
| `OOD-15` Col A Full-Vocab (`15` docs, `30,530` pos, `BF16 PPL = 3.736885`) | `KL = 0.143070`, `PPL = 3.948887`, `T1 = 88.778%`, `TV95 = 0.374006` | `0.14307` / `3.948887` / `88.778%` / `0.374006` | EXACT |
| `panel-v1` (`12,276` pos) | `live_kl = 0.098024`, `T1 = 89.418%` | `0.098024` / `89.418%` | EXACT |
| Internal `eval_dev_384` (`321` rows, `332,939` all / `281,806` compl) | `ALL = 0.195763` (`87.076%`), `COMPL = 0.133134` (`89.128%`) | `0.195763` / `0.133134` | EXACT |
| Gate 0 4L Real-Hessian (`2.50` / `2.45 bpw`) | `E2E-NSE = 0.036514` / `0.038809` | `0.036514` / `0.038809` | EXACT |
| 40L encode wall time & roundtrip | `12,746.48 s` (`212.44 min`), `max_rt = 0.0` | `12,746.48 s`, `0.0` | EXACT |

---

## 3. Safety, Hardware Telemetry & Anti-Confounder Disclosures

1. **Safety & Memory Hygiene:** `memcheck_probe.log` confirms `ERROR SUMMARY: 0 errors` across all 7 `(k_step, s_bits)` encoder + GEMM + GEMV(`SK=1,4`) configurations; `22/22` encoder kernels and `66/66` single-plane ABI kernels verified `0 B` local / `0` spills / `0` `STL/LDL`; inhomogeneous `row_scale` (`[0.02..2.50]`) parity `max_gemm_rel_err = 7e-7` (`< 1e-4`).
2. **Unified-Memory Hardware Disclosure:** Executed on `1× NVIDIA DGX Spark GB10` (`sm_121a`, unified LPDDR5X). `nvml_telemetry.json` confirms `nvml_gpc_vf_offset = 0` (`rc=0`) and `nvml_mem_vf_offset = null` (`rc=3`, `NVML_ERROR_NOT_SUPPORTED` on GB10). This run is a Tier-2 quality & encode receipt (`cold_l2_flush_mib = 0`), not a `14,001 MHz / 600 W` discrete-VRAM latency microbenchmark.
3. **Calibration-Version Anti-Mixing Disclosure:** Frozen `dev/v4` `HYB-E4M3` and matched Track 1B `LUT-E4M3` / `HYB-4K-D4 D=32` baselines used `EidoCal-PTQ v1.1.1+` (`44214fd`, BOS-clean). Archived Wave 3 Stage 3 `eval_dev_384` numbers (`1MAD-E4M3` `0.196201`, `LUT-E4M3` `0.206051`) used `EidoCal-PTQ v1.1.0` and must not be mixed into a headline single-table comparison without explicit disclosure.
4. **Public IP Hygiene:** Verified `0` forbidden strings, private hostnames, or local paths via `./.git/hooks/pre-push`.
