# Independent Adversarial Audit — `Qwen4-35B-A3B-BVT-HYB-E4M3-2.50bpw`

**Audit Date:** December 29, 2026 (`13:42 UTC`)  
**Target Directory:** `experiments/models/qwen4_35b_a3b_250bpw/`  
**Schema Spec:** `spec/receipt.schema.json` (`e512e56`, JSON Schema Draft 2020-12)  
**Verdict:** **PASS**

---

## 1. Raw Artifact & Checksum Integrity

- Source build archive `SHA256SUMS.txt` verified **21/21 OK**; complete 3-benchmark matched reasoning archive verified **49/49 OK** prior to staging sanitized public files.
- Published directory `SHA256SUMS.txt` covers all 18 files (`receipt.json`, `REPORT.md`, `AUDIT_VERIFICATION.md`, `raw_bvt4_40L_kld_results.json`, `raw_gate0_bvt4_results.json`, `raw_aime2425_summary.json`, `raw_aime2425_ext32k_10trunc_summary.json`, `raw_aime2425_bf16_summary.json`, `raw_aime2425_bf16_ext32k_summary.json`, `raw_gpqa_diamond_summary.json`, `raw_gpqa_diamond_bf16_summary.json`, `raw_math500_summary.json`, `raw_math500_bf16_summary.json`, `qwen4_paired_3bench_audit.json`, `qwen4_paired_3bench_audit.md`, `bvt_manifest.json`, `nvml_telemetry.json`, `memcheck_probe.log`).
- All 8 raw per-item JSONL traces (`HYB 2.50bpw` & matched `BF16` across `AIME 16K`, `AIME 32K ext`, `GPQA Diamond`, `MATH-500`) independently recounted (`0` non-truncated parse fails across all `1,516` evaluations): `BF16` `AIME 16K 50/60`, `32K 54/60`, `GPQA 160/198 (1 lp)`, `MATH-500 427/500 raw / 482/500 Sym`; `HYB 2.50bpw` `AIME 16K 46/60`, `32K 51/60`, `GPQA 149/198 (3 lp)`, `MATH-500 441/500 raw / 482/500 Sym` (`682/758 = 89.97%` vs `696/758 = 91.82%`, `97.99%` BF16 retention, `p = 0.0595`).
- Canonical LUT verified fail-closed: `P1_8K_D2` (`MUL_0xCB622CEC`, `sigma=16.00`, `rms=15.99838`, `0` NaNs) `sha256 = 40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49`.

## 2. Numerical Cross-Verification (`receipt.json` vs. Raw JSONs)

| Metric | `receipt.json` | Raw Source JSON | Status |
|---|---:|---:|---|
| Effective resident `bpw` | `2.499997` | `2.499997` (`10,066,317,312 B`) | **EXACT MATCH** |
| 40L encode time (`s`) | `12746.48` (`212.44 min`) | `12746.48` | **EXACT MATCH** |
| 40L max circular roundtrip error | `0.0` | `0.0` | **EXACT MATCH** |
| 4L real-Hessian `2.50 bpw` E2E-NSE | `0.036514` (`14.3753 dB`) | `0.036514` (`-9.61%` vs `LUT-E4M3`) | **EXACT MATCH** |
| 4L real-Hessian `2.45 bpw` E2E-NSE | `0.038809` (`14.1107 dB`) | `0.038809` (`-0.78%` vs `1MAD-E4M3`) | **EXACT MATCH** |
| `WikiText-2` (`296,815` pos) PPL / KL / T1 | `7.704683` / `0.228699` / `81.934%` | `7.704683` / `0.228699` / `81.934%` | **EXACT MATCH** |
| `OOD-15` Col A (`30,530` pos) KL / PPL / T1 | `0.143070` / `3.948887` / `88.778%` | `0.14307` / `3.948887` / `88.778%` | **EXACT MATCH** |
| `panel-v1` (`12,276` pos) Live KL / T1 | `0.098024` / `89.418%` | `0.098024` / `89.418%` | **EXACT MATCH** |
| `eval_dev_384` (`321` rows) ALL / COMPL KL | `0.195763` / `0.133134` | `0.195763` / `0.133134` | **EXACT MATCH** |
| `sm_121a` inhomogeneous `row_scale` GEMM err | `7.0e-07` | `7e-07` (`< 1e-4`) | **EXACT MATCH** |
| `compute-sanitizer --tool memcheck` errors | `0` | `0` (`memcheck_probe.log`) | **EXACT MATCH** |
| `AIME 24+25` (`60`, `16K`, `T=0.7`, `W_q+A16`) | `46/60 (76.67%)`, `46/50` NT, `lp=0` | `46/60`, `46/50` NT, `lp=0` (raw `.jsonl`) | **EXACT MATCH** |
| `AIME 24+25` (`32K` ext. merged, `B=10` ext.) | `51/60 (85.00%)`, `51/55` NT, `lp=0` | `5/5` NT on exact `10` trunc IDs (raw `.jsonl`) | **EXACT MATCH** |
| `GPQA Diamond` (`198`, `16K`, `T=0.7`, `W_q+A16`) | `149/198 (75.25%)` vs `BF16 160/198 (80.81%)` | `149/198` (`lp=3`) vs `160/198` (`lp=1`) (raw `.jsonl`) | **EXACT MATCH** |
| `MATH-500` (`500`, `16K`, `T=0.7`, `W_q+A16`) | `482/500 (96.40%)` Sym (`441` raw) vs `BF16 482/500` (`427` raw) | `441/500` vs `427/500` raw, `482` vs `482` Sym (`p=1.0`) | **EXACT MATCH** |
| Pooled All-3 (`758`, `AIME 32K`, Sym) | `682/758 (89.97%)` vs `BF16 696/758 (91.82%)` | `97.99%` retention, McNemar `p=0.0595` | **EXACT MATCH** |

## 3. Anti-Confounder & Hygiene Checks

1. **Schema Validation:** `receipt.json` validates with 0 errors under `Draft202012Validator` against `spec/receipt.schema.json` (`e512e56`), including `memory_architecture = "unified_lpddr5x"`, `nvml_gpc_vf_offset = 0`, `qad_stage = "ptq_step0"`, and `teacher_engine = "same_engine_bf16"`.
2. **Hardware Scope:** Run on `1× NVIDIA DGX Spark GB10` (`sm_121a`); explicitly scoped to PTQ encode, functional parity, and exact 248,320-vocab FP64 quality (not a `14,001 MHz / 600 W` discrete-VRAM latency benchmark).
3. **Calibration Boundary Note:** Headline third-party `WikiText-2` (`-4.48%` KLD, `P=1.0000`) and `OOD-15` (`-6.72%` KLD, `P=1.0000`) comparisons against `LUT-E4M3` and `HYB-E4M3 (D=32)` are strictly matched on BOS-clean `EidoCal-PTQ v1.1.1+`. Archived internal `eval_dev_384` Stage 3 references (`LUT-E4M3`, `1MAD-E4M3`) were calibrated on `v1.1.0` and are flagged explicitly as internal diagnostics only (excluded from mixed headline paper tables).
4. **IP & Naming Hygiene:** Retired internal tokens sanitized in `receipt.json` and `REPORT.md`; zero private hostnames, private paths, or forbidden strings (`./.git/hooks/pre-push` PASS).
