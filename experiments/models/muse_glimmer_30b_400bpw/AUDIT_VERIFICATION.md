# Independent Adversarial Audit — `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.00bpw`

**Audit Date:** December 29, 2026 (`10:02 UTC`)  
**Target Directory:** `experiments/models/muse_glimmer_30b_400bpw/`  
**Schema Spec:** `spec/receipt.schema.json` (`e512e56`, JSON Schema Draft 2020-12)  
**Verdict:** **PASS**

---

## 1. Raw Artifact & Checksum Integrity

- Source build archive `SHA256SUMS.txt` verified **23/23 OK** prior to staging sanitized public files.
- Published directory `SHA256SUMS.txt` covers all 12 files (`receipt.json`, `REPORT.md`, `AUDIT_VERIFICATION.md`, `raw_wikitext2_results.json`, `raw_gate0_verify.json`, `raw_400bpw_results.json`, `raw_aime2425_summary.json`, `raw_gpqa_diamond_summary.json`, `raw_math500_summary.json`, `raw_grading_and_paired_audit.json`, `bvt_manifest.json`, `memcheck_bvt4_r400.log`).
- Source reasoning archive `SHA256SUMS.txt` verified **16/16 OK**; raw per-item JSONL traces independently recounted (`AIME 24+25`: `60` rows, `54` correct [`90.00%`], `6` trunc, `0` loops, `53/54` NT [`98.15%`], `0` NT parse fails; `GPQA Diamond`: `198` rows, `158` correct [`79.80%`], `28` trunc, `1` loop, `157/170` NT [`92.35%`], `0` NT parse fails).
- Canonical LUT verified fail-closed: `P1_8K_D2` (`MUL_0xCB622CEC`, `sigma=16.00`, `rms=15.998380`, `0` NaNs) `sha256 = 40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49`.
- `bvt_manifest.json` confirms `tile_layout = "hyb_n32k64"`, `sign_xor_mode = "hash_msb_d2"`, `rate_ids = [7]`, `rate_s_bits = [11, 11, 11, 10, 9, 8]`, `416` quantized projections (`25,163,726,848` params), and `1,020` bit-exact BF16 tensors preserved.

## 2. Numerical Cross-Verification (`receipt.json` vs. Raw JSONs)

| Metric | `receipt.json` | Raw Source JSON | Status |
|---|---:|---:|---|
| Effective resident `bpw` | `4.002048` | `4.002048` (`12,588,306,432 B` linear) | **EXACT MATCH** |
| 52L encode time (`s`) | `7123.53` (`118.73 min`) | `7123.53` | **EXACT MATCH** |
| Roundtrip max error (`L00/L25/L51`) | `0.0` | `0.0` (CUDA & CPU NumPy) | **EXACT MATCH** |
| `N(0,1)` `R400` direct / FP32-WAVA / tiled (dB) | `23.1561` / `23.1593` / `23.1374` | `23.1561` / `23.1593` / `23.1374` | **EXACT MATCH** |
| `WikiText-2` (`288,627` pos, HW) PPL / KL / T1 | `6.681979` / `0.026895` / `93.537%` | `6.681979` / `0.026895` / `93.537%` | **EXACT MATCH** |
| `WikiText-2` (`288,627` pos, A16) PPL / KL / T1 | `6.668459` / `0.023593` / `93.955%` | `6.668459` / `0.023593` / `93.955%` | **EXACT MATCH** |
| `WikiText-2` BF16 teacher PPL (FP64) | `6.560493` | `6.560493` | **EXACT MATCH** |
| `OOD-15` (`29,127` pos, HW) KL / T1 / TV95 | `0.037915` / `93.621%` / `0.18939` | `0.037915` / `93.621%` / `0.18939` | **EXACT MATCH** |
| `OOD-15` (`29,127` pos, A16) KL / T1 | `0.033986` / `94.088%` | `0.033986` / `94.088%` | **EXACT MATCH** |
| `eval_dev_384` (`24,249` pos, HW) KL / T1 | `0.027390` / `95.113%` | `0.02739` / `95.113%` | **EXACT MATCH** |
| Sealed `eval_confirm_1152` (`72,916` pos, HW) KL / T1 | `0.028010` / `94.948%` | `0.02801` / `94.948%` | **EXACT MATCH** |
| `sm_121a` inhomogeneous `row_scale` GEMM max err | `9.5e-07` | `9.5e-07` (`< 1e-4`) | **EXACT MATCH** |
| `compute-sanitizer --tool memcheck` errors | `0` | `0` (`memcheck_bvt4_r400.log`) | **EXACT MATCH** |
| `cuobjdump` / `ptxas` local / `STL` / `LDL` | `0 B` / `0` / `0` | `0 B` / `0` / `0` | **EXACT MATCH** |
| `AIME 24+25` (`60`, HW `H128+E4M3`, `T=0.0`) | `54/60 (90.00%)`, `53/54` NT, `lp=0` | `54/60`, `53/54` NT, `lp=0` (raw `.jsonl`) | **EXACT MATCH** |
| `GPQA Diamond` (`198`, HW `H128+E4M3`, `T=0.0`) | `158/198 (79.80%)`, `157/170` NT, `lp=1` | `158/198`, `157/170` NT, `lp=1` (raw `.jsonl`) | **EXACT MATCH** |
| `MATH-500` (`500`, `16K` diag, `8ef59a64` / Uniform Sym) | `478/500 (95.60%)` / `498/500 (99.60%)`, `lp=0` | `478/500` / `498/500`, `tr=2, lp=0` (raw `.jsonl`) | **EXACT MATCH** |
| **Uniform `64K` `AIME 24+25` (`60`)** | **`59/60 (98.33%)`**, `30/30` AIME 25, `tr=0, lp=0` | `59/60`, exact 60/60 tie w/ BF16 (`p=1.0000`) | **EXACT MATCH** |
| **Uniform `64K` `GPQA Diamond` (`198`)** | **`172/198 (86.87%)`**, Physics `83/86 (96.51%)`, `tr=5` | `172/198`, `tr=5` (raw `.jsonl`) | **EXACT MATCH** |
| **Uniform `64K` `MATH-500` (`500`)** | **`479/500 (95.80%)` / `499/500 (99.80%)`**, `tr=0, lp=0` | `479/500` / `499/500`, `tr=0, lp=0` (raw `.jsonl`) | **EXACT MATCH** |
| **Uniform `64K` Pooled All-758 (`uniform_sym`)** | **`730/758 (96.31%)`** (exact tie w/ `4.50bpw` Meta QAD NVFP4 at `-0.50 bpw`, `0` QAD) | `730/758` (`+20` vs `16K`, `p<1e-4`) | **EXACT MATCH** |

## 3. Anti-Confounder & Hygiene Checks

1. **Schema Validation:** `receipt.json` validates with 0 errors under `Draft202012Validator` against `spec/receipt.schema.json` (`e512e56`), including `memory_architecture = "unified_lpddr5x"`, `nvml_gpc_vf_offset = 0`, `qad_stage = "ptq_step0"`, and `teacher_engine = "same_engine_bf16"`.
2. **Hardware Scope:** Run on `1× NVIDIA DGX Spark (GB10)` (`sm_121a`, `128 GiB` unified LPDDR5X); explicitly scoped to offline PTQ encode, functional parity, and exact `202,048`-vocab FP64 KLD/PPL quality (not a `14,001 MHz / 600 W` discrete-VRAM latency benchmark).
3. **Calibration & Teacher Lock:** Calibrated strictly on BOS-clean `EidoCal-PTQ v1.1.1+` (`44214fd`); evaluated against native BF16 teacher (`lm_head_sha256 = f2d3604e...`, `parity_ref_max_err = 0.0`, `allow_bf16_reduced_precision_reduction = false`, `no_mtp_verified = true`, `missing_tokens = 0`).
4. **IP & Naming Hygiene:** Zero private hostnames, private paths, IPv4 addresses, or retired codec tokens across all 11 published files (`./.git/hooks/pre-push` PASS).
