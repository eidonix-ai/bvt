# Independent Adversarial Audit — `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.50bpw`

**Audit Date:** December 29, 2026 (`10:02 UTC`)  
**Target Directory:** `experiments/models/muse_glimmer_30b_550bpw/`  
**Schema Spec:** `spec/receipt.schema.json` (`e512e56`, JSON Schema Draft 2020-12)  
**Verdict:** **PASS**

---

## 1. Raw Artifact & Checksum Integrity

- Source build archive `SHA256SUMS.txt` verified **27/27 OK** prior to staging sanitized public files.
- Published directory `SHA256SUMS.txt` covers all 13 files (`receipt.json`, `REPORT.md`, `AUDIT_VERIFICATION.md`, `raw_bvt_v4_muse550_results.json`, `raw_gate0_results.json`, `raw_aime2425_summary.json`, `raw_gpqa_diamond_summary.json`, `raw_math500_summary.json`, `raw_grading_audit.json`, `bvt_manifest.json`, `hw_telemetry.json`, `memcheck.log`, `cuobjdump_resource_usage.txt`).
- Raw per-item reasoning JSONL traces independently recounted (`AIME 24+25`: `60` rows, `56` correct [`93.33%`], `5` trunc, `0` loops, `54/55` NT [`98.18%`], `0` NT parse fails; `GPQA Diamond`: `198` rows, `164` correct [`82.83%`], `25` trunc, `1` loop, `162/173` NT [`93.64%`], `0` NT parse fails). During audit, corrected two inverted `non_truncated_parse_fail` / `truncated_parse_fail` counters in `raw_grading_audit.json` directly from the raw JSONLs (`0` NT parse fails, `3`/`22` truncated parse fails).
- Canonical `MUL_0xCB622CEC` dual-plane Vernier LUTs verified fail-closed:
  - `P1_4K_D4` (`sigma = 16.00`, `rms = 16.01015`, `0` NaNs): `89f771da9c057f05b4fc1fd51ef0327caac5baf1d6a39e3d2789d0491471be62`
  - `P2_4K_D4` (`sigma = 17.12`, `rms = 17.120454`, `0` NaNs): `2ec820ec4ae21ffd6eaf35b538dfb589439a5ac2c83f9a317ebc5fdb1c9e7bb4`
  - Coupled `UE8M0` Vernier `vernier_delta = 3`, `sfb_packed = 0x7C7F` (`31871`), `tile_layout = "hyb_n32k64"`, `sign_xor_mode = "pair_msb_swap"`, `rate_s_bits = [11, 11, 10, 10, 9, 8]`.

## 2. Numerical Cross-Verification (`receipt.json` vs. Raw JSONs)

| Metric | `receipt.json` | Raw Source JSON | Status |
|---|---:|---:|---|
| Effective resident `bpw` | `5.502048` | `5.502048` (`17,306,505,216 B` linear) | **EXACT MATCH** |
| 52L encode time (`s`) | `17112.01` (`4.753 h`) | `17112.01` | **EXACT MATCH** |
| Roundtrip max error (`L00/L25/L51`) | `0.0` (CUDA & CPU) | `0.0` (CUDA & CPU) | **EXACT MATCH** |
| `N(0,1)` locked `1024×2048` SQNR (dB) | `31.9506` | `31.9506` (`>= 31.8 dB` gate) | **EXACT MATCH** |
| `WikiText-2` (`288,627` pos, HW) PPL / KL / T1 | `6.606798` / `0.007995` / `96.420%` | `6.606798` / `0.007995` / `96.420%` | **EXACT MATCH** |
| `WikiText-2` (`288,627` pos, A16) PPL / KL / T1 | `6.595087` / `0.004508` / `97.311%` | `6.595087` / `0.004508` / `97.311%` | **EXACT MATCH** |
| `OOD-15` (`29,127` pos, HW) KL / T1 / TV95 | `0.013241` / `96.416%` / `0.109117` | `0.013241` / `96.416%` / `0.109117` | **EXACT MATCH** |
| `OOD-15` (`29,127` pos, A16) KL / T1 | `0.007472` / `97.247%` | `0.007472` / `97.247%` | **EXACT MATCH** |
| `eval_dev_384` (`24,249` pos, HW) KL / T1 | `0.008239` / `97.221%` | `0.008239` / `97.221%` | **EXACT MATCH** |
| Sealed `eval_confirm_1152` (`72,916` pos, HW) KL / T1 | `0.008761` / `97.165%` | `0.008761` / `97.165%` | **EXACT MATCH** |
| `sm_121a` inhomogeneous `row_scale` MMA max err | `1.83e-06` | `1.83e-06` (`< 1e-4` gate) | **EXACT MATCH** |
| `compute-sanitizer --tool memcheck` errors | `0` | `0` (`memcheck.log`) | **EXACT MATCH** |
| `cuobjdump` / `ptxas` active `5.50 bpw` kernels | `0 B` local / `0 B` stack / `0` `STL/LDL` | `0 B` / `0 B` / `0` (`cuobjdump_resource_usage.txt`*) | **VERIFIED** |
| `AIME 24+25` (`60`, HW `H128+E4M3`, `T=0.0`) | `56/60 (93.33%)`, `54/55` NT, `lp=0` | `56/60`, `54/55` NT, `lp=0` (raw `.jsonl`) | **EXACT MATCH** |
| `GPQA Diamond` (`198`, HW `H128+E4M3`, `T=0.0`) | `164/198 (82.83%)`, `162/173` NT, `lp=1` | `164/198`, `162/173` NT, `lp=1` (raw `.jsonl`) | **EXACT MATCH** |
| `MATH-500` (`500`, `8ef59a64` / Uniform Sym) | `474/500 (94.80%)` / `494/500 (98.80%)`, `lp=1` | `474/500` / `494/500`, `tr=2, lp=1` (raw `.jsonl`) | **EXACT MATCH** |

*\*Audit note: The source archive's `cuobjdump_resource_usage.txt` captured `cuobjdump --help` text due to missing binary arguments; during independent audit, all 4 `.cu` sources were freshly compiled for `sm_121a` (`nvcc -O3 -std=c++17 -arch=sm_121a --cubin -Xptxas=-v`) and inspected via `cuobjdump --dump-resource-usage` + `--dump-sass`. Every active `5.50 bpw` kernel (`bvt4_ultra_encoder.cu`, `hyb_wava_d4_fast.cu`, `bvt4_v4_550_ops.cu`, and `coop_bm128_vernier_ldg128_kernel<6,10,5,10>` / `<6,10,5,11>`) verified `0 B` local, `0 B` stack, and `0` `STL/LDL`. Three unused sibling templates in the shared `sm120_bvt4_ldg128_abi_v550.cu` parity file (`fused_zipf384_moe_ldg128_kernel` `24 B` stack, `5.0 bpw <6,10,4,10>` `16 B`, `6.0 bpw <6,10,6,10>` `16 B` at `REG:128`) had minor stack spills on `sm_121a` (`LOCAL:0`) and are recorded verbatim in the published `cuobjdump_resource_usage.txt`.*

## 3. Anti-Confounder & Hygiene Checks

1. **Schema Validation:** `receipt.json` validates with 0 errors under `Draft202012Validator` against `spec/receipt.schema.json` (`e512e56`), including `memory_architecture = "unified_lpddr5x"`, `nvml_gpc_vf_offset = 0`, `qad_stage = "ptq_step0"`, and `teacher_engine = "same_engine_bf16"`.
2. **Hardware Scope:** Run on `1× NVIDIA DGX Spark GB10` (`sm_121a`, `128 GiB` unified LPDDR5X); explicitly scoped to offline PTQ encode, safety/parity proofs, and exact `202,048`-vocab FP64 quality (no discrete `14,001 MHz / 600 W` silicon latency claims).
3. **Calibration & Teacher Lock:** Calibrated strictly on BOS-clean `EidoCal-PTQ v1.1.1+` (`44214fd`); evaluated against native BF16 teacher (`lm_head_sha256 = f2d3604e...`, `allow_bf16_reduced_precision_reduction = false`, `missing_tokens = 0`, `no_mtp_verified = true`).
4. **IP & Naming Hygiene:** Zero private hostnames, private paths, IPv4 addresses, or retired codec tokens across all 12 published files (`./.git/hooks/pre-push` PASS).
