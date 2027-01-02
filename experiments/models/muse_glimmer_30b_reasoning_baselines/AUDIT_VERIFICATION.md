# Independent Adversarial Audit — `Muse-Glimmer-1.5-30B` Complete 5-Arm Reasoning Suite

**Audit Date:** December 29, 2026 (`10:02 UTC`)  
**Target Directory:** `experiments/models/muse_glimmer_30b_reasoning_baselines/`  
**Verdict:** **PASS**

---

## 1. Raw Artifact & Checksum Integrity

- Source 5-arm archive `SHA256SUMS.txt` verified **78/78 OK** across all 15 untouched raw `.jsonl`/`.jsonl.gz` prediction files (`5` arms × `3` benchmarks = `3,790` evaluations), summary JSONs, harness scripts, and uniform symbolic-equivalence audit artifacts.
- All 3 baseline arms (`bf16`, `hw_mxfp8`, `meta_qad_nvfp4`) × all 3 benchmarks (`aime2425`, `gpqa_diamond`, `math500`) plus both frozen BVT v4 arms (`4.00 bpw`, `5.50 bpw`) were independently verified against untouched raw prediction traces:

| Arm | `AIME 24+25` (`60`) | `GPQA Diamond` (`198`) | `MATH-500` (`8ef59a64`) | `MATH-500` (Uniform Sym) | `MATH-500` `tr / lp / NT-pf` | Status |
|---|---:|---:|---:|---:|---:|---|
| `bf16` | `56/60 (93.33%)` | `164/198 (82.83%)` | `478/500 (95.60%)` | `497/500 (99.40%)` | `1 / 0 / 0` | **EXACT MATCH** |
| `hw_mxfp8` | `54/60 (90.00%)` | `168/198 (84.85%)` | `480/500 (96.00%)` | `498/500 (99.60%)` | `1 / 0 / 0` | **EXACT MATCH** |
| `meta_qad_nvfp4` | `53/60 (88.33%)` | `163/198 (82.32%)` | `479/500 (95.80%)` | `498/500 (99.60%)` | `2 / 1 / 0` | **EXACT MATCH** |
| `bvt_v4_hyb_e4m3_550bpw_hw` | `56/60 (93.33%)` | `164/198 (82.83%)` | `474/500 (94.80%)` | `494/500 (98.80%)` | `2 / 1 / 0` | **EXACT MATCH** |
| `bvt_v4_hyb_e4m3_400bpw_hw` | `54/60 (90.00%)` | `158/198 (79.80%)` | `478/500 (95.60%)` | `498/500 (99.60%)` | `2 / 0 / 0` | **EXACT MATCH** |

## 2. Uniform Symbolic-Equivalence Grader & Hygiene Checks

- Audited `math500_uniform_5arm_audit.py` source line-by-line: **zero item-ID hardcoding** (8 strictly general LaTeX/SymPy canonicalization rules applied identically across all `2,500` responses; `0` negative flips; all `21` flipped problem patterns manually verified mathematically equivalent).
- Local filesystem paths (`model_dir`, `input_jsonl`, local hostnames) normalized to canonical model IDs and relative filenames while preserving input SHA-256 digests verbatim.
- Zero private hostnames, private paths, IPv4 addresses, or retired codec tokens (`./.git/hooks/pre-push` PASS).
- Published `SHA256SUMS.txt` covers all 14 files in `experiments/models/muse_glimmer_30b_reasoning_baselines/` (`14/14 OK`).
