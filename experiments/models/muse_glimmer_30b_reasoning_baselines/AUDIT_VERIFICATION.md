# Independent Adversarial Audit — `Muse-Glimmer-1.5-30B` 3-Arm Reasoning Baselines

**Audit Date:** December 29, 2026 (`04:28 UTC`)  
**Target Directory:** `experiments/models/muse_glimmer_30b_reasoning_baselines/`  
**Verdict:** **PASS**

---

## 1. Raw Artifact & Checksum Integrity

- Source archive `SHA256SUMS.txt` verified **21/21 OK** across all benchmark JSONLs, gzipped per-item prediction logs, summaries, and harness scripts.
- All 6 gzipped raw prediction files (`bf16`, `hw_mxfp8`, `meta_qad_nvfp4` × `aime2425`, `gpqa_diamond`) were independently decompressed and re-counted:

| Arm | Benchmark | Unique IDs | Raw Re-Count Correct | Summary JSON Correct | Trunc / Loop | Status |
|---|---|---:|---:|---:|---:|---|
| `bf16` | `aime2425` | `60/60` | `56` (`93.33%`) | `56` (`93.33%`) | `3 / 0` | **EXACT MATCH** |
| `bf16` | `gpqa_diamond` | `198/198` | `164` (`82.83%`) | `164` (`82.83%`) | `24 / 0` | **EXACT MATCH** |
| `hw_mxfp8` | `aime2425` | `60/60` | `54` (`90.00%`) | `54` (`90.00%`) | `5 / 0` | **EXACT MATCH** |
| `hw_mxfp8` | `gpqa_diamond` | `198/198` | `168` (`84.85%`) | `168` (`84.85%`) | `21 / 0` | **EXACT MATCH** |
| `meta_qad_nvfp4` | `aime2425` | `60/60` | `53` (`88.33%`) | `53` (`88.33%`) | `6 / 0` | **EXACT MATCH** |
| `meta_qad_nvfp4` | `gpqa_diamond` | `198/198` | `163` (`82.32%`) | `163` (`82.32%`) | `23 / 1` | **EXACT MATCH** |

## 2. Sanitization & Hygiene Checks

- Local filesystem paths (`model_dir`, `input_jsonl`) in the 6 published summary JSONs were normalized to canonical model IDs (`meta-models/Muse-Glimmer-1.5-30B`, `meta-models/Muse-Glimmer-1.5-30B-NVFP4`) and relative benchmark filenames (`benchmarks/aime2425_60.jsonl`, `benchmarks/gpqa_diamond_198.jsonl`) with identical SHA-256 input digests preserved verbatim.
- Zero private hostnames, private paths, IPv4 addresses, or retired codec tokens (`./.git/hooks/pre-push` PASS).
- Published `SHA256SUMS.txt` covers all 9 files in `experiments/models/muse_glimmer_30b_reasoning_baselines/` (`9/9 OK`).
