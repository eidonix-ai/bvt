# Independent Adversarial Audit — `NemoChonk-Flash-422B-BVT-HYB-E4M3-2.75bpw`

**Audit Date:** December 29, 2026 (`02:27 UTC`)  
**Target Directory:** `experiments/models/flash422b_275bpw/`  
**Schema Spec:** `spec/receipt.schema.json` (`e512e56`, JSON Schema Draft 2020-12)  
**Verdict:** **PASS**

---

## 1. Raw Artifact & Checksum Integrity

- Source archive `SHA256SUMS.txt` verified **21/21 OK** prior to staging sanitized public files (multi-MB raw 1 Hz CSV telemetry dumps and full-text generation JSONLs remain archived locally; compact verified JSON summaries, NVML offset dumps, and Gate 0 receipts are published here).
- Published directory `SHA256SUMS.txt` covers all 10 files (`receipt.json`, `REPORT.md`, `AUDIT_VERIFICATION.md`, `raw_l0_gate_receipt.json`, `raw_alloc_summary.json`, `raw_kld_eval_dev_384.json`, `raw_kld_eval_confirm_1152.json`, `raw_speed_needles_gateb.json`, `raw_nvml_offsets.json`, `raw_tier2_reasoning_summary.json`, `raw_needles_gateb_toolcall.json` — 11 files verified exact).
- Canonical LUT verified fail-closed: `P1_8K_D2` (`MUL_0xCB622CEC`) `sha256 = 40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49`.

## 2. Numerical Cross-Verification (`receipt.json` vs. Raw Source Files)

| Metric | `receipt.json` | Raw Source Artifact | Status |
|---|---:|---:|---|
| Effective resident `bpw` (`390.98B` routed) | `2.75` | `2.75` (`raw_alloc_summary.json`) | **EXACT MATCH** |
| Gate 0 roundtrip across 6/6 rates (`0,1,3,5,6,7`) | `0.0` | `0.0` (`raw_l0_gate_receipt.json`) | **EXACT MATCH** |
| Gate 0 inhomog `row_scale` & Split-K parity | `0.0` | `0.0` (`raw_l0_gate_receipt.json`) | **EXACT MATCH** |
| Live `Bvt33` `R0/R1/R2` cos parity | `0.9995 / 0.9995 / 0.9995` | `0.999537 / 0.999463 / 0.999470` | **EXACT MATCH** |
| `eval_dev_384` (Col B `KL_lumped`, No-MTP) | `0.037876` / `94.935%` | `0.037876` / `94.935%` (`raw_kld_eval_dev_384.json`) | **EXACT MATCH** |
| Sealed `eval_confirm_1152` (Col B `KL_lumped`, No-MTP) | `0.038492` / `94.854%` | `0.038492` / `94.854%` (`raw_kld_eval_confirm_1152.json`) | **EXACT MATCH** |
| `AIME 24+25` (`n=60`, re-counted from raw JSONL) | `59 / 60 (98.33%)`, `0` err | `60` uniq IDs, `59` correct, `0` err (`aime.jsonl`) | **EXACT MATCH** |
| `GPQA Diamond` (`n=198`, re-counted from raw JSONL) | `176 / 198 (88.89%)`, `0` err | `198` uniq IDs, `176` correct, `0` err (`gpqa_diamond.jsonl`) | **EXACT MATCH** |
| Needles (`8K/32K/128K`) / Tool-Call / Multi-Turn | `3/3 PASS` / `PASS (0 err)` | `3/3` `FALCON-*` / `gpu_id=2` / `7500 ALBATROSS` | **EXACT MATCH** |
| Cold Prefill (`8K / 32K / 128K`, `2× 300 W`) | `5209.4 / 6068.4 / 6195.4` | `5209.4 / 6068.4 / 6195.4` (`raw_speed_needles_gateb.json`) | **EXACT MATCH** |
| Sustained `MTP-5` Decode (`C=1/4/8/32`, `2× 300 W`) | `110.9 / 292.4 / 439.3 / 868.3` | `110.9 / 292.4 / 439.3 / 868.3` | **EXACT MATCH** |
| NVML VF offsets (`GPU 0 & 1`) | `mem=0, gpc=0` | `mem=0, gpc=0` (`raw_nvml_offsets.json`) | **EXACT MATCH** |

## 3. Audit Corrections & Anti-Confounder Checks

1. **Two Exact Raw-Telemetry Corrections Applied During Audit:**
   - `hardware.power_default_limit_w`: corrected from `300.0` to **`600.0`** (with `power_limit_w = 300.0`) to match the raw 1 Hz NVML CSV (`power.limit = 300.00 W, power.default_limit = 600.00 W`) verbatim; explicitly added `hardware.memory_architecture = "discrete_vram"`.
   - `metrics.serving.topology.kv_cache_tokens`: corrected from `1,720,320` (`No-MTP` capacity) to **`1,687,552`** under `mtp_depth = 5` (matching `metrics_mtp5_post.prom` verbatim, with `kv_cache_tokens_no_mtp = 1720320` recorded alongside).
2. **Schema & Hygiene Validation:** `receipt.json` validates with 0 errors under `Draft202012Validator` against `spec/receipt.schema.json` (`e512e56`); Col B `kl_lumped` is explicitly preserved and never mixed with Col A full-vocab KLD; zero private hostnames, private paths, or retired codec tokens (`./.git/hooks/pre-push` PASS).
