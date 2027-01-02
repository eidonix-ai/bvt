# Audit Verification — `GLM-5.4-BVT-HYB-E4M3-3.42bpw`

- **Audit Status:** **PASS**
- **Schema Validation:** `spec/receipt.schema.json` (Draft 2020-12) — **0 errors**
- **Source Archive Integrity:** 38/38 source files verified via `shasum -a 256 -c SHA256SUMS.txt` (`OK`)
- **Packaged Artifact Integrity:** All files in `experiments/models/glm54_754b_342bpw/` verified via `SHA256SUMS.txt` (`OK`)

## Independent Cross-Checks Performed
1. **Safety & ABI (`raw_gate0_receipt.json`):** `P1_8K_D2` SHA-256 `40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49`, `0` `compute-sanitizer --tool memcheck` errors, `0 B` local/stack spills, `0` `STL/LDL`, `0.0` circular roundtrip, `BVT4-008` (`v34 @ 3ee42186`) Regime-0 FP32 FMA verified across `26/26` decode cubins.
2. **Zero-Offset Clocks (`raw_nvml_offsets.json`, `raw_telemetry_summary.json`, `raw_telemetry_64k_summary.json`):** `nvml_gpc_vf_offset = 0` and `nvml_mem_vf_offset = 0` on all 4 GPUs; `300.0 W` Max-Q TDP cap explicitly disclosed (`0` non-idle throttle samples across `50,344` `64K` `1 Hz` samples).
3. **No-MTP KLD Verification:** Prometheus pre/post counters verified `speculative_rounds_delta = 0.0` and `missing_tokens = 0` across `OOD-15`, `EidoCat v2.2.0`, `eval_dev_384`, and sealed `eval_confirm_1152`. Every KLD/Top-1/CI figure in `receipt.json` and `REPORT.md` matches the raw JSON outputs verbatim.
4. **Authoritative `64K` Tier-2 Reasoning Verification:** Independently audited raw per-item `64K` (`max_new_tokens=65536`) JSONL logs (`60/60` AIME → `28/30` 2024 + `29/30` 2025 = `57/60 [95.00%]`, `lcap=3`, `0` errors; `198/198` GPQA → `176/198 [88.89%]`, `lcap=9`, `0` errors; `500/500` MATH-500 → `495/500 [99.00%]`, `lcap=0`, `0` errors, SIGALRM-free `math_verify`). Prior `16K` run (`55/60`, `163/198`, `493/500`) preserved transparently for comparison.
5. **IP Hygiene:** Verified zero private hostnames, private filesystem paths, retired codec tokens, or key material (`./.git/hooks/pre-push` PASS).
