# Audit Verification — `Ling-3.3-flash-BVT-HYB-E4M3-3.55bpw`

- **Audit Status:** **PASS**
- **Schema Validation:** `spec/receipt.schema.json` (Draft 2020-12) — **0 errors**
- **Source Archive Integrity:** 24/24 source files verified via `shasum -a 256 -c SHA256SUMS.txt` (`OK`)
- **Packaged Artifact Integrity:** All files in `experiments/models/ling33_flash_355bpw/` verified via `SHA256SUMS.txt` (`OK`)

## Independent Cross-Checks Performed
1. **Safety & ABI (`raw_gate0_receipt.json`):** `P1_8K_D2` SHA-256 `40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49`, `0.0` bit-exact circular roundtrip across all 6 rates (`rate_0..rate_7`), `0` `compute-sanitizer --tool memcheck` errors, `0 B` local/stack spills across `26/26` `BVT4-008` `v34` decode cubins, live `bvt33 v34` parity verified on `L04` (`clamp=0`) and `L64` (`clamp=10`).
2. **Zero-Offset Clocks (`raw_nvml_offsets.json`, `raw_telemetry_summary.json`):** `nvml_gpc_vf_offset = 0` and `nvml_mem_vf_offset = 0` on all 4 GPUs; `300.0 W` Max-Q TDP explicitly disclosed; `0` non-idle throttle samples across encode, qual, `16K`, and `64K` `1 Hz` telemetry logs.
3. **No-MTP KLD Verification:** Prometheus pre/post counters verified `spec_delta = 0.0` across all 18 speculative/draft/MTP counters; `kl_pos_mean = 0.035049`, `top1_pct = 92.864%` verified verbatim against `raw_kld_fp8_eval_dev.json`.
4. **Authoritative `64K` Tier-2 Reasoning Verification:** Independently audited raw per-item `64K` (`max_new_tokens=65536`) JSONL logs (`60/60` AIME → `28/30` 2024 + `29/30` 2025 = `57/60 [95.00%]`, `lcap=3`, `0` errors; `198/198` GPQA → `178/198 [89.90%]`, `lcap=10`, `0` errors; `500/500` MATH-500 → `489/500 [97.80%]`, `lcap=1`, `0` errors, SIGALRM-free `math_verify`). Prior `16K` run (`53/60`, `155/198`, `484/500`) preserved transparently for comparison.
5. **IP Hygiene:** Verified zero private hostnames, private filesystem paths, retired codec tokens, or key material (`./.git/hooks/pre-push` PASS).
