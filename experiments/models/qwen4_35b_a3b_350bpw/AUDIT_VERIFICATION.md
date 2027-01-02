# Audit Verification — `Qwen4-35B-A3B-BVT-HYB-E4M3-3.50bpw`

- **Audit Status:** **PASS**
- **Schema Validation:** `spec/receipt.schema.json` (Draft 2020-12) — **0 errors**
- **Source Archive Integrity:** 13/13 source files verified via `shasum -a 256 -c SHA256SUMS.txt` (`OK`)
- **Packaged Artifact Integrity:** All files in `experiments/models/qwen4_35b_a3b_350bpw/` verified via `SHA256SUMS.txt` (`OK`)

## Independent Cross-Checks Performed
1. **Safety & Gate A (`raw_gate_a_parity.json`):** `P1_8K_D2` SHA-256 `40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49`, `0` `compute-sanitizer --tool memcheck` errors, `0 B` local/stack spills, `18/18` shard unpack checks `CUDA == CPU max_abs = 0.0e+00`, `L00 HW GEMM max_rel = 2.290e-07`, `L00 HW GEMV max_rel = 2.235e-04`, inhomog `row_scale` rel err `2.18e-07`.
2. **Exact Full-Vocab FP64 KLD (`raw_kld_results.json`):** Every figure (`WikiText-2` `7.3463 / 0.076138 / 89.212%`, `OOD-15` `0.055726 / 93.020% / PPL 3.7659`, `panel-v1` `0.043061`, `eval_dev_384` `ALL 0.106673 / COMPL 0.052455`) verified verbatim against raw JSON (`missing_tokens = 0`, `vocab_size = 248320`, `no_mtp_verified = true`, evaluated directly from written native `hyb_n32k64` shards).
3. **Zero-Offset Clocks (`raw_nvml_telemetry.json`):** `nvml_gpc_vf_offset = 0` (`rc=0`), `zero_offset_verified = true`, unified LPDDR5X GB10 NVML `NOT_SUPPORTED` fields explicitly disclosed.
4. **IP Hygiene:** Verified zero private hostnames, private filesystem paths, retired codec tokens, or key material (`./.git/hooks/pre-push` PASS).
