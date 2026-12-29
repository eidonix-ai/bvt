# Independent Audit Verification — `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-6.00bpw`

- **Auditor:** Coordinator independent verification against raw artifacts & frozen `spec/receipt.schema.json`
- **Date (UTC):** `2026-12-29`
- **Verdict:** **PASS**

## Verification Checklist
1. **Source Archive Integrity:** `29/29` files verified `OK` via `shasum -a 256 -c SHA256SUMS.txt`.
2. **Schema Validation:** `receipt.json` validates with `0` errors against `spec/receipt.schema.json` (`SCHEMA_PASS`).
3. **Raw JSON Parity (`6/6` Suites Exact Match):**
   - `wikitext2_2048_hw`: `KL = 0.006569` (`CI95 [0.006339, 0.006832]`), `Top-1 = 96.784%` (`7.70×` lower than `4.50 bpw Meta QAD NVFP4`)
   - `wikitext2_2048_a16`: `KL = 0.003004` (`CI95 [0.002901, 0.003125]`), `Top-1 = 97.812%`
   - `ood15_hw`: `KL = 0.011005` (`CI95 [0.006785, 0.016144]`), `Top-1 = 96.766%`
   - `ood15_a16`: `KL = 0.005097` (`CI95 [0.003294, 0.007308]`), `Top-1 = 97.693%`
   - `eval_dev_384_hw`: `KL = 0.007133` (`CI95 [0.006636, 0.007642]`), `Top-1 = 97.431%`
   - `eval_confirm_1152_hw` (SEALED): `KL = 0.007360` (`CI95 [0.007039, 0.007704]`), `Top-1 = 97.363%`
4. **Safety & ABI Compliance:**
   - Frozen `HYB-E4M3` Coupled Vernier (`3.00 + 3.00`, `vernier_delta = 3`, `pair_msb_swap`, `P1_4K_D4` + `P2_4K_D4`, `4 + 4 = 8 KiB` SMEM, `0` QAD / `ptq_step0`, `effective_bpw = 6.002048`).
   - `compute-sanitizer --tool memcheck`: `0` errors.
   - Circular bit-pack roundtrip (`L00/L25/L51`): `EXACT_0.0`.
5. **IP & Hygiene Gate:** `0` private hostnames, private paths, retired codec tokens, or sensitive keys across all published files; `./.git/hooks/pre-push` `PASS`.
