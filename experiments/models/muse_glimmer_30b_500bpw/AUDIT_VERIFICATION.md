# Independent Audit Verification — `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.00bpw`

- **Auditor:** Coordinator independent verification against raw artifacts & frozen `spec/receipt.schema.json`
- **Date (UTC):** `2026-12-29`
- **Verdict:** **PASS**

## Verification Checklist
1. **Source Archive Integrity:** `26/26` files verified `OK` via `shasum -a 256 -c SHA256SUMS.txt`.
2. **Schema Validation:** `receipt.json` validates with `0` errors against `spec/receipt.schema.json` (`SCHEMA_PASS`).
3. **Raw JSON Parity (`6/6` Suites Exact Match):**
   - `wikitext2_2048_hw`: `KL = 0.011466` (`CI95 [0.011039, 0.011970]`), `PPL = 6.616023` (`BF16 = 6.560333`, `Δ = +0.055690`), `Top-1 = 95.749%`
   - `wikitext2_2048_a16`: `KL = 0.008010` (`CI95 [0.007717, 0.008352]`), `PPL = 6.600552` (`Δ = +0.040219`), `Top-1 = 96.393%`
   - `ood15_hw`: `KL = 0.017003` (`CI95 [0.010160, 0.025352]`), `Top-1 = 95.678%`
   - `ood15_a16`: `KL = 0.011855` (`CI95 [0.007049, 0.017736]`), `Top-1 = 96.388%`
   - `eval_dev_384_hw`: `KL = 0.012164` (`CI95 [0.011272, 0.013079]`), `Top-1 = 96.746%`
   - `eval_confirm_1152_hw` (SEALED): `KL = 0.012281` (`CI95 [0.011711, 0.012918]`), `Top-1 = 96.684%`
4. **Safety & ABI Compliance:**
   - Frozen `HYB-E4M3` Coupled Vernier (`2.50 + 2.50`, `vernier_delta = 2`, `pair_msb_swap`, `P1_4K_D4` `89f771da...` + `P2_4K_D4` `2ec820ec...`, `4 + 4 = 8 KiB` SMEM, `0` QAD / `ptq_step0`, `effective_bpw = 5.002048`).
   - `compute-sanitizer --tool memcheck`: `MEMCHECK_SELFTEST_500_OK`, `0` errors.
   - Circular bit-pack roundtrip (`L00/L25/L51`): `EXACT_0.0`.
5. **IP & Hygiene Gate:** `0` private hostnames, private paths, retired codec tokens, or sensitive keys across all published files; `./.git/hooks/pre-push` `PASS`.
