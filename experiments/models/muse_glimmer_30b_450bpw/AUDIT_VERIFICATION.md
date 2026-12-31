# Independent Audit Verification — `Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.50bpw` (Phase 1 KLD + Uniform-64K Reasoning)

- **Auditor:** Coordinator independent verification against raw artifacts & frozen `spec/receipt.schema.json`
- **Date (UTC):** `2026-12-31`
- **Verdict:** **PASS**

## Verification Checklist
1. **Source Archive Integrity:** Phase 1 `25/25` files verified `OK`; Phase 2 Uniform-`64K` reasoning `22/22` files verified `OK` via `shasum -a 256 -c SHA256SUMS.txt`.
2. **Schema Validation:** `receipt.json` and `receipt_reasoning_64k.json` validate with `0` errors against `spec/receipt.schema.json` (`SCHEMA_PASS`).
3. **Phase 1 Raw JSON Parity (`6/6` Suites Exact Match):**
   - `wikitext2_2048_hw`: `KL = 0.017896` (`CI95 [0.017278, 0.018622]`), `Top-1 = 94.680%` (`2.82×` lower KLD than iso-bitrate `4.50 bpw Meta QAD NVFP4` `0.050552`)
   - `wikitext2_2048_a16`: `KL = 0.014543` (`CI95 [0.014031, 0.015136]`), `Top-1 = 95.240%`
   - `ood15_hw`: `KL = 0.026839` (`CI95 [0.015553, 0.040665]`), `Top-1 = 94.771%` (`2.43×` lower KLD than `4.50 bpw Meta QAD NVFP4` `0.065270`)
   - `ood15_a16`: `KL = 0.021811` (`CI95 [0.012624, 0.033141]`), `Top-1 = 95.245%`
   - `eval_dev_384_hw`: `KL = 0.018381` (`CI95 [0.017054, 0.019731]`), `Top-1 = 95.909%`
   - `eval_confirm_1152_hw` (SEALED): `KL = 0.018661` (`CI95 [0.017771, 0.019646]`), `Top-1 = 95.894%`
4. **Phase 2 Uniform-`64K` Official Reasoning Raw JSONL Parity (`N = 758`, greedy `T = 0.0`, `xhigh`, `0` QAD, `100%` bit-exact Option A prefix proof):**
   - `AIME 24+25` (`60` items): **`58/60 = 96.67%`** (`tr=1, lp_h=0, pf=1`).
   - `GPQA Diamond` (`198` items): **`178/198 = 89.90%`** (**exact tie with `16.0 bpw BF16`**, `+1` vs `HW MXFP8`, **`+4` vs iso-bitrate `Meta QAD NVFP4`**; `tr=4, lp_h=1, pf=4`).
   - `MATH-500` (`500` items, full `0→64K`): canonical `8ef59a64` **`478/500 = 95.60%`** (exact tie `BF16`); `uniform_symbolic_v1` **`498/500 = 99.60%`** (`+20/-0` flips, `+1` above `BF16` `497/500`; `tr=1, lp_h=1`).
   - **Pooled All-758 (`uniform_symbolic_v1`):** **`734/758 = 96.834%`** — **exact `734 = 734` tie with both `16.0 bpw BF16` (`p = 1.0000`) and `8.25 bpw HW MXFP8` (`p = 1.0000`) at `3.55×` compression & `0` QAD**, and **`+4` above iso-bitrate `Meta QAD NVFP4` (`730/758`)**.
5. **Safety & ABI Compliance:**
   - Frozen `HYB-E4M3` Coupled Vernier (`2.50 + 2.00`, `vernier_delta = 2`, `pair_msb_swap`, `P1_4K_D4` + `P2_4K_D4`, `4 + 4 = 8 KiB` SMEM, `0` QAD / `ptq_step0`, `effective_bpw = 4.502048`).
   - `compute-sanitizer --tool memcheck`: `0` errors.
   - Circular bit-pack roundtrip (`L00/L25/L51`): `EXACT_0.0`.
6. **IP & Hygiene Gate:** All internal paths/hostnames sanitized before staging (`0` private hostnames, private paths, retired codec tokens, or sensitive keys across all published files); `./.git/hooks/pre-push` `PASS`.
