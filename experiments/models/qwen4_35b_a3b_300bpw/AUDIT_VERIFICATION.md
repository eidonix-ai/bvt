# Independent Audit Verification — `Qwen4-35B-A3B-BVT-HYB-E4M3-3.00bpw` (Phase 1 KLD + Phase 2 Uniform-64K Reasoning)

- **Auditor:** Coordinator independent verification against raw artifacts & frozen `spec/receipt.schema.json`
- **Date (UTC):** `2026-12-31`
- **Verdict:** **PASS**

## Verification Checklist
1. **Source Archive Integrity:** Phase 1 `20/20` files verified `OK`; Phase 2 reasoning `37/37` files verified `OK` via `shasum -a 256 -c SHA256SUMS.txt`.
2. **Schema Validation:** Sanitized `receipt.json` and `receipt_reasoning.json` validate with `0` errors against `spec/receipt.schema.json` (`SCHEMA_PASS`).
3. **Phase 1 Raw JSON Parity (Exact Full `248,320`-Vocab FP64 vs Frozen Same-Engine BF16 Teacher, `self-KL = 0.0`):**
   - `WikiText-2` (`296,815` pos): `PPL = 7.3766` (`BF16 = 7.2891`, `+1.20%`), `KL = 0.113026` (`CI95 [0.110330, 0.115808]`), `Top-1 = 86.988%` (`-50.58%` KLD vs `2.50bpw`, `P = 1.0000`)
   - `OOD-15` (`30,530` pos): `KL = 0.082735` (`CI95 [0.057576, 0.113189]`), `Top-1 = 91.422%`, `PPL = 3.8037` (`-42.17%` KLD vs `2.50bpw`, `P = 1.0000`)
   - `panel-v1` (`12,276` pos): `live_kl = 0.059981`, `Top-1 = 91.634%` (`-38.81%` vs `2.50bpw`)
   - `eval_dev_384` (`321` rows): `ALL = 0.136690` (`CI95 [0.119238, 0.156432]`, `Top-1 = 89.593%`, `-30.18%` vs `2.50bpw`) | `COMPL = 0.075735` (`CI95 [0.067683, 0.084033]`, `Top-1 = 91.677%`, `-43.11%` vs `2.50bpw`)
4. **Phase 2 Official Reasoning Raw JSONL Parity (`N = 758`, pinned `T = 0.7`, `top_p = 0.95`, `top_k = 20`, `seed = 42`, `0` QAD):**
   - `AIME 24+25` (`60` items): `16K` `49/60` (`tr=8`), `32K` `53/60` (`tr=4`), `64K` **`53/60 = 88.33%`** (`CI95 [77.82, 94.23]`, `tr=4, lp=0, non_trunc_pf=0`).
   - `GPQA Diamond` (`198` items): `16K` `153/198` (`77.27%`, `tr=31`), `64K` **`168/198 = 84.85%`** (`CI95 [79.19, 89.18]`, `+15` rescued, Physics `80/86 = 93.02%` `0` tr/`0` lp; `tr=9, lp=3, non_trunc_pf=0`).
   - `MATH-500` (`500` items, `493 @ 32K + 7 @ 64K`, `tr=0, lp=0, pf=0`): canonical `8ef59a64` **`431/500 = 86.20%`**; `uniform_symbolic_v1` **`486/500 = 97.20%`** (`+55/-0` flips, `0` item-ID hardcoding, beats `BF16` `485/500 = 97.00%`).
   - Pooled All-758 (`uniform_symbolic_v1`): Matched (`AIME 32K / GPQA 16K / MATH-500`) **`692/758 = 91.29%`** (`99.43%` of matched `BF16` `696/758`, McNemar `p = 0.659`); Uncapped `64K` **`707/758 = 93.27%`** (`CI95 [91.26, 94.85]`, `0/745` non-trunc parse fails).
5. **Safety & ABI Compliance:**
   - Frozen `HYB-E4M3` Uniform `R300` (`effective_bpw = 3.015671`, `tile_layout = hyb_n32k64`, `sign_xor_mode = hash_msb_d2`, `P1_8K_D2 = 40a28527...`, `0` QAD / `ptq_step0`).
   - `compute-sanitizer --tool memcheck`: `0` errors; `0 B` spills across `88` `sm_121a` kernels; `0.0` circular bit-pack roundtrip across all 6 rates and 40L encode.
6. **IP & Hygiene Gate:** Legacy alias strings normalized to canonical `LUT-E4M3` / `1MAD-E4M3` names; `0` forbidden strings; `./.git/hooks/pre-push` `PASS`.
