# Muse-Glimmer-1.5-30B BVT v4 HYB-E4M3 `4.00 bpw` (`Single-Plane R400`, `eff_bpw=4.002048` = `48.5%` MXFP8, `0` QAD, `--hw-act-h128-e4m3`) — Complete Uniform `64K` (`758`-Item) Archive

- **Hardware / Engine:** `DGX Spark GB10` physical GPU `0` (`NVIDIA DGX Spark GB10`, `sm_121a`, `128 GiB` unified LPDDR5X, `nvml_gpc_vf_offset=0`), OOM-safe `eval_reasoning_continue.py` (`39c28fba`) importing locked `muse_engine.py` (`818a9858`), `eval_reasoning.py` (`81623b64`), and `grading.py` (`8ef59a64`, `sympy 1.14.0`), plus unmodified repo `uniform_symbolic_v1` (`math500_uniform_5arm_audit.py` `90f5f65c`, zero item-ID hardcoding) and `audit_and_merge_arm.py` (`59da5f54`).
- **Model Checkpoint (Read-Only Local NVMe):** `DGX Spark GB10:<sanitized_local_ckpt> (`Single-Plane R400`, `rate_id=7`, `tile_layout="hyb_n32k64"`, `sign_xor_mode="hash_msb_d2"`, `P1_8K_D2` `40a28527...`, `eff_bpw=4.002048` = `48.5%` of `8.25 bpw` MXFP8 / `0.50 bpw` smaller than `4.50 bpw` Meta QAD `NVFP4`, `0` QAD, `--hw-act-h128-e4m3`).
- **Option A Protocol:** Exact `16,384 -> 65,536` prefix prefill continuation (`B=32`, `--prefill-chunk-size 128`, read-before-write SWA-2048 ring-buffer fix, `compact_tail=False`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `empty_cache()` every `512` steps, `T=0.0`, `top_p=0.95`, `top_k=64`, `reasoning_effort="xhigh"`, `seed_base=20261228`, `current_date="2026-12-28"`) across **ALL `36` `16K`-truncated items** (`6` AIME + `28` GPQA + `2` MATH-500; `26,028.53 s` combined wall time, `598,404` new tokens emitted, `22.99 tok/s` aggregate).
  - **Gate 1 Prefix Roundtrip Audit (`gate1_prefix_audit.json`):** **`35/36` (`97.2%`)** passed exact `16,384`-token roundtrip (`continue_16384_to_64k`, `decode_roundtrip_exact=true`, `no_double_bos=true`); **`1/36`** (`gpqa_diamond_186`, `reencoded_len=16,383`, `decode_roundtrip_exact=true`, `no_double_bos=true` — identical BPE boundary merge as `HW MXFP8` & `Meta QAD NVFP4`) automatically fell back to a clean full `0 -> 65,536` decode from scratch (`fallback_scratch`) and **recovered `OK` at `14,778` tokens**.
  - Merged onto untouched canonical `16K` raw `.jsonl`s (`aime2425` `cd879b82`, `gpqa_diamond` `61009430`, `math500` `b86661d4`): `60 + 198 + 500 = 758` unique items, zero duplicate IDs, zero missing IDs, **`0/753 (0.00%)` non-truncated parse fails**.

---

## 1. Complete Audited `64K` Results (`758` Items — Dual Grading)

| Benchmark | `16K` (`8ef59a64` / `uniform_v1`) | **`64K` (`8ef59a64`)** | **`64K` (`uniform_symbolic_v1`)** | 95% Wilson CI (`8ef` / `uniform_v1`) | `64K` Tr / Lp_h / PF | `64K` Mean / P95 / Max Tok |
|---|---:|---:|---:|---|---:|---|
| **AIME 24+25 (`60`)** | `54/60` (`90.00%`) | **`59/60` (`98.33%`)** | **`59/60` (`98.33%`)** | `[91.14, 99.71]%` | `0 / 0 / 0` | `6,998 / 23,227 / 46,041` |
| **GPQA Diamond (`198`)** | `158/198` (`79.80%`) | **`172/198` (`86.87%`)** | **`172/198` (`86.87%`)** | `[81.46, 90.88]%` | `5 / 1 / 5` | `8,202 / 33,508 / 65,536` |
| **MATH-500 (`500`)** | `478` / `498` (`95.60%` / `99.60%`) | **`479/500` (`95.80%`)** | **`499/500` (`99.80%`)** | `[93.66, 97.24]%` / `[98.88, 99.96]%` | `0 / 0 / 0` | `1,268 / 4,008 / 30,557` |
| **Pooled `AIME+GPQA (258)`** | `212/258` (`82.17%`) | **`231/258` (`89.53%`)** | **`231/258` (`89.53%`)** | `[85.20, 92.71]%` | `5 / 1 / 5` | — |
| **Pooled `ALL 758`** | `690` / `710` (`91.03%` / `93.67%`) | **`710/758` (`93.67%`)** | **`730/758` (`96.31%`)** | `[91.70, 95.19]%` / `[94.71, 97.43]%` | `5 / 1 / 5` | — |

### Subgroups & Highlights
- **`AIME 24+25 (60)`:** **`59/60 = 98.33%`** (`AIME 24: 29/30 [96.67%]`, **`AIME 25: 30/30 [100.00%]`**), **`6/6 (100.0%)` `16K`-truncated recovered `OK`**, `0` trunc, `0` loops, `0` parse fails (`+5` net vs `16K`, `p=0.0625`). **Exact `0:0` item-for-item tie with `16.0 bpw BF16 64K` (`59/60`), `HYB 5.50bpw 64K` (`59/60`), and `HYB 6.00bpw 64K` (`59/60`)**, beating **`HW MXFP8 64K` (`58/60`)**, **`Meta QAD NVFP4 64K` (`58/60`)**, and **`HYB 4.50bpw 64K` (`58/60`)**!
- **`GPQA Diamond (198)`:** **`172/198 = 86.87%`** (**Physics `83/86 [96.51%]`, `0` trunc**; Chemistry `75/93 [80.65%]`, `4` trunc; Biology `14/19 [73.68%]`, `1` trunc), `15/28` `16K`-truncated recovered `OK` (including `gpqa_diamond_071 OK @ 39,060` tok and `gpqa_diamond_074 OK @ 60,456` tok; `+14` net vs `16K`, `p=0.0001`). `0/193 (0.00%)` non-truncated parse fails.
- **`MATH-500 (500)`:** **`479/500 = 95.80%`** (`8ef59a64`, `sympy 1.14.0`) / **`499/500 = 99.80%`** (unmodified `uniform_symbolic_v1`, **`+20/-0` flips**, `0` negative flips across 8 purely general rules: `base_subscript_strip=4`, `trailing_unit_strip=4`, `general_frac_canon=3`, `matrix_elementwise_sympy=3`, `pm_and_set_equiv=2`, `var_prefix_strip=2`, `equation_sympy_equiv=1`, `inequality_interval_equiv=1`), **`2/2 (100.0%)` `16K`-truncated recovered `OK`** (`math500_154 OK @ 18,429` tok, `math500_478 OK @ 30,557` tok), **`0` trunc, `0` loops, `0` parse fails**. Only **1 miss** out of `500` remains (`math500_284`, Precalculus, `3,196` tok). **Ties `#1` of all 7 `64K` arms (`HW MXFP8 499/500`) and beats `BF16 64K` (`497/500`), `Meta QAD NVFP4 64K` (`498/500`), `HYB 4.50bpw` (`498/500`), `HYB 5.50bpw` (`495/500`), and `HYB 6.00bpw` (`497/500`)!**

---

## 2. Paired Exact Two-Sided McNemar vs All 6 Other Uniform-`64K` Arms & `4.00 bpw 16K`

| Comparator Arm | Bitrate (`bpw`) | `AIME (60)` Δ (`a:b`, `p`) | `GPQA (198)` Δ (`a:b`, `p`) | `MATH-500` `uniform_v1` Δ (`a:b`, `p`) | `AIME+GPQA (258)` Δ (`a:b`, `p`) | **`ALL 758` (`uniform_v1`) Δ (`a:b`, `p`)** | `ALL 758` (`8ef`) Δ (`p`) |
|---|---:|---|---|---|---|---|---|
| **`BF16 64K`** | `16.000` | **`0` (`0:0`, `1.0000`)** | `-6` (`3:9`, `0.1460`) | **`+2` (`2:0`, `0.5000`)** | `-6` (`3:9`, `0.1460`) | **`-4` (`5:9`, `p=0.4240` — `730` vs `734`, n.s.)** | `-5` (`0.3323`) |
| **`HW b12x MXFP8 64K`** | `8.250` | **`+1` (`1:0`, `1.0000`)** | `-5` (`5:10`, `0.3018`) | **`0` (`0:0`, `1.0000`)** | `-4` (`6:10`, `0.4545`) | `-4` (`6:10`, `p=0.4545` — `730` vs `734`) | `-6` (`0.2632`) |
| **`Meta QAD NVFP4 64K`** | `4.500` | **`+1` (`1:0`, `1.0000`)** | `-2` (`5:7`, `0.7744`) | **`+1` (`1:0`, `1.0000`)** | `-1` (`6:7`, `1.0000`) | **`0` (`7:7`, `p=1.0000` — EXACT `730=730` TIE @ `-0.50 bpw`, `0` QAD!)** | `-1` (`1.0000`) |
| **`BVT v4 HYB 4.50bpw 64K`** | `4.502` | **`+1` (`1:0`, `1.0000`)** | `-6` (`3:9`, `0.1460`) | **`+1` (`1:0`, `1.0000`)** | `-5` (`4:9`, `0.2668`) | `-4` (`5:9`, `p=0.4240` — `730` vs `734`) | `-4` (`0.4545`) |
| **`BVT v4 HYB 5.50bpw 64K`** | `5.502` | **`0` (`0:0`, `1.0000`)** | `-8` (`4:12`, `0.0768`) | **`+4` (`4:0`, `0.1250`)** | `-8` (`4:12`, `0.0768`) | `-4` (`8:12`, `p=0.5034` — `730` vs `734`) | `-4` (`0.5235`) |
| **`BVT v4 HYB 6.00bpw 64K`** | `6.002` | **`0` (`0:0`, `1.0000`)** | `-7` (`3:10`, `0.0923`) | **`+2` (`2:0`, `0.5000`)** | `-7` (`3:10`, `0.0923`) | `-5` (`5:10`, `p=0.3018` — `730` vs `735`) | `-4` (`0.4545`) |
| **`BVT v4 HYB 4.00bpw 16K`** | `4.002` | **`+5` (`5:0`, `0.0625`)** | **`+14` (`14:0`, `0.0001`)** | `+1` (`1:0`, `1.0000`) | **`+19` (`19:0`, `<0.0001`)** | **`+20` (`20:0`, `p<0.0001` — `730` vs `710`)** | **`+20` (`<0.0001`)** |

*Headline:* At **`4.002 bpw` single-plane with ZERO QAD** (`4.00×` smaller than `BF16`, `48.5%` of `MXFP8`, `0.50 bpw` smaller than `Meta QAD NVFP4`), `BVT v4 HYB-E4M3 4.00bpw` **ties `4.50 bpw Meta QAD NVFP4` (`730/758`, `7:7`, `p=1.0000`)**, **ties `BF16` on `AIME 24+25` (`59/60`, `0:0`)**, **ties `#1` on `MATH-500` (`499/500`, `99.80%`)**, and stays statistically indistinguishable from **`16.0 bpw BF16`** across all `758` problems (`730` vs `734`, `p=0.4240`)!

---

## 3. P0 Loop-Onset & Truncation Audit (`loop_and_truncation_audit.json`, `5` Truncated Across `758`: `2` Clean + `3` Loops)

All `36` `16K`-truncated items were audited (`23` recovered `OK`, `8` recovered wrong, `3` loop-detected at `64K`, `2` clean non-loop truncations at `64K`). Full exact Muse tokenizer token indices, character indices, repetition counts, periods, and motif excerpts are archived in `loop_and_truncation_audit.json`:

1. **`gpqa_diamond_069`** (Chemistry): `65,536` tok, **severe repetition loop** (`tr=1, lp_h=1, lp_ng=1`), onset **char `45,183` / exact token `14,243`** (`30.58%` of output — already initiated prior to `16K`!), **`502×`** `200`-char motif (`235×` tail, `period=204.0` chars), motif: `` "???" "???" "???" "???" "???" ...``.
2. **`gpqa_diamond_079`** (Biology): `65,536` tok, **late n-gram loop** (`tr=1, lp_h=0, lp_ng=1`), onset **char `141,069` / exact token `50,529`** (`78.28%` of output), **`8×`** `120`-char motif (`period=6,772.0` chars), motif: ``o think of ??? "???" ???\n\nMaybe it's about ??? "???" ???\n\nLet's try to think of 115 and 176 as ??? Maybe they are ??``.
3. **`gpqa_diamond_147`** (Chemistry): `65,536` tok, **very-late-tail n-gram loop** (`tr=1, lp_h=0, lp_ng=1`), onset **char `157,702` / exact token `63,611`** (`96.86%` of output), **`10×`** full (`8×` cluster, `36`-char motif, `period=339.0` chars), motif: `` is colorless, stable.\n\nWhat about "``.
4. **`gpqa_diamond_081`** (Chemistry): `65,536` tok, **clean non-loop truncation** (`tr=1, lp_h=0, lp_ng=0, loop_motif_found=False`).
5. **`gpqa_diamond_118`** (Chemistry): `65,536` tok, **clean non-loop truncation** (`tr=1, lp_h=0, lp_ng=0, loop_motif_found=False`).

---

## 4. Methodological Caveat: 1-ULP Continuous-Batching Non-Associativity & Gate 1 Scratch Fallback

- **1-ULP Continuous-Batching Non-Associativity Caveat:** Under `T=0.0` greedy decoding in BF16 on GPU, changing the co-batched slot composition or active batch `global_len` (as occurs between the original `758`-item `16K` queue and the `36`-item Option A `64K` circle-back queue) can introduce benign `1`-ULP BF16 floating-point reduction non-associativity in attention/GEMM accumulation. When two top logits are within `1` ULP, greedy `argmax` can branch onto an alternative valid reasoning trajectory. This exact effect is directly observed on the single Gate 1 scratch-fallback item `gpqa_diamond_186` (`reencoded_len=16,383`, run `0 -> 65,536` from scratch in the `B=32` circle-back queue), which completed cleanly with the correct answer (`OK`, `pred=D, gold=D`) at `14,778` tokens rather than reaching the `16,384`-token cap. Across all `35/36` `continue_16384_to_64k` items, the exact `16,384`-token prefix from the untouched `16K` run was bit-identically preserved via Gate 1 roundtrip verification (`decode_roundtrip_exact=true`, `no_double_bos=true`) and read-before-write SWA-2048 prefill.
- **No Padding Proof Items (`0` Padding Items):** Because `bvt_v4_hyb_e4m3_400bpw` had `36` `16K`-truncated items (`> B=32`), all `32` continuous-batching slots were filled with real truncated items from step 0 (`bit_exact_identity_proof.json` is intentionally absent, matching Arm 5 `5.50 bpw`).
