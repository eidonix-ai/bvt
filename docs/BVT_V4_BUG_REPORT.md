# BVT v4 Verification Bug Report & Downstream Hygiene Checklist

**Date:** December 28, 2026  
**Branch:** `eidonix-ai/bvt@dev/v4` (base `313d22b`)  
**Scope:** Consolidated bug report covering every verified runtime, kernel, schema, codebook, and encoder defect discovered during the BVT v4 `(N32, K64)` ABI freeze and Gate 0 parity audits across SM120 (`RTX PRO 6000 Blackwell`) and SM121 (`DGX Spark GB10`).

---

## Summary Index

| ID | Severity | Component | Status | Action Needed |
| :--- | :--- | :--- | :--- | :--- |
| **BVT4-001** | **CRITICAL** | `bvt33/kernels_decode.py` (`R1` `m16` coupled Vernier) | **Fixed locally, NOT yet upstreamed** | Apply 4-line `ks0` `b3_ldmatrix_x4` reload fix in `flashinfer` before compiling any `m16` Vernier serving build |
| **BVT4-002** | **HIGH** | `bvt33` CuTeDSL `max_rregcount` caps (`H=6144` / Vernier) | **Open (runtime only; encoding unaffected)** | Tune `max_rregcount` on 4 capped kernels (`8–48 B` local spills) to restore `max_local_bytes = 0` before Tier-2 serving export |
| **BVT4-003** | **MEDIUM** | `spec/receipt.schema.json` (unified-memory GB10 NVML) | **Open (schema edge case)** | Allow `null` for unsupported NVML memory/power fields on unified-memory `GB10` while keeping `== 0` strict on discrete GDDR7 `zero_offset_verified: true` |
| **BVT4-004** | **MEDIUM** | `bvt_moe.py` `tile_layout` forwarding & `expandable_segments` | **Action checklist for serving builds** | Forward `tile_layout` from checkpoint metadata into `Bvt33Pair8kNativeTPMoE`; disable `expandable_segments:True` during `TP=4` CUDA graph capture |
| **BVT4-005** | **HIGH** | Golden-ratio LUT permutation resonance (`0x9E3779B1`) | **Fixed & frozen in `spec/BVT_V4_ABI.md`** | Enforce canonical `MUL_0xCB622CEC` LUT SHA-256s fail-closed (`40a28527...`, `89f771da...`, `2ec820ec...`) |
| **BVT4-006** | **MEDIUM** | `bvt4_ultra_encoder.cu` / `sm120_tile4x32_proof.cu` / `uint16` & `rms_cb` traps | **Fixed in `4989ee3` / `dev/v4`** | Verify downstream scripts obey 1-ULP tolerance, `uint32` windows, single `K32_PERM`, `K // 64` stride, and fail-closed `sign_xor_mode` |

---

## 1. Open / Upstream Action Required

### BVT4-001 (CRITICAL): Missing `ks0` Activation Reload in `bvt33` `R1` `m16` Coupled Vernier Kernels

- **File:** `b12x/moe/_shared/p8/bvt33/kernels_decode.py` (`v31` `hyb_n32k64` branch)
- **Trigger:** `tile_layout="hyb_n32k64"`, `sign_xor_mode="pair_msb_swap"`, coupled Vernier `rate in (8, 12)` (`4.5` / `5.0 bpw`, `sfb_lo = 125`), intermediate-batch `R1` regime (`M=16` 8-warp and `M=32` 4-warp).
- **Observed Symptom:** `R0` (decode, `M=3`) and `R2` (`Coop-BM128` prefill, `M=160/256`) passed (`cos = 0.9989–0.9994`), while `R1` (`m16_w1_4w`, `m16_w1_8w`, `m16_w2`) silently dropped to **`cos = 0.935–0.945`**.
- **Root Cause:** In all four `if cutlass.const_expr(int(rate) in (8, 12)):` lo-plane blocks, the preceding `ks1` hi-plane MMA overwrote activation registers `a0..a3`. The lo-plane `ks0` MMA then reused stale `ks1` activations without reloading `ks0` via `b3_ldmatrix_x4`, multiplying `ks0` lo-plane weights by `ks1` activations.
- **Exact 4 Sites & Patch:** Insert the identical `ks0` `b3_ldmatrix_x4` reload immediately after `bvt33_load_n32k64_const(... + Int64(640), ...)` in all four locations:
  1. `_p8k_m16_w1_4w_kloop` — gate lo-plane (`slg_la`, right after `slg_la, slg_lb = bvt33_load_n32k64_const(sbg + Int64(640), ...)`)
  2. `_p8k_m16_w1_4w_kloop` — up lo-plane (`slu_la`, right after `slu_la, slu_lb = bvt33_load_n32k64_const(sbu + Int64(640), ...)`)
  3. `_p8k_m16_w1_8w_kloop` — (`sl_la`, right after `sl_la, sl_lb = bvt33_load_n32k64_const(tp + Int64(640), ...)`)
  4. `_p8k_m16_w2_kloop` — (`sl_la`, right after `sl_la, sl_lb = bvt33_load_n32k64_const(tp + Int64(640), ...)`)

```python
# Add immediately after bvt33_load_n32k64_const(<ptr> + Int64(640), lane, r_lo, l2_policy, use_noalloc):
a0, a1, a2, a3 = b3_ldmatrix_x4(
    s_a + Uint32((stg * Int32(16 * 128)) + (ld_r * Int32(128)) + (((Int32(ks0 * 2) + ld_c_hi) ^ ld_swz) << Int32(4)))
)
```

- **Verified Fix (SM120 `RTX PRO 6000 Blackwell`, real `GLM-5.4` `L09` & synthetic `H=512, I=128`, `compute-sanitizer --tool memcheck`: `0 errors`):**
  - Synthetic `rate=12` (`4.5 bpw`): `R0_M3 = 0.99945 | R1_M16_8w = 0.99890 | R1_M32_4w = 0.99895 | R2_M160 = 0.99894`
  - Synthetic `rate=8` (`5.0 bpw`): `R0_M3 = 0.99924 | R1_M16_8w = 0.99887 | R1_M32_4w = 0.99893 | R2_M160 = 0.99898`
  - Real `L09` coupled Vernier (`pair_msb_swap`, `P1_4K_D4` `89f771da...` + `P2_4K_D4` `2ec820ec...`, `delta=2`): `exact_x1_decw1_rel_err = 0.0`, `R0_M3 cos = 0.99931`, `R1_M32 cos = 0.99902`, `R2_M256 cos = 0.99896`.

---

### BVT4-002 (HIGH): Minor Local Spills (`8–48 B`) on 4 `max_rregcount`-Capped `bvt33` Kernels (`H=6144` / Vernier)

- **Component:** `bvt33` live SM120 driver compilation for `GLM-5.4` (`H=6144, I_local=512`, `tile_layout="hyb_n32k64"`).
- **Observed Telemetry (Live Driver Audit Across 19 Compiled Kernels Per Mode):**
  - **Single-plane `hash_msb_d2`:** 18/19 kernels at `0 B local`; **`Bvt33M16W2Kernel`** hit **`local_bytes = 8`** at `regs = 96` (`max_rregcount = 96`).
  - **Coupled Vernier `pair_msb_swap` (after BVT4-001 `ks0` reload fix):** 16/19 kernels at `0 B local`; 3 kernels spilled against their register caps:
    - `Bvt33M16W1Fused4WarpKernel`: `regs = 128`, `local_bytes = 48`
    - `Bvt33M16W1Fused8WarpKernel`: `regs = 128`, `local_bytes = 8`
    - `Bvt33WsFc1M128SiluKernel`: `regs = 168`, `local_bytes = 16`
- **Impact:** Zero effect on encoded on-disk weights or numerical parity (`compute-sanitizer --tool memcheck`: `0 errors`), but fails the Tier-2 `max_local_bytes == 0` cleanliness bar for serving receipts.
- **Recommended Fix:** Relax `max_rregcount` slightly (or shorten live range of `sl*_lb` / `a0..a3` in the Vernier lo-plane block) on those 4 kernels and re-verify `max_local_bytes = 0` before compiling final Tier-2 FLARE serving cores.

---

### BVT4-003 (MEDIUM): `spec/receipt.schema.json` Rejects `null` NVML Memory/Power Fields on Unified-Memory `GB10`

- **Component:** `spec/receipt.schema.json` (`313d22b`) `hardware` object.
- **Observed Symptom:** On `NVIDIA DGX Spark (GB10)` (unified LPDDR5X system memory), NVML returns `NVMLError_NotSupported` (`null`) for `clocks_mem_max_mhz`, `clocks_mem_active_mhz`, `nvml_mem_vf_offset`, and `power_limit_w` (while `nvmlDeviceGetGpcClkVfOffset` works and returns `0`). Current `receipt.schema.json` types those fields strictly as `integer`/`number` (non-nullable), which will reject valid Tier-2 Spark quality/reasoning receipts (`Muse-Glimmer-1.5-30B`, `Qwen4-35B-A3B`).
- **Recommended Fix:** Update `spec/receipt.schema.json` to allow `null` on those four fields when `hardware.unified_memory == true` (or `["integer", "null"]` / `["number", "null"]` for unified-memory SKUs) while continuing to enforce strict `nvml_mem_vf_offset == 0` AND `nvml_gpc_vf_offset == 0` on all discrete GDDR7 `zero_offset_verified: true` Tier-2 silicon and serving receipts.

---

### BVT4-004 (MEDIUM): Downstream Serving Integration Traps (`bvt_moe.py` & CUDA Graph Export)

1. **`tile_layout` metadata forwarding (`bvt_moe.py`):** Verify that `flare-recipes` forwards `tile_layout` (`"hyb_n32k64"`) from checkpoint metadata into `Bvt33Pair8kNativeTPMoE`; omitting it silently falls back to legacy `n16k128` geometry.
2. **CUDA allocator setting on `TP=4` Core F1 export:** Avoid `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` during `TP=4 / DCP=4` FLARE Core F1 graph capture (causes graph capture failure on large 754B exports; removing it restores clean 112-graph export).

---

## 2. Already Fixed in Frozen `dev/v4` / `4989ee3` (Downstream Audit Checklist)

All items below are resolved on `dev/v4` / `4989ee3`, listed here so every contributor's local scripts and forks stay aligned:

### BVT4-005 (HIGH — FIXED): Golden-Ratio LUT Permutation Resonance (`0x9E3779B1`)

- **Root Cause:** `HYB_HMUL = 0x61C86A4D` and the legacy LUT permutation multiplier `0x9E3779B1` sum to `0xFFFFE3FE` (`-0x1C02 mod 2^32`), causing consecutive Viterbi branches to step by `-4` through the `R2` quasi-random table (mean largest radial CDF hole `0.3231` vs `0.2070`).
- **Observed Impact on Pre-Fix Builds:** `-0.056 dB` on `N(0,1)` `R400`, `+0.86%` to `+1.32%` worse 4-layer real-Hessian `Qwen4-35B` `E2E-NSE`, and a `code_python` tail spike on 52-layer `Muse-Glimmer-1.5-30B` `4.00 bpw` `OOD-15` (`0.039585` vs `0.036712`).
- **Fix (Frozen in `spec/BVT_V4_ABI.md`):** Use ONLY canonical `MUL_0xCB622CEC` LUTs and verify SHA-256 fail-closed at startup:
  - `P1_8K_D2` (`hash_msb_d2`, `sigma=16.00`): `40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49`
  - `P1_4K_D4` (`pair_msb_swap`, `sigma=16.00`): `89f771da9c057f05b4fc1fd51ef0327caac5baf1d6a39e3d2789d0491471be62`
  - `P2_4K_D4` (`pair_msb_swap`, `sigma=17.12`): `2ec820ec4ae21ffd6eaf35b538dfb589439a5ac2c83f9a317ebc5fdb1c9e7bb4`

### BVT4-006 (MEDIUM — FIXED): Encoder, Layout, Baseline, & Host-Clock Hygiene Traps

1. **Legacy `uint16` bit-window helpers & overloaded `"pair_msb"`:** Audit all window extraction helpers to `uint32` (exact through `L=17, 18`); reject legacy `"pair_msb"` fail-closed on `hyb_n32k64` (`ValueError`), requiring explicit `"hash_msb_d2"` or `"pair_msb_swap"`.
2. **Coordinate & Bounds Traps (`FWHT128 -> K32_PERM` & `K % 64 == 32`):** Apply `K32_PERM` **exactly once** matching production `PrepA` (never double-permute activations); never use `K >> 7` indexing on `K % 64 == 0` shapes; guard `k32_b` (`guard_k32_b`) for `K % 64 == 32` tails and bounds-check `N`-tail global reads.
3. **1-ULP FP32 Host Assertion on `inv_rms * lut_rms`:** Strict `== 1.0` float check in host validation trips by 1 ULP (`2.38e-7`); use `abs(x - 1.0) < 1e-6`.
4. **GB10 (`sm_121a`) `R400 (S=256)` Encoder Note:** On `sm_121a`, FP32-WAVA (`206.1 ms`, `99.3%` direct close, `23.1593 dB`) runs `2.23×` faster than `bvt4_ultra_encoder.cu` (`460.1 ms`, `15.6%` direct close, `23.1561 dB`) at `R400 (S=256)` with `0.0` bit-exact roundtrip parity (no ABI difference).
5. **Baseline & Telemetry Confounders Fixed in `e280e78` / `4989ee3` / `313d22b`:**
   - Fixed `LUT-E4M3` `rms_cb` scaling bug (`-3.40 dB` false drop) and stale `1MAD-E4M3` Vernier sweep rows in `moduleC` receipts.
   - Fixed `1MAD-E4M3` `2.86σ` vs locked `3.33σ PAL_HB16` + packed `prmt.b32` fairness in standalone SM120 benchmarks.
   - Added mandatory `256 MiB` Cold-L2 flush on every microbenchmark iteration and explicit `nvml_mem_vf_offset == 0` / `nvml_gpc_vf_offset == 0` checks (`nvidia-smi -lmc 14001` alone does not guarantee zero NVML VF offset when a host offset service is active).
