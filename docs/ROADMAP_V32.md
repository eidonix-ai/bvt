# BVT v3.2 Engineering Roadmap

**Status:** Active development (December 2026)  
**Goal:** Push **`BVT v3`** rate-distortion quality even further at `2.42–2.50 bpw` while preserving Blackwell `sm_120a`/`sm_121a` zero-SMEM speed (`2 IMAD + 2 PRMT` pure-int register decode, pre-fused `H512`, Uniform `W4A8` low-route decode for `R <= 24`, fused `DS41-LAYER-MEGA`, and `24/24` `0 B`-spill kernels).

---

## 1. Hybrid Dual-Plane `R400_DUAL2` (`2× R200_S32`, `shift = 2`, `4.00 bpw`, `0` Extra Scale Bits)

- **Motivation:** Single-plane raw `4.00 bpw` `1× e2m1` (`R400_RAW`) has only 15 non-uniform quantization levels (`{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`), leaving a `~0.0156` MSE floor on sensitive experts.
- **Design:** Replace `R400_RAW` on the top `~5–10%` highest-sensitivity experts with two consecutive `2.00 bpw` `R200_S32` codeplanes (`W_hi + 0.25 · W_lo`) at the exact same `4.00 bpw` byte budget and `0` extra scale bytes.
- **Blackwell `mxf8f6f4` Trick:** Because `UE8M0` scale byte `127 = 2^0 = 1.0` and `125 = 2^{-2} = 0.25`, `W_hi` passes `sfb = 127` and `W_lo` passes `sfb = 125` directly into the **same FP32 MMA accumulator** — zero extra scale storage, zero SMEM LUT, and `~2.0×` lower MSE on real `4.00 bpw` MoE experts (`0.00789` vs `0.01565`).

## 2. Optional Tile-Interleaved `2-bit delta-UE8M0` per-32 `sfb` (`+0.0625 bpw`)

- For FWHT-rotated MoE layers that already carry continuous per-row FP16 scales `s0` (`BVT v3`), within-row 32-weight block RMS spread is tight (`~0.18` octaves, `95.7%` of blocks staying at a single exponent), so keeping `sfb = 127` (`0 B` scale overhead) wins at matched bit budgets.
- For **un-rotated** or high-variance channel architectures where within-row 32-weight dynamic range exceeds `2×`, adding optional tile-interleaved `2-bit delta-UE8M0` (`sfb = 127 + delta2`, `+0.0625 bpw`) recovers per-32 block dynamic range at `< 3.8%` `sm_120a` kernel overhead.

## 3. OOD-Guarded PTQ Calibration & Allocation

- **Balanced multi-domain calibration:** Combine on-policy model rollouts (reasoning, tool use, long-context trajectories) with clean unanchored raw code (Python, Rust, C++, TypeScript) and technical prose, audited for zero overlap against evaluation sets.
- **Preventing OOD overfitting:** Validate coupled `W2` ridge damping (`d_down = 0.25` + `eff_rank`-adaptive damping) and layer-sensitivity damping (`pow = 0.40`, preventing any layer from starving below `~2.2 bpw`) on a disjoint held-out validation split before full-model encoding.

## 4. Fast `half2` CUDA Viterbi & Low-RAM QAD Polish

- **Viterbi acceleration:** Upgrade `k_bvt3_viterbi_encode_blk32` (`src/trellis_residual/cuda/bvt_v3_kernels.cu`) from FP32 shared-memory DP to `half2` SIMD warp-specialized transitions for faster PTQ sweeps and QAD re-encoding.
- **Low-RAM QAD polish:** Pair continuous pre-snap `W_ldlq` initialization (`Q(W_ldlq) == W_hat_cal` bit-exact) + changed-sub-block Schmitt-trigger flip hysteresis (`τ* = 0.05`) + `1 B/param int8 δ` Trust-Ratio SGD (`2.67×` lower host RAM than FP32 Adam).

## 5. Upstream Ecosystem Integration

- **CuTeDSL unpacker wrapper:** Port the ~40-line `2 IMAD + 2 PRMT` `BVT v3` lane unpacker into a CuTeDSL inline-PTX device helper for seamless integration into CuTeDSL Blackwell kernel libraries (`b12x`).
- **FLARE serving flags (`C=16..32`):** Preserve all `40×` `PreFFN`/`PostFFN` + `DS41-LAYER-MEGA` graph fusions and export with `--speculative-token-capacity 128 --speculative-graph-budget 64` for high-concurrency speculative coding workloads.
