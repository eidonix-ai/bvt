# Practical PTQ & Calibration Notes (`BVT v3.1`)

**Author:** Derek Yates (`Eidonix`)  
**Date:** December 22, 2026

This document summarizes the post-training quantization (PTQ) and statistical calibration methods that proved effective (and key negative results to avoid) when quantizing 95B–544B Mixture-of-Experts models with **`BVT v3.1`** (`100% 1× e2m1`, zero-SMEM circular Viterbi trellis) on NVIDIA Blackwell (`sm_120a` / `sm_121a`).

---

## 1. Quick Context: What `BVT v3.1` Is Doing Under the Hood

- **Register-native circular Viterbi trellis (`sm_120a` / `sm_121a`):** `0 B` SMEM LUT, `0` `LDS`, `0` `POPC`, `0` `SHFL`, `0` `.bss`, `0` register spills (`22/22` kernels).
- **100% `1× e2m1` with constant `sfb = 127`:** No `SFB` scale loads; FP16 per-row scales apply once in the epilogue.
- **4 weights/step `1-IMAD + 2-PRMT` decode (~2.5 ops/w):** Pre-permuted directly into Blackwell `m16n8k32` B-fragment lane order (each lane owns two 32-weight tail-biting tiles across `K=128`).
- **Per-expert mixed bitrates (`0 B` pad, 64B-aligned superblocks):** `1.75 / 2.00 / 2.25 / 2.50 / 2.75 / 3.00 / 3.50 / 4.00 bpw`.
- **No per-rate bandwidth cliff:** Across all 8 rates (and shuffled 2/3/8-rate mixes), `M=64` saturates `99%–102%` of memory bandwidth with `0%` rate-mix divergence.
- **Native megakernel path:** Pre-fusing `W2_rot = H512 @ W2` at encode time eliminates any runtime `h512_inplace` shim on DS41 decode (`routes_f32`), un-rotating via `FWHT512` only on standalone prefill.

---

## 2. The 5 Statistical PTQ Techniques That Actually Matter (All Zero Extra Bytes)

Everything below folds into existing codes + FP16 row scales (`0` extra weight bytes) and works with **any** calibration dataset (raw text, chat, or on-policy rollouts).

### 1) Parallel Coupled Down-Projection LDLQ (`H_mid(Â)`) + Folded Gain `β_e`
Quantizing `W1` and `W2` independently under clean activations `A_0` ignores the fact that `W1_hat` shifts the post-activation intermediate `A_q = act(W1_hat X_0)`.
- **How to run it:**
  1. Quantize `W1` with Hessian-weighted LDLQ under `H_in = X_0^T X_0 + λ_1 I`.
  2. Recompute the actual quantized intermediate `A_q = act(W1_hat X_0)` and solve the coupled ridge target for `W2`:
     $$H_{\text{mid}} = A_q^T A_q + \lambda_2 I, \qquad W_{2,\text{coupled}}^* = W_2 (A_0^T A_q) H_{\text{mid}}^{-1}$$
  3. Quantize `W2_coupled^*` under `H_mid`, then fit a per-expert scalar gain `β_e` (or joint `E × E` layer-level ridge gain `b`) minimizing `‖∑ r_e β_e W2_hat_e A_q_e − Y_0‖²`, and **fold `β_e` straight into `W2`'s FP16 row scales**.
  4. **Monotone 85/15 guard:** Hold out 15% of calibration tokens per layer and only accept the coupled `W2` refit for expert `e` if held-out output SSE strictly improves (`80%–99%` acceptance in practice).
- **Measured gain:** **`-15%..-22%` held-out expert SSE** across DS41, Flash-422B, and Nano-95B; **`-17.7%` full-model KLD** (`0.0969 → 0.0798`) with zero training steps.

### 2) `KL-LDLQ`: 1-Pass KL Output-Gradient Weighting (Big Win on Your Datasets!)
Standard `X^T X` weights every calibration token equally, including tokens where the logits are flat or insensitive to MoE error.
- **How to run it:**
  1. Do **one** forward+backward pass over ~256 calibration sequences (`~524K` tokens, `~10–20 min`) on your dataset (e.g., mix of raw OOD text + on-policy rollouts) to record each MoE layer's per-token KL output-gradient energy:
     $$g_{l,t} = \left\|\frac{\partial \mathrm{KL}}{\partial y_{l,t}}\right\|_2^2$$
  2. Weight `H_in`, coupled `D_* = A_q^T A_0`, `H_mid`, and the joint gain `b` by:
     $$\omega_{e,t} = r_{t,e}^2 \cdot \mathrm{clip}\!\left(\frac{g_{l,t}}{\bar{g}_l},\; 0.25,\; 8.0\right)^{0.5}$$
- **Measured gain:** Cuts another **`-5.7%` KLD below unweighted Coupled-LDLQ** (`0.0798 → 0.0721`, `-25.6%` vs uniform RTN; `+1.33 pp` Top-1) — pure PTQ, zero backprop updates, zero extra bytes.

### 3) Activation-Aware `W1` vs `W2` Bit Allocation (`clamped_relu2` vs `SwiGLU`)
- **For gated SwiGLU (`DS41`):** `W1` and `W2` have similar sensitivity (`w2_importance_mult ≈ 0.70` works well with routing-weighted global waterfill across `{2.00..4.00 bpw}`).
- **For ungated `clamped_relu2` (`Flash-422B` / `Nano-95B`, `relu(16*tanh(z/16))^2`):** Squaring the activation amplifies `W1` quantization error **`~3.5×`** relative to `W2`!
  - Setting **`w2_importance_mult = 0.35`** + **`lsqrt` layer damping** (protecting early MoE layers `L05..L14`) shifts `+0.62 bpw` from `W2` to `W1` (`mean W1 = 2.805 / W2 = 2.183` at `2.500 bpw`) and cut Flash-422B 32-prompt multi-domain KLD by **`-14.4%`** at identical size.

### 4) `eff_rank`-Adaptive Hessian Damping (Critical for OOD Generalization)
- Low-rank MoE experts (e.g. `eff_rank = 2.3–3.4 / 768` on `H_fc1`) blow up OOD if you invert `H` with aggressive `damp = 0.01`.
- **Practical rule:** Use `d1 = 0.03–0.05`, `d2 = 0.05` by default, and raise damping up to `0.20–0.25` for experts with very low `eff_rank < 10`. Always check **both** calibration-weighted (`ID`) and unweighted/isotropic (`OOD_iso`) error when tuning damping.

### 5) `2-LDG` Rate Menus When Prefill Speed Matters
- Full `all7 {2.00..4.00}` gives maximum RD granularity; restricting to `2-LDG` rates (`{2.00, 2.25, 2.50, 3.00}` or `{3.00, 4.00}`) eliminates the `+1.7%..+2.3%` `3-LDG` prefill tax while still cutting OOD covariance error `-14%..-18%` vs narrow 2-rate allocations.

---

## 3. Practical Gotchas / Negative Results (Skip These!)

1. **Do NOT use sequential `X_q → Y_0` trajectory-propagated LDLQ on deep MoEs:**
   - Across 40 layers, Top-K routing agreement drifts (`100% → 83.9%` by `L33`). Forcing late-layer LDLQ to absorb upstream routing drift made KLD **`+26.4%` WORSE** (`0.0911` vs `0.0721`). **Always use Parallel clean-teacher inputs `X_0 → Y_0`** for PTQ, and let global QAD handle cross-layer drift.
2. **Do NOT allocate bits using unweighted minibatch-grad² EMA:**
   - Gradient² vanishes where the student already agrees with the teacher and starves late layers (`L34–L38`), losing on `16/16` general and `15/16` code windows. Weight by **`Fisher × exact_tier_MSE`** instead.
3. **Do NOT initialize QAD continuous masters from snapped PTQ centers:**
   - Snapped centers put every weight in a Voronoi dead-zone (`resid = 0`). Instead, save the continuous pre-snap LDLQ weights **`W_ldlq`** (`Q(W_ldlq) == W_hat_cal` bit-exact `0.0` diff, `frac_nonzero_resid = 1.0`, median cell ratio `0.984`) as your QAD starting point!

---

## 4. Bonus Finding for QAD Handoff: Changed-Block Flip Hysteresis

If you follow PTQ with QAD on a vector/trellis quantizer, we tested a 1-line **Schmitt-trigger flip hysteresis** (zero extra memory) on the exact `W_ldlq` starting point:
- Only flip a block from `c_cur` to `c_new` if `d_new_S < (1 − τ) · d_cur_S` summed strictly over the **changed sub-block(s)** (summing over a wider 128w group dilutes `τ` by `16×`!), paired with exact scale co-scaling (`W ← W · (rs_new / rs_prev)` so scale updates cause `0` spurious flips).
- On a controlled 20-step (`655K`-tok) sweep:
  - `τ = 0.00`: `24.1%` boundary ping-pong chatter (`12.2%` reversals).
  - `τ = 0.00` at **`16×` lower LR** (flip-rate-matched control): **still `24.1%` ping-pong chatter** — refuting the "just implicit LR scaling" confound — and lost on both in-dist (`0.0730` vs `0.0719`) and unseen 112-prompt multi-domain KL (`0.1271` vs `0.1255`).
  - **`τ = 0.05`:** **`0.0%` ping-pong chatter, `1.000` 4-step persistence**, best unseen 112-prompt multi-domain KL (`0.1453 → 0.1255`, `-13.6%`).
  - **`τ ≥ 0.15`:** STE staleness cliff kicks in and degrades KLD.
- Pairing `W_ldlq` initialization with `τ = 0.05` changed-sub-block hysteresis provides a clean drop-in baseline for QAD training loops over vector/trellis quantizers.

---

## 5. Blackwell PDL (`griddepcontrol`) Race Fix in Prefill Kernels

During live FLARE graph verification on 188-SM `GB202`, we root-caused a subtle hardware PDL barrier race:
- Our input-prep kernel `k_bvt3_prep_a_mxfp8` (runs on every MoE layer during prefill) was launched with `use_pdl = true` **but was missing `B3_PDL_WAIT();` at kernel entry** (the only kernel in `bvt_v3_kernels.cu` missing it).
- Because standalone kernel unit tests had no preceding PDL kernel, they passed `cos = 1.000000`. Inside live FLARE graphs on 188-SM `GB202`, the preceding `b12x` CuTeDSL GEMM fired `launch_dependents` while trailing CTAs were still writing, causing `k_bvt3_prep_a_mxfp8` to read stale/unwritten rows!
- **Adding `B3_PDL_WAIT();` (plus `__syncthreads();` before `B3_PDL_LAUNCH();` in `k_bvt3_route_group`) fixed it completely on `Flash-422B`:**
  - `L = 288..351` prefill cliff dropped **`229×`** (`KL 2.54 → 0.011`), bit-exact `0.000000` across cold boots.
  - 32-prompt multi-domain KLD jumped from `0.0314 / 91.4%` Top-1 → **`0.02868 / 96.48%` Top-1** (cold) and **`0.03065 / 96.68%` Top-1** (cached).
  - `MTP-5` concurrent stress suites at `C=8` (`8/8` across two independent suites) and `C=16` (`16/16` @ `722 tok/s` @ `300 W`) all pass cleanly.
- **Verified Post-PDL Results (Live on Stock `flare 0.7.8`):**
  - **`Flash-422B` (`C=24 @gb202` + full 7-suite `llm-tasks-v1`, `2,258/2,258`, `0` retries/loops):**
    - 256-prompt multi-domain KLD (zero-spec): **`0.030841 nats` / `95.51%` Top-1** (`-73.1%` vs pre-PDL `0.11465`, `L=320..335` dropped **`177×`** `2.5388 → 0.0143`).
    - 7-suite `MTP-5`: **`MATH-500 99.80%`** (`499/500`), **`AIME 24+25 96.67%`** (`58/60`), **`IFBench 69.00% strict / 76.00% loose`**, **`MMLU-Pro 86.60%`**, **`GPQA Diamond 87.37%`**, **`AA-LCR 77.00%`**, **`AA-Omniscience +10.67`**.
    - Live `300 W` Max-Q `C=24` (`2.70M` pure-VRAM KV, zero KV loss vs `C=16`): **`741.6 comm / 821.4 sum tok/s`** (`MTP-5`, `66.1%` accept).
  - **`DS41 v6` (`C=32 @gb202`, zero re-encode — pure 2-line PDL fix):**
    - `Gate 5A MTP-7`: **`0.08621 → 0.009926` (`-88.5%` / `8.7×` better!)**; `No-MTP`: **`0.01929 → 0.012114` (`-37.2%`)**.
    - OOD-15: **`0.05495 / 90.21% → 0.05225 / 91.35%`** (`-4.91%` KL, `+1.15 pp` T1); 256-prompt multi-domain KLD: **`0.03888 / 90.75%`**.
    - Live `300 W` Max-Q `C=32` (`19.00M` pure-VRAM KV `MTP-7` / `19.43M` `No-MTP`): **`1,399.9 comm / 1,595.5 sum tok/s`** (`+21.4%` vs pre-PDL `C=32`).
- **For `BVT v3.2` improvements** (`R400_DUAL2` dual-plane `shift=2`, optional per-32 `delta-UE8M0` scales, and damped coupled PTQ), see **`docs/ROADMAP_V32.md`**.

---

## 6. Suggested Quick-Start Checklist to Try This on Your Datasets

1. **Calibration mix (~256 seqs / `~524K` tok):** Combine raw OOD text (code/prose/math) + your on-policy rollouts.
2. **Pass 1 (`KL-LDLQ` weights):** 1 fwd+bwd pass to capture per-layer `g_{l,t} = ‖∂KL/∂y_{l,t}‖₂²` and compute `ω_{e,t} = r_{t,e}² · clip(g_{l,t}/mean, 0.25, 8.0)^0.5`.
3. **Global Rate Allocation:** Waterfill using `Fisher × exact_tier_MSE` (`w2_importance_mult = 0.70` for SwiGLU, `0.35` + `lsqrt` for `clamped_relu2`; `2-LDG` menu if maximizing prefill speed).
4. **Parallel Clean-Input Coupled LDLQ (`X_0 → Y_0`):**
   - `W1` under `ω`-weighted `H_in` (`d1 = 0.03–0.05`, raise for `eff_rank < 10`).
   - Recompute `A_q = act(W1_hat X_0)`, solve coupled `W2_coupled^*` under `ω`-weighted `H_mid(A_q)` (`d2 = 0.05`) with 85/15 held-out monotone acceptance.
   - Fit scalar/joint `β_e` and fold directly into `W2` FP16 row scales.
5. **Save `W_ldlq`** if you plan to run QAD afterward, and verify `B3_PDL_WAIT();` is present in `k_bvt3_prep_a_mxfp8` (commit `81b42be` / updated kit tarball `bvt_v31_export_kit_20261222_pdlfix.tar.gz`)!
