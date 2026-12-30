# BVT v4.1 / v5 Engineering Roadmap

**Status:** Post-freeze forward track (December 2026)  
**Scope Firewall:** `dev/v4` (`HYB-E4M3`, `hyb_n32k64`, `EidoCal-PTQ v1.1.1+`) remains strictly frozen for Paper 1. All codec, LUT, calibration-mix, and allocator upgrades below live exclusively on **`feat/v4.1`** and subsequent branches — zero mixing with Paper 1 receipts.

---

## 1. Cross-Platform Codec, LUT & Layout Upgrades (Community Contributions — Nero)

These five hardware- and silicon-verified proposals strengthen BVT across Blackwell (`sm_120a`/`sm_121a`), Apple Silicon (`Apple10` NAX / Metal), Hopper INT8, and edge NPUs:

### 1.1 Exact Dyadic INT8 Codebook Alignment (`σ = 16.0`, `max(LUT) ≤ 63.5`) — **`feat/v4.1` Easy Win**
- **Observation (Nero):** `V4_P1_8K_D2` (`σ = 16.0`) already achieves `46.82 dB` INT8 LUT SQNR because `99.51%` of signal power sits on exact multiples of `0.5` in `[4.0, 60.0]` (`0.0` INT8 quantization error), with only a single codepoint clipping at `64.0`.
- **v4.1 Implementation:** Explicitly cap `max(|LUT|) ≤ 63.5` in canonical v4.1 codebook generation (`src/bvt/v41/lut_dyadic.py`). Costs `0.000 dB` on Blackwell E4M3 (`mxf8f6f4`) while guaranteeing exact lossless dyadic INT8 tensor-core representation across Apple10 NAX, Hopper/Blackwell INT8, and NPUs.

### 1.2 Cross-Block Energy Equalization (`Stride-Perm + H128` and/or Native Block Scales) — **High Priority `v4.1`/`v5`**
- **Root Cause (Nero):** `FWHT128` equalizes weight energy *within* each 128-column block, not *across* `K/128` blocks. Even `1/12` blocks at `3×` RMS collapses single-row-scale `R400` by `-7.41 dB` (`23.24 → 15.84 dB`), mirroring the multi-octave cross-block variance seen on high-dynamic-range MoE projections.
- **Two Complementary Fixes:**
  1. **Zero-Bitrate Inter-Block Stride Permutation (`0.000` extra bpw):** Deterministic stride-`K/128` permutation (or 2D `H128 ⊗ H_B`) before `H128` equalizes energy across the full row at zero extra bits and zero runtime FLOPs whenever folded into an upstream linear projection (or fused into SwiGLU/scatter epilogues).
  2. **Hardware Block-Scale Unlock (`UE4M0` / Blackwell Native `UE8M0` `sfb`):** Where arbitrary unrotated `K` prevents fusion, adding a 4-bit per-`H128` shared exponent delta (`UE4M0`, `+0.031 bpw`) — or unlocking Blackwell `mxf8f6f4`'s native per-32 `UE8M0` `sfb` hardware scale factor (pinned to `127 = 1.0` in frozen v4) — restores `> 23.2 dB` with zero extra dequant ALU on Blackwell.

### 1.3 Compact Multi-Backend LUT Profiles (`P1_4K_D4` `4 KiB`, `P1_2K_D4` `2 KiB`) & Bank-Replicated Decode — **`feat/v4.1`**
- **Status & Hardware Nuance:**
  - `P1_4K_D4` (`2,048` entries, `4 KiB`, `D4` octant folding) is already a canonical v4 ABI profile alongside `P1_8K_D2` (`4,096` entries, `8 KiB`, `PRMT=0`).
  - On Blackwell SM120 (`99 KiB` SMEM/SM), `P1_8K_D2` remains the default because it already holds full occupancy (`2` CTAs/SM prefill, `6` CTAs/SM decode) with zero swap ops.
  - On Apple10 (`16 KiB` threadgroup 3-TG/core cliff) and small-SMEM targets, `P1_4K_D4` and `P1_2K_D4` (`1,024` entries, `2 KiB`, within `-0.011 dB` at `R400` and `+0.04..+0.12 dB` at `R200–R250`) enable `2×–4×` bank-replicated LUTs (`-32%` to `-53%` bank conflicts) plus double-buffered weight staging.
- **v4.1 Action:** Add canonical dyadic `P1_2K_D4` generation alongside `P1_4K_D4`/`P1_8K_D2`, and benchmark bank-replicated `4K_D4`/`2K_D4` on SM120 low-batch decode (`M=1..16`).

### 1.4 Enforce Calibrated Block-32 Hessian LDLQ Default Everywhere — **`feat/v4.1` Hygiene**
- **Status:** All official BVT v4 production checkpoints already mandate calibrated Coupled Per-Block Hessian LDLQ + `scale_iters=2` + `beta_fold=True` (`+5` to `+12.2 dB` over data-free `H = I` WAVA on spiked/low-rank math & reasoning subspaces).
- **v4.1 Action:** Audit and retire or gate any legacy data-free `H = I` quantization scripts so production scripts fail closed unless calibrated Hessians are provided, and expose standalone post-quant `row_scale_fp16` / per-expert `β_e` calibration utilities.

### 1.5 Load-Time `tile_order` Interop (`gu_interleaved`) — **`v4.1` Runtime Spec**
- Keep a **single canonical on-disk Hugging Face layout** (`hyb_n32k64` per frozen v4 ABI) to prevent checkpoint fragmentation across serving engines.
- Document an optional load-time / compiled-engine-cache superblock permutation (e.g., `n128_k64_gu_interleaved` / `n128_k32_gu_interleaved`, `< 2 s` pure memcpy at load time, zero re-quantization) so Metal/MLX/FLARE runtimes can fuse `W13 + SwiGLU + FWHT128` with contiguous burst reads.

---

## 2. Calibration Corpus Overhaul (`EidoCal-PTQ v1.2.0`) — **Pre-Release Production Gate**

Independent token/extension auditing of `EidoCal-PTQ v1.1` uncovered three calibration skews (directly correlating with selective Rust/Java underperformance on early `3.30 bpw` checkpoints and `7×` higher `structured_tools` KLD):

1. **Eliminate Code Monoculture:** In `v1.1` `raw_text/code`, `137/137` `stackv2_code_long` files were `.py`/`.pyi` (`95.55%` Python, `0.95%` Rust, `0.00%` Java). **`v1.2.0`** enforces balanced 6-way core coding languages (**Python, Rust, Java, C/C++, Go, JS/TS**) plus a secondary tier across all three styles (`raw_text`, `chat_sft`, `swe_agent`).
2. **Strict Per-Sub-Domain Token Budgeting:** Fix row-interleaving token drowning where long `4K`-token sources drowned `250`-token sources (`eCFR` `93.8%` of legal, `doab_open_books` `68.0%` of prose, `arxiv_math` `95.5%` of math, `stackv2_code_long` `94.8%` of code).
3. **English-Weighted Core + Light Multilingual Floor + Native Multi-Turn Tools:** Keep core allocation heavily English (`~94–95%`) while adding a light-touch multilingual floor (`~5–6%`) so non-English experts are not starved without stealing bitrate from core English experts; add native multi-turn (`>2` messages) `tools_json` trajectories and replace MySQL DDL padding; keep strict MIT/Apache-2.0/CC0/Public-Domain license hygiene and add a held-out `eval_code_langs` multi-language diagnostic split.

---

## 3. Signal-Processing Depth Allocation (`Jackson SNR-Normalized Full-L + dB-Wiener`) — **`feat/v4.1`**

Replace piecewise empirical U-shape overrides and artificial expert floors (`c_min`) with a single, smooth, theory-based digital-filter allocation framework (`src/bvt/v41/jackson_allocator.py`):

1. **Jackson's Cascaded Roundoff-Noise Transfer Theorem (Full-$L$, Nyquist-Complete):**
   - Treat the $L$-layer transformer as a cascaded fixed-point digital filter ($h_{l+1} = h_l + f_l(h_l) + e_l$).
   - Inject **SNR-normalized** relative Gaussian noise ($\sigma = -15\,\text{dB}$ scaled to each layer's own routed-expert output RMS, capturing real discrete MoE router-flip cascades) at **every layer** $l \in \{0, \dots, L-1\}$ on clean assistant + raw OOD tokens (zero loss-masked prompt tokens).
   - Unlike 5-anchor parametric fits (which alias over narrowband architectural poles by `1.3–2.6 bpw` on real `DS-4.1`, `Qwen4`, and `GLM-5.4` curves), full-$L$ measurement captures both the natural U-shape (early cascade + pre-`lm_head` boundary) and every genuine architectural resonance automatically.
2. **Automatic Log-Domain (dB) Wiener Shrinkage:**
   - Run two independent stratified probe halves ($G_l^{(A)}, G_l^{(B)}$) to measure empirical probe variance $\sigma_{\text{probe}}^2$ vs. true cross-layer signal variance $\sigma_{\text{sig}}^2$, automatically setting the raised-cosine (Hann) low-pass shrinkage weight $\beta = \sigma_{\text{probe}}^2 / (\sigma_{\text{sig}}^2 + \sigma_{\text{probe}}^2)$.
   - Smooths finite-batch probe jitter without blurring repeatable architectural poles — zero magic constants, zero step discontinuities.
3. **Pure Mix-Steered KKT Reverse Water-Filling (Zero Expert `c_min` Floor):**
   - Allocate rates across `(layer, expert)` via exact global Lagrangian / KKT reverse water-filling using $G_l^{\text{opt}} \cdot \text{routing\_energy}_{l,e} \cdot \text{HNSE}_{l,e}(R)$ with **no artificial expert `c_min` floor**, allowing `EidoCal-PTQ v1.2.0` to steer expert bitrate allocation directly.

---

## 4. Paper 2 / Longer-Horizon Research Track

- **Damped Inter-Layer $\Sigma\Delta$ Error Feedback:** Stability-bounded ($\alpha < 0.5$) cross-layer residual compensation avoiding router-flip limit cycles.
- **Inverse-Filter / Stopband-Focused QAD:** Concentrate QAD learning-rate budget on heavily compressed stopband layers (`1 - W(x)`) while keeping clean passband layers stable.
- **Prompt-KL-Masked + KV-L2 QAD & Decision-Aware Fidelity Diagnostics:** Separate uncalibrated loss-masked prompt logits from assistant/OOD fidelity (`KL_rev`, `FlipRegret`, high-confidence tail leaks, sequence-level cluster bootstrap CIs).
- **Active-Zipf Bandwidth-Aware KKT & Carry-Free INT8 Vernier:** Account for real active top-$k$ decode bytes at `R400` and characterize single-MMA INT8 Vernier at `4.5–5.0 bpw`.
