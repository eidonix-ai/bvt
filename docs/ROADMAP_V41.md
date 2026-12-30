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
3. **Clean Per-Domain `80/20` EN/Foreign Default + Native Multi-Turn Tools & Zero-Duplication Sidecars:** Keep `code` `raw_text` and `structured_tools` schemas cleanly decoupled (`language: null`), apply `80/20` EN/Foreign per natural-language domain (`~11–13%` realized global foreign share, with `ptq_default_en94_multi06.yaml` shipped alongside for English-core PTQ), add native multi-turn MCP `tools_json` (`Toucan-1.5M`, `Nemotron-Post-Training-v1/tool_calling`) + bundled-snapshot mock-tool agentic OPD, preserve strict non-copyleft permissive licensing + `in_family` vs `ood_only` eval separation, and ship `eval_diagnostics_v12.jsonl` + `eval_eidocal_kld.py` v1.2 (full locked contract in `spec/EIDOCAL_PTQ_V12_SPEC.md`).

---

## 3. Signal-Processing & Information-Geometry Depth Allocation (`√(BF16-Bg × Exact-Fisher)` + dB-Wiener) — **`feat/v4.1`**

Replace piecewise empirical U-shape overrides and artificial expert floors (`c_min`) with a smooth, parameter-free allocation framework (`src/bvt_v41/jackson_allocator.py`):

1. **Full-$L$ SNR-Normalized Finite-Noise Transfer Probe (`BF16-Bg -15 dB`):**
   - Inject SNR-normalized relative Gaussian noise ($\sigma = -15\,\text{dB}$ scaled to each layer's routed-expert output RMS) at every layer $l \in \{0, \dots, L-1\}$ on clean assistant + raw OOD tokens (zero loss-masked prompts), capturing discrete `top_k` MoE router-flip cascades (`37×` larger than continuous backprop on early layers!) plus narrowband architectural poles (`L22`, `L27*`, `L09`).
   - Run two independent stratified halves ($G_l^{(A)}, G_l^{(B)}$) to apply automatic log-domain (dB) Wiener shrinkage ($\beta = \sigma_{\text{probe}}^2 / (\sigma_{\text{sig}}^2 + \sigma_{\text{probe}}^2)$), smoothing batch jitter without blurring repeatable poles.
2. **Parameter-Free Geometric Mean with 1-Pass Exact Output Fisher (`√(G_BF16 × G_Fisher)`):**
   - Pair the discrete-cascade-aware `BF16-Bg` gain with 1-pass exact backprop Output Fisher (which captures continuous pre-`lm_head` logit sensitivity) via their parameter-free geometric mean $\sqrt{G_{\text{BF16}} \cdot G_{\text{Fisher}}}$ — automatically recovering early cascade protection, narrowband poles, and the late output boundary with zero hardcoded constants.
3. **Pure Mix-Steered KKT Reverse Water-Filling (Zero Expert `c_min` Floor):**
   - Allocate rates across `(layer, expert)` via exact global Lagrangian / KKT reverse water-filling with **no artificial expert `c_min` floor**, allowing `EidoCal-PTQ v1.2.0` to steer expert bitrate allocation directly.

---

## 4. Cold-Expert Hessian Regularization, Bilinear Gauges & Stability Guards (Cited: `nagi-quant`) — **`feat/v4.1`**

Inspired by empirical findings and boundary laws documented in [`nagisanzenin/nagi-quant`](https://github.com/nagisanzenin/nagi-quant) (Pillars XV–XXIII, Boundary Laws #1–#34; verified across `Muse-Glimmer-1.5-30B` and `Qwen4-35B-A3B`):

1. **Empirical-Bayes Cold-Expert Hessian Shrinkage (`EB-MoE` + Ledoit-Wolf) — `feat/v4.1` (`src/bvt_v41/eb_moe_gauge.py`):**
   - Rather than adding an artificial `c_min` bitrate floor (which fights calibration-mix steering), regularize rare/cold MoE expert Hessians directly toward the full-rank layer-pooled input Hessian $\bar{H}_{\text{layer}}$ (`nagi-quant` Pillar XXIII `T23d` / `E26`, where `EB-MoE` cut cold-expert OOD MSE by `-26.9%` and overall OOD MSE by `-40.3%` with `0` cold regressions):
     $$\tilde{H}_e = \frac{N_e}{N_e + N_0}\hat{H}_e + \frac{N_0}{N_e + N_0}\bar{H}_{\text{layer}}$$
     with optional Ledoit-Wolf diagonal shrinkage ($\eta \approx 0.28$). Zero wire-ABI change, zero runtime cost, zero `c_min` floor.
2. **Monotone-Gated Zero-Cost Bilinear Gauge Transforms (`SwiGLU Up↔Down` `D^+` & `VO-gauge`) — `feat/v4.1` (`src/bvt_v41/eb_moe_gauge.py`):**
   - Exploit exact homogeneity of `SiLU(W_gate x) ⊙ (W_up x)` in `W_up` (scaling `W_up` row $j$ by $s_j > 0$ and dividing `W_down` column $j$ by $s_j$) and exact `W_V ↔ W_O` gauge invariance in dense attention (`nagi-quant` `G_stock^eco`, `E22`, `52/52` `VO-gauge` and `48/52` `SwiGLU` accepts with `P_res = I`, preserving `mmproj`/`MTP`/`DFlash-2` bit-identically).
   - Complements Nero's Item #2 (`W_down` outlier equalization before `FWHT128`) at `0` extra bytes and `0` runtime FLOPs. Gate strictly monotonically per layer/expert so flat-spectrum layers stay untouched (`nagi-quant` Boundary Law #34).
3. **Native Chat-Template Alignment, Long-Horizon Calibration & Multi-Domain `p99.9 / L_max` Guards:**
   - Render all `chat_sft` / `agentic_reasoning` calibration sequences through each target model's exact `chat_template.jinja` (preventing the `4.66×` chat-template nullspace explosion in `nagi-quant` Boundary Laws #9 & #24) and preserve genuine `4K–8K` long-reasoning traces (avoiding the `seq_len = 1024` premature-exit anti-proxy in Boundary Laws #19 & #22).
   - Gate per-layer v4.1 transforms on `(mean MSE + worst-domain + p99.9 + L_max)` and adopt 3-channel loop auditing (`n-gram` + motif + monotonic arithmetic spiral, Boundary Law #16).
4. **Explicitly Excluded Dead-Ends (Already Falsified in `nagi-quant`):**
   - *Row-coupled router-nullspace CDQ on deep MoEs* (Boundary Law #33: `+7.4%` isotropic collateral exceeds `3.85%` 40L dilution ceiling).
   - *Activation-importance or flat-spectrum weight-norm column sorting* (`PermPack` / `WNormSort`, Boundary Laws #29 & #34: hurts `+1.5%–15.5%` MSE; prefer Nero's cross-block `Stride-Perm` or native Blackwell `sfb` block scales).
   - *Folding FP32 `RMSNorm` into 2-bit weights* (Boundary Law #1: `3.3×–3.6×` KL blowup).
   - *`Q3c` sink eviction on narrow MoE experts* (`d_ff = 512`, `B = 2`, Boundary Law #33: `+10%` MSE regression).
   - *Over-distilling already-clean PTQ on short contexts* (Boundary Law #23: always gate QAD on held-out OOD + long-CoT reasoning).

---

## 5. Paper 2 / Longer-Horizon Research Track

- **Damped Inter-Layer $\Sigma\Delta$ Error Feedback:** Stability-bounded ($\alpha < 0.5$) cross-layer residual compensation avoiding router-flip limit cycles.
- **Inverse-Filter / Stopband-Focused QAD:** Concentrate QAD learning-rate budget on heavily compressed stopband layers (`1 - W(x)`) while keeping clean passband layers stable.
- **Prompt-KL-Masked + KV-L2 QAD & Decision-Aware Fidelity Diagnostics:** Separate uncalibrated loss-masked prompt logits from assistant/OOD fidelity (`KL_rev`, `FlipRegret`, high-confidence tail leaks, sequence-level cluster bootstrap CIs).
- **Active-Zipf Bandwidth-Aware KKT & Carry-Free INT8 Vernier:** Account for real active top-$k$ decode bytes at `R400` and characterize single-MMA INT8 Vernier at `4.5–5.0 bpw`.
