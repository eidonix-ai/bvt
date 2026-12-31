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

## 3. Locked BVT v4.1 Allocator: Direct Routed-Expert 5-Point RD + `√rc` (`α=0.50`) + `EB-MoE (W1+W2)` (`c_min=0`) — **SILICON-LOCKED on `feat/v4.1`**

Replaces empirical U-shape piecewise schedules and artificial expert `c_min` floors with a zero-magic-constant, 2-stage principled allocator (`src/bvt_v41/jackson_allocator.py::solve_direct_rd_v41_allocation` + `src/bvt_v41/eb_moe_gauge.py::EBMoEPriorConfig`):

1. **Stage 1 — Direct 5-Point Routed-Expert-Only Layer RD Probe (`~3 min` on 4 GPUs):**
   - Measure exact FP64 KL across all $L$ layers when perturbing **only the quantized routed experts (`W1`, `W2`)** at the exact codec NMSE menu (`R200..R400`), excluding the unquantized shared expert and residual stream (eliminating the single-point whole-layer-output pole mirage at `L22`).
   - Extract each layer's lower convex hull of $(\text{bpw}, \text{KL}_l)$ and solve the exact global marginal-slope ($-\Delta \text{KL}_l / \Delta \text{bpw}$) Lagrangian for per-layer bit budgets $B_l$.
2. **Stage 2 — Sublinear Square-Root Within-Layer Allocation (`w_{l,e} = √route_count`, `α=0.50`, `c_min=0.0`):**
   - Inside each layer, solve exact KKT discrete water-filling to match $B_l$ with $w_{l,e} = \sqrt{N_{l,e}}$ and **strictly zero artificial `c_min` floor**, allowing `EidoCal-PTQ v1.2.0` to steer expert budgets directly.
3. **Cold-Expert Hessian Regularization (`EB-MoE` on BOTH `W1` and `W2`):**
   - Regularize every expert's input Hessian toward its layer-pooled full-rank Hessian via $\tilde{H}_e = \frac{N_e}{N_e + N_0}\hat{H}_e + \frac{N_0}{N_e + N_0}\bar{H}_{\text{layer}}$ (`n0_w1 = 512`, `n0_w2 = 256`), protecting cold experts without stealing bits via a floor.

### Audited Silicon Validation (`Qwen4-35B-A3B`, Exact Iso-Bitrate `2.500000 bpw` = `10,066,317,312 B`, `W4A8`, 248K-Vocab FP64 KLD)

| Arm (`2.500 bpw` exact, `0` extra bytes, `c_min=0`) | WikiText-2 KL / PPL / Top-1 | OOD-15 KL / PPL / Top-1 | `eval_dev_384` ALL / COMPL (T1) |
|---|---|---|---|
| Audited `dev/v4` `HYB-E4M3 2.50` ref (`c_min=0.15`, `rc^0.75`) | `0.228699` / `7.7047` / `81.934%` | `0.143070` / `3.9489` / `88.778%` | `0.195763` / `0.133134` |
| `uniform` (`2.50` flat, no `EB-MoE`) | `0.180927` / `7.5187` / `83.875%` | `0.129314` / `3.8966` / `89.109%` | `0.188544` / `0.119821` |
| `uniform + EB-MoE (W1+W2)` | `0.164667` / `7.5079` / `84.359%` | `0.119240` / `3.8495` / `89.679%` | `0.180886` / `0.111286` (`89.78%`) |
| `rd5pt_layer_only + EB-MoE (W1+W2)` (`α=0.00`) | `0.160170` / `7.5274` / `84.421%` | `0.120573` / `3.8602` / `89.407%` | `0.181266` / `0.109557` (`89.83%`) |
| `rd5pt_exp25 + EB-MoE (W1+W2)` (`α=0.25`) | **`0.156385`** / `7.4998` / **`84.691%`** | `0.109568` / `3.8374` / `89.633%` | `0.171411` / `0.101632` (`90.25%`) |
| **`rd5pt_exp50 + EB-MoE (W1+W2)` (`α=0.50`, LOCKED)** | `0.160876` (`-29.7%`) / **`7.4971`** / `84.640%` | **`0.107635` (`-24.8%`)** / **`3.8364`** / **`90.033%`** | **`0.168715` (`-13.8%`) / `0.100586` (`-24.4%`, `90.39%`)** |
| *Reference: Audited `dev/v4` **`3.00 bpw`** (`+20%` bytes)* | *`0.1489`* | *`0.1060`* | — |

`rd5pt_exp50` (`α=0.50`) wins **WT2 PPL (`7.4971`)**, **OOD-15 KL/PPL/Top-1/p99 (`0.107635` / `3.8364` / `90.033%` / `1.6526`)**, **`eval_dev_384` ALL (`0.168715`) & COMPL (`0.100586`)**, **all 3 styles** (`agentic_reasoning` `0.2971`, `assistant` `0.2385`, `raw_text` `0.0776`), and **7 of 8 domains** — bringing `2.500 bpw` within `+0.0016` OOD-15 KL of `dev/v4`'s `3.00 bpw` checkpoint with zero wire-ABI changes.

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

## 5. Production Scaling Upgrades Verified on DeepSeek-V4.1 & Kimi-K3.1-Pro — **`feat/v4.1`**

Full-scale Step-0 PTQ deployments on `DeepSeek-V4.1` (40L × 384E, sparse-attention DSA + capped SwiGLU) and `Kimi-K3.1-Pro` (92L × 384E, `SiTU`, TP=8) surfaced four targeted numerical and allocation upgrades, all implemented backward-compatibly on `feat/v4.1` with zero wire-ABI changes:

1. **Early-Layer Cascade-Weighted Smooth Waterfill (`jackson_allocator.py::compute_early_cascade_weights`, `solve_direct_rd_v41_allocation`):**
   - Controlled iso-`2.55 bpw` causal layer-swap experiments on `DeepSeek-V4.1` proved that frozen-route / frozen-topk 5-pt RD probes underestimate true unfrozen early-layer sensitivity: layers `L00–L10` exhibit **`2.0×–4.3×` higher unfrozen `dKL/dB`** because early quantization noise drives downstream hard top-$k$ router flips and sparse-attention (`DSA`) indexer selection drift.
   - Adding a smooth decaying early cascade prior $c_{\text{casc}}(\ell) = A\,(1 - \ell / L_{\text{cut}})^p$ (`cascade_amp=1.60`, `cascade_cutoff=20`, `cascade_power=1.2`) + optional `layer_min_bpw` guards (e.g., `DSpark` / MTP-7 feeders `L36..L39`) inside continuous log-linear water-filling cut DS-4.1 Step-0 `98K` combined KL from `0.13023 → 0.11969` (`-8.1%`, `8K` KL `0.12751 → 0.11544`, `-9.5%`) while boosting `DSA` top-512 recall `87.37% → 88.44%` and router top-6 Jaccard `81.79% → 83.46%` at iso-`2.54 bpw`.
2. **MoE `W2` Ledoit-Wolf Diagonal Shrinkage (`eb_moe_gauge.py::EBMoEPriorConfig.ledoit_wolf_eta_w2`, `eb_moe_shrink_w2_hessian`):**
   - Applying trace-preserving Ledoit-Wolf shrinkage (`ledoit_wolf_eta_w2 = 0.28`, default `0.0` for backward compatibility) specifically on post-activation `W2` Hessians (`H_mid`) on top of `EB-MoE (W1+W2)` delivers a consistent **`+0.05..+0.06 dB`** SQNR gain across both `DeepSeek-V4.1` `L22` (`R200`: `10.2805 → 10.3348 dB`, `R250`: `13.1690 → 13.2277 dB`) and `Kimi-K3.1-Pro` `L36`/`L83` without touching `W1`.
3. **Kimi-K3.1-Pro `SiTU` Strict FP64 Relative Cholesky & `1e-7` Row-Scale Floor (`eb_moe_gauge.py::prepare_cholesky_fp64_rel`, `FLARE_RS_MIN`):**
   - Across `Kimi-K3.1-Pro`'s 92 layers, `H_fc1` spans **`1,321×`** (`3.36e-4` on `L12` to `4.44e-1` on `L83`) and post-`SiTU` `H_mid` spans **`249,041×`** (`6.64e-7` on `L12` to `1.65e-1` on `L89`, `1.69e-5` on `L36`). Any fixed `1e-5`/`1e-6` absolute damping floor swamps `L36` by `59%` and `L12` by `1,506%`. `prepare_cholesky_fp64_rel` normalizes `H_sym / max(mean_diag, 1e-30)` in strict FP64 **before** adding relative damping `lam_rel * I` (zero absolute damping floor), restoring exact scale invariance across `1e-8..1e+2`.
   - `FLARE_RS_MIN = 1e-7` (`~1.68×` FP16 min subnormal `5.96e-8`) replaces legacy `1e-5` row-scale clamps so near-dead `Kimi-K3.1-Pro` `L01..L36` `w1`/`w3` rows down to `9.88e-7` remain strictly positive in FP16 without `10×` clamping collapse.
4. **`EidoCal-PTQ v1.2.2` Hygiene Recommendations (`eidocal_v12/verify_eidocal_ptq.py`, `schema.py`):**
   - **65 Embedded-NUL Purge:** Fail-closed NUL-byte (`\x00`) rejection (`contains_nul_byte` / `find_nul_byte_fields` enforced inside `verify_row_hygiene`) catches the 65 corrupted NUL rows found across upstream `v1.2.1` `eval_*` splits (`eval_dev_384`, `eval_confirm_1152`, `eval_diagnostics_v12`) across both raw text and JSON-serialized message payloads.
   - **MIT `ziglang/zig` Tail-Code Backfill:** Backfill paper-thin long-tail systems code (`zig` at 2 rows / `478` tok in `v1.2.1`, plus `cuda`, `verilog`, `dockerfile`, `assembly`, `glsl`) using strictly permissive `MIT` `ziglang/zig/lib/std` and permissive-SPDX `bigcode/commitpackft`.
   - **Optional 17th Human Language (`Apache-2.0` Czech):** Add strictly permissive `Apache-2.0` `CohereLabs/aya_collection_language_split` (`czech` train + disjoint `test`) for Central European / Slavic MoE coverage without breaking the pinned 16-language `v1.2.1` default schema.

---

## 6. Paper 2 / Longer-Horizon Research Track

- **Damped Inter-Layer $\Sigma\Delta$ Error Feedback:** Stability-bounded ($\alpha < 0.5$) cross-layer residual compensation avoiding router-flip limit cycles.
- **Inverse-Filter / Stopband-Focused QAD:** Concentrate QAD learning-rate budget on heavily compressed stopband layers (`1 - W(x)`) while keeping clean passband layers stable.
- **Prompt-KL-Masked + KV-L2 QAD & Decision-Aware Fidelity Diagnostics:** Separate uncalibrated loss-masked prompt logits from assistant/OOD fidelity (`KL_rev`, `FlipRegret`, high-confidence tail leaks, sequence-level cluster bootstrap CIs).
- **Active-Zipf Bandwidth-Aware KKT & Carry-Free INT8 Vernier:** Account for real active top-$k$ decode bytes at `R400` and characterize single-MMA INT8 Vernier at `4.5–5.0 bpw`.
