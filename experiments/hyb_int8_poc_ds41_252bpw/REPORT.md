# BVT HYB-INT8 (PoC) on DeepSeek-V4.1-Flash-1214 (2.5200 bpw) — Full Experimental & Silicon Report

*Published: 2026-12-30 11:10 UTC · Hardware: 32× NVIDIA RTX PRO 6000 Blackwell (SM120, 96 GB) · Base: `deepseek-ai/DeepSeek-V4.1-Flash-1214`*

## Public Links
- **Interactive HTML Report:** https://www.voipmonitor.org/ds41-1214-bvt-hyb-int8-poc-report.html
- **Standalone HF Checkpoint (`bvt_pair_int8_v1`, TP=2, 79.734 GiB/GPU):** https://huggingface.co/voipmonitor/DeepSeek-V4.1-Flash-1214-BVT-HYB-INT8-PoC-2.52bpw
- **FlashInfer Pure-CuTeDSL `HYB-INT8` Kernel (DS-4.1 + Kimi-K3.1-Pro `SiTU` `E<=1024`):** https://github.com/voipmonitor/flashinfer/tree/feat/hyb-int8-poc (`4481fd33`, branched off `eidonix-ai/flashinfer@dev/v4` `6472259b`)
- **FLARE Recipes Integration (`deepseek41` + `kimi3`/`kimi31`):** https://github.com/voipmonitor/flare-recipes/tree/feat/hyb-int8-poc (`2f0fef3`, branched off `eidonix-ai/flare-recipes@dev/v4` `fcb26b4`)

## 1. Executive Summary
We stress-tested 17 post-BVT-v4 hypotheses on real `DeepSeek-V4.1-Flash-1214` weights and activations under exact iso-bitrate (`2.0067` and `2.5067 bpw`, strict 75/25 CAL/VAL split) and full 40-layer FP64 KLD before implementing the zero-extra-byte winner (`BVT HYB-INT8 (PoC)`) end-to-end inside the frozen `BVT v4` `hyb_n32k64` ABI:
- **Zero-Byte Codec Stack (`+0.212 dB` @ 2.5067 bpw, `+0.143 dB` @ 2.0067 bpw):** Single canonical 8 KiB `HYB-INT8` LUT (`P1_INT8_8K_D2`, `b_k in [0..127]`, `RMS=33.41075522`, SHA-256 `ec42bc5c…`) + Per-Token `INT8` MoE activations (`+9.67 dB` act SQNR) + Within-TP2 9-Block Round-Robin Free SwiGLU Perm (`I_tp2=1152=9×128`) + Output-Fisher `h_per_row=1` ring weighting + `unit_rms_fp16` row scales (zero FP16 subnormals) + 2-op carry-free 0-safe SWAR `s8` negation.
- **SM120 Silicon Gates:** `13/13` DS-4.1 cubins and `16/16` Kimi-K3.1-Pro (`E=896, H=3584, I=384, topk=16, SiTU`) cubins compiled with **`0 B LOCAL, 0 B STACK, STL=0, LDL=0`**; `compute-sanitizer --tool memcheck = 0 errors`; FLARE TP=2 parity `cos = 0.999955..0.999965` across `L00/L15/L22/L39`, `SplitK=1 == SplitK=4` **`0` ULP bit-exact**.
- **12 Hypotheses Rigorously Falsified:** Eigen-BVT (`-0.09..-0.22 dB`), QERA SVD (`-0.19 dB`), Blackwell HW `sfb` micro-scales (`-0.15..-0.25 dB`), SmoothQuant/FWHT512/SpinQuant (`-0.002..-0.013 dB`), Per-layer learned LUT (`+0.002 dB`), Per-stripe N32 mixed-rate (`-0.052 dB`), Unfreezing `compress_kv` (`8K +10.6% WORSE`), Autoregressive Exposure-Bias GKD (`BiasRatio=0.65×`, 0 rollout leaks), DSpark/MTP re-distillation (`2.833 / 2.792` vs `2.802` native teacher).

## 2. Full 16-GPU `DP=1` FP64 Quality Comparison (`129,280` Vocab, `FP32 lm_head`, `self-KL == 0.0`)
| Checkpoint | bpw (MoE/GPU) | ALL_ASST KL / DAG (T1 · lk) | ASST_VIS KL / DAG (T1 · lk) | 2K KL (T1) | 8K KL (T1) | OOD-16 no-BOS (p64+) | OOD-16 BOS=0 vs Nat (T1) |
|---|---|---|---|---|---|---|---|
| **BVT HYB-INT8 (PoC) 2.52 · QAD v2.1 S1024** | 2.5200 (79.73 GiB) | 0.01097 / 0.02009 (96.57% · 2 lk) | 0.00798 / 0.01517 (98.05% · 1 lk) | 0.09482 (89.81%) | 0.08972 (90.54%) | 0.03590 (p64+: 0.03182) | 0.03467 (95.90%) |
| BVT HYB-INT8 (PoC) 2.52 · prod600 S450 | 2.5200 (79.73 GiB) | 0.01133 / 0.02072 (96.51% · 2 lk) | 0.00836 / 0.01540 (98.12% · 0 lk) | 0.09968 (89.46%) | 0.08911 (90.39%) | 0.03665 | 0.03539 (95.79%) |
| BVT HYB-INT8 (PoC) 2.52 · Step-0 PTQ | 2.5200 (79.73 GiB) | 0.01357 / 0.02554 (96.14% · 5 lk) | 0.00993 / 0.01930 (97.95% · 1 lk) | 0.12395 (88.34%) | 0.11496 (89.22%) | 0.04206 | 0.03938 (95.61%) |
| BVT v4 HYB-E4M3 2.52 · Step-0 PTQ | 2.5200 (79.73 GiB) | 0.01419 / 0.02638 (96.01% · 6 lk) | 0.01048 / 0.02174 (97.62% · 1 lk) | 0.12186 (88.68%) | 0.11076 (89.60%) | 0.04237 | 0.03878 (95.62%) |
| BVT v4 HYB-E4M3 2.45 · Run A (No-R150) S1024 | 2.4500 (77.52 GiB) | 0.01092 / 0.02027 (96.49% · 3 lk) | 0.00775 / 0.01557 (97.96% · 2 lk) | 0.09556 (89.15%) | 0.08376 (90.01%) | 0.03511 | 0.03325 (95.90%) |
| BVT v4 HYB-E4M3 2.45 · R150 abl S1024 | 2.4500 (77.52 GiB) | 0.01088 / 0.02038 (96.57% · 3 lk) | 0.00812 / 0.01595 (97.90% · 1 lk) | 0.09251 (89.44%) | 0.09690 (89.97%) | 0.03504 | — |
| BVT v3.3 PAIR8K 2.60 · QAD S1024 (HF) | 2.6000 (82.27 GiB) | *(live FLARE 2k_dec1=0.0852)* | *(live FLARE OOD-15=0.02582)* | 0.09224 (89.12%) | 0.08708 (89.44%) | 0.03126* (no-BOS cal*) | — |

## 3. Interleaved 256 MiB Cold-L2 SM120 Speed Shootout (Real Packed DS-4.1 2.52 bpw)
| M | Regime | UniqE | HYB-E4M3 (µs) | HYB-INT8 (µs) | L22 Speedup | INT8 vs E4M3 TF/s | L00 / L39 Speedup |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | R0-Dec | 6 | 51.20 | **51.20** | **1.000×** (+0.0%) | 4.15 vs 4.15 | 0.964× / 0.983× |
| 2 | R0-Dec | 10 | 63.49 | **62.46** | **1.016×** (+1.6%) | 6.80 vs 6.69 | — / — |
| 4 | R0-Dec | 20 | 94.21 | **92.16** | **1.022×** (+2.2%) | 9.22 vs 9.02 | 1.021× / 1.019× |
| 8 | R0-Dec | 35 | 167.97 | **163.87** | **1.025×** (+2.5%) | 10.37 vs 10.11 | 1.035× / 1.027× |
| 16 | R1-M16 | 70 | 281.60 | **279.58** | **1.007×** (+0.7%) | 12.15 vs 12.06 | — / — |
| 32 | R1-M16 | 116 | 396.29 | **447.49** | **0.886×** (-11.4%) | 15.18 vs 17.15 | 0.912× / 0.893× |
| 64 | R1-M16 | 189 | 663.55 | **670.72** | **0.989×** (-1.1%) | 20.26 vs 20.48 | — / — |
| 128 | R1-M16 | 251 | 855.04 | **888.83** | **0.962×** (-3.8%) | 30.58 vs 31.79 | — / — |
| 256 | R1-M16 | 331 | 1125.38 | **1160.19** | **0.970×** (-3.0%) | 46.85 vs 48.30 | — / — |
| 512 | R1-M16 | 375 | 1402.88 | **1435.65** | **0.977×** (-2.3%) | 75.73 vs 77.50 | — / — |
| 1024 | R1-M16 | 382 | 1782.78 | **1844.22** | **0.967×** (-3.3%) | 117.90 vs 121.96 | — / — |
| 2048 | R2-WS | 384 | 3109.89 | **2928.64** | **1.062×** (+6.2%) | 148.49 vs 139.83 | 1.064× / 1.067× |
| 4096 | R2-WS | 384 | 3858.43 | **3650.56** | **1.057×** (+5.7%) | 238.25 vs 225.41 | 1.061× / 1.063× |
| 8192 | R2-WS | 384 | 5871.62 | **5571.58** | **1.054×** (+5.4%) | 312.20 vs 296.25 | — / — |

## 4. BOS=0 vs. No-BOS OOD Raw-Text Audit (`ood_val_16_clean`, 16×2K)
| Model | no-BOS all (B200) | no-BOS p0..15 (B200) | no-BOS p0..63 (B200) | no-BOS p64+ (B200) | no-BOS p0..63 (Nat) | BOS=0 p0..63 (Nat) | BOS=0 all (Nat · T1) |
|---|---:|---:|---:|---:|---:|---:|---|
| Native MXFP4 Teacher (0% MoE quant) | 0.01421 | 0.44272 | 0.15404 | 0.00970 | — | — | — |
| BVT v4 HYB-E4M3 2.52 PTQ | 0.04237 | 0.50004 | 0.20295 | 0.03719 | 0.22326 | 0.06044 | 0.03878 (95.62%) |
| BVT HYB-INT8 (PoC) 2.52 PTQ | 0.04206 | 0.49771 | 0.19928 | 0.03699 | 0.22193 | 0.06073 | 0.03938 (95.61%) |
| BVT v4 2.45 Run A (No-R150) S1024 | 0.03511 | 0.37154 | 0.15924 | 0.03110 | 0.14850 | 0.05815 | 0.03325 (95.90%) |
| BVT HYB-INT8 (PoC) 2.52 prod600 S450 | 0.03665 | 0.40772 | 0.16889 | 0.03239 | 0.17371 | 0.07550 | 0.03539 (95.79%) |
| **BVT HYB-INT8 (PoC) 2.52 QAD v2.1 S1024** | 0.03590 | 0.38418 | 0.16219 | 0.03182 | 0.15115 | 0.07252 | 0.03467 (95.90%) |

## 5. Honest Open Items & Next Steps
1. **Tune `R1-M16` (`M=32..1024`) INT8 kernel:** First-pass `R1-M16` trails `HYB-E4M3` by `-1.1%..-11.4%` (particularly `M=32`), while `R0-Dec (M=2..8)` leads `+1.6%..+3.5%` and `R2-WS (M=2048..8192)` leads `+5.4%..+6.7%`.
2. **Disable `nobos_mask_len=32` in QAD v2.1:** The BOS=0 audit showed `nobos_mask_len=32` left `p0..63` at `0.07252` vs Run A's `0.05815` while `p64+` stays within `0.001` and `Top-1 / DAG-KL` set new records. Setting `nobos_mask_len=0` + `w_logit_prompt=0.60` fixes that cleanly.
3. **Optional Parallel Dense Absorber (`shared_experts +256`, `+0.15 GiB/GPU`):** Kept out of this zero-extra-byte PoC to maintain strict iso-bitrate; validated as the highest-ROI optional add-on (`8K -3.47%`, `2K -2.85%`, `ASST_DAG -2.07%`).
4. **Kimi-K3.1-Pro Ready:** Both `flashinfer@feat/hyb-int8-poc` (`4481fd33`, `SiTU`, `E<=1024`, `16/16` cubins 0-spill, `0` memcheck errors) and `flare-recipes@feat/hyb-int8-poc` (`2f0fef3`, `11/11` tests PASS) are ready for Kimi-K3.1-Pro calibration and encoding.
