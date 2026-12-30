# BVT HYB-INT8 (PoC) on DeepSeek-V4.1-Flash-1214 (2.5200 bpw) — Full Experimental & Silicon Report

*Published: 2026-12-30 14:03 UTC · Hardware: 32× NVIDIA RTX PRO 6000 Blackwell (SM120, 96 GB) · Base: `deepseek-ai/DeepSeek-V4.1-Flash-1214`*

## Public Links
- **Interactive HTML Report:** https://www.voipmonitor.org/ds41-1214-bvt-hyb-int8-poc-report.html
- **Standalone HF Checkpoint (`bvt_pair_int8_v1`, TP=2, 79.734 GiB/GPU):** https://huggingface.co/voipmonitor/DeepSeek-V4.1-Flash-1214-BVT-HYB-INT8-PoC-2.52bpw
- **FlashInfer SM120 Rooftop Pure-CuTeDSL `HYB-INT8` Kernel (DS-4.1 + Kimi-K3.1-Pro `SiTU` `E<=1024`):** https://github.com/voipmonitor/flashinfer/tree/feat/hyb-int8-poc (`cffee74e`, branched off `eidonix-ai/flashinfer@dev/v4` `6472259b`)
- **FLARE Recipes Integration (`deepseek41` + Persistent Decode + Zero-Spike Loader + `kimi3`/`kimi31`):** https://github.com/voipmonitor/flare-recipes/tree/feat/hyb-int8-poc (`bb16e48`, branched off `eidonix-ai/flare-recipes@dev/v4` `fcb26b4`)

## 1. Executive Summary
We stress-tested 17 post-BVT-v4 hypotheses on real `DeepSeek-V4.1-Flash-1214` weights and activations under exact iso-bitrate (`2.0067` and `2.5067 bpw`, strict 75/25 CAL/VAL split) and full 40-layer FP64 KLD before implementing the zero-extra-byte winner (`BVT HYB-INT8 (PoC)`) end-to-end inside the frozen `BVT v4` `hyb_n32k64` ABI:
- **Zero-Byte Codec Stack (`+0.212 dB` on DS-4.1, `+0.361 dB` on Kimi-K3.1-Pro @ 2.52 bpw):** Single canonical 8 KiB `HYB-INT8` LUT (`P1_INT8_8K_D2`, `b_k in [0..127]`, `RMS=33.41075522`, SHA-256 `ec42bc5c…`) + Per-Token `INT8` MoE activations + Within-TP Free SwiGLU/SiTU Perm + Output-Fisher `h_per_row=1` ring weighting + `unit_rms_fp16` row scales + 2-op carry-free 0-safe SWAR `s8` negation.
- **SM120 Rooftop Silicon Performance:** **14/14 wins (`+4.1%..+35.1%`)** on DS-4.1 L22 (`381.30 TF/s` @ `M=8192`, `M=1 +31.6%`), **`+9.9%` @ `M=1` / `+8.9%` @ `M=16`** on 3-stage Persistent Decode (`cos=0.999999`), and **`463.99 TF/s` (`+60.1%..+69.8%` prefill, `+40.6%` M=1 decode)** on Kimi-K3.1-Pro TP=8 `SiTU`.
- **Live End-to-End FLARE `gb202-tp2-dcp2` (`2× 96 GB`) vs. Published HF `BVT v3.3 2.60 bpw`:** **`9,815,808` KV tokens (`8.2 GiB`, `2.28×` larger KV pool)**, **`33.2K–33.4K tok/s` cold prefill (`+4.4%..+5.1%` faster)**, **Tetris `AVG 409.6–417.7 tok/s` (`+1.9%`, `MAX 595.5`)**, **`C=1/4/8/16 @ 0K = 275.3 / 624.5 / 1,011.6 / 1,440.5 tok/s`**, **`C=16 @ 32K = 1,457.1 tok/s`**, **`OOD-15 Top-1 = 93.65%`**, **`8k_decode1 = 0.09293` (`-10.3%` vs HF 2.60)**, **`0` server errors**.
- **SM120 Safety Gates:** `34/34` cubins (`16/16` DS-4.1 + `16/16` Kimi TP=8 + `2/2` Persistent Decode `PreFfn`/`PostFfn`) = **`0 B LOCAL, 0 B STACK, STL=0, LDL=0`**; `compute-sanitizer --tool memcheck = 0 errors` on BOTH DS-4.1 and Kimi; `13/13` FlashInfer CUDA pytest + `23/23` `flare-recipes` pytest PASS; FLARE TP=2 parity `cos = 0.999955..0.999965`, `SplitK=1 == SplitK=4` **`0` ULP bit-exact**.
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
| 1 | R0-Dec | 6 | 51.20 | **38.91** | **1.316×** (+31.6%) | 5.46 vs 4.15 | 1.256× / 1.302× |
| 2 | R0-Dec | 10 | 62.43 | **54.27** | **1.150×** (+15.0%) | 7.82 vs 6.80 | — / — |
| 4 | R0-Dec | 20 | 94.21 | **90.11** | **1.046×** (+4.5%) | 9.43 vs 9.02 | 1.044× / 1.038× |
| 8 | R0-Dec | 35 | 166.91 | **155.68** | **1.072×** (+7.2%) | 10.91 vs 10.18 | 1.085× / 1.057× |
| 16 | R1-M16 | 70 | 279.55 | **252.93** | **1.105×** (+10.5%) | 13.43 vs 12.15 | — / — |
| 32 | R1-M16 | 116 | 393.22 | **377.82** | **1.041×** (+4.1%) | 17.98 vs 17.28 | 1.035× / 1.038× |
| 64 | R1-M16 | 189 | 656.38 | **606.21** | **1.083×** (+8.3%) | 22.42 vs 20.70 | — / — |
| 128 | R1-M16 | 251 | 855.04 | **775.20** | **1.103×** (+10.3%) | 35.06 vs 31.79 | — / — |
| 256 | R1-M16 | 331 | 1105.92 | **1031.14** | **1.073×** (+7.2%) | 52.72 vs 49.15 | — / — |
| 512 | R1-M16 | 375 | 1379.33 | **1275.87** | **1.081×** (+8.1%) | 85.21 vs 78.82 | — / — |
| 1024 | R1-M16 | 382 | 1756.16 | **1645.60** | **1.067×** (+6.7%) | 132.13 vs 123.81 | — / — |
| 2048 | R2-WS | 384 | 3088.35 | **2286.59** | **1.351×** (+35.1%) | 190.18 vs 140.81 | 1.339× / 1.342× |
| 4096 | R2-WS | 384 | 3822.59 | **2922.50** | **1.308×** (+30.8%) | 297.60 vs 227.52 | 1.305× / 1.312× |
| 8192 | R2-WS | 384 | 5760.00 | **4561.95** | **1.263×** (+26.3%) | 381.30 vs 301.99 | — / — |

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
1. **Disable `nobos_mask_len=32` in QAD v2.1:** The BOS=0 audit showed `nobos_mask_len=32` left `p0..63` at `0.07252` vs Run A's `0.05815` while `p64+` stays within `0.001` and `Top-1 / DAG-KL` set new records. Setting `nobos_mask_len=0` + `w_logit_prompt=0.60` fixes that cleanly.
2. **Optional Parallel Dense Absorber (`shared_experts +256`, `+0.15 GiB/GPU`):** Kept out of this zero-extra-byte PoC to maintain strict iso-bitrate; validated as the highest-ROI optional add-on (`8K -3.47%`, `2K -2.85%`, `ASST_DAG -2.07%`).
3. **Kimi-K3.1-Pro Phase 0 Complete -> Ready for Full Encoding:** All 93 layers calibrated (`256` cal + `64` qual), ultra-flat routing verified across all 8 AttnRes blocks (`rc_p10 = 0.421–0.573`), and 5-layer knee check confirms `HYB-INT8 (PoC)` dominates `HYB-E4M3` across every rate (`+0.361 dB @ 2.52 bpw`, `+1.794 dB @ R400`) alongside `464 TF/s` (`+60–70%`) SM120 prefill speed.
