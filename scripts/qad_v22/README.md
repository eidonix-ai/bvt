# BVT v4.1 — 32-GPU QAD v2.2 & Kimi-K3.1-Pro TP=8 `HYB-E4M3` Stack

Verified 32-GPU (`PP=1 × DP=2 × EP=16`) **BVT v4.1 (`HYB-E4M3`, frozen `dev/v4` `bvt_pair_e4m3_v1` wire ABI)** PTQ, Continuous QAD v2.2, 0-ULP FLARE packing, and FP64 / live-serving audit stack for:

1. **DeepSeek-V4.1-Flash-1214 (`DS-4.1`, `TP=2`, `2.54 bpw`)** — `scripts/qad_v22/ds41/`
2. **Kimi-K3.1-Pro (`TP=8`, `1.90 bpw`, `SiTU`, 92 MoE layers × 896 experts)** — `scripts/qad_v22/kimi31/`

All artifacts target the frozen `dev/v4` `HYB-E4M3` wire format (`P1_8K_D2` LUT, `MUL_0xCB622CEC`, SHA-256 `40a28527...`, `tile_layout="hyb_n32k64"`, `sign_xor_mode="hash_msb_d2"`, `sfb=127`) with **0-ULP raw-E4M3 FP16 `row_scales` parity** across `PTQ == QAD == FLARE`.

---

## Directory Layout

```text
scripts/qad_v22/
├── README.md
├── ds41/
│   ├── bvt41_hyb_autograd_rooftop.py   # SM120 rooftop HYB-E4M3 MoE autograd w/ 0-ULP raw-E4M3 scale parity
│   ├── bvt41_sparse_attn_rooftop.py    # Fused Triton sparse-attn backward for --compress-kv-grad + dIndexK
│   ├── capture_ds41_v41_calib_16gpu.py # 16-GPU native MXFP4 teacher calibration + Output-Fisher capture
│   ├── encode_bvt41_ds41_32gpu.py      # 32-GPU Step-0 PTQ encoder (RR9 SwiGLU perm, EB-MoE, Output-Fisher)
│   ├── eval_dsa_recall_16gpu.py        # 16-GPU 8-layer DSA Top-512 indexer recall + Router Top-6 Jaccard
│   ├── eval_polyglot_czech_ood_16gpu.py# 16-GPU FP64 8-lang Polyglot Code + Czech OOD evaluator
│   ├── pack_bvt41_qad_checkpoint.py    # 0-ULP raw-E4M3 standalone HF/FLARE checkpoint packer
│   ├── probe_ds41_v41_rd5pt_16gpu.py   # 16-GPU direct 5-pt smooth cascade-weighted RD probe & waterfill
│   ├── run_bvt41_dp2_qadv22_ib.sh      # Parameterized 2-node 32-GPU InfiniBand launcher (env-driven)
│   └── train_bvt41_dp2_ep16_qadv22.py  # 32-GPU zero-bubble DP=2 x EP=16 QAD v2.2 trainer
└── kimi31/
    ├── audit_landmine_all92.py         # Full 92-layer norm / Hessian / FP16 subnormal range audit
    ├── encode_kimi31_bvt41_tp8_32gpu.py# 32-GPU TP=8 HYB-E4M3 SiTU encoder (FP64 rel-damp, EB-MoE, LW)
    ├── kimi31_bvt41_moe_autograd.py    # SM120 rooftop TP=8 packed-codes SiTU MoE autograd (FLARE_RS_MIN=1e-7)
    ├── pack_kimi31_bvt41_tp8_checkpoint.py # 0-ULP standalone TP=8 HF/FLARE packer & validator
    ├── train_kimi31_bvt41_tp8_qadv22_32gpu.py # 32-GPU DP=2 x EP=16 Kimi-K3.1-Pro QAD v2.2 trainer
    └── verify_l36_l83_ablation.py      # SM120 L36 & L83 held-out SQNR ablation + 2,112-stream parity suite
```

---

## 1. Locked DS-4.1 QAD v2.2 Recipe

- **Allocator (`probe_ds41_v41_rd5pt_16gpu.py`):** Direct 5-point routed-expert-only smooth perturbation RD probe (`{R200..R400}`, `0% R150`) with cascade-weighted smooth propagation, `DSpark` MTP-7 feeder guard (`L36 >= 2.35, L37 >= 2.45, L38 >= 2.45, L39 >= 2.50 bpw`), and within-layer `√route_count` (`α=0.50`, `c_min=0.0`) separate `(W1, W2)` KKT waterfill (`w2_mult=0.72`) at **`2.54 bpw`**.
- **Composite Logit Loss (zero-extra-GEMM analytical gradient):**
  - `w_kl_fwd = 0.55`
  - `w_kl_rev = 0.45` (`rev_eps = 1e-3`, exact zero-bias skew-reverse KL)
  - `w_fr = 0.18` (`fr_tau = 0.25`, `fr_topk = 64`, smooth expected FlipRegret)
  - `w_peak = 1.25` (`peak_p_thresh = 0.90`, `peak_margin = 0.015`, ReQAT confident-peak retention guard)
- **Fused `--compress-kv-grad` + `dIndexK` (`bvt41_sparse_attn_rooftop.py`):** Computes exact `dKV_comp = p^T @ dO + dS^T @ Q` directly inside `_rooftop_sparse_attn_bwd_dq_and_comp_kernel` for compressed slots (`idx >= S`) with zero extra kernel launches or extra `Q`/`dO`/`KV`/`LSE` reads, backpropagating exact `dCompressKV` and `dIndexK` through DS-4.1 KV-source layers (`L2, L8, L14, L20`).
- **Schedule, Cooldown & Packing:**
  - **WSD** (`1,024` steps, `30`-step warmup, Wave-2 routers + indexers @ step `550` with frozen Engram) + **BF16 precision cooldown** starting step `860` (`FP8_FWD_Y_A2A=False`).
  - **EMA (`decay = 0.995`)**, best checkpoint selected at **`s1000`**.
  - **0-ULP Raw-E4M3 FLARE Packing (`pack_bvt41_qad_checkpoint.py`):** Quantizes `((base * gain) * P1_8K_D2_INV_RMS).to(torch.float16)` directly during training, eval, and export so `PTQ == QAD == FLARE` at `0` ULP.

### Verified DS-4.1 `v4.1-v2 2.54 bpw` Results (EMA Best `s1000`)

#### Offline Exact FP64 Audit (`true_vocab_size = 129,280`, FP32 `lm_head`, `self_kl_max = 0.0`)

| Suite / Slice | Tokens | `KL_fwd` | `KL_rev` | `DAG_KL` | `Top-1` | `ReQAT p95→q80 Leaks` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ref_1214` `ALL_ASSISTANT` | 47,578 | **0.01078** | **0.01071** | **0.01974** | **96.62%** | **0 / 24,548 (0.000%)** |
| `ref_1214` `ASST_VIS` | 7,892 | **0.00790** | **0.00802** | **0.01394** | **98.11%** | **0 / 6,249 (0.000%)** |
| `OOD-16` (`16×2K`) | 32,752 | **0.03179** | **0.03193** | **0.05674** | **95.69%** | — |
| **Polyglot 8-Lang Code** (`cpp/cuda/go/java/py/rs/ts/zig`) | 54,909 | **0.02344** | — | — | — | **`-21.4%` vs Run A (`0.02980`) / `-14.3%` vs HF 2.60 (`0.02736`)** |
| **Czech OOD** (`human:czech`) | 7,112 | **0.04420** | **0.04468** | — | **92.10%** | `-21.1%` vs Run A (`0.05601`) / `-10.6%` vs HF 2.60 (`0.04942`) |
| **Polyglot + Czech Combined** | 62,021 | **0.02582** | **0.02732** | **0.04863** | **96.27%** | `83 / 41,346 (0.201%)` |
| **8-Layer DSA Top-512 Recall** (`8×8K`, `pos ≥ 1024`) | — | Mean **88.09%** (`L2 94.84%`, `L8 93.91%`, `L14 91.42%`) | Router Top-6 Jaccard **83.46%** | — | — | — |

#### Live `flare v0.8.0` Serving Qualification (`TP=2`, `DCP=2`, `C=32`)

- **Pure-VRAM KV Cache:** `8.07M` tokens
- **Tetris Throughput:** `405.5 AVG`
- **128K Prefill:** `31.8K tok/s`
- **Live `OOD-15` KLD:** `0.02972`
- **Errors:** `0`

---

## 2. Kimi-K3.1-Pro `TP=8` `HYB-E4M3` `1.90 bpw` `SiTU` Stack

Targets `moonshotai/Kimi-K3.1-Pro` (`92` MoE layers `L01..L92`, `896` routed experts, `top_k=16`, `H=3584`, `I_global=3072`, `I_tp8=384 = 3×128`, `SiTU` activation) under the frozen `dev/v4` `HYB-E4M3` wire ABI.

### Full 92-Layer Landmine Audit & Protections (`audit_landmine_all92.py`, `encode_kimi31_bvt41_tp8_32gpu.py`)

1. **Strictly Relative FP64 LDLQ Cholesky Damping:** Normalizes `H_rot / max(tr, 1e-30)` in FP64 *before* adding `lam_rel * I` (zero fixed `1e-5`/`1e-6` floor). Eliminates Hessian swamping across Kimi-K3.1-Pro's **`1,321×` `H_fc1` swing** (`3.36e-4` L12 .. `4.44e-1` L83) and **`249,041×` `H_mid` swing** (`6.64e-7` L12 .. `1.65e-1` L89; `1.69e-5` on L36).
2. **0-ULP Raw-E4M3 FP16 `row_scales` (`FLARE_RS_MIN = 1e-7`) & No Norm Folding:** Preserves near-dead `w1`/`w3` rows on `L01..L04/L24/L36` down to `9.88e-7` at `0` ULP (strictly above `FP16_MIN_SUBNORMAL = 5.96e-8`), while keeping `routed_expert_norm` unfolded (`W2` stays `≥ 7.86e-4 = 12.9×` FP16 normal floor; folding would distort RMSNorm on L36 where `eps / E[latent_sum^2] = 1.38`).
3. **Within-TP8 `RR3-snake` Free SiTU Permutation + Analytical SiTU Output-Fisher + `EB-MoE` + Ledoit-Wolf + Serving-Exact `beta_fold`:** `EB-MoE` `W1(N0=512)` + `W2(N0=256)` + `LW W2(eta=0.28)` + serving-exact `SiTU + MXFP8(bs=32, zero 1e-4 floor)` `beta_fold` (`[0.95, 1.05]`).

### Verified SM120 Ablation & Bit-Exact Parity (`verify_l36_l83_ablation.py`)

Strict 75% CAL / 25% held-out VAL temporal split on 32 real routed experts per layer (10 Cold, 12 Median, 10 Hot), scored on serving-exact `MXFP8(bs=32) + SiTU` expert output SQNR (dB):

| Layer & Regime | Rate | Baseline PTQ (naive `1e-5` damp) | Full BVT v4.1 (`HYB-E4M3`) | Gain |
| --- | --- | ---: | ---: | ---: |
| **L36** (`norm = 3.36e-3`, `H_mid = 1.69e-5`) | `R150` | `7.682 dB` | **`8.323 dB`** | **`+0.64 dB`** (`+0.641 dB`) |
| **L36** (`norm = 3.36e-3`, `H_mid = 1.69e-5`) | `R200` | `10.637 dB` | **`11.263 dB`** | **`+0.63 dB`** (`+0.626 dB`) |
| **L83** (`norm = 0.224`, `66.5×` L36) | `R150` | `5.515 dB` | **`6.597 dB`** | **`+1.08 dB`** (`+1.082 dB`) |
| **L83** (`norm = 0.224`, `66.5×` L36) | `R200` | `8.293 dB` | **`9.508 dB`** | **`+1.22 dB`** (`+1.215 dB`) |

- **Circular Roundtrip:** **`0.0`** max error across all **`2,112`** packed `(N32, K64)` streams.
- **0-ULP Reload & Autograd Parity:** `0.0` max diff across `w1_rs`, `w2_rs`, `w13_bf16`, `w2_bf16`, and `moe_fwd`; `9.88e-7` subnormal preserved at `0` ULP; finite non-zero backward verified in `kimi31_bvt41_moe_autograd.py`.
- **FLARE Serving Validation:** `detect_bvt_checkpoint`, `ModelConfig.load` + `validate_shard(TP=8)`, and `Bvt33Pair8kNativeTPMoE` `SiTU` layer load all verified.

---

## 3. Running DS-4.1 QAD v2.2 (2-Node 32-GPU IB)

Set your cluster and dataset paths via environment variables (no hardcoded node IPs):

```bash
export MASTER_ADDR="<node0-rdma-ip-or-hostname>"   # defaults to 127.0.0.1
export MASTER_PORT=29872
export NCCL_IB_HCA=mlx5_0
export NCCL_SOCKET_IFNAME=ib0
export GLOO_SOCKET_IFNAME=ib0

export DS41_SNAPSHOT_DIR="/path/to/DeepSeek-V4.1-Flash-1214"
export DP0_TEACHER_DIR="/path/to/teacher_idx_268m_onpolicy"
export DP0_HFINAL_DIR="/path/to/teacher_hfinal_268m_onpolicy"
export B200_DIR="/path/to/eval/ref_1214_clean"
export OOD_DIR="/path/to/eval/ood_val_16_clean"

# Node 0:
bash scripts/qad_v22/ds41/run_bvt41_dp2_qadv22_ib.sh 0 /path/to/sidecars_tp2 /path/to/out_qad /path/to/logs/qadv22
# Node 1:
bash scripts/qad_v22/ds41/run_bvt41_dp2_qadv22_ib.sh 1 /path/to/sidecars_tp2 /path/to/out_qad /path/to/logs/qadv22
```
