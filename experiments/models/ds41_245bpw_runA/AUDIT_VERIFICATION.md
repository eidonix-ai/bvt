# Audit Verification — `ds41_245bpw_runA` (Frozen `dev/v4` `HYB-E4M3` `2.4500 bpw`)

- **HF Post-QAD (s1024):** `https://huggingface.co/voipmonitor/DeepSeek-V4.1-Flash-1214-BVT-HYB-E4M3-2.45bpw` (rev `2080c24ede476b1d0ddb20dc3452535009225dee`)
- **HF Step-0 PTQ:** `https://huggingface.co/voipmonitor/DeepSeek-V4.1-Flash-1214-BVT-HYB-E4M3-2.45bpw-Step0-PTQ` (rev `3284f1b0731d164388c038fe1127030d03f19cb2`)
- **ABI & Stack:** `bvt_pair_e4m3_v1`, `hyb_n32k64`, `hash_msb_d2`, `P1_8K_D2` (`40a285275c549993...`), `R200` floor (`0% R150`), `EidoCal-PTQ v1.1.1+` (`44214fd`), `detect_bvt_checkpoint` PASS on `flare-recipes@fcb26b4` + `flashinfer@6472259b` (`77.520 GiB/GPU` TP=2).
- **Explicit QAD Disclosure:** `compress_kv_grad: false` (`compress_kv` detached under `torch.no_grad()` during QAD).
- **Primitive IEEE-754 FP64 Metrics (129,280 vocab, FP32 `lm_head`, self-KL `0.000000`):**
  - `ref_1214 8x8K`: Step-0 `0.12083` -> QAD-1024 **`0.08376`** (`Top-1 90.01%`; iso-bitrate R150 control `0.09690`)
  - `ref_1214 ALL_ASSISTANT` (`47,578` tok): Step-0 `0.01544` -> QAD-1024 **`0.01092`** (`KL_rev 0.01114`, `Top-1 96.49%`, `p>=0.80` cat-flip `0.0099%`, ReQAT `p>=0.95 & q<0.80`: `3`)
  - `ASST_THINK`: `0.01155` (`Top-1 96.20%`) | `ASST_VIS`: **`0.00775`** (`Top-1 97.96%`)
  - `ood_val_16x2K` (raw text): Step-0 `0.04383` -> QAD-1024 **`0.03511`** (`Top-1 95.55%`)
