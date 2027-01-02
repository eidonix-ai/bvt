# BVT — Block-Scaled Vernier Trellis

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**BVT (Block-Scaled Vernier Trellis)** is a hardware-co-designed mixed-rate MoE weight quantizer and CUDA C++ inference kernel suite targeting block-scaled tensor cores on NVIDIA Blackwell GPUs (`sm_120a` and `sm_121a`).

- **Whitepaper:** [paper/bvt.pdf](paper/bvt.pdf) ([LaTeX source](paper/bvt.tex))
- **Calibration Corpus:** [`local-inference-lab/eidocal-ptq`](https://huggingface.co/datasets/local-inference-lab/eidocal-ptq) (`v1.2.2`, strictly non-ShareAlike permissive-SPDX calibration pantry & OOD eval suite; Paper 1 `v1.1.1` permanently pinned via git tag `v1.1.1`)

`BVT v4.2` (`src/bvt/`, `src/quantkit/`, `spec/BVT_V4_ABI.md`) delivers 10-rate single- and dual-plane Vernier `HYB-E4M3` (`1.50–6.00 bpw`), 1-pass Weight-Space Backward-Fisher sensitivity (`rademacher_sqrt_p`) + Cholesky-LDLQ coding gain + unified Joint Global KKT allocation, `256`-block universal online TP-splitting (`tp_degree=1 -> 2/4/8`), and a `0`-spill CTA-cooperative CUDA WAVA encoder (`1.8×–3.0×` faster). Legacy `BVT v3.2` (`bvt_v32`) and `v3.1` modules remain included for backwards compatibility.

`BVT v3.2` combines a zero-shared-memory, single-plane (`1× e2m1`) circular trellis across `1.75–3.50 bpw` with a zero-scale-overhead **Vernier dual-plane (`R400_DUAL2`)** superposition (`W_hi + 2⁻² W_lo` at `4.00 bpw`) for the most sensitive experts, executing inside a single **Uniform W4A8** (`mxf8f6f4`, `e4m3 × e2m1`) kernel pipeline with **0 bytes of SMEM lookup tables** and **0 register spills**. *(The `v3.1` single-plane modules remain included under `bvt_v3*` / `flare_bvt_v3_moe` for backwards compatibility.)*

## Design Summary

- **Zero-SMEM register decode (`2 IMAD + 2 PRMT`):** Maps each `L`-bit trellis window (`L ∈ [12, 16]`) to 4 signed `e2m1` nibbles using a standard 32-bit 1-MAD linear congruential integer hash (`IMAD`), two `PRMT.B32` gathers from a 16-entry Gaussian-shaped magnitude palette pinned in two constant registers, and a sign-scatter `IMAD` (`0 B` SMEM LUT, `0` `LDS`, `0` `SHFL`, `0` `POPC`).
- **32-weight tail-biting lane tiles:** Weights are pre-permuted offline into Blackwell `m16n8k32` B-fragment order so each warp lane owns two self-contained 32-weight tail-biting trellis tiles (`D = 8` steps) across `K = 128`.
- **9 mixed bitrates, zero padding:** `1.75 / 2.00 / 2.25 / 2.50 / 2.75 / 3.00 / 3.50 / 4.00 (raw) / 4.00 (Vernier dual-plane) bpw` packed into 64B-aligned `(N=16, K=128)` super-blocks (`0 B` pad, `0%` mixed-rate bandwidth penalty).
- **Vernier dual-plane at `4.00 bpw` (`R400_DUAL2`):** Superposes two `2.00 bpw` trellis planes inside the same FP32 Tensor Core accumulator using hardware `UE8M0` scales `127` (`1.0`) and `125` (`0.25`) with zero extra scale storage, nearly halving 4-bit MSE (`1.98×` reduction on DeepSeek-V4.1 routed experts).
- **Uniform W4A8 across all batch sizes:** Applies identical online `MXFP8` (`e4m3` + per-32 `UE8M0`) activation quantization across both low-batch direct decode (`R = M · k_top <= 24`) and grouped `mxf8f6f4` Tensor Core MMA (`R > 24`), tightening decode-to-prefill numerical parity by `5.5×–7.3×` (`cos >= 0.999990`).
- **Static PTQ calibration:** GPU all-state circular Viterbi (`BVT v3.2` zero-SMEM warp-LUT exact at **`2.1M–12.6M blk/s`** on `sm_120a`, plus `BVT v3.3 PAIR8K` `LDS.128` `O(S)` WAVA by **Martin Vit (`@voipmonitor`)** at **`1.0M–4.8M blk/s`**) + Block-32 LDLQ with batched Cholesky reuse (`96×` faster `H` prep), single-pass `scale_iters=1` + closed-form `H`-scale refit, uncoupled post-activation `H_mid` `W2` calibration, activation-aware `W1/W2` bit allocation, `eff_rank`-adaptive damping, and optional per-32 2-bit scales for un-rotated models. See [docs/CLOUD_PTQ_SUB1HR_STRATEGY.md](docs/CLOUD_PTQ_SUB1HR_STRATEGY.md) for the measured `< 1 hour` frontier-MoE cloud PTQ recipe.
- **QAD-ready tooling:** Includes the native `0`-spill CUDA circular Viterbi re-encoder (`k_bvt32_viterbi_encode_blk32`), continuous pre-snap `W_ldlq` warm-start export (`--save-w-ldlq-dir`, bit-exact Step-0 parity without Voronoi dead-zone), and documented changed-sub-block flip hysteresis (`τ = 0.05`) for downstream QAD loops.

## Quick Start

```bash
# 1. Install editable (or pinned from GitHub: pip install git+https://github.com/local-inference-lab/bvt.git@main)
pip install -e .

# 2. Verify bit-exact encode/pack/unpack across all bitrates (CPU or GPU)
python3 examples/quickstart_bvt3.py

# 3. Run standalone test suite
PYTHONPATH=. pytest -v tests/

# 4. List available codebooks (RECOMMENDED vs. LEGACY + contributor attribution)
python3 scripts/encode_bvt.py --list-codebooks

# 5. Unified multi-GPU PTQ safetensors encode (defaults: --codebook e4m3_pair8k, --quality balanced)
python3 scripts/encode_bvt.py \
  --model-dir /path/to/base_hf \
  --calib-dir /path/to/phase1_banks \
  --out-dir /path/to/bvt_shards \
  --target-bpw 3.30 --tp 4 --gpus 0,1,2,3 \
  --pack-hf-dir /path/to/standalone_hf_out

# 6. Compile libbvt_v32.so for Blackwell (sm_120a or sm_121a)
nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC \
  --ptxas-options=-v,-warn-spills \
  -gencode=arch=compute_120a,code=sm_120a \
  src/trellis_residual/cuda/bvt_v32_kernels.cu -o libbvt_v32_sm120a.so
```

> **Requirements:** Standalone CUDA C++ (`.cu`) for PyTorch and FLARE (`CuTeDSL` wrapper planned). On **`sm_121a` (DGX Spark)**, compile with **CUDA 13.2+** to avoid a CUDA 13.0 SwiGLU codegen issue at `M >= 32`.

## Repository Layout

| Path | Description |
|---|---|
| `paper/bvt.pdf` (`paper/bvt.tex`) | BVT technical whitepaper (architecture, PTQ calibration, serving telemetry, EidoCal-PTQ) |
| `src/trellis_residual/cuda/bvt_v32_kernels.cu` | Production `BVT v3.2` `sm_120a`/`sm_121a` CUDA kernels (Uniform W4A8, Vernier `R400_DUAL2`, `0`-spill) |
| `src/trellis_residual/bvt_v32.py` | `BVT v3.2` PyTorch/GPU circular Viterbi + Block-32 LDLQ + Vernier dual-plane codec |
| `src/trellis_residual/bvt_v32_cuda.py` | `BVT v3.2` `nvcc` JIT wrapper, `(N16, K128)` super-block packer, benchmark harness |
| `src/trellis_residual/bvt_v33_pair8k.py` | `BVT v3.3 PAIR8K` single-plane `E4M3 × E4M3` 8 KiB Pair-LUT codec + `O(S)` circular WAVA + Block-32 LDLQ |
| `src/trellis_residual/bvt_v33_pair8k_cuda.py` | `BVT v3.3 PAIR8K` `nvcc` JIT wrapper for `sm_120a`/`sm_121a` `O(S)` WAVA encoder, GPU unpacker & C host decoder |
| `src/trellis_residual/cuda/bvt_v33_pair8k_kernels.cu` | Zero-spill `sm_120a`/`sm_121a` `O(S)` circular tail-biting WAVA encoder & super-block unpacker (`h_per_row` + hysteresis) |
| `src/trellis_residual/qad_io.py` | Stage-2 QAD safetensors I/O (`load_bvt_layer_for_qad` / `export_bvt_layer_from_qad` for `e4m3_pair8k` & `e2m1`) |
| `src/trellis_residual/calibration_qc.py` | Zero-overhead Phase-1 `LayerSensitivityRecorder`, routing-health audit & pre-encode `allocation_qc.json` gate |
| `src/flare_bvt_v32_moe/` | `BVT v3.2` FLARE MoE runtime bindings & 3-stage decode megakernel |
| `scripts/encode_bvt.py` | **Unified multi-GPU BVT PTQ safetensors encoder** (`--list-codebooks`, sane default `e4m3_pair8k` `2.00–4.00 bpw` + legacy `e2m1`, `--quality {fast,balanced,max}`, auto-detect BF16/FP8/MXFP4, async prefetch, direct `--pack-hf-dir`) |
| `scripts/pack_hf_bvt_checkpoint.py` | Standalone Hugging Face safetensors pack/unpack tool (`quant_method: "bvt"`, zero-copy pure non-expert shards, embeds validated `8 KiB` `pair8k_lut_u16` by default) |
| `src/trellis_residual/cuda/bvt_v3_kernels.cu` | `BVT v3.1` single-plane CUDA kernels & runtime (`src/flare_bvt_v3_moe/`, backwards compatible) |
| `flare_patch/` | `hyperflare-recipes` integration patch & shard extractor |
| `examples/quickstart_bvt3.py` | 1-command encode/decode verification across bitrates (`quickstart_pair8k.py` for `BVT v3.3 PAIR8K`) |
| `docs/BVT_V33_PAIR8K.md` | `BVT v3.3 PAIR8K` format spec, 8 KiB `E4M3` Pair-LUT, `O(S)` WAVA algorithm (by Martin Vit `@voipmonitor`) & Blackwell `e4m3×e4m3` unpack contract |
| `docs/PIPELINE_ARCHITECTURE.md` | Canonical 3-stage pipeline guide (Stage 1 PTQ → Stage 2 QAD → Stage 3 Runtime Cores + slow-uplink deployment notes) |
| `docs/CLOUD_PTQ_SUB1HR_STRATEGY.md` | Measured `sm_120a` benchmarks & sub-1-hour cloud PTQ pipeline strategy for frontier MoE models |
| `docs/PTQ_CALIBRATION_GUIDE.md` | Standard `Phase 1 → QC → Encode` contract, token-budgeted `EidoCal-PTQ` mixing & steering guide |
| `docs/BVT_V31_PTQ_NOTES.md` | PTQ methodology, negative results, and PDL barrier notes |
| `docs/ROADMAP_V32.md` | `BVT v3.2` & post-v3.2 roadmap (`FP8` alphabets, `prepacked_a`, portable kernels) |
| `tests/` | Standalone codec, kernel & calibration QC verification tests |

## Pre-Built Checkpoints, FLARE Cores & Calibration Data

- [`local-inference-lab/eidocal-ptq`](https://huggingface.co/datasets/local-inference-lab/eidocal-ptq) (`v1.2.2`, `v1.1.1` tagged for Paper 1) — Strictly non-ShareAlike permissive-SPDX PTQ/QAD calibration & evaluation corpus (`0` `CC-BY-SA` rows)
- [`local-inference-lab/DeepSeek-V4.1-Flash-1214-BVT4.1-HYB-E4M3-2.54bpw-QAD-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-BVT4.1-HYB-E4M3-2.54bpw-QAD-FLARE) (`@gb202`) — `DeepSeek-V4.1-Flash-1214` `BVT v4.1` (`HYB-E4M3`, `2.54 bpw` + Symmetric-KL QAD v2.2 + single-launch persistent decode megakernel) signed FLARE core (`2× 96 GB` Blackwell all-VRAM `TP=2`, `8.55M` KV, `C=32`, `496.7 AVG / 705.4 MAX` coding, `2,153 tok/s @ C=32`, `OOD-15 KLD 0.02711`)
- [`eidonix/GLM-5.4-BVT32-E4M3-3.30bpw-TP4`](https://huggingface.co/eidonix/GLM-5.4-BVT32-E4M3-3.30bpw-TP4) — Standalone `GLM-5.4` (`754B`) `3.30 bpw` BVT safetensors checkpoint
- [`eidonix/DeepSeek-V4.1-Flash-1214-BVT3-2.42bpw-TP2-FLARE`](https://huggingface.co/eidonix/DeepSeek-V4.1-Flash-1214-BVT3-2.42bpw-TP2-FLARE) (`@gb202`, `@gb10`)
- [`eidonix/NemoChonk-Flash-422B-A24B-Preview-BVT3-2.50bpw-TP2-FLARE`](https://huggingface.co/eidonix/NemoChonk-Flash-422B-A24B-Preview-BVT3-2.50bpw-TP2-FLARE) (`@gb202`, `@gb10`)

## Acknowledgments & License

- **`BVT v3.3 PAIR8K` & `O(S)` Circular WAVA:** Originally contributed by **Martin Vit (`@voipmonitor`)** ([#1](https://github.com/local-inference-lab/bvt/pull/1)), with subsequent Blackwell `LDS.128` vectorization, `4 CTAs/SM` SMEM carveout tuning, NaN-safe hardening, and batched-LDLQ integration.
- **Coalition Collaboration:** **Brandon M. Music (`@brandonmusic`)** (`TrellisMX v2`, Apache-2.0) for cross-layer 2-rate Fisher-KLD DP allocation insights, ESS-damped KL-LDLQ guidance, SM120 `BM=128` warpgroup-specialized prefill collaboration, and ShareAlike license hygiene review on `EidoCal-PTQ v1.1.0`.
- Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

*NVIDIA, Blackwell, RTX, CUDA, and DGX Spark are trademarks of NVIDIA Corporation. Eidonix is not affiliated with or endorsed by NVIDIA Corporation.*
