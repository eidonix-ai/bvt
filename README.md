# BVT — Block-Scaled Vernier Trellis

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**BVT (Block-Scaled Vernier Trellis)** is a hardware-co-designed mixed-rate MoE & dense weight quantizer, `QuantKit` PTQ workbench, and CUDA C++ inference kernel suite targeting block-scaled tensor cores on NVIDIA Blackwell GPUs (`sm_120a` and `sm_121a`).

- **Whitepaper:** [paper/bvt.pdf](paper/bvt.pdf) ([LaTeX source](paper/bvt.tex))
- **Frozen v4 Wire ABI:** [spec/BVT_V4_ABI.md](spec/BVT_V4_ABI.md)
- **Calibration Corpus:** [`local-inference-lab/eidocal-ptq`](https://huggingface.co/datasets/local-inference-lab/eidocal-ptq) (`v1.2.2`, strictly non-ShareAlike permissive-SPDX calibration pantry & OOD eval suite; Paper 1 `v1.1.1` permanently pinned via git tag `v1.1.1`)

## `BVT v4.2` Design Summary

- **10-Rate Single- & Dual-Plane Vernier `HYB-E4M3` (`1.50–6.00 bpw`):** Frozen `(N=32, K=64)` tile ABI combining 6 single-plane `E4M3` trellis rates (`R150..R400`) with 4 coupled Vernier dual-plane rates (`R450`/`R500` at `delta=2`, `R550`/`R600` at `delta=3`), bundled SHA-256-verified canonical LUTs (`src/bvt/luts/`), and bit-exact (`0.0e+00`) Gate-0 unpack oracle verification.
- **1-Pass Weight-Space Backward-Fisher Sensitivity (`bvt.causal_sensitivity`):** Computes exact 1st-order Taylor weight-quantization logit-KL sensitivity (`rademacher_sqrt_p`) in a single frozen-weight pass (`0 B` weight gradients, `use_reentrant=False` checkpointing compatible) using per-token median aggregation (`agg="token_median"` default, `--fisher-agg mean` opt-in) for invariance to KV-cache Jacobian outlier spikes, with optional Cholesky-LDLQ coding-gain refinement — replacing empirical U-shape depth curves.
- **Zero-Magic-Number `quantkit bpw-survey` & Unified Joint Global KKT Allocator:** Evaluates exact TP-sharded scale overhead (`16 / cols`), per-GPU linear GiB & KV-cache headroom, single-plane vs. dual-plane compute/bandwidth tradeoffs, and geometric Pareto knee recommendations (`best_single_plane`, `best_quality_speed_knee`, `best_vram_fit`), exporting `layer_sensitivity.json` for zero-waste reuse by `quantkit quant`.
- **Universal Online TP-Splitting (`tp_degree=1 → 2/4/8`):** `256`-block-aligned `within_tp_perm` commutes bit-exactly (`0.0e+00`) with online tensor-parallel slicing, paired with EB-MoE cold-expert Hessian shrinkage (`eb_moe_gauge.py`), strict FP64 relative Cholesky (`FLARE_RS_MIN`), and Output-Fisher ring weighting.
- **Zero-Spill CTA-Cooperative CUDA WAVA Encoder (`src/bvt/cuda/bvt4_l16_turbo_prod.cu`):** Precomputed 14-bit signed error table `L=16` TURBO WAVA kernel (`0 B` stack / `0 B` local spills across all 14 template instantiations, `1.8×–3.0×` faster end-to-end) + GPU bit-packer and `precompute_ldlq_propagation_G`.
- **EidoCal-PTQ `v1.2.2` (`src/eidocal_v12/`):** Balanced 6-language coding coverage, strict per-sub-domain token budgeting, chat-template-aware BOS-clean/pad-masked calibration packing, and fail-closed NUL-byte hygiene.

## Quick Start (`BVT v4.2` + `QuantKit`)

```bash
# 1. Install editable (or pinned from GitHub: pip install git+https://github.com/local-inference-lab/bvt.git@main)
pip install -e .

# 2. Verify environment, CUDA/nvcc, bundled LUT SHA-256s, and model adapter auto-detection
quantkit doctor --model /path/to/base_hf --tp 4 --gpus 0,1,2,3

# 3. Sweep BPW operating points, VRAM/KV headroom, and Pareto knees (CPU < 1s with cached --sensitivity,
#    or compute 1-pass Backward-Fisher layer_sensitivity.json from --calib)
quantkit bpw-survey \
  --model /path/to/base_hf \
  --calib /path/to/calib_pack.pt \
  --tp 4 --gpu-vram-gb 96 \
  --max-dual-plane-frac 0.10 \
  --out ./survey_out

# 4. Run end-to-end QuantKit PTQ reusing the cached Backward-Fisher sensitivity JSON
quantkit quant \
  --protocol bvt \
  --model /path/to/base_hf \
  --sensitivity ./survey_out/layer_sensitivity.json \
  --depth-profile backward_fisher \
  --target-bpw 3.30 --tp 4 --gpus 0,1,2,3 \
  --out ./model-bvt-v42-3.30bpw

# 5. Run standalone test suite
PYTHONPATH=.:src pytest -q tests/
```

> **Requirements:** Standalone CUDA C++ (`.cu`) for PyTorch and FLARE (`sm_120a` / `sm_121a`). On **`sm_121a` (DGX Spark)**, compile with **CUDA 13.2+** for FLARE SwiGLU runtime kernels (`M >= 32`).

## Repository Layout

| Path | Description |
|---|---|
| `src/bvt/` | Consolidated `BVT v4 / v4.1 / v4.2` package: `turbo_codec.py`, `causal_sensitivity.py` (1-pass Weight-Space Backward-Fisher), `jackson_allocator.py`, `eb_moe_gauge.py`, `swiglu_perm_fisher.py`, `lut_dyadic.py`, `cuda/bvt4_l16_turbo_prod.cu`, and bundled SHA-256-verified `luts/*.npy` |
| `src/quantkit/` | Universal protocol-agnostic quantization workbench (`quantkit bpw-survey \| quant \| pack \| doctor \| protocols \| adapters`): `core/{survey,allocator,transforms,gates,calib,exporter,jit_cache,receipt,runner}.py`, `protocols/bvt.py`, `adapters/{hf_moe,glm_loop}.py` |
| `src/eidocal_v12/` | `EidoCal-PTQ v1.2.2` permissive-SPDX calibration mixer, thinking/chat-template adapter, OOD KLD evaluator, OPD sidecars, and recipes |
| `spec/BVT_V4_ABI.md` | Frozen `BVT v4` (`bvt_v4_n32k64` / `HYB-E4M3`) wire ABI, LUT SHA-256s, and receipt schemas (`spec/receipt.schema.json`, `spec/EIDOCAL_PTQ_V12_SPEC.md`) |
| `docs/QUANTKIT_SPEC.md` | `QuantKit` architectural specification, fail-closed Gates 0–4, `RunFingerprint`, and `bpw-survey` / `backward_fisher` contract |
| `docs/ROADMAP_V41.md` | `BVT v4.1` / `v4.2` allocator, EB-MoE shrinkage, relative FP64 Cholesky, and `EidoCal-PTQ v1.2.2` validation notes |
| `paper/bvt.pdf` (`paper/bvt.tex`) | BVT technical whitepaper (architecture, PTQ calibration, serving telemetry, EidoCal-PTQ) |
| `tests/` | Unit & Blackwell CUDA verification tests (`test_bvt_v42.py`, `test_bvt_v42_cuda.py`, `test_quantkit_bpw_survey.py`, `test_quantkit_*.py`, `test_bvt_v41_turbo_packer.py`, `test_v41_*.py`) |

### Legacy Compatibility Modules (`BVT v3.1 / v3.2 / v3.3`)

Legacy `BVT v3.1`, `v3.2` (zero-SMEM `e2m1` Uniform W4A8 + `R400_DUAL2`), and `v3.3 PAIR8K` modules remain included for backward compatibility with Paper 1 checkpoints and existing FLARE v3 runtimes:

| Path | Description |
|---|---|
| `src/trellis_residual/` | `BVT v3.1/v3.2` (`bvt_v32*.py`, `cuda/bvt_v32_kernels.cu`, `cuda/bvt_v3_kernels.cu`), `BVT v3.3 PAIR8K` (`bvt_v33_pair8k*.py`, `cuda/bvt_v33_pair8k_kernels.cu`), `qad_io.py`, `calibration_qc.py`, and shared `_cuda_jit.py` |
| `src/flare_bvt_v32_moe/`, `src/flare_bvt_v3_moe/` | Legacy `BVT v3.2` / `v3.1` FLARE MoE runtime bindings & decode megakernels (`flare_patch/` for legacy `hyperflare-recipes` patches) |
| `scripts/encode_bvt.py`, `scripts/pack_hf_bvt_checkpoint.py` | Legacy multi-GPU `v3.x` PTQ encoder & HF safetensors packer (`examples/quickstart_bvt3.py`, `examples/quickstart_pair8k.py`) |
| `docs/BVT_V33_PAIR8K.md`, `docs/PIPELINE_ARCHITECTURE.md`, `docs/CLOUD_PTQ_SUB1HR_STRATEGY.md`, `docs/PTQ_CALIBRATION_GUIDE.md`, `docs/BVT_V31_PTQ_NOTES.md`, `docs/ROADMAP_V32.md` | Legacy `v3.x` format specs, calibration guides, and cloud PTQ notes |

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
