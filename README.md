# BVT — Block-Scaled Vernier Trellis

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**BVT (Block-Scaled Vernier Trellis)** is a hardware-co-designed mixed-rate MoE weight quantizer and CUDA C++ inference kernel suite targeting block-scaled tensor cores on NVIDIA Blackwell GPUs (`sm_120a` and `sm_121a`).

`BVT v3.1` is the zero-shared-memory, single-plane (`1× e2m1`) circular trellis core of the BVT family — designed to decode directly into Blackwell `mxf8f6f4` (`e4m3 × e2m1`) tensor-core fragments inside warp registers with **0 bytes of SMEM lookup tables** and **0 register spills** across all 22 kernels. *(The Vernier dual-plane `W_hi + 2⁻² W_lo` superposition for high-sensitivity `4.00 bpw` experts returns in `v3.2`; see [docs/ROADMAP_V32.md](docs/ROADMAP_V32.md).)*

## Design Summary

- **Zero-SMEM register decode (`2 IMAD + 2 PRMT`):** Maps each `L`-bit trellis window (`L ∈ [12, 16]`) to 4 signed `e2m1` nibbles using a 32-bit Korobov-Weyl hash (`IMAD`), two `PRMT.B32` gathers from a 16-entry Gaussian-shaped magnitude palette pinned in two constant registers, and a sign-scatter `IMAD` (`0 B` SMEM LUT, `0` `LDS`, `0` `SHFL`, `0` `POPC`).
- **32-weight circular lane tiles:** Weights are pre-permuted offline into Blackwell `m16n8k32` B-fragment order so each warp lane owns one self-contained 32-weight circular trellis tile across `K = 128`.
- **8 mixed bitrates, zero padding:** `1.75 / 2.00 / 2.25 / 2.50 / 2.75 / 3.00 / 3.50 / 4.00 bpw` packed into 64B-aligned `(N=16, K=128)` super-blocks (`0 B` pad, `0%` mixed-rate bandwidth penalty).
- **W4A8 execution (`mxf8f6f4` + low-route decode):** Runs direct-indexed decode kernels at low route counts (`R = M · top_k <= 24`, including pre-fused `W2_rot = H512 @ W2` for DS41) and native `mxf8f6f4` (`e4m3 × e2m1`, constant `sfb = 127` + FP16 per-row scale `s0`) at `R > 24`. *(Uniform `W4A8` alignment across all regimes lands in `v3.2`.)*
- **Pure-PTQ calibration:** GPU all-state circular Viterbi + Block-32 LDLQ, activation-aware `W1/W2` bit allocation, `eff_rank`-adaptive Hessian damping, and coupled `W2` compensation (`0` QAD steps required).
- **QAD-ready tooling:** Includes the native `0`-spill CUDA circular Viterbi re-encoder (`k_bvt3_viterbi_encode_blk32`), continuous pre-snap `W_ldlq` warm-start export (`--save-w-ldlq-dir`, bit-exact Step-0 parity without Voronoi dead-zone), and documented changed-sub-block flip hysteresis (`τ = 0.05`) for downstream QAD loops.

## Quick Start

```bash
# 1. Install editable (or pinned from GitHub: pip install git+https://github.com/eidonix-ai/bvt.git@v3.1.0)
pip install -e .

# 2. Verify bit-exact encode/pack/unpack across all 8 rates (CPU or GPU)
python3 examples/quickstart_bvt3.py

# 3. Run standalone test suite
PYTHONPATH=. pytest -v tests/test_bvt_v3_package.py

# 4. Compile libbvt_v3.so for Blackwell (sm_120a or sm_121a)
nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC \
  --ptxas-options=-v,-warn-spills \
  -gencode=arch=compute_120a,code=sm_120a \
  src/trellis_residual/cuda/bvt_v3_kernels.cu -o libbvt_v3_sm120a.so
```

> **Requirements:** Standalone CUDA C++ (`.cu`) for PyTorch and FLARE (`CuTeDSL` wrapper planned). On **`sm_121a` (DGX Spark)**, compile with **CUDA 13.2+** to avoid a CUDA 13.0 SwiGLU codegen issue at `M >= 32`.

## Repository Layout

| Path | Description |
|---|---|
| `src/trellis_residual/cuda/bvt_v3_kernels.cu` | Production `sm_120a`/`sm_121a` CUDA kernels (22/22 `0`-spill, PDL-safe) |
| `src/trellis_residual/bvt_v3.py` | Reference PyTorch/GPU circular Viterbi + Block-32 LDLQ codec |
| `src/trellis_residual/bvt_v3_cuda.py` | `nvcc` JIT wrapper, `(N16, K128)` super-block packer, benchmark harness |
| `src/flare_bvt_v3_moe/` | FLARE MoE runtime bindings & 3-stage decode megakernel |
| `flare_patch/` | `hyperflare-recipes` integration patch & shard extractor |
| `scripts/encode_bvt_v31_coupled_ldlq.py` | Multi-GPU PTQ encoder for large sparse MoE models |
| `examples/quickstart_bvt3.py` | 1-command encode/decode verification across all 8 bitrates |
| `docs/BVT_V31_PTQ_NOTES.md` | PTQ methodology, negative results, and PDL barrier notes |
| `docs/ROADMAP_V32.md` | `BVT v3.2` roadmap (`R400_DUAL2` Vernier dual-plane, `half2` Viterbi, CuTeDSL) |
| `tests/test_bvt_v3_package.py` | Standalone verification tests |

## Pre-Built FLARE Cores

- `eidonix/DeepSeek-V4.1-Flash-1214-BVT3-2.42bpw-TP2-FLARE` (`@gb202`, `@gb10`)
- `eidonix/NemoChonk-Flash-422B-A24B-Preview-BVT3-2.50bpw-TP2-FLARE` (`@gb202`, `@gb10`)

## License & Trademarks

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

*NVIDIA, Blackwell, CUDA, and DGX Spark are trademarks of NVIDIA Corporation. Eidonix is not affiliated with or endorsed by NVIDIA Corporation.*
