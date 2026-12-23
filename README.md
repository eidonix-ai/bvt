# BVT v3.1 — Blackwell-Native Zero-SMEM Circular Viterbi Trellis (`sm_120a` / `sm_121a`)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Complete, self-contained **BVT v3.1** production source tree — including the PDL-fixed Blackwell `sm_120a` / `sm_121a` CUDA C++ kernels (`bvt_v3_kernels.cu`), GPU Viterbi + Block-32 LDLQ codec, ctypes CUDA runner, FLARE MoE integration (`flare_bvt_v3_moe` + `ds41_custom_moe_megakernel.py` + `hyperflare-recipes` patch), and our multi-GPU `KL-LDLQ` + Coupled `W2` + Joint Gain `b` + `eff_rank`-adaptive PTQ encoder.

## Requirements & Scope Notes
- **Blackwell CUDA C++ (`.cu`) standalone stack:** `bvt_v3_kernels.cu` compiles directly via `nvcc -O3 -std=c++17` (`0` register spills, `0 B` stack, `0 B` `.bss`, `0 B` SMEM LUT across all 22 kernels) for PyTorch custom ops and FLARE cores. *(A CuTeDSL wrapper for upstream `b12x` integration is planned on the roadmap.)*
- **CUDA Toolkit Requirement:** Use **CUDA 13.2+** when compiling for `sm_121a` (NVIDIA DGX Spark GB10) to avoid a `CUDA 13.0` SwiGLU codegen bug at `M >= 32`. On `sm_120a` (RTX PRO 6000 / GB202), CUDA 13.0+ works cleanly.

## Directory Layout

- `src/trellis_residual/cuda/bvt_v3_kernels.cu` — Production Blackwell (`sm_120a`/`sm_121a`) CUDA kernels (`0 B` SMEM LUT, `0` `LDS`, `0` `.bss`, `0` spills, `100% 1x e2m1` `mxf8f6f4` `e4m3 x e2m1` W4A8 + FP16 low-M decode, pre-fused `H512`, 3-stage `DS41-LAYER-MEGA`, and the `B3_PDL_WAIT()` + `__syncthreads()` PDL barrier fix).
- `src/trellis_residual/bvt_v3.py` — Exact GPU/PyTorch all-state circular Viterbi + Block-32 LDLQ encoder, `FWHT128`/`FWHT512`, `QMMA_LANE128_TO_H128` static lane permutation, 8-rate menu (`1.75..4.00 bpw`), and exact byte ledger.
- `src/trellis_residual/bvt_v3_cuda.py` — `nvcc` JIT compiler (`load_bvt3_lib`), coalesced `(N16, K128)` super-block packer (`pack_bvt3_sb_bytes`), and `BVT3MoEBank` benchmark harness.
- `src/flare_bvt_v3_moe/` — FLARE runtime bindings (`_ext.py`, `_prepared.py`, `_weights.py`, `ds41_custom_moe_megakernel.py`) ready to drop into `hyperflare_recipes/components/`.
- `flare_patch/` — `bvt_v31_upstream_hyperflare_recipes.patch`, `extract_bvt3_shards_from_core.py`, and FLARE integration notes.
- `scripts/encode_bvt_v31_coupled_ldlq.py` — Multi-GPU production encoder for `DeepSeek-V4.1-Flash-1214` (40L x 384E) and `NemoChonk-Flash-422B` (36L x 512E): `KL-LDLQ`, Coupled `W2` (`85/15` monotone guard), Joint `E x E` Gain `b`, `eff_rank`-adaptive damping, convex-hull water-filling, and exact `W_ldlq` recovery.
- `examples/quickstart_bvt3.py` — 1-command runnable demo verifying bit-exact encode/pack/unpack across all 8 rates (CPU or Blackwell GPU).
- `docs/BVT_V31_PTQ_NOTES.md` — Practical PTQ, statistical calibration, post-PDL verification, and QAD handoff notes.
- `docs/ROADMAP_V32.md` — Public `BVT v3.2` engineering roadmap (`R400_DUAL2` `2× e2m1` dual-plane `shift=2`, optional `2-bit delta-UE8M0` per-32 `sfb`, `half2` CUDA Viterbi, low-RAM QAD, and FLARE graph-fusion recipes).
- `tests/test_bvt_v3_package.py` — Standalone verification suite.

## Quick Start

```bash
# 1. Verify package integrity
sha256sum -c SHA256SUMS.txt

# 2. Run 1-command encode/pack/unpack demo (CPU or GPU)
python3 examples/quickstart_bvt3.py

# 3. Run standalone codec + PTQ self-tests (CPU or GPU)
PYTHONPATH=. pytest -v tests/test_bvt_v3_package.py

# 4. Compile libbvt_v3.so directly on Blackwell (SM120a / SM121a)
nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC \
  --ptxas-options=-v,-warn-spills \
  -gencode=arch=compute_120a,code=sm_120a \
  src/trellis_residual/cuda/bvt_v3_kernels.cu -o libbvt_v3_sm120a.so
```

## License
Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Architecture Notes
- The W4A8 MMA helper is `b3_mma_4x_sfb127` in `src/trellis_residual/cuda/bvt_v3_kernels.cu` (`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0`, passing constant `kSfb = 127u`).
- The Korobov-Weyl pure-int register unpackers (`bvt3_load_lane_r<RATE>` + `bvt3_unpack4_p16` / `b3_presplit_to_qmma`) and low-M FP16 decode kernels (`k_bvt3_dec_*`) are completely self-contained in the same `.cu` file — straightforward to extend with dual-plane `shift=2` (`R400_DUAL2`) or per-32 block scales.
