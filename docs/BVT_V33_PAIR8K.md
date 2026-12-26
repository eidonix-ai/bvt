# BVT v3.3 `PAIR8K` — Single-Plane `E4M3 × E4M3` Pair-LUT & `O(S)` Circular WAVA

> **Attribution:** `BVT v3.3 PAIR8K` and the `O(S)` circular tail-biting Wrap-Around Viterbi Algorithm (WAVA) encoder were contributed by **Martin Vit (`@voipmonitor`)**, with subsequent Blackwell `LDS.128` (`uint4`/`float4`) vectorization, NaN-safe hardening, and batched-LDLQ integration in `eidonix-ai/bvt`.

`BVT v3.3 PAIR8K` extends the BVT `(N=16, K=128)` 64B-aligned super-block architecture with a **100% single-plane OCP FP8 `E4M3` alphabet** (`mma.sync.aligned.kind::mxf8f6f4...e4m3.e4m3...`, constant `sfb = 127`, zero per-block scale bytes) and an **`O(S)` Wrap-Around Viterbi Algorithm (WAVA)** encoder that scales exact circular tail-biting trellises up to `S = 256` states on Blackwell (`sm_120a` and `sm_121a`) with **0 register spills and 0 bytes of stack**.

---

## 1. Rate Menu & Distortion vs. `BVT v3.2`

Every `PAIR8K` rate preserves exact `BVT v3.2` `(N=16, K=128)` super-block byte sizes (`512–1024 B/SB`), zero alignment padding, and `sfb = 127` with continuous FP16 per-row scales `s0`:

| `rate_id` | Name | BPW | `B` (B/lane) | SB Bytes | `(k_step, L, S)` | `N(0,1)` MSE | SQNR | vs. `BVT v3.2` (`e2m1`) |
|---:|---|---:|---:|---:|---|---:|---:|---|
| `1` | `P8K_R200` | `2.00` | `16` | `512 B` | `(4, 12, 256)` | `0.074871` | `11.26 dB` | `-3.9%` MSE |
| `3` | `P8K_R250` | `2.50` | `20` | `640 B` | `(5, 13, 256)` | `0.037795` | `14.23 dB` | `-11.0%` MSE |
| `5` | `P8K_R300` | `3.00` | `24` | `768 B` | `(6, 14, 256)` | `0.019071` | `17.20 dB` | `-17.5%` MSE |
| `6` | `P8K_R350` | `3.50` | `28` | `896 B` | `(7, 14, 128)` | `0.009812` | `20.08 dB` | `-37.2%` MSE |
| `7` | `P8K_R400` | `4.00` | `32` | `1024 B` | `(8, 14, 64)` | `0.005145` | `22.89 dB` | `-18.1%` vs. `R400_DUAL2` in **1 MMA pass** |
| `8` *(exp)* | `P8K_R500_DUAL2` | `5.00` | `40` | `1280 B` | `R300 + 2⁻³·R200` | `~0.001430` | `~28.45 dB` | Experimental Vernier 2-plane (`--experimental-dual2`, pending serving kernel & rate-ID coordination) |
| `9` *(exp)* | `P8K_R550_DUAL2` | `5.50` | `44` | `1408 B` | `R350 + 2⁻³·R200` | `~0.000735` | `~31.34 dB` | Experimental Vernier 2-plane (`--experimental-dual2`, pending serving kernel & rate-ID coordination) |
| `10` *(exp)* | `P8K_R600_DUAL2` | `6.00` | `48` | `1536 B` | `R400 + 2⁻⁴·R200` | `~0.000385` | `~34.15 dB` | Experimental Vernier 2-plane (`--experimental-dual2`, pending serving kernel & rate-ID coordination) |

---

## 2. Canonical 8 KiB `E4M3 × E4M3` Pair-LUT (Zero Reachable NaNs)

- **Alphabet:** 128 positive Gaussian quantile levels (normalized to `RMS = 2.2`) snapped to exact finite OCP FP8 `E4M3` byte codes (`0..126`, strictly excluding `0x7F`/`0xFF` NaN encodings).
- **Table (`4096 × uint16 = 8 KiB`):** Each 12-bit window `s12 ∈ [0, 4096)` hashes via the standard BVT 1-IMAD linear hash (`h = s12 * 0x9E3779B1 + 0x85EBCA6B`) into two signed `E4M3` bytes packed into a single `uint16` pair (`PAIR8K_U16`).
- **Sign-bit extension for `L = 13` and `L = 14` (still 8 KiB SMEM!):**
  - `L = 12` (`P8K_R200`): direct `ld.shared.u16` at `win & 0xFFF`.
  - `L = 13` (`P8K_R250`): `pair ^= ((win >> 12) & 1) * 0x8080` (flips both signs).
  - `L = 14` (`P8K_R300 / R350 / R400`): `pair ^= (((win >> 12) & 1) << 7) | (((win >> 13) & 1) << 15)` (independent sign flip per weight).
- **Blackwell Serving Unpack Contract:** Four `ld.shared.u16` pair lookups + two `prmt.b32` (`0x5410`) assemble the 8-byte `(b0, b1)` B-fragment directly for `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0` at `sfb = 127` (same `1.0×` Tensor Core pipe rate as `e4m3 × e2m1`), and low-batch decode converts pairs directly via `cvt.rn.f16x2.e4m3x2` + `fma.rn.f16x2`.
- **Embedded Checkpoint LUT (Default):** Both per-layer BVT shards and standalone packed HF checkpoints embed the validated `4096 × uint16` (`8 KiB`, zero E4M3 `NaN`/`Inf`) `pair8k_lut_u16` tensor by default so serving runtimes load the codebook as checkpoint data rather than hardcoding tables.

---

## 3. `O(S)` Circular Tail-Biting WAVA Encoder

Exhaustive all-pairs tail-biting Viterbi requires an `S × S` DP table (`O(S²)` SMEM and `O(S² · B · D)` compute), which fits comfortably for `S ≤ 32` (`BVT v3.2`) but explodes at `S = 256` (`S² = 65,536`).

`bvt_v33_pair8k_kernels.cu::k_pair8k_wava_blk32` solves all 5 `PAIR8K` rates (`S ∈ {64, 128, 256}`, `D = 16` steps = 32 weights) in **`O(S)` SMEM and `O(S · B · D)` time** using three stages per 32-weight tile (1 thread per trellis state):

1. **2-Revolution Wrap-Around Viterbi (WAVA):** Propagates a length-`S` DP vector around the circular 16-step trellis twice with loop-invariant sign folding (`SHIFT >= 0` and `R400` `SHIFT = -2`), recording backpointers on revolution 2.
2. **Parallel All-`S` Closure Verification:** All `S` threads simultaneously trace back 16 steps from their own ending state `tid`. Every state satisfying `s_start == s_end` computes its exact weighted cycle cost in parallel; the lowest-cost closed cycle is selected directly (closing `~99%+` of rows on Pass 1).
3. **Top-`K` Anchored Exact Cycle Fallback:** Only for rare rows where zero of the `S` backpointer chains close naturally, the kernel evaluates exact anchored cycles (`dp[s0] = 0`, others `∞`) over the top-`K` minimum-cost WAVA states (`K = 8` default), **strictly guaranteeing 100% exact circular closure (`s_end == s_start`, `0.0` roundtrip error)** with `~0.02–0.03 dB` gap vs. exhaustive `O(S²)` search (`~85–90%` of tiles match the exact global `O(S²)` optimum at `wava_revs = 2`, and `~97%` / `< 0.01 dB` at `wava_revs = 3`).

### Additional Encoder Features
- **`h_per_row` Mode:** Accepts either a shared diagonal Hessian `h_diag [32]` (Layer PTQ / Block-32 LDLQ) or per-row `h_diag [N, 32]` (batched QAD re-encoding across heterogeneous rows/experts).
- **Schmitt-Trigger Hysteresis:** Optional `prev_v [N, 16]` + `hyst_tau` bonus stabilizes discrete flips during STE-QAD training.
- **Verified Zero-Spill Blackwell Builds (`CUDA 13.2`, `--ptxas-options=-v,-warn-spills`):**
  - `sm_120a` (RTX PRO 6000) & `sm_121a` (DGX Spark GB10): **10/10 kernels (`5×` WAVA + `5×` unpack)** compile with **`0 B` stack, `0` spill stores, `0` spill loads, `0 B` gmem/.bss**, `36–48` registers, and `16.4–23.2 KiB` SMEM (`4 CTAs/SM` via `cudaSharedmemCarveoutMaxShared`), verified across all rates, shapes, `NaN`/`Inf` rows, `h_per_row`, hysteresis, and GPU unpack parity (`0.0` max diff).
  - Measured `sm_120a` throughput (`N = 6,144` blocks, `RMS = 2.2`): **`2.59M / 0.96M / 0.71M / 1.18M / 1.16M blk/s`** at `top_k_fallback=8` (`R200..R400`) and **`4.81M / 1.80M / 1.29M / 1.88M / 1.88M blk/s`** at `top_k_fallback=2` (up to `14.1×` faster than `4-weight E4M3 R400` with `-16%` to `-18%` lower held-out MoE E2E NSE).

---

## 4. Quick Start

```bash
# 1. Verify bit-exact O(S) WAVA encode/pack/unpack across all 5 rates (CPU or GPU)
python3 examples/quickstart_pair8k.py

# 2. Run PAIR8K verification suite
PYTHONPATH=. pytest -v tests/test_bvt_v33_pair8k.py

# 3. Compile standalone Blackwell library (sm_120a or sm_121a)
nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC \
  --ptxas-options=-v,-warn-spills \
  -gencode=arch=compute_120a,code=sm_120a \
  src/trellis_residual/cuda/bvt_v33_pair8k_kernels.cu -o libbvt_v33_pair8k_sm120a.so
```

---

## 5. Data-Driven Codebook Contract (`bvt_pair_e4m3_v1`, Active Coalition Roadmap)

To support arbitrary E4M3 pair codebooks and new MoE architectures without per-model or per-codebook runtime PRs, the BVT coalition (**Eidonix**, **Martin Vit `@voipmonitor`**, and **Brandon M. Music `@brandonmusic`**) is aligning `eidonix-ai/bvt` and upstream FLARE (`flashinfer#767`/`#787`, `hyperflare-blackwell-recipes#730`/`#747`) on the following extensions (in progress):

- **6-rate single-plane `0.50 bpw` ladder (`R150..R400`):** Adding `P8K_R150` (`rate_id = 0`, `B = 12` / `384 B` per SB loaded as `3 × uint32`, `k_step = 3`, `L = 11`, `S = 256`, 11-bit direct LUT index) alongside `R200..R400`, with quarter-bit and dual-plane IDs cleanly reserved in the rate enum.
- **Per-rate `8 KiB` SMEM LUTs (`codebook_lut_u16`, fallback alias `pair8k_lut_u16`):** Direct `rate_id`-indexed `[num_luts, 4096]` `uint16` checkpoint LUTs (`num_luts = 1` shared or `num_luts = 8` per-rate) so each CTA still stages only one `8 KiB` active row (preserving full SM120 occupancy: `6 CTAs/SM` on `M16W2`, `2 CTAs/SM` on prefill) while allowing per-rate centroid optimization at `R150`/`R200`.
- **Decoupled 2-rate `(W1_gate_up, W2_down)` Fisher-KLD DP allocation + ESS-damped KL-LDLQ:** Allocating `W2` (`down_proj`) independently from `W1` (`gate_proj`/`up_proj`) across layers on the `R150..R400` ladder.
