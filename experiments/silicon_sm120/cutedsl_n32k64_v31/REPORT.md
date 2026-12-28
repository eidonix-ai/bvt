# Gate 1 Frozen-ABI Silicon Report — Pure-CuTeDSL `HYB-E4M3 (N32, K64)` (`v31`)

- **Tier:** Tier 1 (Dev / Gate — interleaved 4-codec `256 MiB` Cold-L2 A/B under `300 W` host power cap)
- **Date / Hardware:** 2026-12-28 UTC, `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`sm_120a`, Driver `595.71.05`, CUDA `13.2`)
- **Codebase:** Pure-CuTeDSL `bvt33` (`BVT33_COMPILE_VERSION = 31`, 5 files under `flashinfer/experimental/b12x/moe/_shared/p8/bvt33/{lut.py,ops.py,kernels_decode.py,kernels_prefill.py,runtime.py}`)
- **Clock & Power Disclosure (MANDATORY):**
  - `clocks.max.memory = 14,001 MHz` (**stock, ZERO OC**; `13,365 MHz` active during loads).
  - `clocks.max.graphics = 3,090 MHz`, host `power.limit = 300.00 W` (`power.default_limit = 600.00 W`); `SW Power Cap (0x4)` active during sustained large-`M` prefill, unthrottled (`0x0`) during decode.
  - All 4 codecs (`LUT-E4M3`, `HYB-4K-D4 D=32`, `HYB-8K-D2 (N32, K64)`, `HYB-4K-D4 (N32, K64)`) ran back-to-back in the exact same process with an **identical `256 MiB` Cold-L2 flush** before every timed iteration.
- **Status:** **PASS (GREEN)** — Confirmed alongside zero-offset `600 W / 14,001 MHz` standalone SM120 proofs to lock `(N32, K64)` warp-striped as the frozen BVT v4 ABI (`spec/BVT_V4_ABI.md`).

---

## 1. ABI Verification & Safety Summary

- **Superblock (`hyb_n32k64`):** Two adjacent independent `blk_K = 32` `(4×32)` `D=64` rings packed into `SB_BYTES = 128 * k_step` (`384 / 512 / 640 / 768 / 896 / 1,024 B`), coalesced `LDG.E.128` across `R200..R400`, `1` early `shfl.sync.idx.b32` halo grab, **zero `LDG.E.U16` weight loads**.
- **State schedule & `uint32` windows:** Locked default `rate_ids = [0, 1, 3, 5, 6, 7]`, `k_step = [3, 4, 5, 6, 7, 8]`, `s_bits = [11, 11, 11, 10, 9, 8]` (`L <= 16`), with `uint32` window helpers verified exact through `L = 17, 18`.
- **Fail-closed `sign_xor_mode`:** Explicit `"hash_msb_d2"` (`h[30] -> bit 7`, `h[31] -> bit 15` via `LOP3 0x78`) and `"pair_msb_swap"` (`HYB-4K-D4` / Dual2 Vernier); overloading `"pair_msb"` raises `ValueError`.
- **Parity & Sanitizers (`n32k64_parity.json`):**
  - Inhomogeneous `row_scale` (`[0.02..2.50]` / `[0.01..0.25]`) exact `x=1` DecW1 FP32 (`all 6 rates`, `L=14..18`): **`rel_err = 0.000e+00`** (both `hash_msb_d2` and `pair_msb_swap`).
  - Runtime-only `Split-K grid_z` (`sk=1/2/4`) FP16 parity: **`0.000e+00`**.
  - Cross-regime `cos(R1, R2)`: **`0.9999949`** (`hash_msb_d2`) / **`0.9999974`** (`pair_msb_swap`).
  - `compute-sanitizer --tool memcheck`: **0 errors**; `pytest`: **9/9 PASS**.
- **Live SM120 Driver + `nvdisasm` (`cuobjdump_v31_n32k64_live.json`):**
  - **19/19 compiled kernels:** **`LOCAL = 0 B`**, **`STL/LDL = 0/0`**.
  - `Bvt33WsFc2M128Kernel`: `168` regs / **`2 CTAs/SM`**; `Bvt33DecW1N16SplitKKernel`: `80` regs / **`6 CTAs/SM`** / `LDG.E.U16 = 0`.

---

## 2. 256 MiB Cold-L2 4-Codec Highlights (`n32k64_cold256m_bench.json`)

| Workload (`256 MiB` Cold-L2, Stock `14,001 MHz` Mem) | Rate | `LUT-E4M3` (`D=16`) | `HYB-4K-D4` (`D=32`) | **`HYB-8K-D2 (N32, K64)`** | `8K-D2` vs `LUT-E4M3` | `8K-D2` vs `4K-D4 D=32` |
|---|---|---:|---:|---:|---:|---:|
| **`C=1` FC1 (`4608×5120`, `sk=4`)** | R200 / R250 / R300 / R400 | `22.5 / 24.6 / 26.6 / 27.0 µs` | `22.5 / 24.7 / 26.6 / 28.7 µs` | **`16.9 / 19.4 / 20.0 / 20.6 µs`** | **`-21.1% to -25.0%`** | **`-21.4% to -28.2%`** |
| **`C=1` FC2 (`5120×2304`, `160` CTAs)** | R200 / R250 / R300 / R400 | `16.4 / 16.4 / 18.4 / 18.4 µs` | `16.4 / 16.4 / 18.4 / 18.4 µs` | **`16.4 / 16.4 / 16.4 / 18.4 µs`** | `0%` / **`-11.0%` R300** | `0%` / **`-11.1%` R300** |
| **Sat 188-SM W13 (`73,728×5,120`)** | R200 / R250 / R300 / R400 | `92.2 / 112.8 / 152.2 / 169.4 µs` | `108.7 / 131.7 / 184.4 / 186.2 µs` | **`98.2 / 116.8 / 135.2 / 156.7 µs`** | `+6.6/+3.5` / **`-11.2/-7.5%`** | **`-9.6% to -26.7%`** |
| **Isolated `ws_fc1` `M=8192` (`300 W` cap)** | R200 / R250 / R300 / R400 | `430.4 / 319.6 / 265.8 / 263.4 TF` | `394.0 / 285.5 / 247.2 / 239.7 TF` | **`408.1 / 303.2 / 257.7 / 261.5 TF`** | `-5.2% to -0.7%` | **`+3.6% to +9.1%`** |
| **Isolated `ws_fc2` `M=8192` (`300 W` cap)** | R200 / R250 / R300 / R400 | `284.5 / 227.1 / 203.6 / 204.3 TF` | `273.9 / 214.6 / 193.8 / 188.7 TF` | **`269.6 / 212.1 / 195.2 / 203.4 TF`** | `-6.6% to -0.4%` | `-1.6% to +7.8%` |

---

## 3. Verification Files (`SHA256SUMS.txt`)
- `receipt.json`
- `n32k64_cold256m_bench.json`
- `n32k64_parity.json`
- `cuobjdump_v31_n32k64_live.json`
