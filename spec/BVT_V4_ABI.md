# BVT v4 Frozen On-Disk & Runtime ABI Specification (`bvt_v4_n32k64`)

**Status:** **FROZEN (`v1.0`, December 28, 2026)** — Unanimously verified and signed off across Pure-CuTeDSL `bvt` (`v31`, `19/19` `0 B LOCAL`), zero-offset stock `14,001 MHz / 600 W` standalone SM120 (`54/54` `0 B` spills, `28/28` prefill wins), and `bvt4_l16_turbo_prod.cu` (`0.0e+00` bit-exact roundtrip).

---

## 1. Superblock Geometry (`tile_layout = "hyb_n32k64"`)

- **Ring unit:** Each trellis ring is a **`(4 rows × K=32)` `D=64`** circular ring (`128` weights = `64` pairs), preserving full `blk_K = 32` correlated-Hessian LDLQ feedback and `D = 64` circular ring closure.
- **On-disk superblock:** Two adjacent independent `(4×32)` rings (`k32_a` covering columns `[0..31]`, `k32_b` covering columns `[32..63]`) are paired into one **warp-striped `(N32, K64)` superblock** with exact `128 B` cache-line alignment at every bitrate:

| `rate_id` | Rate (`bpw`) | `k_step` | Default `s_bits` (Fast / Flagship) | Window `L = s_bits + k_step` | `SB_BYTES = 128 * k_step` | Coalesced Vector Load Pattern |
|---:|---:|---:|:---:|---:|---:|---|
| `0` | `1.5` (`R150`) | `3` | `11` / `11` (`S=2048`) | `14` | `384 B` | `v2` + `u32` (`LDG.E.64 + 32`) |
| `1` | `2.0` (`R200`) | `4` | `11` / `11` (`S=2048`) | `15` | `512 B` | `v4` (`LDG.E.128`) |
| `3` | `2.5` (`R250`) | `5` | `10` / `11` (`S=1024/2048`) | `15` / `16` | `640 B` | `v4` + `u32` (`LDG.E.128 + 32`) |
| `5` | `3.0` (`R300`) | `6` | `10` / `10` (`S=1024`) | `16` | `768 B` | `v4` + `v2` (`LDG.E.128 + 64`) |
| `6` | `3.5` (`R350`) | `7` | `9` / `9` (`S=512`) | `16` | `896 B` | `v4` + `v2` + `u32` |
| `7` | `4.0` (`R400`) | `8` | `8` / `8` (`S=256`) | `16` | `1,024 B` | `2 × v4` (`2 × LDG.E.128`) |

- Reserved `rate_id`s `2` and `4` are rejected fail-closed.
- **Warp-striped lane ownership:** Each warp lane owns `k_step` consecutive `uint16` halfwords pre-aligned to bit 0, retrieves the circular wrap halo via **1 early `shfl.sync.idx.b32`** from `(lane & 0x1C) | ((lane + 1) & 3)`, and emits **zero** `LDG.E.U16` weight loads (streaming cache hint `ld.global.nc.L1::no_allocate.L2::evict_first.v4.u32`).
- **Tail alignment:** All target MoE/dense shapes satisfy `N % 32 == 0` and `K % 64 == 0`; if `K % 64 == 32` appears, `k32_b` is zero-padded with explicit `guard_k32_b` bounds checks (`K = 224` verified).
- **Runtime-only dispatch parameters (OUTSIDE serialized ABI):** `Split-K grid_z ∈ {1, 2, 4, 8}` and CTA sizing are purely runtime launch parameters and do not alter on-disk weight bytes.

---

## 2. State Schedule & Window Contract

- **Header-driven `rate_s_bits`:** Every shard header explicitly declares `rate_ids`, `rate_k_step`, and `rate_s_bits`.
- **Locked defaults (`L <= 16` everywhere):**
  - Fast PTQ / QAD default: `rate_s_bits = [11, 11, 10, 10, 9, 8]` (`L = [14, 15, 15, 16, 16, 16]`)
  - Flagship PTQ default: `rate_s_bits = [11, 11, 11, 10, 9, 8]` (`L = [14, 15, 16, 16, 16, 16]`)
- **Future-proof decoder:** All bit-window extraction and masking helpers use `uint32` so header-driven `s_bits <= 16` (verified through `L = 17, 18`) executes at `0.00 µs` extra decoder overhead.

---

## 3. Hash Function, Unpack Modes & Canonical Universal LUTs

- **Hash constants:** `HYB_HMUL = 0x61C86A4D`, `HYB_HADD = 0x85EBCA6B` (`h = (win * HYB_HMUL + HYB_HADD) & 0xFFFFFFFF`).
- **Explicit `sign_xor_mode` (Fail-Closed):**
  - **`"hash_msb_d2"`** *(primary single-plane `1.5–4.0 bpw`, `8 KiB` SMEM, `PRMT = 0`)*: `idx = (h >> 18) & 0xFFF`; `h[30] -> bit 7`, `h[31] -> bit 15` (`0x8080` sign-XOR via `LOP3 0x78`). Overloading legacy `"pair_msb"` on `hyb_n32k64` raises `ValueError`.
  - **`"pair_msb_swap"`** *(coupled dual-plane Vernier `4.5–6.0+ bpw`, `4+4 = 8 KiB` total SMEM)*: `idx = (h >> 18) & 0x7FF`; `h[29]` controls byte-swap (`prmt 0x3201`); `h[30] -> bit 7`, `h[31] -> bit 15`.
- **Canonical Resonance-Free Universal LUTs (`MUL_0xCB622CEC`, zero NaNs, zero `0x9E3779B1` resonance):**

| Plane / Mode | Entries (`u16`) | SMEM | Target `sigma` (RMS) | Canonical `SHA-256` |
|---|---:|---:|---:|---|
| **`P1_8K_D2`** (`hash_msb_d2`) | `4,096` | `8 KiB` | `16.00` | `40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49` |
| **`P1_4K_D4`** (`pair_msb_swap`) | `2,048` | `4 KiB` | `16.00` | `89f771da9c057f05b4fc1fd51ef0327caac5baf1d6a39e3d2789d0491471be62` |
| **`P2_4K_D4`** (`pair_msb_swap`, Vernier Plane 2) | `2,048` | `4 KiB` | `17.12` (`17.120454`) | `2ec820ec4ae21ffd6eaf35b538dfb589439a5ac2c83f9a317ebc5fdb1c9e7bb4` |

---

## 4. Coordinate, Scale & Vernier Manifest Contract

- **Exact coordinate transform:** Normalized `FWHT128` followed by **one** `K32_PERM` (matching production `PrepA`, never double-permuted) mapped into hardware ring order `[t4, ni, 8]` across rows `(r, r+8, r+16, r+24)`.
- **Scale ledger:** Unity `UE8M0` weight microscale (`sfb = 127`, `0 B` microscales) + one continuous `FP16` `row_scale` per output row (`0.006713 bpw` on `K = 2304..5120`).
- **Dual-plane `UE8M0` Vernier RVQ (`4.5–6.0 bpw`, 4 canonical dual-plane rates):**
  - Reconstruction: `Q = row_scale * (Q1 + 2^(-delta) * Q2)` with Blackwell hardware scale register `sfb = 127 | ((127 - delta) << 8)` (`0` extra scale bytes).
  - Plane 1 uses `P1_4K_D4` (`89f771da...`) and Plane 2 uses `P2_4K_D4` (`2ec820ec...`), both decoded with `sign_xor_mode = "pair_msb_swap"` (`4 + 4 = 8 KiB` total SMEM). Each dual-plane superblock concatenates `[plane1_sb | plane2_sb]` with exact `128 B` alignment:

| `rate_id` | Canonical Name | Rate (`bpw`) | Planes (`r_hi + r_lo`) | `delta` | `sfb_lo` (`2^-delta`) | `SB_BYTES` |
|---:|---|---:|---|---:|---:|---:|
| `12` | `R450_DUAL2` | `4.5` | `R250 (3) + R200 (1)` | `2` | `125` (`0.25`) | `1,152 B` |
| `8` | `R500_DUAL2` | `5.0` | `R250 (3) + R250 (3)` | `2` | `125` (`0.25`) | `1,280 B` |
| `9` | `R550_DUAL2` | `5.5` | `R300 (5) + R250 (3)` | `3` | `124` (`0.125`) | `1,408 B` |
| `10` | `R600_DUAL2` | `6.0` | `R300 (5) + R300 (5)` | `3` | `124` (`0.125`) | `1,536 B` |

- **Per-matrix `w1_sign_xor_mode` / `w2_sign_xor_mode` & optional `w2_lut` (`w2_codebook_lut_u16`):**
  - Every `bvt_manifest.json` and per-layer shard metadata JSON explicitly declares per-plane `rate_id`, `lut_sha256`, `lut_entries`, `sign_xor_mode`, `byte_offset`, and `delta` (plus `vernier_rate_deltas` when mixed `delta=2` and `delta=3` rates coexist in one layer).
  - To let `w1` (`w13`) stay on the full `8 KiB` single-plane `P1_8K_D2` (`"hash_msb_d2"`) codebook while `w2` uses dual-plane Vernier (`"pair_msb_swap"`, `[P1_4K_D4 | P2_4K_D4]`) within the same layer (or vice versa), layer metadata supports explicit **`w1_sign_xor_mode`** and **`w2_sign_xor_mode`**:
    - When `w1_sign_xor_mode == w2_sign_xor_mode` (default), both matrices share `codebook_lut_u16`, `w2_lut` is `null` (omitted), and `w2_codebook_lut_u16` is not emitted.
    - When `w1_sign_xor_mode != w2_sign_xor_mode`, `codebook_lut_u16` (and legacy `sign_xor_mode` / `lut`) describes `w1`, and the shard emits an additional **`w2_codebook_lut_u16`** tensor (`4,096 × u16`, zero E4M3 `0x7F` NaN bytes, canonical SHA-256) described by **`w2_lut`**:
      `{"tensor_name": "w2_codebook_lut_u16", "lut_entries": 4096, "num_luts": 1, "sign_xor_mode": "<w2_sign_xor_mode>", "sha256": "<sha256>"}`.
    - Gate-3 validation rejects any shard where `w1_sign_xor_mode != w2_sign_xor_mode` (or `w2_lut` is set) without a matching, SHA-verified `w2_codebook_lut_u16` tensor.
- **Mandatory parity gate:** Any new encoder/packer or runtime kernel must pass inhomogeneous `row_scale` (`[0.02..2.50]` / `[0.01..0.25]`) parity (`rel_err < 1e-4`), `compute-sanitizer --tool memcheck` (`0` errors), and `0 B LOCAL` (`STL/LDL = 0/0`).

---

## 5. Universal `tp_degree = 1` Checkpoints & Bit-Exact Online TP-Splitting

Because every `hyb_n32k64` superblock is stored row-major `[n_n32, n_k64, SB_BYTES]` with exact `128 B` alignment and `FWHT128 + K32_PERM` acts independently on disjoint `128`-element intermediate blocks (`2` consecutive `K64` superblocks), any `hyb_n32k64` checkpoint encoded at `tp_degree` supports **fail-closed, bit-exact (`0.0e+00`) online TP-splitting** to any serving `world_size = S * tp_degree` (`S >= 1`) with **zero re-quantization and zero bytes re-uploaded**:

- **Canonical publishing standard:** Encode all future `hyb_n32k64` MoE checkpoints with **`tp_degree = 1`** (single shard per layer) and **`256`-block-aligned `within_tp_perm`** (`sub_block_size = 256` = `2 × H128`) so ONE standalone Hugging Face upload natively serves `TP = 1, 2, 4, 8` (and any valid divisor `S`) with bit-exact (`0.0e+00`) online TP-slicing commutation. Existing `tp_degree > 1` `hyb_n32k64` checkpoints also split upward immediately (`TP=2 -> TP=4/8`, `TP=4 -> TP=8`).
- **Exact rank mapping (`sub_idx = tp_rank % S`, `src_rank = tp_rank // S`, `I_sub = I_src // S`):**
  - **`w1_codes`:** Row-major `[planes * (I_src // 32), (H + 63) // 64, SB_BYTES]` (`planes = 2` vertically stacked `[gate, up]` for gated SwiGLU; `planes = 1` for ungated `clamped_relu2`). Slice `[sub_idx * (I_sub // 32) : (sub_idx + 1) * (I_sub // 32)]` on gate (and identically on the `up` half when `gated=True`).
  - **`w1_row_scales` (`[E, planes * I_src]` FP16):** Slice `[sub_idx * I_sub : (sub_idx + 1) * I_sub]` on gate (and `I_src + [sub_idx * I_sub : (sub_idx + 1) * I_sub]` on up when `gated=True`).
  - **`w2_codes`:** Row-major `[H // 32, I_src // 64, SB_BYTES]`. Slice axis-1 `[:, sub_idx * (I_sub // 64) : (sub_idx + 1) * (I_sub // 64), :]` (commutes identically with `within_tp_perm` and `H128_mid`).
  - **`w1_expert_offsets` / `w2_expert_offsets`:** Recomputed tightly as cumulative `128 B`-aligned byte offsets.
  - **`w2_row_scales` (`[E, H]` FP16, including folded `beta_e`), `w1/w2_expert_rates`, `codebook_lut_u16`, and optional `w2_codebook_lut_u16` (present when `w1_sign_xor_mode != w2_sign_xor_mode`):** Preserved identical (un-divided) across all `S` sub-ranks by linearity/distributivity of scalar row-scale multiplication.
- **Fail-closed rejection rules (zero silent fallback):**
  1. `world_size < tp_degree` — **rejected** (distinct `w2_row_scales` across source shards cannot be merged without re-quantization).
  2. `world_size % tp_degree != 0` — **rejected**.
  3. `S > 1` with `tile_layout != "hyb_n32k64"` or `w2_output_h512_fused == True` or unexpected extra tensor keys — **rejected**.
  4. `I_sub < 128`, `I_sub > 4096`, `I_sub % 128 != 0` when `apply_h128_mid == True` (or `I_sub % 64 != 0` when `apply_h128_mid == False`) — **rejected**.

| Model | `I_global` | Source `tp_degree` | Valid Online Serving `TP` (`I_local`) | Rejected Fail-Closed |
|---|---:|---:|---|---|
| **GLM-5.4** (`silu`, gated) | `2048` | `4` (`I_src=512`) or `1` | `TP=4` (`512`), `TP=8` (`256`) (plus `1, 2` if `tp_degree=1`) | `TP < tp_degree`, `TP=6` |
| **NemoChonk-Flash-422B** (`clamped_relu2`) | `7168` | `2` (`I_src=3584`) or `1` | `TP=2` (`3584`), `TP=4` (`1792`), `TP=8` (`896`) | `TP=1` (when `tp_degree=2`) |
| **NemoChonk-Nano-95B** (`clamped_relu2`) | `4096` | `1` (`I_src=4096`) | `TP=1` (`4096`), `TP=2` (`2048`), `TP=4` (`1024`), `TP=8` (`512`) | `TP=3, 6` |
| **DeepSeek-V4.1** (`silu`, gated) | `2304` | `1` (`I_src=2304`) | `TP=1` (`2304`), `TP=2` (`1152`), `TP=3` (`768`), `TP=6` (`384`) | `TP=4` (`576 % 128 != 0`), `TP=8` (`288 % 128 != 0`) |
