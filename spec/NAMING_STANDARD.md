# Naming Standard — BVT Checkpoints, Hugging Face Repos & Paper Tables

**Date:** December 28, 2026  
**Scope:** All newly generated BVT checkpoints, Hugging Face repositories, manifests, and paper tables starting from the frozen BVT v4 ABI. *(Existing published repos stay as-is to avoid broken links.)*

---

## Standard Format

```text
{org}/{model-name}-BVT-{codec}-{bpw}[-{qualifier}]
```

- **`{org}`:** Org-agnostic — shared coalition releases publish under **Local Inference Lab (LIL)**; individual/partner builds use their respective org namespace.

---

## 1. Canonical Codec Tokens (QTIP-Derived + OCP Dtype)

To keep all public repositories, manifests, and paper prose concise, professional, and accurately credited to prior art (**QTIP**, Tseng et al., NeurIPS 2024; OCP FP8/FP4), we retire ad-hoc internal names (`PAIR8K`, `PAIR4K`, `NPK 2.0`, `HASH-PAIR`, `A1-D32`) across all new releases and manuscript tables:

| Token | Role & Attribution | Replaces |
|---|---|---|
| **`HYB-E4M3`** | **Unified BVT v4 hash-LUT codec** — QTIP `HYB` hash-indexed `E4M3` LUT (`8 KiB` `hash_msb_d2` single-plane `1.5–4.0 bpw` + `4+4 KiB` coupled `UE8M0` Vernier RVQ `4.5–6.0+ bpw` on `(4×32)` `D=64`) | `HASH-PAIR`, `PAIR4K`, `A1-D32`, `HYB-8K-D2` |
| **`1MAD-E4M3`** | **Independent `0 B`-SMEM procedural Pareto codec** — QTIP `1MAD` bitwise `E4M3` register synthesis (`3.33σ PAL_HB16`, packed `prmt.b32`; independent prior/parallel work, not a BVT ablation) | `NPK`, `NPK 2.0` |
| **`LUT-E4M3`** | **Direct-indexed unhashed `8 KiB` LUT baseline** (`D=16`) | `PAIR8K` |
| **`1MAD-E2M1`** | **Prior NVFP4 (`E2M1`) dual-plane Vernier baseline** | `BVT-v3.2`, `V2` |

*(Note for independent non-BVT releases of `1MAD-E4M3`, authors may of course omit `-BVT-` and use their own model-card naming; when compared side-by-side inside the shared BVT container/paper tables, `1MAD-E4M3` is credited cleanly as an independent `0 B`-SMEM Pareto codec.)*

---

## 2. Formatting Rules

- **`{model-name}`:** Official upstream model casing (`DeepSeek-V4.1-Flash-1214`, `Muse-Glimmer-1.5-30B`, `Qwen4-35B-A3B`, `GLM-5.4`, `NemoChonk-Flash-422B`).
- **`{bpw}`:** Always two decimal places + `bpw` (`2.45bpw`, `2.50bpw`, `2.75bpw`, `3.42bpw`, `4.00bpw`, `5.50bpw`, `6.00bpw`).
- **Keep micro-ABI details out of the repo slug:** Omit `8K-D2`, `4x32`, `N32K64`, `S2048`, `v33`, `v4` from repo names. Record exact `tile_layout`, `sign_xor_mode`, `rate_s_bits`, Plane-1/Plane-2 `lut_sha256`, and `EidoCal-PTQ` commit inside `bvt_manifest.json` and the model card README.
- **Optional `-{qualifier}` only when disambiguating post-training stage or deployment form:**
  - `-QAD` (post-QAD checkpoint)
  - `-OPD` (post-OPD checkpoint)
  - `-TP1` / `-TP2` (only for pre-compiled topology-baked engine cores; omit for universal HF weights)
  - `-D32` (only if archiving a pre-freeze `D=32` build alongside the frozen v4 ABI)

---

## 3. Reference Examples

- `{org}/DeepSeek-V4.1-Flash-1214-BVT-HYB-E4M3-2.45bpw`
- `{org}/DeepSeek-V4.1-Flash-1214-BVT-HYB-E4M3-2.45bpw-QAD`
- `{org}/DeepSeek-V4.1-Flash-1214-BVT-1MAD-E4M3-2.45bpw` *(independent `0 B`-SMEM procedural Pareto codec)*
- `{org}/DeepSeek-V4.1-Flash-1214-BVT-LUT-E4M3-2.45bpw` *(direct-LUT baseline)*
- `{org}/Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.00bpw`
- `{org}/Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.50bpw`
- `{org}/Qwen4-35B-A3B-BVT-HYB-E4M3-2.50bpw`
- `{org}/GLM-5.4-BVT-HYB-E4M3-3.42bpw`
- `{org}/NemoChonk-Flash-422B-BVT-HYB-E4M3-2.75bpw`
