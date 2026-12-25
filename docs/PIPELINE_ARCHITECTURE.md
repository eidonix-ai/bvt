# BVT 3-Stage Pipeline Architecture (PTQ → QAD → Runtime Cores)

`eidonix-ai/bvt` organizes model quantization, optional QAD refinement, and runtime packaging around **one canonical, engine-agnostic artifact: standalone Hugging Face BVT safetensors** (`"quant_method": "bvt"`).

Every stage reads and writes standard Hugging Face safetensors, so contributors and downstream users can enter at any stage, run locally or in the cloud, and rebuild runtime-specific cores as inference engines evolve — without ever re-quantizing.

```text
[Base HF Checkpoint + eidonix/eidocal-ptq]
                   │
                   ▼   STAGE 1 — PTQ & Public Release (scripts/encode_bvt.py)
┌────────────────────────────────────────────────────────────────────┐
│  Standalone HF Safetensors:  eidonix/<Model>-BVT-<bpw>bpw          │
│  • config.json (quant_method="bvt", codebook="e4m3_pair8k")        │
│  • Untouched pure non-expert shards (embeddings/attn/Engram/vision)│
│  • bvt_layer_XX_rY.safetensors + bvt_manifest.json                 │
│  • allocation_qc.json + encode_summary.json + SHA256SUMS.txt       │
└──────────────────────────┬─────────────────────────────────────────┘
                           │
           ┌───────────────┴───────────────┐
           ▼                               ▼
 STAGE 2 — Optional QAD          STAGE 3 — Runtime Core Packaging
 (src/trellis_residual/qad_io.py) (pack_hf_bvt_checkpoint.py unpack)
 • Load BVT safetensors          • Unpack BVT shards (0 re-encoding)
 • STE-QAD w/ O(S) WAVA +        • Compile & sign FLARE core
   h_per_row + hysteresis          (@gb202 / @gb10) or vLLM/SGLang
 • Export updated safetensors    • Verify Gate 4/5A/B + KLD
           │                               │
           ▼                               ▼
┌─────────────────────────────┐ ┌────────────────────────────────────┐
│ eidonix/<Model>-BVT-        │ │ eidonix/<Model>-BVT-<bpw>bpw-FLARE │
│   <bpw>bpw-QAD              │ │ (Tagged by runtime version; fast   │
│ (Same standalone format!)   │ │  rebuilds as engines improve!)     │
└──────────────┬──────────────┘ └────────────────────────────────────┘
               └───────────────────────────▲
                  (Stage 3 builds QAD FLARE core directly!)
```

---

## Stage 1 — PTQ & Public Safetensors Release

**Goal:** Produce a high-quality, verified PTQ checkpoint once and publish it as the canonical base for community inference, QAD training, and downstream runtime packaging.

### Recommended Codebooks (`python3 scripts/encode_bvt.py --list-codebooks`)
- **`e4m3_pair8k` (`RECOMMENDED`, default, aliases `fp8`, `pair8k`):** `2.00–4.00 bpw` single-plane `E4M3 × E4M3` 8 KiB Pair-LUT encoded with `O(S)` circular WAVA (**Martin Vit `@voipmonitor`**; Blackwell `LDS.128` & `4 CTAs/SM` by **Derek Yates `@yatesdr` / Eidonix**). *(Experimental `5.00–6.00 bpw` Vernier dual-plane is opt-in via `--experimental-dual2` pending serving kernel & rate-ID coordination.)*
- **`e2m1` (`LEGACY (v3.2)`, aliases `fp4-legacy`, `v32-legacy`):** `1.75–3.50 bpw` + `4.00_DUAL2` zero-SMEM register-hash codebook (**Derek Yates `@yatesdr` / Eidonix**), maintained for backwards compatibility with existing FLARE `v0.7.x` cores.

### Standard Command
```bash
python3 scripts/encode_bvt.py \
  --model-dir /path/to/base_hf \
  --calib-dir /path/to/phase1_banks \
  --out-dir /path/to/bvt_shards \
  --target-bpw 3.30 \
  --quality balanced \
  --tp 4 \
  --gpus 0,1,2,3 \
  --pack-hf-dir /path/to/standalone_hf_out
```

### What Stage 1 Publishes (and What Stays Ephemeral)
- **Publish to HF:** The standalone `--pack-hf-dir` checkpoint (untouched non-expert shards + BVT expert shards + `config.json` + `bvt_manifest.json` + `allocation_qc.json` + `SHA256SUMS.txt`).
- **Optional tiny reproducibility receipt (`< 250 KB`):** `layer_sensitivity.json` + `route_counts_cache.json`.
- **Keep local/ephemeral (never upload):** Raw `phase1_banks/` (`~1+ TiB`) and optional continuous `W_ldlq` warm-start tensors.

---

## Stage 2 — QAD Refinement (Safetensors → Safetensors)

**Goal:** Start from any Stage-1 standalone BVT safetensors checkpoint, run STE-QAD (Quantization-Aware Distillation) with teacher KL loss, and write back improved standalone BVT safetensors in the exact same format.

### Why QAD Starts From Safetensors (Not Compiled Runtime Cores)
1. Compiled inference cores (e.g., FLARE cores) are runtime-locked execution bundles that PyTorch/FSDP training loops cannot train directly.
2. Standalone BVT safetensors carry the exact per-expert `rate_id`, `row_scale`, and initial `codes` needed to initialize QAD with zero format translation.
3. Our `bvt_v33_pair8k_kernels.cu` WAVA encoder already includes native **`h_per_row`** (per-row diagonal curvature) and **Schmitt-trigger hysteresis** (`prev_v_steps`, `hyst_tau = 0.05`) to prevent discrete trellis chattering during STE updates.

### Programmatic I/O (`src/trellis_residual/qad_io.py`)
```python
from trellis_residual.qad_io import (
    export_bvt_layer_codes,
    export_bvt_layer_from_qad,
    load_bvt_layer_for_qad,
)

# 1. Unpack one layer's true model-space W1/W2 (automatically un-fusing H512 when set!)
layer_state = load_bvt_layer_for_qad(hf_bvt_dir, layer_idx=32, device="cuda:0")

# 2. Run your STE-QAD training loop (quant_blk32_pair8k_cuda w/ h_per_row + hyst_tau)
# ...

# 3a. Preferred (zero lossy re-quantization): export the exact trained discrete QAD codes
export_bvt_layer_codes(
    w1_slabs_by_rank=qad_w1_slabs, w1_scales_by_rank=qad_w1_scales,
    w2_slabs_by_rank=qad_w2_slabs, w2_scales_by_rank=qad_w2_scales,
    layer_state=layer_state, out_dir=qad_shards_dir,
)
# 3b. Or re-encode continuous weights with per-expert H_in / H_mid curvature (preserving H512)
# export_bvt_layer_from_qad(w1_updated=..., w2_updated=..., layer_state=layer_state, H_in=..., H_mid=..., ...)
# Then run `scripts/pack_hf_bvt_checkpoint.py pack` to emit the QAD standalone HF repo!
```

### Bandwidth Efficiency via HF Xet Deduplication
Because `pack_hf_bvt_checkpoint.py` preserves pure non-expert shards **byte-for-byte untouched**, pushing a Stage-2 QAD checkpoint to a branch or sibling HF repo lets **Hugging Face Xet (`HF_XET_HIGH_PERFORMANCE=1`)** deduplicate all unchanged non-expert chunks automatically — only updated routed expert shards transfer.

---

## Stage 3 — Runtime Core Distribution (Safetensors → FLARE / Engine Cores)

**Goal:** Package target-specific serving cores (e.g. FLARE `@gb202` / `@gb10`, or future vLLM/SGLang plugins) directly from Stage-1 (PTQ) or Stage-2 (QAD) standalone safetensors — with **zero re-calibration and zero re-encoding**.

```bash
# 1. Unpack BVT shards from the standalone HF safetensors repo (0 re-encoding)
python3 scripts/pack_hf_bvt_checkpoint.py unpack \
  --hf-bvt-dir /path/to/standalone_hf \
  --out-bvt-dir /path/to/bvt_experts_dir

# 2. Build & verify target-specific FLARE core against your chosen FLARE release
#    (e.g., @gb202 TP4 or @gb10 TP2) and publish to eidonix/<Model>-BVT-<bpw>bpw-FLARE
```

Separating runtime cores (`*-FLARE`) from weight repositories (`*-BVT-<bpw>bpw`) means whenever an inference engine ships new kernel or VRAM optimizations, anyone can rebuild a fresh core in **`~10–15 minutes`** directly from the published safetensors.

---

## Deployment & Bandwidth Notes (Optional — For Slow Uplinks)

Every stage above runs identically on local workstations, on-prem clusters, or cloud GPUs — pick whichever matches your network and hardware:

- **Fast uplink (1–40 Gbps / datacenter / colocation):** Run any combination of Stage 1, 2, and 3 wherever your GPUs live and push directly with `HF_XET_HIGH_PERFORMANCE=1`.
- **Slow residential uplink (e.g., 5–10 MB/s):** Uploading a `300+ GiB` checkpoint locally takes `10–14 hours`, whereas a datacenter cloud pod transfers the same `300 GiB` in **`~5–8 minutes`**:
  1. **Develop & screen locally (`$0`):** Iterate on kernels, `EidoCal-PTQ` mixes, 4-layer screens, and local KLD/reasoning evaluations on local GPUs.
  2. **Sync only recipes, not weights (`< 5 MB`):** Push code (`eidonix-ai/bvt`) and optional calibration metadata (`layer_sensitivity.json`, `route_counts_cache.json`).
  3. **Burst on a cloud pod for full build + publish:** Pull base weights (`~6–10 min`), run Stage 1 PTQ (`~1h` on 8× Blackwell / `~2h` on 4× Blackwell), push standalone HF safetensors (`~6 min`), and optionally run Stage 3 core packaging on the **same local NVMe** (`0` re-download, `~10 min` build + push) before shutting down the pod.
  4. **Fast core-only refreshes:** To rebuild a FLARE core from already-published HF safetensors without touching a slow uplink, spin up a single cloud node for `~15 minutes` (pull `~5 min`, `unpack` + `flare build` `~5 min`, push `~5 min`).
