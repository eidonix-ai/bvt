# BVT v3.1 Standalone Export & Shard-Extractor Kit (DeepSeek-V4.1-Flash-1214 & NemoChonk-Flash-422B)

Self-contained kit to extract bit-exact `BVT v3.1` routed-MoE shards directly from our published `@gb202` / `@gb202-staging` Hugging Face FLARE cores and re-export with any custom `hyperflare-recipes` branch (e.g. WARMIND v3.5 DUO hooks, custom `--max-concurrency`, etc.) with **zero re-encoding** and **zero weight changes**.

## Hardware Note
- `bvt_v3_kernels.cu` uses Blackwell `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` (`22/22` kernels, `0` spills, `0` `.bss`) and targets **`sm_120a` (RTX PRO 6000 / 5090)** and **`sm_121a` (DGX Spark GB10)**.
- *(Note for GB300 / `sm_103a`: Blackwell datacenter GPUs use `tcgen05` instead of `mma.sync` for MXFP4, so this kernel is `sm_120a` / `sm_121a` only for now — ready out-of-the-box on your `2× 96 GB` RTX PRO 6000 rig!)*

## Contents
- `hyperflare_recipes/components/bvt_v3_moe/` — standalone `BVT v3.1` Flare component + `csrc/bvt_v3_kernels.cu`
- `hyperflare_recipes/components/ds41_custom_moe_megakernel.py` — native 3-stage `DS41-BVT-V3-MEGA` (`routes_f32`, zero `h512_inplace` shim)
- `bvt_v31_upstream_hyperflare_recipes.patch` — minimal 232-line surgical patch verified (`git apply --check`) against stock `local-inference-lab/hyperflare-recipes@88f22c43` (uses `BVT_V3_EXPERTS_DIR` env var so it won't collide with custom CLI flags!)
- `extract_bvt3_shards_from_core.py` — fail-closed zero-re-encode shard extractor for **both `ds41` and `flash422b`** (CPU-only, no `flare` binary required)

## 3-Step Usage

### Step 1: Drop components + apply patch to your `hyperflare-recipes` checkout
```bash
cp -r hyperflare_recipes/components/bvt_v3_moe <HYPERFLARE_RECIPES>/hyperflare_recipes/components/
cp hyperflare_recipes/components/ds41_custom_moe_megakernel.py <HYPERFLARE_RECIPES>/hyperflare_recipes/components/
cd <HYPERFLARE_RECIPES>
git apply --check /path/to/bvt_v31_upstream_hyperflare_recipes.patch
git apply /path/to/bvt_v31_upstream_hyperflare_recipes.patch
```

### Step 2: Extract bit-exact `BVT v3.1` shards directly from the HF FLARE core (CPU-only)
```bash
# DeepSeek-V4.1-Flash-1214 (40 MoE layers x 2 ranks = 80 shards)
python3 extract_bvt3_shards_from_core.py \
  --model ds41 \
  --core-dir /path/to/DeepSeek-V4.1-Flash-1214-BVT3-2.42bpw-TP2-FLARE \
  --out-dir /path/to/shards_ds41_bvt3

# NemoChonk-Flash-422B-A24B-Preview (36 MoE layers x 2 ranks = 72 shards)
python3 extract_bvt3_shards_from_core.py \
  --model flash422b \
  --core-dir /path/to/NemoChonk-Flash-422B-A24B-Preview-BVT3-2.50bpw-TP2-FLARE \
  --out-dir /path/to/shards_flash422b_bvt3
```

### Step 3: Run your standard `hyperflare_recipes.cli export` with `BVT_V3_EXPERTS_DIR`
```bash
# DeepSeek-V4.1-Flash-1214 (TP2, DCP=2)
BVT_V3_EXPERTS_DIR=/path/to/shards_ds41_bvt3 \
python -m hyperflare_recipes.cli export /path/to/DeepSeek-V4.1-Flash-1214 \
  --config flare-config-ds41.toml \
  --gpus 0,1 --max-concurrency 16 --prefill-chunk-size 8192 \
  --packed-prefill --vocabulary-parallel-sampling \
  --markov-head-quantization fp8 --speculative-token-capacity 64 \
  --speculative-graph-budget 48 --draft-head-quantization nvfp4 \
  --mla-compute-mode bf16 --row-shard-prefill \
  --dcp --dcp-degree 2 --mtp-draft-tokens 7 --include-no-mtp \
  --image-concurrency 1 --autotune-effort default

# NemoChonk-Flash-422B-A24B-Preview (TP2, DCP=2 auto-enabled, Tier-2 MXFP8 + Vision)
BVT_V3_EXPERTS_DIR=/path/to/shards_flash422b_bvt3 \
python -m hyperflare_recipes.cli export /path/to/NemoChonk-Flash-422B-A24B-Preview \
  --config flare-config-flash422b.toml \
  --gpus 0,1 --max-concurrency 16 --image-concurrency 1 \
  --prefill-chunk-size 4096 --mtp-draft-tokens 5 --include-no-mtp \
  --gdp-quantization mxfp8 --shared-dense-quantization mxfp8 \
  --lm-head-quantization bf12 --draft-head-quantization nvfp4 \
  --autotune-effort default
```
