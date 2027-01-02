# QuantKit Architectural Specification (`v1.1-freeze-candidate`)

**Status:** Revised Freeze Candidate (Addresses Adversarial Review C1–C4, H1–H5, M1–M4, L1–L4)  
**Target Repository:** `local-inference-lab/bvt` (`src/quantkit/`, wrapping `src/bvt/`, `src/eidocal_v12/`, and `src/trellis_residual/_cuda_jit.py`)  
**Scope:** Universal, protocol-agnostic quantization, calibration, capture, allocation, verification, and receipt workbench.

> **Core Architectural Premise:** **BVT is a protocol plugin for QuantKit — NOT the other way around.**  
> QuantKit owns the universal PTQ lifecycle (calibration packing, model adaptation & activation capture, GPU-vectorized Hessian/transform engineering, unified KKT rate allocation, fail-closed verification gates, atomic checkpoint export, and standardized receipts). Quantization codecs (`bvt`, `bvt-int8`, `mxfp4`, `nvfp4`, `fp8`, `gptq`, etc.) are strictly isolated `--protocol` plugins conforming to `QuantProtocol`.

```bash
quantkit quant \
  --protocol=bvt \
  --model=zai-org/GLM-5.4 \
  --target-bpw=3.30 \
  --tp=4 \
  --mix=ptq_default_en80_multi20.yaml \
  --out=./GLM-5.4-BVT-3.30bpw
```

---

## 0. Grounding in Existing Silicon-Verified Assets & Phase-1 Prerequisites

QuantKit wraps and unifies existing, silicon-verified modules in this repository (`eidonix-ai/bvt`), with four targeted upstream fixes required during Phase 1 before turning on production runs:

| Existing Module | Silicon-Verified Capability Reused by QuantKit | Required Phase-1 Fix / Upgrade |
|---|---|---|
| `src/bvt/turbo_codec.py` | Frozen `bvt_v4_n32k64` (`hyb_n32k64`) ABI constants, canonical LUT SHA-256 verification, `RATE_SBITS_FLAGSHIP` (`L=16`), single `FWHT128 -> K32_PERM`, FP32-first `prep_ldlq_batch()`, 21× GPU bit-packer `pack_vsteps_to_n32k64_u8_gpu()`, `h_per_row=1` batched `encode_batch_matrices_n32k64()`, coupled Vernier `encode_coupled_vernier_n32k64()`. | (1) Upgrade `prep_ldlq_batch()` to **per-index** FP64 fallback (only failing indices rerun in FP64). (2) Add `row_w_list` (`h_per_row=1`) support to `encode_coupled_vernier_n32k64()`. (3) Load bundled LUTs from `src/bvt/luts/` via `importlib.resources` (zero external freeze-directory hardcoding). *(Phase 1.5: add hybrid `H128+H64` `fwht64` + `K32_PERM_64` for `K % 64 == 0, K % 128 != 0`.)* |
| `src/bvt/cuda/bvt4_l16_turbo_prod.cu` | 0-spill SM120 TURBO WAVA CUDA kernel (`half2` SMEM LUT, 4-way tiled `s_next` for `R300`/`R350`/`R400`, `mode_halo=1` 80+64 and `mode_halo=2` 16+16+64). | Query `multi_processor_count` dynamically instead of hardcoding `grid_ctas=188`. |
| `src/bvt/lut_dyadic.py` | Dyadic INT8 codebook alignment (`sigma=16.0`, `max(|LUT|) <= 63.5`). | **Fix corrupted 63-char SHA at `lut_dyadic.py:24`** to canonical 64-char `40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49`. |
| `src/bvt/swiglu_perm_fisher.py` | Reference math for `compute_swiglu_output_fisher`, `normalize_fisher_row_weights`, `build_within_tp_free_swiglu_perm`. | Used as numerical oracle (`< 1e-6`) for QuantKit's GPU-vectorized implementation. |
| `src/bvt/eb_moe_gauge.py` | `EBMoEPriorConfig(n0_w1=512, n0_w2=256, ledoit_wolf_eta=0.0)`, fail-closed bilinear `D^+` guard, `monotone_tail_guard`. | Reused directly by `HessianAndTransformEngine` and Gate 4. |
| `src/bvt/jackson_allocator.py` | Lower convex hull & 2-half dB-Wiener helpers (`compute_wiener_transfer_gain`). | Unified into QuantKit's single Joint Global KKT allocator (`quantkit/core/allocator.py`). |
| `src/eidocal_v12/` | `eidocal_mix.py` (`run_mix`, `resolve_recipe`, IPF raking), `thinking_adapter.py` (`verify_clean_start_stop_tokens`, `isolate_thinking_and_answer_spans`), `eval_eidocal_kld.py` (metrics, `compute_protocol_hash`, `sample_span_exact_positions`), `eidocal_opd.py`, `recipes/*.yaml`, `eidonix/eidocal-ptq@v1.2.1`. | **Move module-level `os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")` inside `if __name__ == "__main__":`** in `eidocal_mix.py`, `eval_eidocal_kld.py`, and `eidocal_opd.py` (plus isolate `CalibPacker` in a CPU child process). |
| `src/trellis_residual/_cuda_jit.py` | `find_nvcc()`, `find_cccl_includes()`, `find_host_cxx()` (CUDA 13 / `cu13` wheel / `-ccbin` discovery). | Reused directly inside `quantkit/core/jit_cache.py`. |
| `scripts/pack_hf_bvt_checkpoint.py` | Byte-exact non-expert shard preservation & HF `index.json` packing. | Replaced by canonical `quantkit/core/exporter.py` (script delegates to it), removing legacy `"pair_msb"` fallbacks at `L444` and `L464`. |

---

## 1. Motivation & Failure Modes Eliminated

Bespoke per-model scripts (`scripts/encode_bvt.py`, `scripts/glm54_v41/encode_glm54_v41_streaming.py`, `scripts/glm54_v41/build_glm54_eidocal_v12_pack.py`, and external `--ref-dir` scripts) exhibited eight concrete classes of silent numerical, ABI, and operational failures:

| # | Observed Failure Mode | Concrete Evidence in Existing Code | QuantKit Structural Elimination |
|---|---|---|---|
| **FM-1** | **Cross-model transform drift** | `scripts/glm54_v41/encode_glm54_v41_streaming.py` omits Within-TP Free SwiGLU Perm, Output-Fisher (`row_w_list`), expert batching, serving-exact `MXFP8 bs=32` `beta_fold`, and even `valid_mask_cpu` on MTP `L78` (`L926`). | Single `HessianAndTransformEngine` driven by `ModelSpec` + `protocol.transform_constraints()`; `GlmLoopAdapter` enforces `valid_mask_cpu` across Prelude, Loop, Coda, and MTP `L78`. |
| **FM-2** | **Accidental `RATE_SBITS_FAST` (`L<16`) & legacy `"pair_msb"` drift** | Stale `--ref-dir` imports downgrade `R250` to `s_bits=10` (`L=15`); `pack_hf_bvt_checkpoint.py` falls back to legacy `"pair_msb"` at `L444` & `L464`; `lut_dyadic.py:24` has a 63-char truncated SHA. | `BVTProtocol` defaults to `--protocol-opt profile=flagship` (`RATE_SBITS_FLAGSHIP` `L=16`), bundles verified LUTs in `src/bvt/luts/`, bans `--ref-dir`, and **Gate 3** validates all ABI fields & SHAs fail-closed. |
| **FM-3** | **FP64 Cholesky, CPU bit-packer, & sync-stall regressions** | Per-expert FP64 Cholesky (`~11.5×` slower on SM120), CPU NumPy packing (`~21×` slower), and `.item()`/`.tolist()` syncs stall GPU utilization. | Batched FP32-first `prep_ldlq_batch()` with per-index FP64 fallback, GPU-resident `h_per_row=1` expert batching, GPU bit-packing, and runtime GPU sync-counter regression test. |
| **FM-4** | **Silent `B>1` microbatching corruption (`rel_l2 = 18.7%`)** | Custom capture harnesses with pad-bleed, mask broadcast, RoPE offset, or loop KV-cache bugs corrupt `H = X^T X` silently while exiting `0`. | **Mandatory per-layer incremental `B>1 vs B=1` parity gate** (including variable-length padded sequences and loop/gate/MTP layers) before capture, with automatic `B=1` fallback or `--strict-batch-parity` abort. |
| **FM-5** | **Shadowed safetensors keys & orphaned scales on export** | `DEFAULT_ROUTED_EXPERT_REGEX` misses fused expert layouts (`gate_up_proj`/`w13_weight`) or leaves orphaned base `weight_scale_inv` keys shadowing quantized weights. | `ModelAdapter.is_replaced_weight_key()` predicate + `byte_ledger` in `quantkit/core/exporter.py`; **Gate 3** proves zero shadowed keys, zero unindexed shards, and exact byte-sum equality. |
| **FM-6** | **Invalid bilinear `D^+` gauge on capped SwiGLU / `SiTU`** | Scaling `W_up * s`, `W_down / s` under `swiglu_limit=10.0` (DS-4.1) or `SiTU` shifts clip bounds to `±L / s_j` (`+2.89%` unquantized L2 error). | `HessianAndTransformEngine` reads `swiglu_limit` & `hidden_act` from `ModelSpec`, refuses bilinear `D^+` fail-closed, and uses exact zero-error Free SwiGLU Perm (`Gate 1 < 1e-5`). |
| **FM-7** | **4× `W2` scale-overhead undercount in allocation** | `encode_glm54_v41_streaming.py:131` divides FP16 scale overhead by `I_FULL` (`2048`) instead of TP-sharded `I_LOCAL` (`512`), undercounting `W2` overhead by `4×` (`+0.0078 bpw` overshoot at `TP=4`). | `RateAllocator` queries `protocol.overhead_bpw(rate_id, rows, cols, options)` on actual TP-shard dimensions (`cols = I_local` for `W2`). |
| **FM-8** | **Stale `--resume` contamination & import-time `CUDA_VISIBLE_DEVICES=""`** | Filename-only resume mixes mismatched recipes/protocols; importing `eidocal_v12` sets `CUDA_VISIBLE_DEVICES=""` at module import time. | Stage-scoped cryptographic `RunFingerprint` (fail-closed on dirty `--work-dir` or hash drift) + OS subprocess isolation between CPU pack, capture, and encode workers. |

---

## 2. CLI & Configuration Contract (`quantkit`)

Entry point: `quantkit = "quantkit.cli:main"` in `pyproject.toml`.

### 2.1 Subcommands

| Command | Phase | Purpose | Key Flags |
|---|---|---|---|
| `quantkit bpw-survey` | **P1** | Zero-magic-number BPW Pareto frontier sweep, TP-exact VRAM/KV headroom estimator, and 1-pass Weight-Space Backward-Fisher (`rademacher_sqrt_p`) sensitivity exporter (`layer_sensitivity.json` reusable by `quantkit quant --sensitivity`). | `--model`, `--calib`, `--sensitivity`, `--route-counts`, `--tp`, `--bpw`, `--max-dual-plane-frac`, `--floor-bpw`, `--gpu-vram-gb`, `--vram-reserve-frac`, `--protocol`, `--protocol-opt KEY=VAL`, `--adapter`, `--depth-profile`, `--out`, `--json` |
| `quantkit quant` | **P1** | End-to-end PTQ: `pack -> parity-check -> capture -> allocate -> transform+encode -> gate 0..3 -> export -> receipt` (optional `--eval` runs Gate 4 in P2). | `--protocol`, `--model`, `--revision`, `--trust-remote-code`, `--out`, `--work-dir`, `--config`, `--target-bpw`, `--tp`, `--gpus`, `--mix`, `--calib`, `--sidecar-dir`, `--seq-len`, `--target-seqs`, `--sensitivity`, `--depth-profile`, `--batch-seqs`, `--strict-batch-parity`, `--beta-act-dtype`, `--resume`, `--force-clean`, `--protocol-opt KEY=VAL`, `--adapter` |
| `quantkit pack` | **P1** | Standalone CPU-isolated calibration pack builder wrapping `eidocal_v12.eidocal_mix.run_mix()` (BOS-clean, pad-masked, `chat_template.jinja`-aware, optional OPD join, zero-eval-overlap checked). | `--model`, `--revision`, `--trust-remote-code`, `--mix`, `--calib`, `--sidecar-dir`, `--effort`, `--seq-len`, `--target-seqs`, `--seed`, `--out` |
| `quantkit doctor` | **P1** | Read-only preflight: CUDA/driver/`nvcc`/CCCL/SM-arch, NVML clocks & VF offsets (`== 0` or unified-memory GB10), HF auth/gated-repo & pre-download disk headroom, NVMe/RAM/VRAM budget vs adapter estimate, bundled LUT SHA-256s, cached `.so` health, adapter auto-detection. | `--protocol`, `--model`, `--revision`, `--tp`, `--gpus`, `--work-dir`, `--strict-tier2` |
| `quantkit protocols` | **P1** | Lists registered `--protocol` plugins, ABI versions, rate menus, transform constraints, and runtime compatibility (`quantkit protocols describe <name>`). | `--json` |
| `quantkit adapters` | **P1** | Lists registered `ModelAdapter` plugins and supports `quantkit adapters inspect --model <id_or_path>` to dump auto-extracted `ModelSpec`. | `--model`, `--trust-remote-code`, `--json` |
| `quantkit eval` | **P2** | Standardized `EidoCal v1.2.1` held-out KLD evaluator (`eval_dev_384`, `eval_confirm_1152`, `eval_diagnostics`), HTTP teacher/student scoring, `protocol_hash`, span-exact assistant masking, No-MTP Prometheus check, `monotone_tail_guard`, and receipt update. | `--checkpoint`, `--teacher-model`, `--teacher-url`, `--student-url`, `--eval-split`, `--calib`, `--sidecar-dir`, `--effort`, `--top-k`, `--positions-per-row`, `--max-seq-len`, `--baseline-receipt`, `--out` |

### 2.2 Defaults & Declarative Config Precedence

- **Precedence:** `CLI flags` > `--config job.yaml|job.json` > `Protocol / Adapter defaults`.
- **`--calib` default:** `eidonix/eidocal-ptq@v1.2.1` (local directory or pinned HF snapshot into `QUANTKIT_CACHE_DIR/datasets/`, preceded by disk-headroom & HF auth check).
- **`--mix` resolution:** Local `.yaml`/`.json` path -> else built-in recipe under `src/eidocal_v12/recipes/` (with or without `.yaml`) -> else default `ptq_default_en80_multi20.yaml`.
- **`--depth-profile` default:** `uniform` automatically when `len(protocol.rate_menu()) == 1`; else `loaded_json` if `--sensitivity` is passed; else **`warped_hann`** (zero-probe cold-start default). Passing `--depth-profile backward_fisher` resolves cleanly to `LoadedSensitivityJsonProfile` when `--sensitivity` is provided and fails closed with an actionable error if `--sensitivity` is omitted (never falling back silently to `warped_hann`).
- **`--trust-remote-code`:** Defaults to `False`; must be explicitly enabled when loading models/tokenizers with custom remote Python code.
- **`--protocol-opt KEY=VAL` (repeatable):** Validated strictly by `protocol.parse_options()`. For `bvt`, exposes clean presets:
  - `profile=flagship` *(default)*: `RATE_SBITS_FLAGSHIP` (`[11, 11, 11, 10, 9, 8]`, `L=16`), `mode_halo=1` (80+64 halo+fb), `scale_iters=1`.
  - `profile=fast`: `RATE_SBITS_FAST` (`[11, 11, 10, 10, 9, 8]`), `mode_halo=2` (two-sided 16+16+64 pinned closure), `scale_iters=1`.
  - Individual overrides (`scale_iters=2`, `mode_halo=1`, `max_vernier_frac=0.06`, `allow_w1_vernier_layers=9`) apply on top of the selected preset and are recorded verbatim in `RunFingerprint` and `receipt.json`.

#### Example Declarative Job File (`job.yaml`)

```yaml
schema: quantkit.job.v1
model:
  id: zai-org/GLM-5.4
  revision: main
  trust_remote_code: true
  adapter: auto                     # resolves to GlmLoopAdapter
protocol:
  name: bvt                         # resolves to BVTProtocol (bvt_v4_n32k64)
  options:
    profile: flagship               # RATE_SBITS_FLAGSHIP L=16, mode_halo=1, scale_iters=1
    scale_iters: 2                  # optional override
    max_vernier_frac: 0.06
    allow_w1_vernier_layers: [9]
quant:
  target_bpw: 3.30
  tp: 4
  gpus: [0, 1, 2, 3]
  batch_seqs: 8
  strict_batch_parity: false        # true = abort on B>1 mismatch; false = auto-fallback B=1
calib:
  dataset: eidonix/eidocal-ptq@v1.2.1
  mix: ptq_default_en80_multi20.yaml
  sidecar_dir: null
  seq_len: 2048
  target_seqs: 256
  seed: 20261230
transforms:
  free_swiglu_perm: true            # auto block_size before H_mid_pool
  output_fisher: true               # h_per_row=1 on W13 (incl. Vernier)
  eb_n0_w1: 512.0
  eb_n0_w2: 256.0
  ledoit_wolf_eta: 0.0
  damp_w1: 0.05
  damp_w2: 0.08
  beta_fold: true
  beta_act_dtype: auto              # mxfp8_bs32 | fp8 | bf16 (via protocol.simulate_serving_linear)
  bilinear_d_plus: false            # fail-closed if enabled on swiglu_limit / non-swiglu
allocator:
  depth_profile: backward_fisher    # backward_fisher (req. sensitivity_path) | loaded_json | warped_hann | uniform | [P2: direct_rd | jackson_wiener]
  sensitivity_path: ./layer_sensitivity.json
  route_exp: 0.50                   # sqrt(rc)
  c_min: 0.0                        # strictly zero floor
  policy:
    min_rate_bpw: 2.0               # 0% R150 floor
    min_rate_loop_bpw: 3.0          # loop & early pole floor
    w2_mult: 0.80
    mtp_policy: pin_r250
output:
  work_dir: ./work_glm54_bvt330
  out_dir: ./GLM-5.4-BVT-3.30bpw
  resume: true
```

### 2.3 Cryptographic `--resume` Invalidation (`RunFingerprint`)

QuantKit **never** resumes by filename existence, and **fails closed** if `--work-dir` is non-empty when neither `--resume` nor `--force-clean` is passed. Every `--work-dir` maintains `.quantkit_state.json` with a stage-scoped SHA-256 DAG:

```python
@dataclass(frozen=True)
class RunFingerprint:
    quantkit_schema: str            # "quantkit.state.v1"
    model_digest: str               # sha256(resolved_commit_sha + config.json + safetensors_index.json bytes)
    pack_hash: str                  # sha256(calib_rev + mix_canonical + sidecar_manifest_sha + tokenizer_digest + chat_template_bytes + effort_map + trust_remote_code + seq_len + target_seqs + seed)
    capture_hash: str               # sha256(model_digest + pack_hash + adapter_name + adapter_version)
    alloc_hash: str                 # sha256(capture_hash + protocol_name + protocol_abi_hash + target_bpw + tp + allocator_config + sensitivity_sha)
    encode_hash: str                # sha256(alloc_hash + transform_config + protocol_options + lut_sha256_all_planes + kernel_source_sha + cuda_arch)
    export_hash: str                # sha256(encode_hash + model_digest + exporter_version)
```

**Design Invariants (Zero Holes, Zero Spurious Busts):**
1. `model_digest` is hashed into `capture_hash` (preventing cross-model bank reuse if two models share a tokenizer/pack).
2. `chat_template*` bytes and `effort_map` are hashed into `pack_hash`; `lut_sha256_all_planes` and `cuda_arch` are hashed into `encode_hash`.
3. `effective_batch_seqs` and `parity_mode` are intentionally **excluded** from `capture_hash` (logged as telemetry in `.quantkit_state.json` and `receipt.json` only) so an automatic `B=1` parity fallback or microbatch resize never spuriously invalidates valid upstream captures.
4. Every persisted shard embeds `__metadata__.quantkit_encode_hash` inside its safetensors header; `--resume` reuses a layer iff all shards exist, every shard header matches `current.encode_hash`, and Gate-2 status is `PASS`. Any upstream hash mismatch fails closed (exit code `2`) with a field-level diff unless `--force-clean` is passed (which deletes only invalidated downstream stages while keeping still-valid upstream artifacts).
5. All state and shard writes use write-to-temp + `fsync` + atomic `os.replace()`.

---

## 3. Core Abstractions & Exact Python Interfaces

QuantKit's core (`src/quantkit/core/`) imports **zero** BVT-specific symbols and **zero** hardcoded SwiGLU-MoE assumptions.

```text
                       ┌──────────────────────┐
                       │     quantkit CLI     │  (Parent coordinator: ZERO CUDA init!)
                       │  (YAML + RunHash)    │
                       └──────────┬───────────┘
         ┌────────────────────────┼────────────────────────┐
         ▼ (CPU subprocess)       ▼ (Capture subprocess)   ▼ (mp.spawn encode workers)
┌────────────────┐       ┌─────────────────┐      ┌──────────────────┐
│  CalibPacker   │──────▶│  ModelAdapter   │─────▶│  QuantProtocol   │
│ (eidocal_v12)  │       │ HFMoE / GlmLoop │      │ bvt | mxfp4 |    │
│ BOS+Pad+OPD    │       │ + B>1 Gate      │      │ nvfp4 | fp8      │
└────────────────┘       └────────┬────────┘      └────────┬─────────┘
                                  │ LayerBank + QuantBlock │
                                  ▼                        │
                      ┌───────────────────────┐            │
                      │     RateAllocator     │◀───────────┤ rate_menu() + overhead_bpw()
                      │ Unified Joint KKT+√rc │            │
                      └───────────┬───────────┘            │
                                  │ AllocationPlan         │
                                  ▼                        │
                  ┌─────────────────────────────────┐      │
                  │    HessianAndTransformEngine    │◀─────┤ transform_constraints()
                  │ GPU SwiGLU Perm -> H_mid_pool   │      │ prepare_layer() / prep_ldlq_batch()
                  │ Output-Fisher -> EB-MoE -> β    │─────▶│ encode_matrix_batch() / sim_serving()
                  └───────────────┬─────────────────┘      │
                                  │ QuantizedLayerArtifact │
                                  ▼                        │
                      ┌───────────────────────┐            │
                      │   VerificationGates   │◀───────────┘ unpack_matrix_oracle()
                      │  G0 -> G1 -> G2 -> G3 │              export_layer() + exporter.py
                      │  -> [P2: G4 KLD]      │
                      └───────────┬───────────┘
                                  ▼
             Standalone HF Safetensors + receipt.json + SHA256SUMS.txt
```

---

### 3.1 Generalized `QuantBlock` & `QuantProtocol` (Zero BVT/SwiGLU Leakage)

```python
# src/quantkit/core/blocks.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Optional
import torch

LinearRole = Literal["gate", "up", "gate_up", "down", "q", "k", "v", "o", "generic"]
BlockKind = Literal["swiglu_moe", "dense_mlp", "attention"]


@dataclass
class LinearSpec:
    """Protocol-agnostic linear weight tensor belonging to a QuantBlock."""
    name: str                               # canonical local name, e.g. "w13", "w2", "q_proj"
    weight: torch.Tensor                    # [E, N, K] for MoE or [N, K] for dense (CPU BF16/FP32)
    role: LinearRole
    tp_split_axis: Optional[int]            # None (replicated), 0 (row/output parallel), 1 (col/input parallel)
    hf_source_keys: tuple[str, ...] = ()    # base keys replaced by this linear


@dataclass
class QuantBlock:
    """Generalized layer payload returned by ModelAdapter.load_layer_block()."""
    layer_idx: int
    kind: BlockKind
    linears: dict[str, LinearSpec]          # SwiGLUMoE: {"gate", "up", "down"} or {"gate_up", "down"}; DenseMLP / Attention likewise
    num_experts: int = 1                    # >1 for MoE, 1 for dense
    activation: str = "silu"                # "silu" | "gelu" | "relu" | "situ" | "none"
    swiglu_limit: Optional[float] = None
    extra: Mapping[str, Any] = field(default_factory=dict)
```

```python
# src/quantkit/protocols/base.py
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence, runtime_checkable
import torch
from quantkit.core.blocks import QuantBlock


@dataclass(frozen=True)
class RatePoint:
    """One discrete rate option offered by a quantization protocol."""
    rate_id: int
    label: str                              # e.g. "R300", "MXFP4", "NVFP4", "FP8_E4M3"
    code_bpw: float                         # payload bits/weight excluding scale/metadata overhead
    n01_mse: float                          # empirical N(0,1) normalized MSE for KKT water-filling
    group: str = "primary"                  # e.g. "primary" | "vernier" (optional slot-capped tier)
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TransformConstraints:
    """Protocol-declared geometric and algebraic contract read by HessianAndTransformEngine."""
    n_multiple: int                         # e.g. 32 (BVT), 16 (NVFP4), 1 (FP8)
    k_multiple: int                         # e.g. 128 (BVT H128), 64 (BVT H128+H64), 32 (MXFP4), 16 (NVFP4)
    allowed_free_perm_block_sizes: tuple[int, ...]  # (128,) for pure H128; (128, 64) for hybrid H128+H64; (32,) MXFP4; () FP8
    supports_hessian_ldlq: bool             # True for BVT/GPTQ; False for RTN FP8/MXFP4
    supports_row_fisher_weights: bool       # True for BVT (h_per_row=1)
    supports_scalar_beta_fold: bool         # True for BVT/NVFP4/FP8; False for block-only UE8M0 MXFP4 w/o tensor scale
    requires_tp_sharding: bool              # True for BVT native TP shards; False for TP-agnostic HF/compressed-tensors
    scale_group_size: Optional[int]         # None (per-row), 32 (MXFP4), 16 (NVFP4), 128 (FP8 block128)
    allows_bilinear_gauge: bool             # Still gated by ModelSpec (swiglu_limit / non-swiglu)!
    requires_activation_transform: Optional[str] = None  # "fwht128_k32perm" | "fwht_hybrid_h128_h64_k32perm" | None
    native_serving_act_dtype: str = "bf16"  # "mxfp8_bs32" | "fp8" | "nvfp4" | "bf16"


@dataclass(frozen=True)
class RuntimeCompatibility:
    engines: tuple[str, ...]
    min_compute_capability: tuple[int, int]
    hf_quant_method: str                    # config.json["quantization_config"]["quant_method"]


@dataclass
class EncodedMatrix:
    rate_id: int
    shape: tuple[int, int]                  # (N, K)
    tensors: dict[str, torch.Tensor]        # serialized codes/scales (CPU or pinned)
    w_hat: torch.Tensor                     # [N, K] float32 model-space dequant (on device)
    w_hat_transform: torch.Tensor           # [N, K] float32 pre-inverse-transform dequant (for Gate-0 0.0e+00)
    metadata: dict[str, Any]
    diagnostics: dict[str, float] = field(default_factory=dict)


@dataclass
class QuantizedLayerArtifact:
    layer_idx: int
    tp_size: int
    shard_paths: list[Path]
    meta_paths: list[Path]
    metrics: dict[str, float]
    encode_hash: str


@runtime_checkable
class QuantProtocol(Protocol):
    name: str
    abi_version: str

    def parse_options(self, raw_opts: Mapping[str, Any]) -> Mapping[str, Any]: ...
    def abi_fingerprint(self, options: Mapping[str, Any]) -> str: ...
    def rate_menu(self, options: Mapping[str, Any]) -> Sequence[RatePoint]: ...
    def overhead_bpw(self, rate_id: int, rows: int, cols: int, options: Mapping[str, Any]) -> float:
        """Exact scale/metadata bpw overhead for a serialized matrix of actual stored shape (rows, cols)."""
        ...
    def transform_constraints(self, options: Mapping[str, Any]) -> TransformConstraints: ...
    def runtime_compatibility(self, options: Mapping[str, Any]) -> RuntimeCompatibility: ...
    def lut_digests(self, options: Mapping[str, Any]) -> Mapping[str, str]: ...

    def create_context(self, device: torch.device, cache_dir: Path, options: Mapping[str, Any]) -> Any: ...

    def prepare_layer(
        self,
        layer_idx: int,
        layer_rate_plan: Mapping[str, Sequence[int]],
        options: Mapping[str, Any],
    ) -> Any:
        """Protocol-owned per-layer context (e.g. BVT resolves hash_msb_d2 vs pair_msb_swap & LUT plane)."""
        ...

    def prepare_hessian_batch(self, ctx: Any, h_list: Sequence[torch.Tensor]) -> list[Any]: ...

    def encode_matrix_batch(
        self,
        ctx: Any,
        w_list: Sequence[torch.Tensor],
        rate_id: int,
        prepped_hessians: Optional[Sequence[Any]],
        row_weights: Optional[Sequence[torch.Tensor]] = None,
        *,
        layer_ctx: Any = None,
        options: Mapping[str, Any],
    ) -> list[EncodedMatrix]: ...

    def unpack_matrix_oracle(
        self, ctx: Any, encoded: EncodedMatrix, *, layer_ctx: Any = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """MANDATORY Gate-0 oracle returning (w_hat_transform, w_hat_model) strictly from serialized tensors.
        w_hat_transform must match encoded.w_hat_transform to 0.0e+00; w_hat_model within < 1e-6."""
        ...

    def apply_scalar_beta_fold(self, encoded: EncodedMatrix, beta: float) -> EncodedMatrix:
        """Fold beta into quantized scale tensor (respecting hardware rounding e.g. FP16) and recompute
        both w_hat_transform and w_hat so post-beta Gate-0 remains 0.0e+00."""
        ...

    def simulate_serving_linear(
        self, ctx: Any, x: torch.Tensor, encoded: EncodedMatrix, *, act_dtype: str, options: Mapping[str, Any]
    ) -> torch.Tensor:
        """Serving-exact linear forward for beta_fold (e.g. BVT applies FWHT128 BEFORE MXFP8 bs=32
        quantization to match FLARE PrepA hardware order!)."""
        ...

    def validate_layer_diagnostics(self, metrics: Mapping[str, float], options: Mapping[str, Any]) -> None:
        """Protocol-specific Gate-2 checks (e.g. BVT direct_closed_frac >= 0.90 under mode_halo=1)."""
        ...

    def export_layer(
        self,
        layer_idx: int,
        block: QuantBlock,
        encoded_by_linear: Mapping[str, Sequence[EncodedMatrix]],
        tp_size: int,
        out_dir: Path,
        *,
        layer_ctx: Any,
        model_spec: Any,
        encode_hash: str,
        options: Mapping[str, Any],
    ) -> QuantizedLayerArtifact: ...

    def validate_shard_abi(self, shard_path: Path, meta_path: Path, options: Mapping[str, Any]) -> None: ...
    def quantization_config_dict(self, layer_artifacts: Sequence[QuantizedLayerArtifact], alloc_summary: Mapping[str, Any], options: Mapping[str, Any]) -> dict[str, Any]: ...
```

#### Concrete Mapping Across Four Protocols

| Dimension | `BVTProtocol` (`bvt` / `bvt-v41`) | `MXFP4Protocol` (`mxfp4`, P2) | `NVFP4Protocol` (`nvfp4`, P2) | `FP8Protocol` (`fp8`, P2) |
|---|---|---|---|---|
| **Code & ABI** | Wraps `bvt/turbo_codec.py` + `bvt4_l16_turbo_prod.cu`; bundled LUTs in `src/bvt/luts/` | OCP MXFP4 (E2M1 + UE8M0/32) | Blackwell NVFP4 (E2M1 + E4M3/16 + FP32 global) | E4M3FN (`128×128` block or per-channel) |
| **`rate_menu()`** | 6 primary (`0..7`, `1.5..4.0`) + 2 Vernier (`12=4.5`, `8=5.0`, `group="vernier"`); default `profile=flagship` (`L=16`, `mode_halo=1`, `scale_iters=1`) | 1 point (`code_bpw=4.0`) | 1 point (`code_bpw=4.0`) | 1 point (`code_bpw=8.0`) |
| **`overhead_bpw(r, N, K)`** | `16.0 / K` (actual TP-shard `K`, e.g. `16/6144` for W13, `16/512` for W2 at TP=4!) | `8.0 / 32 = 0.25` | `8.0 / 16 + 32 / (N*K)` | `32.0 / (128*128)` or `32.0 / K` |
| **`transform_constraints()`** | **P1:** `fwht128_k32perm`, `k_mult=128`, `free_perm=(128,)`; **P1.5:** `fwht_hybrid_h128_h64_k32perm`, `k_mult=64`, `free_perm=(128, 64)`; `ldlq=True`, `row_fisher=True`, `beta_fold=True`, `tp_shard=True`, `native_act="mxfp8_bs32"` | `k_mult=32`, `free_perm=(32,)`, `ldlq=False`, `row_fisher=False`, `beta_fold=False`, `tp_shard=False`, `scale_group=32` | `k_mult=16`, `free_perm=(16,)`, `ldlq=False`, `row_fisher=False`, `beta_fold=True`, `tp_shard=False`, `scale_group=16` | `k_mult=128\|1`, `free_perm=()`, `ldlq=False`, `row_fisher=False`, `beta_fold=True`, `tp_shard=False`, `scale_group=128\|None` |
| **`prepare_layer()`** | Resolves `pair_msb_swap` if any expert has `rate in (8,12)` else `hash_msb_d2`, selects matching verified LUT | No-op (`None`) | No-op (`None`) | No-op (`None`) |
| **`simulate_serving_linear()`** | `q_mxfp8_bs32(fwht128(x)) @ w_hat_h^T` (exact FLARE `PrepA` order!) | `q_mxfp8_bs32(x) @ w_hat^T` | `q_nvfp4(x) @ w_hat^T` | `q_fp8(x) @ w_hat^T` |
| **`unpack_matrix_oracle()`** | Unpacks `(N32, K64)` superblocks -> `uint32` circular window -> LUT + `row_scale_fp16` -> `(w_hat_h, inv_fwht(w_hat_h))` | Nibbles -> E2M1 × UE8M0 | Nibbles -> E2M1 × E4M3 × FP32 | E4M3FN × `scale_inv` |
| **`export_layer()`** | Writes TP-sharded `layer_XX_rY.{safetensors,json}` with full v4 ABI metadata | Writes TP-agnostic `compressed-tensors` / HF shards | Writes TP-agnostic HF/NVFP4 shards | Writes TP-agnostic HF/FP8 shards |

---

### 3.2 `ModelAdapter` (Architecture & Subprocess-Isolated Capture)

```python
# src/quantkit/adapters/base.py
@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    model_type: str
    architectures: tuple[str, ...]
    num_layers: int
    quant_layers: tuple[int, ...]           # MoE or target dense layers
    loop_layers: tuple[int, ...] = ()
    mtp_layers: tuple[int, ...] = ()
    h_dim: int = 0
    i_full: int = 0
    tp_size: int = 1
    i_local: int = 0
    num_experts: int = 0
    top_k: int = 0
    hidden_act: str = "silu"                # normalized: "silu" | "gelu" | "relu" | "situ"
    swiglu_limit: Optional[float] = None
    base_weight_format: str = "bf16"        # "bf16" | "mxfp8_bs32" | "fp8_block128"
    bos_token_id: Optional[int] = None
    eos_token_ids: tuple[int, ...] = ()
    pad_token_id: Optional[int] = None
    has_chat_template: bool = False
    chat_family: str = "generic"            # "glm" | "deepseek" | "qwen" | "harmony" | "generic"
    routed_expert_regex: str = r"(?:^|\.)experts\.\d+\."
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BatchParityReport:
    tested_batch_seqs: int
    effective_batch_seqs: int
    max_rel_l2: float
    min_routing_exact_match: float
    variable_len_pad_probe_passed: bool
    fell_back_to_b1: bool
    per_layer_rel_l2: dict[int, float]
    per_layer_routing_match: dict[int, float]


class ModelAdapter(ABC):
    name: str
    version: str

    @classmethod
    @abstractmethod
    def matches(cls, config_dict: Mapping[str, Any]) -> bool: ...

    @abstractmethod
    def inspect_model(self, model_dir: Path, tp_size: int, *, trust_remote_code: bool = False) -> ModelSpec: ...

    @abstractmethod
    def select_capture_strategy(
        self, spec: ModelSpec, gpus: Sequence[int], avail_nvme_gb: float, avail_ram_gb: float
    ) -> CaptureStrategy: ...

    @abstractmethod
    def verify_batch_parity(
        self,
        model_dir: Path,
        spec: ModelSpec,
        sample_input_ids: torch.Tensor,         # [N_probe, T], N_probe >= 4
        sample_real_lens: torch.Tensor,         # includes variable-length padded rows [T, T//2, T//4, 3*T//4]!
        batch_seqs: int,
        gpus: Sequence[int],                    # supports single-GPU streaming AND TP-sharded multi-GPU!
        *,
        rel_l2_tol: float = 5e-3,               # per-layer incremental BF16 tolerance
        routing_match_tol: float = 0.99,
        strict: bool = False,
    ) -> BatchParityReport:
        """MANDATORY startup per-layer incremental B>1 vs B=1 causal & pad-masking parity gate.
        Runs inside the capture subprocess (never initializes CUDA in the coordinator parent).
        Feeds identical B=1 hidden inputs into each probed layer (early dense, first MoE,
        loop entry/exit + loop gates, MTP) under `batch_seqs` vs `B=1` on variable-length
        padded sequences. Fails closed under strict=True, else auto-falls back to B=1."""
        ...

    @abstractmethod
    def capture_route_counts(...) -> dict[int, list[int]]: ...

    @abstractmethod
    def stream_layer_banks(...) -> Iterator[LayerBank]: ...

    @abstractmethod
    def load_layer_block(self, model_dir: Path, spec: ModelSpec, layer_idx: int, device: torch.device) -> QuantBlock: ...

    @abstractmethod
    def is_replaced_weight_key(self, key: str, encoded_layers: set[int], spec: ModelSpec) -> bool: ...
```

#### Adapter Rollout (Clean Phase Gating)

- **Phase 1:**
  1. **`HFMoEAdapter`:** Generic `transformers` MoE/dense adapter via PyTorch forward hooks (both unfused `experts.{e}.{gate,up,down}_proj` and fused `experts.gate_up_proj` / `down_proj`, base `MXFP8`/`FP8` GPU dequant, `TP_SHARDED_HOOKS` or `ROLLING_WAVE`).
  2. **`GlmLoopAdapter`:** Thin override for `GLM-5.4` 754B (`Prelude L0..25`, `Loop C0/C1 L26..53` with `loop_region_gate_1_0`/`1_1` + `Bank-A` KV + `reld` on `L53`, `Coda L54..77`, `MTP L78` **explicitly passing `valid_mask_cpu`**).
- **Phase 1.5 (Gated on Silicon-Verified `H128+H64` Parity in `turbo_codec.py`):**
  3. **`DS41Adapter`:** Thin override for `DeepSeek-V4.1` (`Engram` + `DSA` indexer preserved untouched, `swiglu_limit=10.0`, `I_local=576 -> block_size=64` using `fwht_hybrid_h128_h64_k32perm`).

---

### 3.3 `CalibPacker` (CPU Subprocess + `eidocal_v12`)

- **Isolation:** Always executes in a dedicated CPU child process (AND `os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")` is moved inside `if __name__ == "__main__":` in `src/eidocal_v12/*.py`).
- **Recipe & Tokenization Contract:**
  1. Loads `--mix` YAML/JSON (or built-in `src/eidocal_v12/recipes/*.yaml`). Overrides `raw_recipe["seq_len"] = seq_len`, `raw_recipe["seed"] = seed`, and passes `cli_tokens = str(target_seqs * seq_len)` (plus a `1.15×` buffer for truncation/packing slack) directly into **`eidocal_v12.eidocal_mix.run_mix()`** over the Parquet `pool/*.parquet` split.
  2. **Fail-Closed Zero-Eval-Overlap:** Reads every eval Parquet split in `--calib` (`eval_dev_384/*.parquet`, `eval_confirm_1152/*.parquet`, `eval_diagnostics/*.parquet`, plus any `eval.jsonl`) and asserts empty intersection on **both** `row_id` AND content digest (`r["sha256"]` in Parquet pantry / `row_sha256` in sidecars).
  3. **Model-Family Chat Rendering (`ChatTemplateEffortAdapter`):** A dedicated `ChatTemplateEffortAdapter` inside `quantkit/calib/packer.py` maps `(spec.chat_family, target_effort)` to model-specific `tokenizer.apply_chat_template(...)` kwargs (e.g., `GLM`: `reasoning_effort`, `clear_thinking=False`; `Qwen`/`DeepSeek`: `enable_thinking`; tool argument JSON normalization) while loading the tokenizer with `trust_remote_code=cfg.trust_remote_code`. (`eidocal_v12.thinking_adapter` is used strictly for its real role: BOS/EOS checks via `verify_clean_start_stop_tokens()` and token-ID span isolation via `isolate_thinking_and_answer_spans()`.)
  4. **Packing into `[N, T]`:** Packs `raw_text` rows by `pack_bin_id` and packs `chat`/`multiturn` rows respecting `seq_len`, emitting `input_ids: int64[N, T]`, `real_token_lengths: int64[N]`, optional `assistant_mask: bool[N, T]`, and `.receipt.json` + `pack_sha256`.
  5. **OPD Sidecar Join (`--sidecar-dir`):** Joins on `(row_id, row_sha256)` against pantry `(row_id, sha256)`, verifies `trace_manifest.json` digests, and preserves verbatim `input_ids` without re-tokenization.

---

### 3.4 `HessianAndTransformEngine` (100% GPU-Vectorized)

1. **Bilinear `D^+` Safety Guard (Fail-Closed):** Refuses `bilinear_d_plus=True` (`ValueError`) whenever `block.swiglu_limit is not None` OR `block.activation != "silu"` OR `not constraints.allows_bilinear_gauge`.
2. **Activation Dispatch Helper:** Supports exact forward + exact derivative on GPU for `silu` (`SwiGLU`, with optional `swiglu_limit` where `g = z_g.clamp(max=L)`, `u = z_u.clamp(-L, L)`, `gate_active = (z_g < L)`), `gelu` (`GeGLU`), `relu` (`ReGLU`), and `situ`.
3. **Layer-Pooled Input Hessian (`H_pool_in`):** Chunked GPU accumulation over pad-masked `bank.x_cpu`, applying optional `pass_reld_weights` (e.g. `GlmLoop L53`).
4. **Pre-Pass Output-Fisher & Within-TP Free SwiGLU Perm (BEFORE `H_mid_pool`!):**
   - Computes GPU-vectorized `imp_gate`, `imp_up`, `imp_mid` from `z_g, z_u` and `||W_down[:, j]||_2^2` (cold fallback `n_e == 0`: `imp_mid = ||W_down[:, j]||_2^2`, uniform row weights `1.0`).
   - Selects largest `block_size` in `constraints.allowed_free_perm_block_sizes` dividing `I_local` (`128` in Phase 1; `128|64` in Phase 1.5). Sorts `imp_mid` descending within each TP rank (`torch.argsort(..., stable=True)`) and builds boustrophedon (`snake=True`) index tensor matching `swiglu_perm_fisher.py` bit-for-bit.
   - Permutes `(W_gate, W_up, W_down)` and `(imp_gate, imp_up)` in-place **before** `H_mid` accumulation so all experts share canonical rank alignment prior to `H_mid_pool`.
   - Runs **Gate 1** algebraic identity check immediately (including on cold experts using a 64-token layer-pooled `X_probe`).
   - Computes median-normalized Fisher row weights (`power=0.5`, clamped `[0.30, 3.50]`) for `W13` (`h_per_row=1`, supported on both single-plane and Vernier `rate_id in (8, 12)`!).
5. **Pass 1 (`W13` / Primary Linears):** Groups experts by `(rate_id, shape)` -> `EB-MoE` (`n0_w1=512, eta=0.0`) + `eff_rank` adaptive ridge -> `protocol.prepare_hessian_batch()` (batched FP32-first w/ **per-index** FP64 fallback) -> `protocol.encode_matrix_batch(..., row_weights=fisher_batch, layer_ctx=layer_ctx)` -> accumulates uncoupled quantized `H_mid_all[e, r]` & `H_mid_pool[r]`.
6. **Pass 2 (`W2` / Secondary Linears + Serving-Exact `beta_fold`):**
   - Groups `(e, r)` `W2` slices by `rate_id` -> `EB-MoE` (`n0_w2=256`) + `eff_rank` ridge -> `prepare_hessian_batch()` -> `encode_matrix_batch()`.
   - When `cfg.beta_fold and constraints.supports_scalar_beta_fold`:
     - Computes `Y_ref` in FP32 using exact `block.activation` + `block.swiglu_limit`.
     - Computes `Y_hat` via **`protocol.simulate_serving_linear(ctx, x, enc, act_dtype=eff_act_dtype)`** on both `W13` and `W2` (guaranteeing BVT applies `FWHT128` **before** `MXFP8 bs=32` quantization, matching FLARE `PrepA`!), with exact `block.activation` + `swiglu_limit` in between.
     - Computes `beta_e = clip(<Y_ref, Y_hat> / ||Y_hat||_2^2, [0.95, 1.05])`, tracks `clipped_beta_frac`, and folds into `W2` via `protocol.apply_scalar_beta_fold()` (updating both quantized FP16 scales AND `w_hat_transform`/`w_hat`).

---

### 3.5 `RateAllocator` (Unified Joint Global KKT)

One unified solver (`quantkit/core/allocator.py::solve_joint_kkt_allocation`) handles every protocol and every depth profile:

- **Inputs:** `protocol.rate_menu()`, `protocol.overhead_bpw(rate_id, rows, cols, options)` evaluated on **actual stored TP-shard shapes** (`W13: (2*I_local, H_dim)` -> `16/H_dim`; `W2: (H_dim, I_local)` -> `16/I_local`, fixing the `4×` undercount!), `DepthProfileResult` (`layer_weights` or per-layer `layer_kl_curves`), `route_counts`, `target_bpw`, and `AllocatorPolicy` (`route_exp=0.50`, `c_min=0.0`, `min_rate_bpw=2.0`, `w2_mult`, optional `min_rate_loop_bpw`, `max_vernier_frac`, `allow_w1_vernier_layers`, `mtp_policy`).
- **Single-Rate Degenerate Path:** If `len(rate_menu) == 1`, assigns that single rate everywhere and reports exact `code_bpw + overhead_bpw`.
- **Multi-Rate Joint Global KKT:**
  1. Deducts exact TP-shard scale overhead from `target_bpw` per role (`W13` vs `W2`).
  2. Builds the lower convex hull of `(code_bpw, distortion)` for each `(layer, role)` — using `layer_kl_curves[l]` directly when provided (`EmpiricalDirectRDProfile`) or `layer_weights[l] * n01_mse[r]` otherwise.
  3. Applies pure `√rc` (`route_exp=0.50`, `c_min=0.0`, `0% R150` floor) and separate `w2_mult` (`0.80`) into one priority queue over all `(role, layer, expert)` marginal gains `(-Δdistortion / Δbits)`, respecting `group="vernier"` caps and `mtp_policy`.
- **Pluggable `DepthSensitivityProfile`s:**
  - **Phase 1:** `WarpedInvertedHannProfile` (`warped_hann`, default when `--sensitivity` is omitted), `LoadedSensitivityJsonProfile` (`loaded_json` and `backward_fisher` [requires `--sensitivity`], supports `loop_c0`/`loop_c1` `reld` and Backward-Fisher JSON), `UniformProfile` (`uniform`).
  - **Phase 2:** `EmpiricalDirectRDProfile` (`direct_rd`, live 5-pt routed-expert probe), `EmpiricalJacksonWienerProfile` (`jackson_wiener`, live 2-half probe).

---

### 3.6 `VerificationGates` (Fail-Closed Gates 0–4)

| Gate | Trigger | Exact Invariant & Threshold |
|---|---|---|
| **Gate 0: Bit-Exact Unpack Oracle** | Startup self-test (all rates, inhomogeneous `row_scale` `[0.01..2.50]`) + 2 experts/layer **both pre- and post-`beta_fold`** | `max_abs(w_hat_h_oracle - enc.w_hat_transform) == 0.0` (**`0.0e+00`** bit-exact in transform/dequant domain!) AND `rel_l2(w_hat_model_oracle, enc.w_hat) < 1e-6` (model space after inverse FWHT). |
| **Gate 1: SwiGLU Perm Algebraic Identity** | Pre-encode per layer (first 2 active experts + 1 cold expert using 64-token layer-pooled `X_probe`) | `||F_perm(X) - F_orig(X)||_2 / ||F_orig(X)||_2 < 1e-5` (under exact `activation` + `swiglu_limit`), bijection `sorted(perm) == range(I_local)`, and `I_local % block_size == 0`. |
| **Gate 2: Per-Layer Quality & Diagnostics** | Post-encode per layer, **before** unlinking rolling banks | (a) Rate-weighted NSE envelope: `mean_w1_nse <= mean_e(n01_mse[r1_e]) * 1.6` and `mean_w2_nse <= mean_e(n01_mse[r2_e]) * 1.6` (plus `> 0`, finite `HNSE`).<br>(b) Non-tautological `beta_fold` health: `clipped_beta_frac < 0.25` (fraction hitting `[0.95, 1.05]` clip bounds) and finite `beta_std`.<br>(c) Zero `NaN`/`Inf` in all tensors.<br>(d) `protocol.validate_layer_diagnostics(metrics, options)` (for BVT `mode_halo=1`: `direct_closed_frac >= 0.90`). |
| **Gate 3: ABI SHA, `RATE_SBITS`, & Zero-Shadowed-Keys Export** | Post-export on `--out` (`quantkit/core/exporter.py`) | (a) `protocol.validate_shard_abi()` passes on every shard (exact `tile_layout`, `sign_xor_mode != "pair_msb"`, exact `rate_s_bits`, canonical LUT SHA-256s, zero E4M3 `0x7F` NaNs).<br>(b) Zero shadowed keys: no key in `model.safetensors.index.json` satisfies `adapter.is_replaced_weight_key(k, encoded_layers, spec)`.<br>(c) `byte_ledger` matches exact shard headers; bijection between `weight_map` files and on-disk `.safetensors`; all frozen v4 ABI fields present in `config.json` & `bvt_manifest.json`. |
| **Gate 4: `EidoCal v1.2.1` KLD & Receipt (P2 Eval; P1 Receipt)** | `quantkit quant` writes `receipt.json` + `SHA256SUMS.txt` (P1); `quantkit eval` appends KLD & `monotone_tail_guard` (P2) | **Extends existing `spec/receipt.schema.json`** (`bvt.receipt.v1` compatible superset adding optional `protocol`, `quantkit`, `batch_parity` objects and unified-memory GB10 `null` NVML fields per `BVT4-003`). Gate 4 adds `protocol_hash`, span-exact FP64 KLD, No-MTP check, and `monotone_tail_guard`. |

---

## 4. Multi-GPU Execution, Subprocess Isolation & Exact Memory Math

### 4.1 Strict OS Subprocess Boundary (Zero CUDA in Coordinator)

The coordinator process (`quantkit quant`) **never initializes CUDA**. Every GPU phase runs in an isolated OS child process so VRAM, caching allocators, and NCCL communicators are reclaimed by the kernel at process exit:

1. **Child 1 (`CalibPacker`, CPU-only):** `CUDA_VISIBLE_DEVICES=""` -> writes `calib_pack.pt` + `.receipt.json` -> exits.
2. **Child 2 (`Parity + RouteCounts` capture):** `torchrun` (for `TP_SHARDED_HOOKS`) or single-GPU streaming child -> runs mandatory `verify_batch_parity()` -> writes `route_counts.json` -> exits (100% VRAM freed).
3. **Coordinator (CPU):** Runs `RateAllocator` -> writes `allocation_plan.json` -> spawns rolling-wave pipeline:
   - **Capture Child** streams layer banks via `tmp_banks_dir` (signaling via atomic `.ready` marker files) while **`mp.spawn` Encode Worker Pool** (1 process per GPU) encodes completed waves, runs Gates 0–2, writes atomic shards, and unlinks temp banks.
4. **Coordinator (CPU):** Runs `quantkit/core/exporter.py` -> Gate 3 -> writes `receipt.json` + `SHA256SUMS.txt`.

### 4.2 Exact Resource Math: 754B `GLM-5.4` (`GlmLoop`) on 4× 96 GB Blackwell (`RTX PRO 6000`)

- **Calibration Pack:** `N_seq = 256, T = 2048` -> `N_active <= 524,288` tokens -> **`6.47 GB` / layer bank** (`X` BF16 `6.442 GB` + `route_ids/weights` `0.025 GB`).
- **NVMe Peak (`<= 185 GB` Hard Guarantee):**
  - *Why naive wave=4 merged files exceed 185 GB:* Writing 4 merged `12.94 GB` C0+C1 files for `L26..L29` while `L30..L53` C0 banks sit on disk peaks at `24 × 6.47 + 4 × 12.94 = 207.0 GB` (`~213.6 GB` with headers/temp files).
  - **QuantKit Strict `<= 185 GB` Strategy (Online C0+C1 Split Read, Zero Merged File on Disk):** During Loop Cycle 1 (`L26..L53`), `GlmLoopAdapter` does **not** write a duplicate `12.94 GB` merged file. Instead, Cycle 1 streams `C1` directly into a bounded 1-layer staging file (or shared-memory `/dev/shm` buffer) and passes `(layer_XX_c0.pt, layer_XX_c1)` directly to the worker, which concatenates in Host RAM during encode and unlinks `layer_XX_c0.pt` immediately after Gate 2! For `L26..L29` (the first wave while 28 C0 files exist), holding the 4 active `C1` banks in Host RAM (`4 × 6.47 = 25.9 GB`) or running `wave=1` for `L26` keeps peak NVMe strictly at **`28 × 6.47 = 181.2 GB <= 185 GB`**, draining monotonically to `0 GB` by `L53`.
- **Host RAM Peak (Exact Accounting + Streaming `beta_fold` Optimization):**
  - *Unoptimized naive parallel 4-worker layout:* `H_cpu` (`6.5 GB`) + `Bank-A` KV (`~20 GB`) + 4 workers × (`raw_weights` `19.3 GB` + `wg_h_bank/wu_h_bank` `19.3 GB` + `bank X` `12.9 GB`) = **`~211–220 GB` Host RAM** (fits comfortably on 491 GB hosts, but risky on 128–256 GB nodes).
  - *QuantKit Streaming `beta_fold` Mode (auto-enabled when `avail_ram_gb < 256` or `--low-ram`):* Eliminates `wg_h_bank` & `wu_h_bank` (`-19.3 GB/worker = -77.2 GB`!) by unpacking `W1_hat` per expert on GPU directly from the already-compressed `tp_w1_codes` (`~2.5 GB` total!) during Pass 2 `beta_fold`, and streams `raw_weights` per expert batch -> cuts peak Host RAM to **`<= 78 GB`** (`~115 GB` during Loop C1 with RAM-staged `C1` banks).
- **Per-GPU VRAM Peak (Exact Accounting for Batched `B=8` `W13`, `B=32` `W2`):**
  - Batched Cholesky workspace (`H_b`, `Hr_b`, `L_b`, `cholesky_inverse(L_b)`, `U_b` at `B=8`, `[8, 6144, 6144]` FP32): `5 × 1.21 = 6.04 GB`.
  - Batched weights & quantization buffers (`W_h`, `W_work`, `Q_unit`, `Q_scaled`, `h_batch`, `v_all_g` at `B=8`, `[8, 4096, 6144]` FP32): `~4.8 GB`.
  - `H_mid_all` `[256, 4, 512, 512]` FP32 (`1.07 GB`) + `H_pool_in` (`0.15 GB`) + `bp_scratch` (`0.20 GB`) + GPU bit-packer (`0.50 GB`) + PyTorch allocator fragmentation (`~3–4 GB`).
  - **Total VRAM / GPU: `~16–19 GB`** (`< 20%` of 96 GB; `runner.py` queries `torch.cuda.mem_get_info()` and auto-reduces `B` to `4` on 48 GB GPUs).
- **Wall-Clock Budget (`GLM-5.4` 754B on 4× SM120):** Calib pack (`~2 min`) + parity gate (`~1.5 min`) + Phase 1a route counts (`~16 min`) + pipelined capture + 4-GPU batched TURBO encode (`~45–55 min` at `scale_iters=1..2` with FP32-first `prep_ldlq_batch` + GPU bit-packer) + Gate-3 export & SHA-256 (`~6 min`) = **`~70–85 min` (`< 2h` guarantee)**.

### 4.3 Auto-JIT CUDA Kernel Caching & Zero-Sync-Stall Enforcement

- **`quantkit/core/jit_cache.py`:** Reuses `src/trellis_residual/_cuda_jit.py` (`find_nvcc`, `find_cccl_includes`, `find_host_cxx`) with `fcntl.flock` + atomic `os.replace()` under `~/.cache/quantkit/kernels/<protocol>/<sm_arch>/<name>_<sha24>.so` (`QUANTKIT_CACHE_DIR` override), querying `torch.cuda.get_device_capability()` and `multi_processor_count` dynamically.
- **Runtime Sync-Stall Verification (Replacing Brittle AST Lint):** `tests/test_quantkit_no_sync_stalls.py` executes a 1-GPU batched encode (`E=16` experts) while instrumenting `torch.cuda.synchronize` and tensor `.item()`/`.cpu()` calls via a lightweight wrapper, asserting total GPU->CPU syncs are strictly `O(num_batches)` (independent of `E` and `n_blk`).

---

## 5. Packaging, Repository Layout & Phased Migration Plan

### 5.1 Repository Layout & `pyproject.toml`

```text
src/
├── bvt/                            # Consolidated BVT v4 / v4.1 / v4.2 codec, causal sensitivity & bundled LUTs
│   ├── luts/                       # Bundled canonical .npy LUTs (P1_8K_D2, P1_4K_D4, P2_4K_D4)
│   ├── cuda/bvt4_l16_turbo_prod.cu
│   ├── causal_sensitivity.py       # 1-pass Weight-Space Backward-Fisher (rademacher_sqrt_p) & block KL
│   ├── turbo_codec.py              # + per-index FP64 fallback, + row_w_list on Vernier, + importlib.resources LUTs
│   ├── lut_dyadic.py               # + fixed 64-char FROZEN_V4_P1_8K_D2_SHA256
│   ├── swiglu_perm_fisher.py
│   ├── eb_moe_gauge.py
│   └── jackson_allocator.py
├── eidocal_v12/                    # EidoCal-PTQ v1.2.2 (CUDA_VISIBLE_DEVICES="" inside __main__)
└── quantkit/
    ├── __init__.py
    ├── cli.py                      # quantkit {bpw-survey, quant, pack, doctor, protocols, adapters, [P2: eval]}
    ├── config.py                   # Job schema, CLI/YAML merge, RunFingerprint
    ├── registry.py                 # P1: simple dict registry; P2: + importlib.metadata entry_points
    ├── core/
    │   ├── blocks.py               # QuantBlock & LinearSpec (SwiGLUMoE / DenseMLP / Attention)
    │   ├── pipeline.py             # Subprocess-isolated orchestrator + atomic stage resume
    │   ├── transform_engine.py     # GPU SwiGLU Perm, Output-Fisher, EB-MoE, protocol-delegated beta_fold
    │   ├── allocator.py            # Unified Joint Global KKT + TP-exact overhead_bpw + DepthSensitivityProfiles
    │   ├── gates.py                # Fail-closed VerificationGates 0, 1, 2, 3 [, P2: 4]
    │   ├── exporter.py             # Canonical HF exporter w/ is_replaced_key + byte_ledger (zero "pair_msb")
    │   ├── jit_cache.py            # flock-safe ~/.cache/quantkit/ reusing trellis_residual/_cuda_jit.py
    │   ├── runner.py               # Subprocess capture + mp.spawn worker pool + auto-batching
    │   └── receipt.py              # Extends spec/receipt.schema.json + NVML/GB10 telemetry + SHA256SUMS
    ├── calib/
    │   └── packer.py               # CPU-isolated CalibPacker + ChatTemplateEffortAdapter
    ├── eval/                       # Phase 2: kld_runner.py (HTTP scoring + No-MTP Prometheus + Gate 4)
    ├── adapters/
    │   ├── base.py                 # ModelAdapter ABC + ModelSpec + incremental B>1 vs B=1 parity gate
    │   ├── hf_moe.py               # P1: Generic HF MoE/dense adapter
    │   ├── glm_loop.py             # P1: GLM-5.4 GlmLoop (C0/C1 + MTP valid_mask_cpu)
    │   └── ds41.py                 # P1.5: DS-4.1 Engram+DSA (gated on hybrid H128+H64 parity)
    └── protocols/
        ├── base.py                 # QuantProtocol Protocol + RatePoint + TransformConstraints
        ├── bvt.py                  # P1: BVTProtocol (bvt / bvt-v41, flagship/fast presets)
        ├── mxfp4.py                # P2: OCP MXFP4
        ├── nvfp4.py                # P2: Blackwell NVFP4
        └── fp8.py                  # P2: FP8 E4M3FN
```

**`pyproject.toml` Packaging Contract:**
- Core dependencies: `numpy>=1.24`, `safetensors>=0.4`, `torch>=2.4`, `pyyaml>=6.0`, `jsonschema>=4.18`.
- Optional extras:
  - `hf`: `transformers>=4.46`, `huggingface_hub>=0.25`, `tokenizers>=0.20`, `jinja2>=3.1`
  - `calib`: `pyarrow>=15.0`, `datasets>=2.20`
  - `eval`: `httpx>=0.27`, `prometheus-client>=0.20`
  - `dev`: `pytest>=7.0`
- `[tool.setuptools.packages.find]`: `include = ["bvt*", "quantkit*", "eidocal_v12*", "trellis_residual*", "flare_bvt_v3_moe*", "flare_bvt_v32_moe*"]`.
- `[tool.setuptools.package-data]`: `bvt = ["cuda/*.cu", "luts/*.npy"]`, `eidocal_v12 = ["recipes/*.yaml"]`, `trellis_residual = ["cuda/*.cu", "cuda/*.cuh"]`.
- `[project.scripts]`: `quantkit = "quantkit.cli:main"`.

### 5.2 Unit & Silicon Verification Test Matrix

| Test Suite | Target | What It Proves |
|---|---|---|
| `tests/test_quantkit_core_agnostic.py` | CPU | Runs a synthetic `MockToyProtocol` + `DenseMLPBlock` & `SwiGLUMoEBlock` through `RateAllocator` -> `HessianAndTransformEngine` -> Gates 0–3 -> `exporter.py`, proving zero BVT/SwiGLU leakage in core. |
| `tests/test_quantkit_resume_hash.py` | CPU | Mutates `model_digest`, `chat_template`, `effort`, `lut_sha256`, `cuda_arch`, `--mix`, `--target-bpw`, and verifies fail-closed rejection; mutates `effective_batch_seqs` and verifies **no** spurious bust; verifies dirty `--work-dir` rejection without `--resume`/`--force-clean`. |
| `tests/test_quantkit_allocator.py` | CPU | Verifies exact TP-shard `overhead_bpw()` (`16/I_local` for `W2`), `0% R150`, `c_min=0`, `√rc`, single-rate bypass, and `warped_hann` / `loaded_json` parity. |
| `tests/test_quantkit_gpu_transforms.py` | 1× GPU | Asserts GPU Output-Fisher & Free SwiGLU Perm match `swiglu_perm_fisher.py` (`< 1e-6`), Gate-1 `< 1e-5` (incl. cold experts w/ `X_probe`), `simulate_serving_linear` `FWHT128 -> MXFP8 bs=32` order, `silu`/`gelu`/`relu`/`situ` dispatch, and bilinear `D^+` refusal under `swiglu_limit`/`situ`. |
| `tests/test_quantkit_parity_gate.py` | 1× GPU | Injects a `B>1` pad-bleed bug (`rel_l2 > 5e-3`) on variable-length sequences and verifies automatic `B=1` fallback and `--strict-batch-parity` abort. |
| `tests/test_quantkit_gate0_bvt.py` | 1× SM120/121 | Exercises `BVTProtocol` (bundled LUTs + `jit_cache.py` + `bvt4_l16_turbo_prod.cu` + Vernier w/ `row_w_list`) across all 8 rates + inhomogeneous `row_scale` `[0.01..2.50]` -> asserts Gate-0 `0.0e+00` (`w_hat_transform`, pre- & post-`beta_fold`) and `< 1e-6` (`w_hat_model`). |
| `tests/test_quantkit_export_gate3.py` | CPU | Injects shadowed base expert keys, orphaned `weight_scale_inv`, legacy `"pair_msb"`, `RATE_SBITS_FAST` downgrade, and missing v4 ABI fields -> asserts Gate 3 rejects every defect fail-closed. |
| `tests/test_quantkit_no_sync_stalls.py` | 1× GPU | Runtime sync counter instrumenting batched encode (`E=16`), proving GPU->CPU syncs scale `O(num_batches)` independent of `E` and `n_blk`. |
| **Silicon E2E Acceptance (P1)** | 4× SM120 | (1) `Qwen4-35B-A3B` via `HFMoEAdapter` + `BVTProtocol` (`2.50 bpw`): matches/beats locked v4.1 KLD (`OOD-15 <= 0.1076`, `dev384 <= 0.1687`).<br>(2) `GLM-5.4` 754B via `GlmLoopAdapter` (`3.30 bpw`): NVMe `<= 185 GB`, wall-clock `< 2h`, Gates 0–3 `100% PASS`, FLARE `TP=4` load & KLD verified. |

### 5.3 Trimmed Phased Build Plan

- **Phase 1 — Lean Production Core + `BVTProtocol` + `HFMoEAdapter` & `GlmLoopAdapter`:**
  1. Upstream prerequisite fixes: bundle `src/bvt/luts/*.npy`, fix `lut_dyadic.py:24` 64-char SHA, add per-index FP64 fallback to `prep_ldlq_batch()`, add `row_w_list` to `encode_coupled_vernier_n32k64()`, move `CUDA_VISIBLE_DEVICES=""` inside `__main__` in `eidocal_v12`.
  2. Core workbench: `blocks.py`, `config.py` (`RunFingerprint`), simple dict `registry.py`, `jit_cache.py` (reusing `_cuda_jit.py`), `exporter.py` (with `pack_hf_bvt_checkpoint.py` delegating), `receipt.py` (extending `spec/receipt.schema.json`), `cli.py` (`quant`, `pack`, `doctor`, `protocols`, `adapters`).
  3. `CalibPacker` (CPU subprocess + `run_mix()` + `ChatTemplateEffortAdapter` + zero-eval-overlap) + `HessianAndTransformEngine` + unified `RateAllocator` (`warped_hann` / `loaded_json` / `uniform`) + Gates 0–3.
  4. `BVTProtocol` (pure `H128`, `profile=flagship|fast`, `simulate_serving_linear`, Gate-0 oracle) + `HFMoEAdapter` + `GlmLoopAdapter` (subprocess isolation + incremental `B>1` parity gate + MTP `valid_mask_cpu`) + full CPU/SM120 test matrix.
- **Phase 1.5 — Hybrid `H128+H64` & `DS41Adapter`:**
  1. Implement and silicon-verify `fwht_hybrid_h128_h64_k32perm` (`fwht64` + `K32_PERM_64`) in `src/bvt/turbo_codec.py` with Gate-0 `0.0e+00` and FLARE kernel parity.
  2. Ship `DS41Adapter` (`Engram` + `DSA`, `swiglu_limit=10.0`, `I_local=576 -> block_size=64`).
- **Phase 2 — Multi-Protocol Generalization, Unified Eval & Ecosystem:**
  1. Ship `MXFP4Protocol`, `NVFP4Protocol`, `FP8Protocol`, and `BVTInt8Protocol`.
  2. Ship `quantkit eval` (`kld_runner.py` HTTP scoring + No-MTP Prometheus + Gate 4 `monotone_tail_guard`), live `direct_rd` / `jackson_wiener` probes, `importlib.metadata` plugin entry points, and Stage-2 QAD bridge.
