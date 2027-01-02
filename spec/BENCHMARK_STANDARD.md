# BVT v4 Benchmark, Dataset & Reporting Standard

**Date:** December 28, 2026  
**Scope:** Shared development and paper-finalization benchmark protocol across all contributors (`eidonix-ai/bvt`, branch `dev/v4`), eliminating measurement confounders before `bvt_v12` assembly and public model-card releases.

---

## 1. Two-Tier Evaluation Protocol

Every experiment must declare whether it is **Tier 1 (Dev / Gate)** or **Tier 2 (Paper-Grade Finalization)**. Never present a Tier 1 shortcut (synthetic `H = I`, Warm-L2, overclocked/throttled clocks, single-expert MSE) inside a Tier 2 paper table.

| Dimension | **Tier 1 — Fast Dev / Gate** (~5–45 min, Go/No-Go) | **Tier 2 — Paper-Grade Finalization** (Required for `bvt_v12` & HF Cards) |
| :--- | :--- | :--- |
| **Calibration Data** | `EidoCal-PTQ v1.1.1+` (`44214fd` BOS-fixed); synthetic `N(0,1)` (`2,097,152` weights, `seed=20261227`) allowed for codebook sweeps | **`EidoCal-PTQ v1.1.1+` (`44214fd`) ONLY.** Never mix `v1.1.0` (BOS bug) and `v1.1.1+` checkpoints inside the same comparison table. |
| **Quality Benchmarks** | • `N(0,1)` SQNR + exact `0.0` bit-roundtrip check<br>• 4 stratified real-Hessian layers (`L00/02/18/36` on `Qwen4`; `L00/10/30` on `DS41`), 80/20 held-out `W1/W2` H-SQNR & `E2E-NSE`<br>• Any Euclidean (`H = I`) probe **must** be explicitly labeled `SYNTHETIC_H_I` | **Independent Third-Party Benchmarks FIRST:**<br>• **Perplexity & KLD (BF16 native teacher, FP64 KL accumulation):** `WikiText-2` (full 288K pos), `OOD-15` (strictly separate `Col A` full-vocab vs `Col B` `KL_lumped` — never mix columns!), `LongCtx-32K` + `8-Layer DSA Top-512 Recall`<br>• **Official Reasoning:** `AIME 24+25` (`60`), `GPQA Diamond` (`198`, `seed=42`), `MATH-500` (`500`) — pin **identical decoding settings per model family** (`temperature`, `top_p`, `max_new_tokens`, `reasoning_effort`, `seed`, logged verbatim in `receipt.json`; e.g., `temp=0.0` on `Muse-Glimmer`, official `T=0.6`/`1.0` where greedy decoding loops), reporting exact `truncations` and `loops`<br>• **Internal Diagnostic (Appendix / Model Card only):** Sealed `eval_confirm_1152` (`missing_tokens=0`, `no_mtp_verified=True`, `CI95` 10K bootstrap) |
| **Silicon & Microbench** | • Interleaved A/B in same process with **`256 MiB` Cold-L2 flush** between every timed iter<br>• Inhomogeneous `row_scale` (`0.02..2.50` / `0.01..0.25`) parity `< 1e-4`<br>• `compute-sanitizer --tool memcheck`: `0` errors<br>• `cuobjdump` / live driver: `0 B LOCAL`, `0 STL/LDL`<br>• `1 Hz` clock & power telemetry logged (disclose any TDP cap or driver offset) | • Verified **zero-offset stock `14,001 MHz / 600 W`** Blackwell GPU (`1 Hz` telemetry attached — `nvml_mem_vf_offset == 0` AND `nvml_gpc_vf_offset == 0` required for `zero_offset_verified: true`; `-lmc 14001` alone is insufficient)<br>• `256 MiB` Cold-L2 flush on every microbench<br>• Live **FLARE serving** (`#787 Coop-BM128` + `#747 ZRA`, `8K/32K/64K/128K` prefill, `C=1` decode; `MTP-0` for KLD, each model's **matched MTP depth** such as `MTP-5` or `MTP-7` matched across compared arms for speed & needles, plus **zero-error tool-call / multi-turn verification**) |
| **Encode & Timing** | Wall-clock `ms/expert` (`scale_iters=2`) + bit-exact `0.0` circular roundtrip | Full-model wall-clock encode time (`s/layer` & total hours), GPU count & SKU, `bvt_manifest.json` (`tile_layout`, `sign_xor_mode`, `rate_s_bits`, Plane-1 & Plane-2 `lut_sha256`) |
| **Verification & Sync** | Lightweight dev gate: sanitized summary/JSON + `SHA256SUMS.txt` when shared on `dev/v4` (`receipt.json` & `AUDIT_VERIFICATION.md` optional to avoid process drag) | **Strict enforcement:** schema-validated `receipt.json` (`spec/receipt.schema.json`) + `REPORT.md` + independent read-only adversarial audit (`AUDIT_VERIFICATION.md`) + `SHA256SUMS.txt` on `dev/v4` |

---

## 2. Hard Anti-Confounder Rules (Fail-Closed)

1. **No Warm-L2 vs. Cold-L2 Mixing:** Every standalone CUDA or CuTeDSL latency benchmark must explicitly flush `>= 256 MiB` GPU L2 before every timed iteration.
2. **No Clock/Power Mixing:** Every silicon and serving table must attach `clocks.max.memory`, active `clocks.mem`, `power.limit`, `power.draw`, and NVML VF offsets (`nvml_mem_vf_offset`, `nvml_gpc_vf_offset`) from `1 Hz` telemetry. Locking clocks with `nvidia-smi -lmc 14001` alone does **not** prove zero offset; `zero_offset_verified: true` requires **`nvml_mem_vf_offset == 0` and `nvml_gpc_vf_offset == 0`**. Runs with a `300 W` TDP cap or non-zero driver memory/GPC offset may be used for Tier 1 interleaved A/B ratios only — **never** as Tier 2 `14 GHz / 600 W` headline throughput.
3. **No KLD, QAD-Stage, or Serving-Topology Mixing:** Always tag KLD metrics with exact schema & vocab scope (`full_vocab_fp64` vs `top128_lumped`, `no_mtp_verified`, `missing_tokens == 0`, exact token count, and 10K bootstrap `CI95`), and explicitly record `qad_stage` (`"ptq_step0"` | `"qad_v22_discrete"` | `"qad_continuous_opd"`), `teacher_engine` (`"same_engine_bf16"` | `"b200_ref"` | `"native_tp4"`), and serving `topology` (`tp`, `dcp`, `mtp_depth`, `concurrency`, `kv_cache_tokens`). Never mix arms with different `qad_stage`, `teacher_engine`, `mtp_depth`, or decoding hyperparameters inside the same comparison column.
4. **Fair Competitor Framing:** When benchmarking independent `1MAD-E4M3` (`0 B` SMEM), always use locked `3.33σ PAL_HB16` + rate-optimal gain (plus `s0` sweep on Vernier) and packed 4-weight `prmt.b32` inside `(4×32)`. When benchmarking `LUT-E4M3`, verify exact `rms_cb` scaling.
5. **Exact Bitrate Ledger:** Report resident `bpw` to 4–6 decimals (`<= target_bpw`), explicitly confirming `sfb = 127` (`0 B` weight microscales) and `FP16` per-row scale overhead.
6. **Public Hygiene (Enforced by `.git/hooks/pre-push`):** Never commit private hostnames, local filesystem paths, private IP addresses, or credentials into `dev/v4`. Use standard GPU SKUs (`RTX PRO 6000 Blackwell Workstation`, `DGX Spark GB10`).

---

## 3. Shared Branch Layout (`eidonix-ai/bvt`, branch `dev/v4`)

All contributors push sanitized logs, scripts, and JSON receipts to **`dev/v4`** so any co-author or automated auditor can `git pull` and verify every table directly:

```text
eidonix-ai/bvt (branch: dev/v4)
├── spec/
│   ├── BENCHMARK_STANDARD.md       # This document
│   ├── NAMING_STANDARD.md          # QTIP-aligned {org}/{model}-BVT-{codec}-{bpw}
│   ├── receipt.schema.json         # Mandatory uniform receipt JSON schema
│   └── BVT_V4_ABI.md               # Frozen v4 ABI & canonical LUT SHA-256s (added at freeze)
├── experiments/
│   ├── silicon_sm120/              # Cold-L2 SM120 proofs (CuTeDSL, standalone, 1MAD/LUT Pareto)
│   └── models/                     # One subfolder per model+bpw (ds41_245, qwen4_250, muse_400, ...)
│       └── <model_run>/
│           ├── receipt.json        # Conforms to spec/receipt.schema.json
│           ├── REPORT.md           # Concise human-readable summary
│           ├── raw_*.json          # Raw benchmark / KLD / cuobjdump JSONs
│           └── SHA256SUMS.txt      # Verified checksums over all files in folder
└── paper/                          # Final bvt_v12.tex assembled strictly from Tier-2 receipts
```

---

## 4. `receipt.json` Contract (Strict on Tier 2, Lightweight on Tier 1)

Every **Tier 2 (`tier2_paper`)** run committed to `dev/v4` **must** pass strict validation against `spec/receipt.schema.json` and include an independent read-only `AUDIT_VERIFICATION.md`. **Tier 1 (`tier1_dev`)** dev gates may keep reporting lightweight (the extra Tier 2 anti-mixing fields below are optional for `tier1_dev` to avoid slowing fast go/no-go loops):
- **`tier`**: `"tier1_dev"` or `"tier2_paper"`
- **`timestamp_utc`** & **`git_commit`**
- **`model`**: `{ "name", "revision", "bpw_resident", "calibration_dataset", "calibration_commit", "qad_stage" ("ptq_step0" | "qad_v22_discrete" | "qad_continuous_opd"), "teacher_engine" ("same_engine_bf16" | "b200_ref" | "native_tp4") }`
- **`codec`**: `{ "token" ("HYB-E4M3" | "1MAD-E4M3" | "LUT-E4M3" | "1MAD-E2M1"), "tile_layout", "sign_xor_mode", "rate_ids", "rate_s_bits", "lut_plane1_sha256", "lut_plane2_sha256" }`
- **`hardware`**: `{ "gpu_sku", "gpu_count", "driver", "cuda", "clocks_mem_max_mhz", "clocks_mem_active_mhz", "nvml_mem_vf_offset", "nvml_gpc_vf_offset", "power_limit_w", "zero_offset_verified" (requires both VF offsets == 0), "cold_l2_flush_mib" }`
- **`safety`**: `{ "memcheck_errors", "max_local_bytes", "max_stl_ldl", "inhomog_row_scale_rel_err" }`
- **`metrics`**: `{ "quality": { ..., "decoding": {...} }, "silicon": {...}, "serving": { "topology": { "tp", "dcp", "mtp_depth", "concurrency", "kv_cache_tokens" }, "tool_call_multiturn_errors": 0, ... }, "encode": {...} }`
- **`artifacts`**: list of raw JSON/log filenames covered by `SHA256SUMS.txt`
