# BVT Sparse-MoE PTQ Calibration & QC Guide

This guide defines the standard **Phase 1 → Pre-Encode QC → Encode** workflow for static post-training quantization (PTQ) of sparse Mixture-of-Experts (MoE) models with **BVT**, combining our empirical findings from `EidoCal-PTQ` (`eidonix/eidocal-ptq`) with fail-closed pre-encode quality gates in `trellis_residual.calibration_qc`.

---

## 1. Standard `Phase 1 → QC → Encode` Contract

Every BVT static-PTQ run follows three stages:

### Stage A — Phase-1 Activation Capture (emit `layer_sensitivity.json`)
Collect activations in parallel from the unquantized teacher (never sequentially from quantized layers) and attach `LayerSensitivityRecorder` so `layer_sensitivity.json` is written alongside `route_counts_cache.json` at zero extra GPU cost:

```python
from trellis_residual.calibration_qc import LayerSensitivityRecorder

recorder = LayerSensitivityRecorder()
for li, moe_block in moe_layers.items():
    recorder.attach_module(li, moe_block, output_is_delta=True)

for batch in calib_loader:
    recorder.reset_forward_pass_counters()  # tracks repeated passes on looped models
    model(**batch)

recorder.remove_hooks()
recorder.save(
    calib_dir / "layer_sensitivity.json",
    model_name="DeepSeek-V4.1-Flash-1214",
    calib_tokens=total_real_tokens,
)
```

- **Why residual sensitivity works automatically:** Recording $\operatorname{rms}(\Delta h_{\text{MoE}}) / \operatorname{rms}(h_{\text{in}})$ summed across every forward pass naturally captures both layer magnitude differences and multi-pass looped/recurrent MoE blocks without hardcoded multipliers.
- **Optional direct KL probe:** If you also run a fast ~16-doc $d\mathrm{KL} / d\mathrm{MSE}_l$ sensitivity sweep (which captures final-logit coupling on early/coda layers), write it to the exact same schema via `write_kl_probe_sensitivity(calib_dir / "layer_sensitivity.json", dkl_map)`.

### Stage B — Pre-Encode Allocation & QC Gate (`allocation_qc.json`)
`scripts/encode_bvt.py` enforces the contract automatically before launching GPUs:

1. **Auto-discovers `<calib_dir>/layer_sensitivity.json`** (or accepts `--layer-sensitivity <path>` for JSON/CSV).
2. **Fail-closed guard:** Refuses to run silently with flat per-layer weights unless `--allow-flat-layer-weights` is passed explicitly.
3. **Normalizes per-expert routing counts within each layer** before multiplying by `layer_sensitivity[L]` so raw routing counts never double-skew layers.
4. **Runs two pre-encode QC checks and writes `out_dir/allocation_qc.json`:**
   - **Routing-balance audit (`audit_routing_health`):** Checks `p99/p10 <= 22×`, `Gini <= 0.42`, and `0`-hit / `<100`-hit experts. If skew exceeds `25×`, stop and fix the calibration pack before burning GPU-hours encoding.
   - **Sensitivity-to-bitrate alignment (`build_allocation_qc`):** Computes Spearman and Pearson `r(sens, assigned_bpw)` and flags any above-median-sensitivity layer sitting more than `0.15 bpw` below target.

### Stage C — Multi-GPU Uncoupled `H_mid` Encoding
Quantize $W_1$ under $H_{\text{in}} = X_0^\top X_0 + \lambda_1 I$, compute quantized intermediates $A_q = \operatorname{act}(\hat{W}_1 X_0)$, and quantize original pre-trained $W_2$ **uncoupled** (`--no-coupled --no-joint-gain --no-per-expert-beta`) under the quantized post-activation Hessian $H_{\text{mid}} = A_q^\top A_q + \lambda_{\text{eff}} I$ with `eff_rank`-adaptive damping. When combining token-weighted KL-LDLQ with adaptive Hessian damping, pass the Effective Sample Size ($\mathrm{ESS} = (\sum w_i)^2 / \sum w_i^2$) rather than raw token count so rarely routed experts are not under-damped.

---

## 2. Calibration Dataset Construction (`eidonix/eidocal-ptq` v1.1.0)

`eidonix/eidocal-ptq` **v1.1.0** is **100% ShareAlike-free** (`0` `CC-BY-SA` rows across all `7,680` calibration and evaluation rows — strictly restricted to `Public-Domain`, `CC0-1.0`, `MIT`, `Apache-2.0`, `Apache-2.0 WITH LLVM-exception`, `BSD-3-Clause`, and `CC-BY-4.0`) so downstream MIT/Apache-2.0 quant and QAD releases carry zero copyleft taint.

Sample **~1.0M active tokens** (`~435–450` sequences at `max_seq_len = 4096`) stratified across **3 interaction styles** and **8 domains**:

| Recipe (`eidonix/eidocal-ptq`) | Style Split (Active Tokens) | Domain Split (Active Tokens) | When to Use |
| :--- | :--- | :--- | :--- |
| **`mix_E_tok_uniform_55_20_25`** | `55%` raw / `20%` assistant / `25%` agentic | Uniform **`12.5%` × 8** domains | **Default general-purpose baseline.** Balanced across raw code/prose, chat, math, legal, and long context. |
| **`mix_F_tok_steered_ds41_55_20_25`** | `55%` raw / `20%` assistant / `25%` agentic | **`20%` code**, `13%` tech_docs, `13%` prose, `12%` tools, `11%` science, `11%` chat, **`10%` math**, **`10%` legal** | **Code / technical-heavy steering.** Lowest MoE routing skew measured on 384-expert DS41 (`p99/p10 = 19.34×`, `Gini = 0.4105`). |

```bash
python sample_recipe.py \
  --recipe recipes/mix_E_tok_uniform_55_20_25.json \
  --target-tokens 1048576 \
  --max-seq-len 4096 \
  --pack-raw-text \
  --tokenizer <target-model-tokenizer>
```

### Empirical Data-Mixing & Steering Laws
1. **Always budget by active tokens — never by row count.** Equal-row sampling starves short-document domains (collapsing `raw_text/code` to `~2.4%`, spiking MoE routing skew from `19.4×` to `31.4×`, and degrading code/OOD KLD by `+50–70%`).
2. **Pack `raw_text`; keep `assistant` and `agentic_reasoning` unpacked.** Packing same-domain raw documents up to `4096` maximizes expert coverage; leaving chat/agentic rows unpacked preserves exact chat-template prefixes and thinking/tool boundaries.
3. **Style saturation is ~7× slower for raw text.** Across a 7-arm style sweep ($E(w) = \text{floor} + A / (1 + k w)$), `assistant` half-saturates at `4.0%`, `agentic_reasoning` at `4.6%`, and `raw_text` at `31.4%`. Keep `raw_text` at **`50–60%`**.
4. **Domain steering slope (`-2.58%` KLD per `+1 pp` token share, $r = -0.850$):** `legal` and `math` saturate near `~10%`, while `code` and `tech_docs` hit a starvation cliff below `~6–8%` raw share. To steer toward a specialty (coding, legal, reasoning), boost that domain to `18–22%`, trim fast-saturating domains to `~10%`, and never drop any core domain below `~8–10%` or total `raw_text` below `~50%`.

---

## 3. Five Sparse-MoE PTQ Guardrails

1. **Audit routing health & layer sensitivity before encoding** (`p99/p10 <= 22×`, `Gini <= 0.42`, `layer_sensitivity.json` present).
2. **Parallel clean teacher activations** — prevents multi-layer router drift (`-20.9%` KLD on Qwen4-35B-A3B).
3. **Uncoupled `H_mid` on original `W2`** — avoids least-squares subspace overfitting on OOD code/prose (`-10.7%` OOD KLD on DS41).
4. **Per-layer normalized allocation + activation-aware `W1/W2` weighting** — prevents `W1` starvation (`+1,003` `W1` matrices rescued on DS41) and protects `W1` on squared activations (`ReLU²`, `--w2-importance-mult 0.35`, `-14.4%` control KLD on NemoChonk-Flash-422B).
5. **Evaluate on both multi-domain held-out splits and independent OOD raw-text/code suites** — never tune on only one benchmark.
