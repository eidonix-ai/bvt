# Audit Verification — `ds41_245bpw_runA_flare_tp2_step0ptq` (Step-0 PTQ)

- **Audit Status:** **PASS** (with disclosed `> 0.95` exact Top-512 DSA set-overlap diagnostic and legacy `thinking`-flag HTTP 400 note)
- **Schema Validation:** `spec/receipt.schema.json` (Draft 2020-12) — **0 errors**
- **Artifact Integrity:** All package files checksummed in `SHA256SUMS.txt` (`sha256sum -c` PASS)

## Independent Cross-Checks Performed
1. **Checkpoint & Revision Integrity:** `voipmonitor/DeepSeek-V4.1-Flash-1214-BVT-HYB-E4M3-2.45bpw-Step0-PTQ` pinned at `a3b653400b6bd131d9a4ac80f8ab70dfda530e40`. Staged pre-config-fix revision `3284f1b0731d164388c038fe1127030d03f19cb2` verified 100% SHA-256 byte-identical across all MoE/non-expert weight shards, manifest, and tokenizer files; the bumped revision modifies only `config.json` (`weight_block_size`, `scale_fmt`, `activation_scheme`).
2. **Stack & Disclosed Export Patch:** Executed on `flare 0.8.0` (`NVIDIA/hyperflare-inference@73a95ac8` incl. `#1507` `10f78b83`), `eidonix-ai/flashinfer@9a8ce95d` (`BVT33_COMPILE_VERSION=35`, containing `BVT4-008` `3ee42186` Regime-0 FP32 FMA overflow fix), and `eidonix-ai/flare-recipes@fcb26b4` with the included 5-file [`flare_recipes_bvt_export_fixes.patch`](flare_recipes_bvt_export_fixes.patch).
3. **Zero-Offset Stock Clocks (`raw_nvml_offsets.json`, `raw_telemetry_summary.json`):** `nvml_mem_vf_offset = 0`, `nvml_gpc_vf_offset = 0`, `power_limit_w = 600.0`, `clocks_mem_max_mhz = 14001`, `zero_offset_verified = true` across all `2023` 1 Hz samples (`hw_slowdown_ticks = 0`, `hw_thermal_ticks = 0`).
4. **Server Stability & Functional Gates:** `0` server errors across prefill, 13-cell MTP-7 decode, 128K needle (`PASS`), vision gamut (`12/13`), and `C=30` agentic tool-call/multi-turn stress (`210/210` across all 7 `flare 0.8.0` suites; Case 8 rejected client-side HTTP 400 on deprecated `thinking` flag).
5. **Zero-Speculation Live KLD Proof (`raw_nomtp_proof.json`):** `no_mtp_verified = True` with all `22` Prometheus speculative/draft counter deltas equal to `0.0` and `missing_total = 0`.
6. **Full-Vocab FP64 Self-KL & Alignment Canary (`raw_fullvocab_*.json`):** `teacher_self_kl = 0.00e+00`, `max_cal_13gram_overlap = 0.0`, shift-1 canary KLD `10.63` (OOD-15) and `13.03` (LongCtx-32K).
7. **Privacy & IP Hygiene:** Automated regex audit confirmed zero private hostnames, private filesystem paths, usernames, or LAN/Tailscale IP addresses across all packaged files.
