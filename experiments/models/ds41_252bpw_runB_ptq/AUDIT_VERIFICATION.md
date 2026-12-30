# Audit Verification — `ds41_252bpw_runB_ptq` (Frozen `dev/v4` `HYB-E4M3` `2.5200 bpw` Operating Point)

- **Scope Note:** Explicitly labeled as a non-ablated `2.5200 bpw` Step-0 PTQ (+ `100`-step QAD v1 control) operating point on frozen `EidoCal-PTQ v1.1.1+` (`44214fd`). Full 1,024-step QAD was intentionally deferred to `BVT v4.1` + `EidoCal v1.2.0` post-Paper-1; Paper 1's full post-QAD DS-4.1 flagship is `ds41_245bpw_runA`.
- **Explicit QAD Disclosure:** `compress_kv_grad: false`.
- **Primitive IEEE-754 FP64 Metrics (129,280 vocab, FP32 `lm_head`, self-KL `0.000000`):**
  - Step-0 PTQ: `ref_1214 8x8K = 0.11076` (`-8.3%` vs Run A Step-0 `0.12083`), `ALL_ASSISTANT = 0.01419` (`-8.1%` vs Run A Step-0 `0.01544`), `ood_val_16x2K = 0.04237`
  - 100-step QAD v1 control: `ref_1214 8x8K = 0.08984`, `ALL_ASSISTANT = 0.01192`, `ood_val_16x2K = 0.03800`
