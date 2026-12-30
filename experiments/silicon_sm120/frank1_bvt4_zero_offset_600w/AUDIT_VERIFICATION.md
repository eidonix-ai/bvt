# Audit Verification — `frank1_bvt4_zero_offset_600w`

- **Date (UTC):** `2026-12-30T18:27:31Z`
- **Host / GPU:** `frank1` GPU `2` — `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (Driver `615.71.10`, CUDA `13.0`)
- **Zero-Offset Proof:** Pure `pynvml` explicitly set `nvml_mem_vf_offset = 0`, `nvml_gpc_vf_offset = 0` and verified `clocks_mem_max_mhz = 14001`, `clocks_mem_active_mhz_median = 13365`, `power_limit_w = 600.0` across `8` 1 Hz samples (`nvml_telemetry.json`).
- **Safety:** `compute-sanitizer --tool memcheck`: `0 errors`; `35/35` inhomogeneous `row_scale` parity PASS (`max_rel = 3.50e-07`); `cuobjdump`: `68/68` standalone kernels `0 B` stack / `0 B` local (`fused_zipf384_moe_ldg128_kernel` transparently disclosed at `40 B` stack / `28` STL+LDL / `0 B` local).
- **Single-Launch Fused 384E Zipf MoE (256 MiB Cold-L2, Zero-Offset 600 W):**
  - `FC1 M=4096`: Single-Plane `8103.4 us` | ColdVern50 `+12.97%` | HotVern50 `+21.58%` (L0-L3 40L `+2.16%`)
  - `FC1 M=8192`: Single-Plane `11769.3 us` | ColdVern50 `+9.42%` | HotVern50 `+27.59%` (L0-L3 40L `+2.76%`)
  - `FC2 M=4096`: Single-Plane `4193.8 us` | ColdVern50 `+11.95%` | HotVern50 `+18.91%`
  - `FC2 M=8192`: Single-Plane `5998.6 us` | ColdVern50 `+9.75%` | HotVern50 `+30.00%`
