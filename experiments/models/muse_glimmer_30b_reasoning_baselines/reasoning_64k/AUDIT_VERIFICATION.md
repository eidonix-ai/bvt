# Audit Verification — Muse-Glimmer-1.5-30B Uniform 64K Baselines

Independently audited directly against raw `.jsonl` predictions (`N=60` AIME 24+25, `N=198` GPQA Diamond, `N=500` MATH-500, `N=758` per arm; `2,274` total baseline items) under locked greedy `max_new_tokens=65536`, `T=0.0`, `reasoning_effort="xhigh"`, `seed_base=20261228`:

| Baseline Arm (`Uniform 64K`) | `bpw` | AIME 24+25 (`60`) | GPQA Diamond (`198`) | MATH-500 (`8ef59a64` / `uniform_v1`) | Pooled `758` (`uniform_v1`) |
|---|---:|---:|---:|---:|---:|
| Native `BF16` | 16.000 | `59/60` (`98.33%`) | `178/198` (`89.90%`) | `478/500` / `497/500` (`99.40%`) | `734/758` (`96.83%`) |
| `HW b12x MXFP8` | 8.250 | `58/60` (`96.67%`) | `177/198` (`89.39%`) | `481/500` / `499/500` (`99.80%`) | `734/758` (`96.83%`) |
| `Meta QAD NVFP4` | 4.500 | `58/60` (`96.67%`) | `174/198` (`87.88%`) | `479/500` / `498/500` (`99.60%`) | `730/758` (`96.31%`) |

All raw-JSONL item counts, truncation flags, and SHA-256 digests verified `100%` consistent; local hostnames and workdir paths sanitized for public archive hygiene.
