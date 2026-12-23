#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""1-command BVT v3.1 quickstart: encode/decode roundtrip across all 8 rates (CPU or Blackwell GPU)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trellis_residual.bvt_v3 import (
    BVT3_RATE_SPECS,
    encode_bvt3_matrix,
    unpack_tile_words_to_f32_np,
)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    N, K = 32, 128
    W = (torch.randn((N, K), dtype=torch.float32) * 0.04).to(device)

    print(f"BVT v3.1 Quickstart | device={device} | shape=({N}, {K})")
    print(f"{'Rate ID':>7} | {'Name':<10} | {'BPW':>5} | {'Rel MSE':>10} | {'Unpack MaxDiff':>14} | {'Time (ms)':>9}")
    print("-" * 68)

    for rate_id, spec in sorted(BVT3_RATE_SPECS.items()):
        t0 = time.perf_counter()
        res = encode_bvt3_matrix(W, rate_id=rate_id, scale_iters=2)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        W_hat = res["W_hat"].cpu().float()
        rel_mse = float(((W.cpu() - W_hat).square().sum() / W.cpu().square().sum()).item())

        q_unpacked = unpack_tile_words_to_f32_np(res["tile_words_u32"], rate_id)
        q_ref = res["Q_e2m1"].cpu().numpy()
        max_diff = float(np.max(np.abs(q_unpacked.reshape(q_ref.shape) - q_ref)))
        assert max_diff == 0.0, f"Unpack mismatch at rate {rate_id}: {max_diff}"

        print(
            f"{rate_id:>7} | {spec.name:<10} | {spec.bpw:>5.2f} | "
            f"{rel_mse:>10.6f} | {max_diff:>14.2e} | {dt_ms:>9.1f}"
        )

    print("\nALL 8 BVT v3.1 RATES PASSED BIT-EXACT ENCODE/PACK/UNPACK CHECK.")


if __name__ == "__main__":
    main()
