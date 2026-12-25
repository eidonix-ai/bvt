#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""1-command BVT v3.3 PAIR8K quickstart: O(S) WAVA encode/pack/unpack across all 5 rates (CPU or Blackwell GPU)."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trellis_residual.bvt_v33_pair8k import (
    PAIR8K_MENU,
    PAIR8K_RATE_SPECS,
    decode_tile_words_ref_np,
    encode_bvt33_pair8k_matrix,
    unpack_pair8k_sb_to_k32_np,
)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    N, K = 32, 128
    W = (torch.randn((N, K), dtype=torch.float32) * 0.04).to(device)

    print(f"BVT v3.3 PAIR8K Quickstart | device={device} | shape=({N}, {K})")
    print(
        f"{'Rate ID':>7} | {'Name':<9} | {'BPW':>5} | {'Rel MSE':>10} | "
        f"{'SQNR (dB)':>9} | {'Tile MaxDiff':>12} | {'SB MaxDiff':>10} | {'Time (ms)':>9}"
    )
    print("-" * 88)

    for rate_id in PAIR8K_MENU:
        spec = PAIR8K_RATE_SPECS[rate_id]
        t0 = time.perf_counter()
        res = encode_bvt33_pair8k_matrix(W, rate_id=rate_id, scale_iters=2)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        W_hat = res["W_hat"].cpu().float()
        rel_mse = float(((W.cpu() - W_hat).square().sum() / W.cpu().square().sum()).item())
        sqnr_db = -10.0 * math.log10(max(rel_mse, 1e-12))

        q_dec = decode_tile_words_ref_np(res["tile_words_u32"], rate_id).reshape(N, K)
        q_ref = res["Q_e4m3"].cpu().numpy()
        tile_diff = float(np.max(np.abs(q_dec - q_ref)))
        assert tile_diff == 0.0, f"Tile unpack mismatch at rate {rate_id}: {tile_diff}"

        w_k32 = unpack_pair8k_sb_to_k32_np(
            res["codes_sb"], rate_id, N, K, row_scale_fp16=res["row_scale_fp16"]
        )
        sb_diff = float(np.max(np.abs(w_k32 - res["W_k32_ref"].cpu().numpy())))
        assert sb_diff == 0.0, f"Super-block unpack mismatch at rate {rate_id}: {sb_diff}"

        print(
            f"{rate_id:>7} | {spec.name:<9} | {spec.bpw:>5.2f} | "
            f"{rel_mse:>10.6f} | {sqnr_db:>9.2f} | {tile_diff:>12.2e} | {sb_diff:>10.2e} | {dt_ms:>9.1f}"
        )

    print("\nALL 5 BVT v3.3 PAIR8K RATES PASSED BIT-EXACT O(S) WAVA ENCODE/PACK/UNPACK CHECK.")


if __name__ == "__main__":
    main()
