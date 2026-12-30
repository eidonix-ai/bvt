# SPDX-License-Identifier: Apache-2.0
"""Bit-exact parity tests for `bvt_v41.turbo_codec.pack_vsteps_to_n32k64_u8_gpu` vs CPU NumPy reference."""
from __future__ import annotations

import numpy as np
import torch

from bvt_v41.turbo_codec import (
    DEFAULT_TURBO_CU_PATH,
    RATE_IDS,
    RATE_KSTEP,
    RATE_SBITS_FLAGSHIP,
    pack_vsteps_to_n32k64_u8,
    pack_vsteps_to_n32k64_u8_gpu,
)


def test_turbo_gpu_packer_bit_exact_all_rates_and_odd_k32() -> None:
    assert DEFAULT_TURBO_CU_PATH.is_file(), f"Missing {DEFAULT_TURBO_CU_PATH}"
    rng = np.random.default_rng(20261230)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for n_k32 in (4, 5):  # test both even and odd n_k32 zero-padding
        for rid in RATE_IDS:
            ks = RATE_KSTEP[rid]
            sb = RATE_SBITS_FLAGSHIP[rid]
            v_np = rng.integers(0, 1 << ks, size=(2, 3, n_k32, 8, 64), dtype=np.uint8)
            ref0 = pack_vsteps_to_n32k64_u8(v_np[0], rid, sb)
            ref1 = pack_vsteps_to_n32k64_u8(v_np[1], rid, sb)
            got = pack_vsteps_to_n32k64_u8_gpu(torch.from_numpy(v_np).to(dev), rid, sb)
            assert got.shape == (2,) + ref0.shape
            assert np.array_equal(got[0], ref0), f"Mismatch batch 0 for rate_id={rid}, n_k32={n_k32}"
            assert np.array_equal(got[1], ref1), f"Mismatch batch 1 for rate_id={rid}, n_k32={n_k32}"
