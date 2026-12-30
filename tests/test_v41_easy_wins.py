# SPDX-License-Identifier: Apache-2.0
"""Unit tests for BVT v4.1 easy wins (dyadic INT8 LUTs, stride-perm H128, Jackson-Wiener allocator)."""
from __future__ import annotations

import math
import random

from src.bvt_v41 import (
    DYADIC_MAX_MAG,
    build_dyadic_lut_u16,
    compute_wiener_transfer_gain,
    inverse_stride_perm_blocks,
    solve_jackson_kkt_waterfill,
    stride_perm_before_h128,
    verify_dyadic_int8_alignment,
)


def test_dyadic_int8_luts_all_profiles():
    for profile, expected_n in (("P1_8K_D2", 4096), ("P1_4K_D4", 2048), ("P1_2K_D4", 1024)):
        lut = build_dyadic_lut_u16(profile)
        assert len(lut) == expected_n
        rep = verify_dyadic_int8_alignment(lut, profile)
        assert rep.clipped_ge_64 == 0, f"{profile} had clipped >=64 entries"
        assert rep.max_magnitude <= DYADIC_MAX_MAG
        # Exact 0.5-dyadic alignment in [4.0, 60.0] yields > 46 dB INT8 SQNR
        assert rep.int8_sqnr_db > 46.0, f"{profile} INT8 SQNR too low: {rep.int8_sqnr_db:.2f} dB"
        assert rep.exact_half_grid_power_frac > 0.99
        # D4 profiles enforce canonical octant ordering lo <= hi
        if profile.endswith("_D4"):
            for entry in lut:
                assert (entry & 0x7F) <= ((entry >> 8) & 0x7F)


def test_stride_perm_before_h128_invertible_and_equalizes_outlier_block():
    rng = random.Random(42)
    n_blocks, bs = 12, 128
    # 11 normal blocks (rms ~ 1.0) + 1 outlier block (rms ~ 3.0)
    row = []
    for b in range(n_blocks):
        scale = 3.0 if b == 5 else 1.0
        row.extend(rng.gauss(0.0, scale) for _ in range(bs))

    perm = stride_perm_before_h128(row, block_size=bs)
    restored = inverse_stride_perm_blocks(perm, block_size=bs)
    assert all(abs(a - b) < 1e-12 for a, b in zip(row, restored))

    def block_rms(vec):
        return [
            math.sqrt(sum(v * v for v in vec[b * bs : (b + 1) * bs]) / bs)
            for b in range(n_blocks)
        ]

    raw_rms = block_rms(row)
    perm_rms = block_rms(perm)
    raw_spread = max(raw_rms) / min(raw_rms)
    perm_spread = max(perm_rms) / min(perm_rms)
    assert raw_spread > 2.5
    assert perm_spread < 1.55 and perm_spread < 0.55 * raw_spread, (
        f"Expected strong cross-block RMS equalization, got raw={raw_spread:.2f}, perm={perm_spread:.2f}"
    )
    # Deterministic constant-magnitude check proves exact algebraic equalization (limited only by 128 % 12)
    det_row = [3.0 if b == 5 else 1.0 for b in range(n_blocks) for _ in range(bs)]
    det_perm = stride_perm_before_h128(det_row, block_size=bs)
    det_rms = block_rms(det_perm)
    assert max(det_rms) / min(det_rms) < 1.06


def test_wiener_gain_preserves_repeatable_pole_and_smooths_jitter():
    L = 40
    # True signal: U-shape + sharp architectural pole at L09 (5x)
    true_g = [
        1.5 * math.exp(-i / 6.0) + 1.2 * math.exp(-(L - 1 - i) / 4.0) + 0.35 + (4.5 if i == 9 else 0.0)
        for i in range(L)
    ]
    # Low-noise 2-half probe -> tiny beta, pole preserved
    rng = random.Random(7)
    gA = [g * math.exp(rng.gauss(0.0, 0.05)) for g in true_g]
    gB = [g * math.exp(rng.gauss(0.0, 0.05)) for g in true_g]
    res_clean = compute_wiener_transfer_gain(gA, gB)
    assert res_clean.split_half_r_log > 0.98
    assert res_clean.wiener_beta < 0.05
    # Pole at L09 stays highest
    assert res_clean.gains_opt_norm.index(max(res_clean.gains_opt_norm)) == 9

    # Pure random jitter -> high beta (strong Hann smoothing)
    nA = [math.exp(rng.gauss(0.0, 0.4)) for _ in range(L)]
    nB = [math.exp(rng.gauss(0.0, 0.4)) for _ in range(L)]
    res_noisy = compute_wiener_transfer_gain(nA, nB)
    assert res_noisy.wiener_beta > 0.70


def test_jackson_kkt_waterfill_zero_floor_beats_uniform():
    # Standard HYB-E4M3 N(0,1) MSE ladder for {R200..R400}
    rate_bpw = [2.0, 2.5, 3.0, 3.5, 4.0]
    rate_mse = [0.07261, 0.03636, 0.01839, 0.00934, 0.00486]
    # U-shaped layer gains + sharp Zipfian expert routing (including a 0-energy unused expert!)
    layer_gains = [2.5, 1.8, 0.8, 0.5, 0.6, 1.9]
    expert_energy = [[0.0 if e == 0 else (1.0 / (e + 1) ** 1.2) for e in range(16)] for _ in layer_gains]
    res = solve_jackson_kkt_waterfill(layer_gains, expert_energy, rate_bpw, rate_mse, target_bpw=3.0)
    assert abs(res.realized_bpw - 3.0) <= 0.01
    # Zero c_min floor: 0-energy expert strictly stays at minimum rate (R200)
    assert all(row[0] == 0 for row in res.rate_indices)
    # Early and late layers strictly get higher average bpw than middle valley
    assert res.layer_mean_bpw[0] > res.layer_mean_bpw[3] + 0.4
    assert res.layer_mean_bpw[-1] > res.layer_mean_bpw[3] + 0.3
    # Significant output-referred noise reduction vs uniform 3.0 bpw
    assert res.noise_reduction_pct > 25.0
