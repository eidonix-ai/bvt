# SPDX-License-Identifier: Apache-2.0
"""Unit tests for BVT v4.1 easy wins (dyadic INT8 LUTs, stride-perm H128, Jackson-Wiener allocator)."""
from __future__ import annotations

import math
import random

from src.bvt_v41 import (
    DYADIC_MAX_MAG,
    EBMoEPriorConfig,
    apply_swiglu_bilinear_gauge,
    apply_within_tp_swiglu_perm,
    build_dyadic_lut_u16,
    build_within_tp_free_swiglu_perm,
    clamp_frozen_lut_dyadic_int8,
    compute_swiglu_bilinear_scales,
    compute_swiglu_output_fisher,
    compute_wiener_transfer_gain,
    eb_moe_shrink_hessian,
    encode_e4m3fn_unsigned,
    inverse_stride_perm_blocks,
    monotone_tail_guard,
    normalize_fisher_row_weights,
    solve_direct_rd_v41_allocation,
    solve_jackson_kkt_waterfill,
    stride_perm_before_h128,
    verify_dyadic_int8_alignment,
)


def test_dyadic_int8_luts_all_profiles():
    # ABI safeguard: P1_8K_D2 refuses Acklam regeneration by default so frozen 40a28527... is never broken
    try:
        build_dyadic_lut_u16("P1_8K_D2")
        raise AssertionError("Expected ValueError for P1_8K_D2 without allow_non_v4_abi=True")
    except ValueError:
        pass

    for profile, expected_n in (("P1_8K_D2", 4096), ("P1_4K_D4", 2048), ("P1_2K_D4", 1024)):
        lut = build_dyadic_lut_u16(profile, allow_non_v4_abi=(profile == "P1_8K_D2"))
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

    # Single-entry clamp preserves untouched entries verbatim and clamps >=64.0 cleanly
    c64 = encode_e4m3fn_unsigned(64.0, max_mag=448.0)
    c16 = encode_e4m3fn_unsigned(16.0, max_mag=448.0)
    sample = [(c16 | (c16 << 8)), (c64 | (c16 << 8))]
    clamped_lut, n_clamped = clamp_frozen_lut_dyadic_int8(sample)
    assert n_clamped == 1
    assert clamped_lut[0] == sample[0]
    assert verify_dyadic_int8_alignment(clamped_lut).clipped_ge_64 == 0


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


def test_eb_moe_shrink_hessian():
    h_layer = [[2.0, 0.2], [0.2, 4.0]]
    h_exp = [[10.0, 0.0], [0.0, 0.0]]
    # Zero-token cold expert cleanly falls back to full-rank H_layer
    h0 = eb_moe_shrink_hessian(h_exp, h_layer, n_expert_tokens=0, prior_tokens_n0=512.0)
    assert h0 == h_layer
    # Equal weight at n_e == N0
    h512 = eb_moe_shrink_hessian(h_exp, h_layer, n_expert_tokens=512, prior_tokens_n0=512.0)
    assert abs(h512[0][0] - 6.0) < 1e-12 and abs(h512[1][1] - 2.0) < 1e-12
    # Ledoit-Wolf shrinkage preserves trace and shrinks off-diagonals
    h_lw = eb_moe_shrink_hessian(h_exp, h_layer, n_expert_tokens=512, prior_tokens_n0=512.0, ledoit_wolf_eta=0.25)
    assert abs((h_lw[0][0] + h_lw[1][1]) - (h512[0][0] + h512[1][1])) < 1e-12
    assert abs(h_lw[0][1] - 0.75 * h512[0][1]) < 1e-12


def test_swiglu_bilinear_gauge_exact_identity():
    rng = random.Random(123)
    d_in, d_ff, d_out = 6, 8, 5
    w_gate = [[rng.gauss(0.0, 1.0) for _ in range(d_in)] for _ in range(d_ff)]
    # Deliberately skew W_up vs W_down norms by 4x on half the channels
    w_up = [[rng.gauss(0.0, 0.25 if j < 4 else 2.0) for _ in range(d_in)] for j in range(d_ff)]
    w_dn = [[rng.gauss(0.0, 2.0 if j < 4 else 0.25) for j in range(d_ff)] for _ in range(d_out)]
    scales = compute_swiglu_bilinear_scales(w_up, w_dn)
    w_up2, w_dn2 = apply_swiglu_bilinear_gauge(w_up, w_dn, scales)

    def swiglu_forward(x, wg, wu, wd):
        h = []
        for j in range(d_ff):
            g = sum(wg[j][k] * x[k] for k in range(d_in))
            u = sum(wu[j][k] * x[k] for k in range(d_in))
            silu_g = g / (1.0 + math.exp(-g))
            h.append(silu_g * u)
        return [sum(wd[i][j] * h[j] for j in range(d_ff)) for i in range(d_out)]

    x = [rng.gauss(0.0, 1.0) for _ in range(d_in)]
    y1 = swiglu_forward(x, w_gate, w_up, w_dn)
    y2 = swiglu_forward(x, w_gate, w_up2, w_dn2)
    assert all(abs(a - b) < 1e-11 for a, b in zip(y1, y2)), "SwiGLU gauge must be exact identity"
    # Verify dynamic-range equalization improved W_down column spread
    def col_spread(mat):
        norms = [math.sqrt(sum(row[j] ** 2 for row in mat)) for j in range(d_ff)]
        return max(norms) / min(norms)
    assert col_spread(w_dn2) < 0.5 * col_spread(w_dn)

    # Safety guard: capped SwiGLU (DS-4.1 swiglu_limit=10.0) and SiTU must fail closed
    for kwargs in ({"swiglu_limit": 10.0}, {"activation": "situ"}):
        try:
            compute_swiglu_bilinear_scales(w_up, w_dn, **kwargs)
            raise AssertionError(f"Expected ValueError for D^+ gauge with {kwargs}")
        except ValueError:
            pass
        try:
            apply_swiglu_bilinear_gauge(w_up, w_dn, scales, **kwargs)
            raise AssertionError(f"Expected ValueError for apply D^+ with {kwargs}")
        except ValueError:
            pass


def test_within_tp_free_swiglu_perm_and_output_fisher():
    rng = random.Random(2026)
    d_in, d_ff, d_out, m = 8, 576, 6, 12  # d_ff=576 tests hybrid TP=4 DS-4.1 (9 x 64)
    w_gate = [[rng.gauss(0.0, 1.0) for _ in range(d_in)] for _ in range(d_ff)]
    w_up = [[rng.gauss(0.0, 1.0) for _ in range(d_in)] for _ in range(d_ff)]
    # Concentrate heavy energy into first 64 channels to verify cross-block equalization
    w_dn = [
        [rng.gauss(0.0, 5.0 if j < 64 else 0.5) for j in range(d_ff)]
        for _ in range(d_out)
    ]
    xs = [[rng.gauss(0.0, 2.0) for _ in range(d_in)] for _ in range(m)]

    z_g = [[sum(w_gate[j][k] * x[k] for k in range(d_in)) for j in range(d_ff)] for x in xs]
    z_u = [[sum(w_up[j][k] * x[k] for k in range(d_in)) for j in range(d_ff)] for x in xs]
    col_norm_sq = [sum(w_dn[i][j] ** 2 for i in range(d_out)) for j in range(d_ff)]

    fish = compute_swiglu_output_fisher(z_g, z_u, col_norm_sq, swiglu_limit=10.0)
    rw = normalize_fisher_row_weights(fish.imp_gate + fish.imp_up)
    assert len(rw) == 2 * d_ff
    assert min(rw) >= 0.30 - 1e-12 and max(rw) <= 3.50 + 1e-12

    perm = build_within_tp_free_swiglu_perm(fish.imp_mid)  # auto block_size=64 for 576
    assert sorted(perm) == list(range(d_ff))
    wg_p, wu_p, wd_p = apply_within_tp_swiglu_perm(w_gate, w_up, w_dn, perm)

    # Exact bit-accurate algebraic invariance EVEN WITH swiglu_limit=10.0!
    def capped_swiglu(x, wg, wu, wd, limit=10.0):
        h = []
        for j in range(d_ff):
            g = min(sum(wg[j][k] * x[k] for k in range(d_in)), limit)
            u = max(-limit, min(limit, sum(wu[j][k] * x[k] for k in range(d_in))))
            silu_g = g / (1.0 + math.exp(-g)) if g >= 0 else (g * math.exp(g)) / (1.0 + math.exp(g))
            h.append(silu_g * u)
        return [sum(wd[i][j] * h[j] for j in range(d_ff)) for i in range(d_out)]

    y_ref = capped_swiglu(xs[0], w_gate, w_up, w_dn)
    y_perm = capped_swiglu(xs[0], wg_p, wu_p, wd_p)
    assert all(abs(a - b) < 1e-10 for a, b in zip(y_ref, y_perm))

    # Cross-block Fisher energy spread drops dramatically across the 9 x 64 blocks
    raw_blk = [sum(fish.imp_mid[b * 64 : (b + 1) * 64]) for b in range(9)]
    perm_imp = [fish.imp_mid[idx] for idx in perm]
    perm_blk = [sum(perm_imp[b * 64 : (b + 1) * 64]) for b in range(9)]
    assert (max(raw_blk) / min(raw_blk)) > 50.0
    assert (max(perm_blk) / min(perm_blk)) < 1.25

    # Plain (non-snake) RR also reduces spread massively while staying a valid bijection
    perm_rr = build_within_tp_free_swiglu_perm(fish.imp_mid, snake=False)
    assert sorted(perm_rr) == list(range(d_ff))
    rr_imp = [fish.imp_mid[idx] for idx in perm_rr]
    rr_blk = [sum(rr_imp[b * 64 : (b + 1) * 64]) for b in range(9)]
    assert (max(rr_blk) / min(rr_blk)) < 1.60


def test_monotone_tail_guard():
    v_ok = monotone_tail_guard(
        1.0, 0.92,
        {"rust": 1.0, "java": 1.0, "prose": 1.0},
        {"rust": 0.90, "java": 0.91, "prose": 1.01},
        baseline_p999=2.0, candidate_p999=2.05,
        baseline_lmax=10.0, candidate_lmax=10.5,
    )
    assert v_ok.accepted and not v_ok.reasons
    # Rejects candidate that lowers mean MSE yet spikes p99.9 or regresses one domain
    v_bad = monotone_tail_guard(
        1.0, 0.85,
        {"rust": 1.0, "prose": 1.0},
        {"rust": 0.80, "prose": 1.08},
        baseline_p999=2.0, candidate_p999=2.20,
        baseline_lmax=10.0, candidate_lmax=10.0,
    )
    assert not v_bad.accepted and len(v_bad.reasons) == 2


def test_direct_rd_v41_locked_allocator():
    cfg = EBMoEPriorConfig()
    assert cfg.n0_w1 == 512.0 and cfg.n0_w2 == 256.0 and cfg.ledoit_wolf_eta == 0.0

    rate_bpw = [2.0, 2.5, 3.0, 3.5, 4.0]
    rate_mse = [0.07261, 0.03636, 0.01839, 0.00934, 0.00486]
    # 4 layers: L0 flat, L1 steep (3x), L2 steep with a non-convex noisy bump at R300, L3 flat
    layer_kl_curves = [
        [0.010, 0.006, 0.004, 0.0025, 0.0015],
        [0.035, 0.018, 0.009, 0.0045, 0.0022],
        [0.032, 0.016, 0.017, 0.0040, 0.0020],  # non-convex bump at R300 handled by lower convex hull
        [0.012, 0.007, 0.0045, 0.003, 0.002],
    ]
    # Expert route counts including a 0-count unused expert at index 0
    route_counts = [[0.0 if e == 0 else float(1000 / (e + 1)) for e in range(16)] for _ in range(4)]

    res = solve_direct_rd_v41_allocation(
        layer_kl_curves, route_counts, rate_bpw, rate_mse, target_bpw=2.50, route_exp=0.50
    )
    assert res.route_exp == 0.50
    assert abs(res.realized_bpw - 2.50) <= 0.02
    # Zero c_min floor: 0-count expert stays strictly at R200 (index 0) in every layer
    assert all(row[0] == 0 for row in res.rate_indices)
    # Steep layers (L1, L2) strictly get more bits than flat layers (L0, L3)
    assert res.layer_mean_bpw[1] > res.layer_mean_bpw[0] + 0.35
    assert res.layer_mean_bpw[2] > res.layer_mean_bpw[3] + 0.35
    # Predicted layer KL sum strictly beats uniform 2.50 bpw
    assert res.predicted_layer_kl_sum < res.uniform_layer_kl_sum


if __name__ == "__main__":
    for fn in [
        test_dyadic_int8_luts_all_profiles,
        test_stride_perm_before_h128_invertible_and_equalizes_outlier_block,
        test_wiener_gain_preserves_repeatable_pole_and_smooths_jitter,
        test_jackson_kkt_waterfill_zero_floor_beats_uniform,
        test_eb_moe_shrink_hessian,
        test_swiglu_bilinear_gauge_exact_identity,
        test_within_tp_free_swiglu_perm_and_output_fisher,
        test_monotone_tail_guard,
        test_direct_rd_v41_locked_allocator,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")
    print("ALL BVT v4.1 UNIT TESTS PASSED (9/9)")
