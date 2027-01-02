# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for BVT v4.2 upgrades:
  1. Clean consolidated `bvt` top-level package (bundled LUTs, CUDA source, cycle-free imports).
  2. Exact block-perturbation causal logit-KL layer sensitivity & KKT Coda reallocation.
  3. Full 10-rate codec/packer/unpacker bit-exact (`0.0e+00`) roundtrip (`R150..R400` +
     `R450/R500` delta=2 + `R550/R600` delta=3).
  4. `256`-block-aligned universal `within_tp_perm` commuting bit-exactly (`0.0e+00`) with
     online `TP=1->2/4/8` slicing on `I=2048` and `I=4096`.
  5. Per-matrix `w1_sign_xor_mode` / `w2_sign_xor_mode` + optional `w2_lut` (`w2_codebook_lut_u16`)
     manifest export, Gate-3 ABI validation, and 10-rate Vernier allocation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file

import bvt
from bvt import (
    ALL_RATE_CODE_BPW,
    ALL_RATE_IDS,
    ALL_RATE_SB_BYTES,
    BackwardFisherHookManager,
    DEFAULT_R300_CODE_MSE,
    DEFAULT_R300_NOISE_REL,
    RATE_IDS,
    RATE_KSTEP,
    RATE_SBITS_FAST,
    RATE_SBITS_FLAGSHIP,
    SHA256_P1_4K_D4,
    SHA256_P1_8K_D2,
    SHA256_P2_4K_D4,
    SIGN_XOR_D2,
    SIGN_XOR_D4,
    VERNIER_RATE_IDS,
    VERNIER_RATE_SPECS,
    accumulate_output_delta_fisher,
    add_calibrated_relative_noise,
    apply_within_tp_swiglu_perm,
    build_within_tp_free_swiglu_perm,
    compute_backward_fisher_sensitivity,
    compute_block_causal_kl_sensitivity,
    compute_ldlq_coding_gain,
    compute_logit_kl,
    fisher_pseudo_loss,
    load_bvt_v4_luts,
    pack_coupled_vernier_n32k64,
    pack_coupled_vernier_n32k64_gpu,
    pack_vsteps_to_n32k64_u8,
    pack_vsteps_to_n32k64_u8_gpu,
    partition_layer_blocks,
    sample_rademacher_fisher_grad,
    solve_direct_rd_v41_allocation,
    solve_jackson_kkt_waterfill,
    summarize_stage_sensitivity,
    unpack_n32k64_to_w_hat,
)
from bvt.turbo_codec import E4M3_F32, HYB_HADD, HYB_HMUL, K32_PERM_LIST
from quantkit.config import AllocatorPolicy
from quantkit.core.allocator import solve_joint_kkt_allocation
from quantkit.core.gates import GateFailureError, verify_gate0_matrix
from quantkit.core.protocol import get_protocol
from quantkit.core.transforms import build_within_tp_free_swiglu_perm_gpu
from quantkit.core.types import EncodedMatrix, LayerPlan, ModelSpec, QuantBlock


# ---------------------------------------------------------------------------
# 1. Clean Consolidated `bvt` Package & Cycle-Free Imports
# ---------------------------------------------------------------------------

def test_bvt_package_exports_and_cycle_free_import_orders() -> None:
    assert bvt.__version__ == "4.2.0"
    assert bvt.default_luts_dir().is_dir()
    assert bvt.DEFAULT_TURBO_CU_PATH.is_file()
    for sym in bvt.__all__:
        assert hasattr(bvt, sym), f"Missing exported symbol {sym!r} on bvt"

    # Verify zero circular import issues in fresh Python processes across all import orders
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{repo_root / 'src'}"
    for snippet in (
        "import bvt; assert bvt.VERNIER_RATE_IDS == (12, 8, 9, 10)",
        "from bvt.turbo_codec import load_bvt_v4_luts; assert load_bvt_v4_luts()['p1_8k_d2_sha256']",
        "from bvt.causal_sensitivity import compute_block_causal_kl_sensitivity; import bvt",
        "from src.bvt import compute_block_causal_kl_sensitivity, pack_coupled_vernier_n32k64",
    ):
        subprocess.run([sys.executable, "-c", snippet], check=True, env=env)


# ---------------------------------------------------------------------------
# 2. Exact Causal Logit-KL Sensitivity & KKT Coda Reallocation
# ---------------------------------------------------------------------------

def test_causal_sensitivity_primitives_and_scale_invariance() -> None:
    blocks = partition_layer_blocks(list(range(78)), n_blocks=10)
    assert len(blocks) == 10
    flat = [l for blk in blocks for l in blk]
    assert flat == list(range(78))
    assert max(len(b) for b in blocks) - min(len(b) for b in blocks) <= 1

    # Calibrated unit-relative noise injection: empirical std / rms(y) ~= noise_rel (0.133)
    gen = torch.Generator().manual_seed(42)
    y = torch.randn(16, 256, 512, generator=gen) * 3.7
    y_zero = add_calibrated_relative_noise(y, noise_rel=0.0)
    assert torch.equal(y_zero, y)
    y_noisy = add_calibrated_relative_noise(y, noise_rel=DEFAULT_R300_NOISE_REL, generator=gen)
    diff_rms = (y_noisy - y).pow(2).mean(dim=-1).sqrt()
    sig_rms = y.pow(2).mean(dim=-1).sqrt()
    rel_ratio = float((diff_rms / sig_rms).mean().item())
    assert abs(rel_ratio - DEFAULT_R300_NOISE_REL) < 0.005

    # Exact logit-KL with valid_mask ignoring corrupted masked tokens
    logits_ref = torch.randn(2, 8, 64, generator=gen)
    assert compute_logit_kl(logits_ref, logits_ref) == 0.0
    logits_pert = logits_ref.clone()
    logits_pert[:, 4:, :] += 5.0  # masked-out tokens
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[:, :4] = True
    assert compute_logit_kl(logits_ref, logits_pert, valid_mask=mask) == 0.0
    logits_pert[:, :4, :] += 0.25 * torch.randn(2, 4, 64, generator=gen)
    kl_masked = compute_logit_kl(logits_ref, logits_pert, valid_mask=mask)
    assert kl_masked > 0.0

    # Normalization by n_layers_in_block * noise_rel**2 is invariant to noise_rel under quadratic KL
    true_density = [0.25 + 0.15 * b for b in range(10)]
    dkl_r300 = [len(blk) * (0.133 ** 2) * d for blk, d in zip(blocks, true_density)]
    dkl_2x = [len(blk) * (0.266 ** 2) * d for blk, d in zip(blocks, true_density)]
    res1 = compute_block_causal_kl_sensitivity(blocks, block_delta_kls=dkl_r300, noise_rel=0.133)
    res2 = compute_block_causal_kl_sensitivity(blocks, block_delta_kls=dkl_2x, noise_rel=0.266)
    for m1, m2 in zip(res1.blocks, res2.blocks):
        assert abs(m1.raw_sensitivity - m2.raw_sensitivity) < 1e-12
    for l in range(78):
        assert abs(res1.layer_sensitivity[l] - res2.layer_sensitivity[l]) < 1e-12
    assert abs(sum(res1.layer_sensitivity.values()) / 78.0 - 1.0) < 1e-12


def test_causal_sensitivity_forward_hook_and_coda_kkt_reallocation() -> None:
    """Verify forward-callback KL measurement, stage summaries, and KKT Coda reallocation vs broken proxy."""
    n_layers = 78
    stages = {
        "prelude": list(range(0, 18)),
        "loop": list(range(18, 54)),
        "coda": list(range(54, 78)),
    }
    blocks = partition_layer_blocks(list(range(n_layers)), n_blocks=10)

    # Synthetic 78-layer logits generator where perturbing Coda layers produces strong logit KL
    # (~67% of total ΔKL, matching GLM-5.4 causal silicon measurements) while Prelude is mild.
    torch.manual_seed(2026)
    base_logits = torch.randn(4, 16, 128)
    layer_directions = torch.randn(n_layers, 4, 16, 128)
    layer_directions = layer_directions / layer_directions.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()

    def _layer_gain(l: int) -> float:
        if l < 18:
            return 0.45
        if l < 54:
            return 0.72
        return 1.90  # Coda L54..L77 causes ~67% of total ΔKL!

    def _run_forward(pert_layers, noise_rel: float) -> torch.Tensor:
        out = base_logits.clone()
        for l in pert_layers:
            out = out + (noise_rel * _layer_gain(int(l))) * layer_directions[int(l)]
        return out

    res = compute_block_causal_kl_sensitivity(
        blocks,
        run_forward_with_noise=_run_forward,
        noise_rel=DEFAULT_R300_NOISE_REL,
        stage_map=stages,
    )
    assert res.stage_summary is not None
    assert len(res.layer_sensitivity) == n_layers
    assert abs(sum(res.layer_sensitivity.values()) / n_layers - 1.0) < 1e-12

    s_pre = res.stage_summary["prelude"]
    s_loop = res.stage_summary["loop"]
    s_coda = res.stage_summary["coda"]
    assert abs((s_pre.sensitivity_share + s_loop.sensitivity_share + s_coda.sensitivity_share) - 1.0) < 1e-12
    assert s_coda.mean_sensitivity > 3.0 * s_pre.mean_sensitivity
    assert s_coda.sensitivity_share > 0.60, f"Expected Coda share > 0.60, got {s_coda.sensitivity_share:.3f}"

    # Verify standalone summarize_stage_sensitivity matches
    s_direct = summarize_stage_sensitivity(res.layer_sensitivity, stages)
    assert abs(s_direct["coda"].sensitivity_share - s_coda.sensitivity_share) < 1e-12

    # Verify KKT Coda reallocation: broken residual_rel_delta proxy inverts Prelude > Coda,
    # whereas causal_layer_sens (with cascade_amp=0.0 default) decisively prioritizes Coda!
    rate_bpw = [2.0, 2.5, 3.0, 3.5, 4.0]
    rate_mse = [0.06939, 0.03525, 0.01775, 0.00920, 0.00483]
    broken_proxy_curves = [
        [(2.5 if l < 18 else (1.0 if l < 54 else 0.35)) * m for m in rate_mse]
        for l in range(n_layers)
    ]
    route_counts = [[0.0 if e == 0 else float(500.0 / (e + 1)) for e in range(16)] for _ in range(n_layers)]

    alloc_proxy = solve_direct_rd_v41_allocation(
        broken_proxy_curves, route_counts, rate_bpw, rate_mse, target_bpw=3.00
    )
    alloc_causal = solve_direct_rd_v41_allocation(
        None,
        route_counts,
        rate_bpw,
        rate_mse,
        target_bpw=3.00,
        causal_layer_sens=res.layer_sensitivity,
    )
    # Passing proxy curves alongside causal_layer_sens must still use causal_layer_sens authoritatively
    alloc_causal_override = solve_direct_rd_v41_allocation(
        broken_proxy_curves,
        route_counts,
        rate_bpw,
        rate_mse,
        target_bpw=3.00,
        causal_layer_sens=res.layer_sensitivity,
    )
    assert alloc_causal.rate_indices == alloc_causal_override.rate_indices

    pre_proxy = sum(alloc_proxy.layer_mean_bpw[:18]) / 18.0
    coda_proxy = sum(alloc_proxy.layer_mean_bpw[54:]) / 24.0
    pre_causal = sum(alloc_causal.layer_mean_bpw[:18]) / 18.0
    coda_causal = sum(alloc_causal.layer_mean_bpw[54:]) / 24.0

    # Broken proxy starves Coda below Prelude; causal sensitivity flips it decisively to Coda!
    assert coda_proxy < pre_proxy - 0.5
    assert coda_causal > pre_causal + 0.8
    assert coda_causal > coda_proxy + 1.0
    assert abs(sum(alloc_causal.layer_target_bpw) / n_layers - 3.00) < 1e-6
    assert abs(alloc_causal.realized_bpw - 3.00) <= 0.04
    # Zero c_min floor preserved: on every unsaturated layer, 0-token expert stays strictly at minimum rate
    for l_idx, row in enumerate(alloc_causal.rate_indices):
        if alloc_causal.layer_target_bpw[l_idx] < 3.80:
            assert row[0] == 0, f"Layer {l_idx} (target={alloc_causal.layer_target_bpw[l_idx]:.3f}) upgraded 0-token expert"
    # Strictly lower predicted causal KL than uniform 3.0 bpw
    assert alloc_causal.predicted_layer_kl_sum < alloc_causal.uniform_layer_kl_sum

    # Also verify solve_jackson_kkt_waterfill accepts causal_layer_sens cleanly
    jk = solve_jackson_kkt_waterfill(
        None, route_counts, rate_bpw, rate_mse, target_bpw=3.00, causal_layer_sens=res.layer_sensitivity
    )
    assert sum(jk.layer_mean_bpw[54:]) / 24.0 > sum(jk.layer_mean_bpw[:18]) / 18.0 + 0.8
    assert jk.noise_reduction_pct > 25.0


# ---------------------------------------------------------------------------
# 3. Full 10-Rate Dual-Plane Vernier Bit-Exact (`0.0e+00`) CPU Roundtrip
# ---------------------------------------------------------------------------

def _direct_decode_vsteps_ring_f32(
    v_blocks: np.ndarray,
    k_step: int,
    s_bits: int,
    lut_u16: np.ndarray,
    sign_xor_mode: str,
) -> np.ndarray:
    """Independent reference decoder straight from `v_blocks [n_n32, n_k32, 8, 64]` (bypassing packer/unpacker)."""
    n_n32, n_k32, r8, d_pairs = v_blocks.shape
    assert r8 == 8 and d_pairs == 64
    n_rings = n_n32 * n_k32 * 8
    ring_bits = 64 * k_step
    win_len = s_bits + k_step
    v_flat = v_blocks.reshape(n_rings, 64).astype(np.uint64) & np.uint64((1 << k_step) - 1)

    # Build unrotated circular bitstream bits[r, b] directly in bit order
    bits = np.zeros((n_rings, ring_bits), dtype=np.uint8)
    for p in range(64):
        for j in range(k_step):
            bits[:, p * k_step + j] = ((v_flat[:, p] >> np.uint64(j)) & np.uint64(1)).astype(np.uint8)

    q_ring = np.empty((n_rings, 128), dtype=np.float32)
    for p in range(64):
        # win(p) covers [(p*k_step - s_bits) .. (p*k_step + k_step - 1)] mod ring_bits
        start = (p * k_step - s_bits) % ring_bits
        win = np.zeros((n_rings,), dtype=np.uint32)
        for j in range(win_len):
            bit_pos = (start + j) % ring_bits
            win |= bits[:, bit_pos].astype(np.uint32) << np.uint32(j)
        h = (win.astype(np.uint64) * np.uint64(HYB_HMUL) + np.uint64(HYB_HADD)).astype(np.uint32)
        if sign_xor_mode == SIGN_XOR_D2:
            raw_u16 = lut_u16[(h >> np.uint32(18)) & np.uint32(0xFFF)]
            b_lo = (raw_u16 & np.uint16(0xFF)).astype(np.uint8)
            b_hi = ((raw_u16 >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
        else:
            raw_u16 = lut_u16[(h >> np.uint32(18)) & np.uint32(0x7FF)]
            b0 = (raw_u16 & np.uint16(0xFF)).astype(np.uint8)
            b1 = ((raw_u16 >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
            swap = (h & np.uint32(0x20000000)) != 0
            b_lo = np.where(swap, b1, b0)
            b_hi = np.where(swap, b0, b1)
        s0 = ((h >> np.uint32(23)) & np.uint32(0x80)).astype(np.uint8)
        s1 = ((h >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
        q_ring[:, 2 * p] = E4M3_F32[b_lo ^ s0]
        q_ring[:, 2 * p + 1] = E4M3_F32[b_hi ^ s1]

    N = n_n32 * 32
    K = n_k32 * 32
    k32_inv = np.argsort(np.asarray(K32_PERM_LIST, dtype=np.int64))
    return (
        q_ring.reshape(n_n32, n_k32, 8, 4, 4, 8)
        .transpose(0, 4, 2, 1, 3, 5)
        .reshape(N, n_k32, 32)[:, :, k32_inv]
        .reshape(N, K)
        .astype(np.float32)
    )


def test_all_10_rates_pure_cpu_roundtrip_bit_exact() -> None:
    assert ALL_RATE_IDS == (0, 1, 3, 5, 6, 7, 12, 8, 9, 10)
    assert VERNIER_RATE_IDS == (12, 8, 9, 10)
    assert ALL_RATE_SB_BYTES == {
        0: 384, 1: 512, 3: 640, 5: 768, 6: 896, 7: 1024,
        12: 1152, 8: 1280, 9: 1408, 10: 1536,
    }
    assert ALL_RATE_CODE_BPW == {
        0: 1.5, 1: 2.0, 3: 2.5, 5: 3.0, 6: 3.5, 7: 4.0,
        12: 4.5, 8: 5.0, 9: 5.5, 10: 6.0,
    }
    # Verify exact delta & sfb_lo hardware contract for all 4 Vernier rates
    assert (VERNIER_RATE_SPECS[12].delta, VERNIER_RATE_SPECS[12].sfb_lo, VERNIER_RATE_SPECS[12].scale) == (2, 125, 0.25)
    assert (VERNIER_RATE_SPECS[8].delta, VERNIER_RATE_SPECS[8].sfb_lo, VERNIER_RATE_SPECS[8].scale) == (2, 125, 0.25)
    assert (VERNIER_RATE_SPECS[9].delta, VERNIER_RATE_SPECS[9].sfb_lo, VERNIER_RATE_SPECS[9].scale) == (3, 124, 0.125)
    assert (VERNIER_RATE_SPECS[10].delta, VERNIER_RATE_SPECS[10].sfb_lo, VERNIER_RATE_SPECS[10].scale) == (3, 124, 0.125)

    luts = load_bvt_v4_luts()
    proto = get_protocol("bvt")
    opts = proto.parse_options({"profile": "flagship"})
    rng = np.random.default_rng(20270101)

    N, K = 64, 128
    rs_np = np.linspace(0.01, 2.50, N, dtype=np.float32).astype(np.float16)

    for s_bits_map in (RATE_SBITS_FLAGSHIP, RATE_SBITS_FAST):
        # 6 single-plane primary rates {0, 1, 3, 5, 6, 7}
        for rid in RATE_IDS:
            ks = RATE_KSTEP[rid]
            sb = s_bits_map[rid]
            v = rng.integers(0, 1 << ks, size=(N // 32, K // 32, 8, 64), dtype=np.uint8)
            codes_cpu = pack_vsteps_to_n32k64_u8(v, rid, sb)
            codes_gpu = pack_vsteps_to_n32k64_u8_gpu(torch.from_numpy(v[None]), rid, sb)[0]
            assert np.array_equal(codes_cpu, codes_gpu)
            assert codes_cpu.shape == (N // 32, K // 64, ALL_RATE_SB_BYTES[rid])

            for sx, lut_arr in ((SIGN_XOR_D2, luts["p1_8k_d2_u16"]), (SIGN_XOR_D4, luts["p1_4k_d4_u16"])):
                ref_raw = _direct_decode_vsteps_ring_f32(v, ks, sb, lut_arr, sx)
                ref_h = torch.from_numpy(ref_raw) * torch.from_numpy(rs_np).float()[:, None]
                got_h, got_w = unpack_n32k64_to_w_hat(
                    codes_cpu, rs_np, rid, s_bits_map=s_bits_map, sign_xor_mode=sx, luts=luts
                )
                assert float((got_h - ref_h).abs().max().item()) == 0.0, f"Non-zero diff for rate={rid}, sx={sx}"

        # 4 dual-plane coupled Vernier rates {12, 8, 9, 10}
        for v_rid in VERNIER_RATE_IDS:
            spec = VERNIER_RATE_SPECS[v_rid]
            v1 = rng.integers(0, 1 << RATE_KSTEP[spec.r_hi], size=(N // 32, K // 32, 8, 64), dtype=np.uint8)
            v2 = rng.integers(0, 1 << RATE_KSTEP[spec.r_lo], size=(N // 32, K // 32, 8, 64), dtype=np.uint8)
            codes_cpu = pack_coupled_vernier_n32k64(v1, v2, v_rid, s_bits_map=s_bits_map)
            codes_gpu = pack_coupled_vernier_n32k64_gpu(
                torch.from_numpy(v1[None]), torch.from_numpy(v2[None]), v_rid, s_bits_map=s_bits_map
            )[0]
            assert np.array_equal(codes_cpu, codes_gpu)
            assert codes_cpu.shape == (N // 32, K // 64, spec.sb_bytes)

            q1_ref = _direct_decode_vsteps_ring_f32(
                v1, RATE_KSTEP[spec.r_hi], s_bits_map[spec.r_hi], luts["p1_4k_d4_u16"], SIGN_XOR_D4
            )
            q2_ref = _direct_decode_vsteps_ring_f32(
                v2, RATE_KSTEP[spec.r_lo], s_bits_map[spec.r_lo], luts["p2_4k_d4_u16"], SIGN_XOR_D4
            )
            ref_h = torch.from_numpy(q1_ref + np.float32(spec.scale) * q2_ref) * torch.from_numpy(rs_np).float()[:, None]
            got_h, got_w = unpack_n32k64_to_w_hat(
                codes_cpu, rs_np, v_rid, s_bits_map=s_bits_map, sign_xor_mode=SIGN_XOR_D4, luts=luts
            )
            assert float((got_h - ref_h).abs().max().item()) == 0.0, f"Non-zero diff for Vernier rate={v_rid}"

            # Gate-0 oracle + post-beta fold exact 0.0e+00 on Flagship profile
            if s_bits_map is RATE_SBITS_FLAGSHIP:
                enc = EncodedMatrix(
                    rate_id=v_rid,
                    shape=(N, K),
                    tensors={"codes_u8": torch.from_numpy(codes_cpu), "row_scale_fp16": torch.from_numpy(rs_np.copy())},
                    w_hat=got_w,
                    w_hat_transform=got_h,
                    metadata={"sign_xor_mode": SIGN_XOR_D4, "n_k32_valid": K // 32},
                )
                assert verify_gate0_matrix(proto, None, enc, options=opts, tag=spec.name)["transform_max_abs"] == 0.0
                enc_b = proto.apply_scalar_beta_fold(enc, 0.96875, options=opts)
                assert verify_gate0_matrix(proto, None, enc_b, options=opts, tag=f"{spec.name}.beta")["transform_max_abs"] == 0.0

    # Fail-closed checks: wrong sign_xor_mode, wrong sb_bytes, reserved rate_ids {2, 4}
    bad_codes = np.zeros((2, 2, 1408), dtype=np.uint8)
    with pytest.raises(ValueError, match="sign_xor_mode"):
        unpack_n32k64_to_w_hat(bad_codes, rs_np, 9, sign_xor_mode=SIGN_XOR_D2, luts=luts)
    with pytest.raises(ValueError, match="1536"):
        unpack_n32k64_to_w_hat(bad_codes, rs_np, 10, sign_xor_mode=SIGN_XOR_D4, luts=luts)
    for bad_rid in (2, 4, 11):
        with pytest.raises(ValueError):
            unpack_n32k64_to_w_hat(np.zeros((2, 2, 512), dtype=np.uint8), rs_np, bad_rid, luts=luts)


# ---------------------------------------------------------------------------
# 4. 256-Block-Aligned Universal `within_tp_perm` Commuting with TP=1->2/4/8
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("i_global,tp_div", [(2048, 8), (4096, 16)])
def test_universal_256_within_tp_perm_commutes_with_tp_slicing_bit_exact(
    i_global: int, tp_div: int
) -> None:
    rng = np.random.default_rng(256 + i_global)
    # Skew energy inside each 256-block to verify H128 cross-block equalization
    imp = rng.lognormal(mean=0.0, sigma=1.5, size=i_global).tolist()
    for sb in range(i_global // 256):
        for j in range(128):
            imp[sb * 256 + j] *= 8.0  # first H128 half of every 256-block is 8x hotter

    perm_sub = build_within_tp_free_swiglu_perm(imp, sub_block_size=256, snake=True)
    perm_div = build_within_tp_free_swiglu_perm(imp, tp_perm_divisor=tp_div, snake=True)
    assert perm_sub == perm_div
    assert sorted(perm_sub) == list(range(i_global))

    # Every disjoint 256-wide sub-block maps strictly onto itself and equalizes its 2 H128 halves
    for sb in range(i_global // 256):
        lo, hi = sb * 256, (sb + 1) * 256
        assert sorted(perm_sub[lo:hi]) == list(range(lo, hi))
        raw_e0 = sum(imp[lo : lo + 128])
        raw_e1 = sum(imp[lo + 128 : hi])
        raw_ratio = max(raw_e0, raw_e1) / min(raw_e0, raw_e1)
        e0 = sum(imp[idx] for idx in perm_sub[lo : lo + 128])
        e1 = sum(imp[idx] for idx in perm_sub[lo + 128 : hi])
        perm_ratio = max(e0, e1) / min(e0, e1)
        assert raw_ratio > 3.0
        assert perm_ratio < 0.35 * raw_ratio, f"Sub-block {sb}: raw={raw_ratio:.2f}, perm={perm_ratio:.2f}"

    # GPU vectorized helper matches bit-for-bit
    imp_t = torch.tensor(imp, dtype=torch.float32)
    for snake in (True, False):
        p_cpu = build_within_tp_free_swiglu_perm(imp, block_size=128, snake=snake, sub_block_size=256)
        p_gpu = build_within_tp_free_swiglu_perm_gpu(imp_t, block_size=128, snake=snake, sub_block_size=256).tolist()
        assert p_gpu == p_cpu
        p_gpu_div = build_within_tp_free_swiglu_perm_gpu(
            imp_t, block_size=128, snake=snake, tp_perm_divisor=tp_div
        ).tolist()
        assert p_gpu_div == p_cpu

    # Exact bit-identical (0.0e+00) commutation with TP = 1, 2, 4, 8 online slicing!
    h_dim = 8
    w_gate = rng.standard_normal((i_global, h_dim)).astype(np.float32)
    w_up = rng.standard_normal((i_global, h_dim)).astype(np.float32)
    w_down = rng.standard_normal((h_dim, i_global)).astype(np.float32)

    perm_idx = np.asarray(perm_sub, dtype=np.int64)
    wg_glob = w_gate[perm_idx]
    wu_glob = w_up[perm_idx]
    wd_glob = w_down[:, perm_idx]

    for tp in (1, 2, 4, 8):
        i_sub = i_global // tp
        for r in range(tp):
            s0, s1 = r * i_sub, (r + 1) * i_sub
            # Path 1: permute universal tp_degree=1 checkpoint, then slice online to rank r
            wg_p1 = wg_glob[s0:s1]
            wu_p1 = wu_glob[s0:s1]
            wd_p1 = wd_glob[:, s0:s1]

            # Path 2: slice raw weights to rank r first, then permute rank r with sub_block_size=256
            p_r = np.asarray(
                build_within_tp_free_swiglu_perm(imp[s0:s1], sub_block_size=256, snake=True),
                dtype=np.int64,
            )
            wg_p2 = w_gate[s0:s1][p_r]
            wu_p2 = w_up[s0:s1][p_r]
            wd_p2 = w_down[:, s0:s1][:, p_r]

            assert float(np.max(np.abs(wg_p1 - wg_p2))) == 0.0
            assert float(np.max(np.abs(wu_p1 - wu_p2))) == 0.0
            assert float(np.max(np.abs(wd_p1 - wd_p2))) == 0.0

    # Exact algebraic SwiGLU invariance even with swiglu_limit=10.0 on sliced ranks
    x = rng.standard_normal(h_dim).astype(np.float64)
    wg_list, wu_list, wd_list = w_gate[:512].tolist(), w_up[:512].tolist(), w_down[:, :512].tolist()
    p512 = build_within_tp_free_swiglu_perm(imp[:512], sub_block_size=256)
    wg_p, wu_p, wd_p = apply_within_tp_swiglu_perm(wg_list, wu_list, wd_list, p512)

    def _capped_swiglu(wg_m, wu_m, wd_m):
        wg_a, wu_a, wd_a = np.asarray(wg_m, dtype=np.float64), np.asarray(wu_m, dtype=np.float64), np.asarray(wd_m, dtype=np.float64)
        g = np.minimum(wg_a @ x, 10.0)
        u = np.clip(wu_a @ x, -10.0, 10.0)
        h = (g / (1.0 + np.exp(-g))) * u
        return wd_a @ h

    assert float(np.max(np.abs(_capped_swiglu(wg_list, wu_list, wd_list) - _capped_swiglu(wg_p, wu_p, wd_p)))) < 1e-10

    # Fail-closed validation on invalid/conflicting sub_block_size & tp_perm_divisor
    with pytest.raises(ValueError, match="Conflicting"):
        build_within_tp_free_swiglu_perm(imp, sub_block_size=256, tp_perm_divisor=4)
    with pytest.raises(ValueError, match="divisible"):
        build_within_tp_free_swiglu_perm(imp, sub_block_size=300)
    with pytest.raises(ValueError, match="divisible"):
        build_within_tp_free_swiglu_perm(imp, tp_perm_divisor=3)


# ---------------------------------------------------------------------------
# 5. Per-Matrix `w1`/`w2` Mode/LUT Manifest Contract & 10-Rate Vernier Menu
# ---------------------------------------------------------------------------

def test_bvt_protocol_10_rate_menu_and_per_matrix_manifest_contract(tmp_path: Path) -> None:
    proto = get_protocol("bvt")
    opts = proto.parse_options({"profile": "flagship"})
    menu = list(proto.rate_menu(opts))
    by_id = {rp.rate_id: rp for rp in menu}

    assert set(by_id.keys()) == {0, 1, 3, 5, 6, 7, 12, 8, 9, 10}
    assert by_id[9].label == "R550_VERN" and by_id[9].code_bpw == 5.5 and by_id[9].extra["delta"] == 3
    assert by_id[10].label == "R600_VERN" and by_id[10].code_bpw == 6.0 and by_id[10].extra["delta"] == 3
    assert by_id[9].extra["sb_bytes"] == 1408 and by_id[10].extra["sb_bytes"] == 1536

    # Joint KKT allocator can select R550_VERN (9) and R600_VERN (10) on hot W2 experts
    spec = ModelSpec(
        model_id="synthetic-v42",
        model_type="glm_loop",
        architectures=("GlmLoopForCausalLM",),
        num_layers=2,
        quant_layers=(0, 1),
        loop_layers=(),
        mtp_layers=(),
        h_dim=128,
        i_full=128,
        tp_size=1,
        i_local=128,
        num_experts=4,
        top_k=2,
    )
    rc = {0: [1000.0, 200.0, 50.0, 10.0], 1: [1000.0, 200.0, 50.0, 10.0]}
    plan = solve_joint_kkt_allocation(
        protocol=proto,
        model_spec=spec,
        route_counts=rc,
        target_bpw=4.35,
        policy=AllocatorPolicy(
            depth_profile="uniform",
            min_rate_bpw=2.0,
            max_vernier_frac=0.50,
            w2_mult=1.20,
        ),
        protocol_options=opts,
    )
    all_w2 = [r for l in (0, 1) for r in plan.layers[l].role_rates["w2"]]
    assert any(r in (9, 10) for r in all_w2), f"Expected R550/R600 Vernier on hot W2 slots, got {all_w2}"

    # Per-matrix prepare_layer & export_layer:
    # 1) Default allow_split_w2_lut=False stays 100% v4.1 single-LUT compatible (shared D4 LUT)
    mixed_lp = LayerPlan(layer_idx=5, role_rates={"w13": [5, 5, 5, 5], "w2": [5, 9, 10, 5]})
    lctx_compat = proto.prepare_layer(5, mixed_lp, opts)
    assert lctx_compat.state["w1_sign_xor_mode"] == SIGN_XOR_D4
    assert lctx_compat.state["w2_sign_xor_mode"] == SIGN_XOR_D4
    assert lctx_compat.state["sign_xor_mode"] == SIGN_XOR_D4

    # 2) Opt-in allow_split_w2_lut=True: w1 single-plane (hash_msb_d2) + w2 Vernier (R550/R600 delta=3)
    opts_split = proto.parse_options({"profile": "flagship", "allow_split_w2_lut": True})
    lctx = proto.prepare_layer(5, mixed_lp, opts_split)
    assert lctx.state["w1_sign_xor_mode"] == SIGN_XOR_D2
    assert lctx.state["w2_sign_xor_mode"] == SIGN_XOR_D4
    assert lctx.state["sign_xor_mode"] == SIGN_XOR_D2
    assert lctx.state["vernier_delta"] == 3
    assert lctx.state["vernier_rate_deltas"] == {"9": 3, "10": 3}

    def _mk_enc(rid: int, rows: int, cols: int, sx: str) -> EncodedMatrix:
        sb = ALL_RATE_SB_BYTES[rid]
        codes = torch.zeros((rows // 32, cols // 64, sb), dtype=torch.uint8)
        rs = torch.ones((rows,), dtype=torch.float16)
        w = torch.zeros((rows, cols), dtype=torch.float32)
        return EncodedMatrix(
            rate_id=rid,
            shape=(rows, cols),
            tensors={"codes_u8": codes, "row_scale_fp16": rs},
            w_hat=w,
            w_hat_transform=w,
            metadata={"sign_xor_mode": sx, "n_k32_valid": cols // 32},
        )

    w13_encs = [_mk_enc(r, 2 * 128, 128, SIGN_XOR_D2) for r in mixed_lp.role_rates["w13"]]
    w2_encs = [_mk_enc(r, 128, 128, SIGN_XOR_D4) for r in mixed_lp.role_rates["w2"]]
    blk = QuantBlock(layer_idx=5, activation="silu", swiglu_limit=None)

    shard_dir = tmp_path / "mixed_shards"
    art = proto.export_layer(
        layer_idx=5,
        block=blk,
        encoded_by_linear={"w13": w13_encs, "w2": w2_encs},
        tp_size=1,
        out_dir=shard_dir,
        layer_ctx=lctx,
        model_spec=spec,
        encode_hash="enc_v42_test",
        options=opts_split,
    )
    st_p, meta_p = art.shard_paths[0], art.meta_paths[0]
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert meta["sign_xor_mode"] == SIGN_XOR_D2
    assert meta["w1_sign_xor_mode"] == SIGN_XOR_D2
    assert meta["w2_sign_xor_mode"] == SIGN_XOR_D4
    assert meta["vernier_delta"] == 3
    assert meta["vernier_rate_deltas"] == {"9": 3, "10": 3}
    assert meta["lut_plane1_sha256"] == SHA256_P1_8K_D2
    assert meta["lut_plane2_sha256"] is None
    assert meta["w2_lut_plane1_sha256"] == SHA256_P1_4K_D4
    assert meta["w2_lut_plane2_sha256"] == SHA256_P2_4K_D4
    assert meta["eidocal_ptq_version"] == "1.2.2"
    assert meta["lut"]["tensor_name"] == "codebook_lut_u16"
    assert meta["lut"]["sign_xor_mode"] == SIGN_XOR_D2
    assert meta["w2_lut"]["tensor_name"] == "w2_codebook_lut_u16"
    assert meta["w2_lut"]["sign_xor_mode"] == SIGN_XOR_D4
    assert meta["w2_lut"]["lut_entries"] == 4096

    with safe_open(str(st_p), framework="numpy") as f:
        keys = set(f.keys())
        assert "codebook_lut_u16" in keys and "w2_codebook_lut_u16" in keys
        w1_lut = f.get_tensor("codebook_lut_u16").astype(np.uint16)
        w2_lut = f.get_tensor("w2_codebook_lut_u16").astype(np.uint16)
        assert hashlib.sha256(w1_lut.tobytes()).hexdigest() == SHA256_P1_8K_D2
        assert hashlib.sha256(w2_lut[:2048].tobytes()).hexdigest() == SHA256_P1_4K_D4
        assert hashlib.sha256(w2_lut[2048:].tobytes()).hexdigest() == SHA256_P2_4K_D4

    # Gate-3 shard validation PASSES on valid per-matrix mixed shard
    proto.validate_shard_abi(st_p, meta_p, opts_split)

    # quantization_config_dict reflects per-matrix modes & has_w2_lut=True without conflating SHAs
    qcfg = proto.quantization_config_dict([art], {"realized_eff_bpw": 4.10}, spec, opts_split)
    assert qcfg["w1_sign_xor_mode"] == SIGN_XOR_D2
    assert qcfg["w2_sign_xor_mode"] == SIGN_XOR_D4
    assert qcfg["lut_plane1_sha256"] == SHA256_P1_8K_D2
    assert qcfg["lut_plane2_sha256"] is None
    assert qcfg["w2_lut_plane1_sha256"] == SHA256_P1_4K_D4
    assert qcfg["w2_lut_plane2_sha256"] == SHA256_P2_4K_D4
    assert qcfg["vernier_delta"] == 3
    assert qcfg["vernier_rate_deltas"] == {"9": 3, "10": 3}
    assert qcfg["has_w2_lut"] is True
    assert qcfg["eidocal_ptq_version"] == "1.2.2"

    # Fail-closed Gate-3 checks on malformed per-matrix metadata / tensors
    # 1) Legacy "pair_msb" in w2_sign_xor_mode rejected
    bad_meta = tmp_path / "bad_meta.json"
    bad_meta.write_text(json.dumps({**meta, "w2_sign_xor_mode": "pair_msb"}), encoding="utf-8")
    with pytest.raises(GateFailureError, match="w2_sign_xor_mode"):
        proto.validate_shard_abi(st_p, bad_meta, opts)

    # 2) Tampered w2_lut.sha256 rejected
    bad_w2_lut = {**meta["w2_lut"], "sha256": "0" * 64}
    bad_meta.write_text(json.dumps({**meta, "w2_lut": bad_w2_lut}), encoding="utf-8")
    with pytest.raises(GateFailureError, match="w2_lut.sha256"):
        proto.validate_shard_abi(st_p, bad_meta, opts)

    # 3) Missing w2_codebook_lut_u16 tensor when w1_sign_xor_mode != w2_sign_xor_mode rejected
    st_missing = tmp_path / "missing_w2_lut.safetensors"
    with safe_open(str(st_p), framework="pt") as f:
        tensors_no_w2 = {k: f.get_tensor(k) for k in f.keys() if k != "w2_codebook_lut_u16"}
    st_save_file(tensors_no_w2, str(st_missing))
    with pytest.raises(GateFailureError, match="w2_codebook_lut_u16"):
        proto.validate_shard_abi(st_missing, meta_p, opts)

    # 4) E4M3 0x7F NaN byte injected into w2_codebook_lut_u16 rejected
    st_nan = tmp_path / "nan_w2_lut.safetensors"
    with safe_open(str(st_p), framework="pt") as f:
        tensors_nan = {k: f.get_tensor(k) for k in f.keys()}
    corrupted = tensors_nan["w2_codebook_lut_u16"].clone()
    corrupted[0] = 0x007F
    tensors_nan["w2_codebook_lut_u16"] = corrupted
    st_save_file(tensors_nan, str(st_nan))
    with pytest.raises(GateFailureError, match="NaN"):
        proto.validate_shard_abi(st_nan, meta_p, opts)

    # Same-mode layer (w1 == w2 == hash_msb_d2) omits w2_codebook_lut_u16 (100% v4.1 compat)
    same_lp = LayerPlan(layer_idx=6, role_rates={"w13": [5, 5, 5, 5], "w2": [5, 5, 5, 5]})
    lctx_same = proto.prepare_layer(6, same_lp, opts)
    w2_same_encs = [_mk_enc(5, 128, 128, SIGN_XOR_D2) for _ in range(4)]
    art_same = proto.export_layer(
        layer_idx=6,
        block=QuantBlock(layer_idx=6, activation="silu", swiglu_limit=None),
        encoded_by_linear={"w13": w13_encs, "w2": w2_same_encs},
        tp_size=1,
        out_dir=tmp_path / "same_shards",
        layer_ctx=lctx_same,
        model_spec=spec,
        encode_hash="enc_v42_same",
        options=opts,
    )
    meta_same = json.loads(art_same.meta_paths[0].read_text(encoding="utf-8"))
    assert meta_same["w2_lut"] is None
    with safe_open(str(art_same.shard_paths[0]), framework="numpy") as f:
        assert "w2_codebook_lut_u16" not in set(f.keys())
    proto.validate_shard_abi(art_same.shard_paths[0], art_same.meta_paths[0], opts)


# ---------------------------------------------------------------------------
# 6. 1-Pass Weight-Space Backward-Fisher Sensitivity (Rademacher-sqrt(p))
# ---------------------------------------------------------------------------

def test_rademacher_fisher_exact_covariance_variance_reduction_and_mask() -> None:
    """Verify E[v v^T] == diag(p) - p p^T, shift invariance, mask zeroing, and variance reduction."""
    # Confident distribution where 1-draw categorical spikes violently while Rademacher-sqrt(p) is tight
    z = torch.tensor([4.6, 0.0, -1.2, -2.4, -3.0], dtype=torch.float32)
    p = torch.softmax(z, dim=-1)
    f_exact = torch.diag(p) - torch.outer(p, p)

    n_mc = 25000
    gen = torch.Generator().manual_seed(1234)
    z_rep = z.unsqueeze(0).expand(n_mc, -1)
    v_rad = sample_rademacher_fisher_grad(z_rep, generator=gen)

    # Exact shift invariance: sum_j v_{t,j} == 0 for every sample
    assert float(v_rad.sum(dim=-1).abs().max().item()) < 1e-6
    # Exact zero mean and exact Fisher covariance diag(p) - p p^T
    assert float(v_rad.mean(dim=0).abs().max().item()) < 0.015
    f_est = (v_rad.T @ v_rad) / float(n_mc)
    assert float((f_est - f_exact).abs().max().item()) < 0.005

    # Compare variance of ||v||^2 vs 1-draw categorical (e_c - p) on confident p (p_0 ~= 0.985)
    c_draws = torch.multinomial(p.unsqueeze(0).expand(n_mc, -1), num_samples=1, generator=gen).squeeze(-1)
    v_cat = torch.nn.functional.one_hot(c_draws, num_classes=5).float() - p.unsqueeze(0)
    var_rad = float(v_rad.pow(2).sum(dim=-1).var().item())
    var_cat = float(v_cat.pow(2).sum(dim=-1).var().item())
    assert var_rad < 0.05 * var_cat, f"Expected >20x variance reduction, got rad={var_rad:.4e}, cat={var_cat:.4e}"

    # Verify valid_mask zeroes masked tokens cleanly in both sample_rademacher_fisher_grad and fisher_pseudo_loss
    logits_bt = torch.randn(2, 6, 12, requires_grad=True)
    mask = torch.tensor([[True, True, True, False, False, False], [True, True, False, False, False, False]])
    v_m = sample_rademacher_fisher_grad(logits_bt, valid_mask=mask, generator=gen)
    assert float(v_m[~mask].abs().max().item()) == 0.0
    loss, n_val = fisher_pseudo_loss(logits_bt, valid_mask=mask, mode="rademacher_sqrt_p", generator=gen)
    assert n_val == 5
    loss.backward()
    assert logits_bt.grad is not None
    assert float(logits_bt.grad[~mask].abs().max().item()) == 0.0


def test_backward_fisher_looped_swiglu_and_moe_matches_exact_weight_kl(tmp_path: Path) -> None:
    """Prove 1-pass Weight-Space Backward-Fisher correlates r > 0.95 with exact single-layer
    weight-perturbation causal KL across a looped Prelude/Loop/Coda SwiGLU + MoE model with
    use_reentrant=False activation checkpointing and zero weight-gradient allocation.
    """
    torch.manual_seed(2026)

    class _SwiGLUBlock(torch.nn.Module):
        def __init__(self, d: int, inter: int, out_scale: float, cancel_factor: float) -> None:
            super().__init__()
            self.gate_proj = torch.nn.Linear(d, inter, bias=False)
            self.up_proj = torch.nn.Linear(d, inter, bias=False)
            self.down_proj = torch.nn.Linear(inter, d, bias=False)
            self.out_scale = float(out_scale)
            # Induce realistic layer-varying conditioning / weight scale differences
            with torch.no_grad():
                self.gate_proj.weight.mul_(0.5)
                self.up_proj.weight.mul_(0.5)
                self.down_proj.weight.mul_(0.5 * cancel_factor)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))
            return x + self.out_scale * y

    class _ToyLoopedModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # 6 physical layers: Prelude [0, 1] (weak), Loop [2, 3] (executed 2x!), Coda [4, 5] (strong!)
            scales = [0.25, 0.30, 0.65, 0.70, 1.45, 1.85]
            cancels = [0.6, 0.7, 1.0, 1.1, 1.6, 1.8]
            self.layers = torch.nn.ModuleList(
                [_SwiGLUBlock(24, 48, s, c) for s, c in zip(scales, cancels)]
            )
            self.loop_gate = torch.nn.Linear(24, 24, bias=False)
            self.lm_head = torch.nn.Linear(24, 32, bias=False)

        def forward(self, x: torch.Tensor, use_ckpt: bool = False) -> torch.Tensor:
            def _run_layer(lay: torch.nn.Module, h: torch.Tensor) -> torch.Tensor:
                if use_ckpt:
                    return torch.utils.checkpoint.checkpoint(lay, h, use_reentrant=False)
                return lay(h)

            # Prelude L0..L1
            h = _run_layer(self.layers[0], x)
            h = _run_layer(self.layers[1], h)
            # Loop Cycle 0: L2..L3
            h_in = h
            h = _run_layer(self.layers[2], h)
            h = _run_layer(self.layers[3], h)
            g = torch.sigmoid(self.loop_gate(h))
            h = h_in + g * (h - h_in)
            # Loop Cycle 1: L2..L3 executed a SECOND time!
            h = _run_layer(self.layers[2], h)
            h = _run_layer(self.layers[3], h)
            # Coda L4..L5
            h = _run_layer(self.layers[4], h)
            h = _run_layer(self.layers[5], h)
            return self.lm_head(h)

    model = _ToyLoopedModel()
    batches = [torch.randn(4, 16, 24) for _ in range(4)]
    layer_mods = {
        i: {
            "gate_proj": model.layers[i].gate_proj,
            "up_proj": model.layers[i].up_proj,
            "down_proj": model.layers[i].down_proj,
        }
        for i in range(6)
    }
    stages = {"prelude": [0, 1], "loop": [2, 3], "coda": [4, 5]}

    # 1. Run 1-pass Weight-Space Backward-Fisher WITHOUT and WITH use_reentrant=False checkpointing
    res_plain = compute_backward_fisher_sensitivity(
        layer_mods,
        batches,
        lambda x: model(x.detach().requires_grad_(True), use_ckpt=False),
        freeze_model=model,
        mode="rademacher_sqrt_p",
        n_draws=2,
        seed=2026,
        stage_map=stages,
    )
    res_ckpt = compute_backward_fisher_sensitivity(
        layer_mods,
        batches,
        lambda x: model(x.detach().requires_grad_(True), use_ckpt=True),
        freeze_model=model,
        mode="rademacher_sqrt_p",
        n_draws=2,
        seed=2026,
        stage_map=stages,
    )

    # Zero parameter gradients allocated, and all original requires_grad=True flags restored cleanly!
    for p in model.parameters():
        assert p.grad is None
        assert p.requires_grad is True

    # Checkpointed vs non-checkpointed must match bit-for-bit (<= 1e-6) and count Loop layers 2x!
    for m_p, m_c in zip(res_plain.layers, res_ckpt.layers):
        assert abs(m_p.raw_fisher - m_c.raw_fisher) / max(m_p.raw_fisher, 1e-12) < 1e-5
        expected_execs = (2 if m_p.layer_idx in (2, 3) else 1) * len(batches) * 2  # n_draws=2
        assert m_c.n_executions == expected_execs

    # 2. Measure exact ground-truth single-layer row-scaled weight-perturbation causal KL (sigma^2 = 0.01775)
    sigma = math.sqrt(DEFAULT_R300_CODE_MSE)
    with torch.no_grad():
        refs = [model(b, use_ckpt=False) for b in batches]
        gt_kls: list[float] = []
        for l_idx in range(6):
            kl_trials = 0.0
            n_trials = 8
            for tr in range(n_trials):
                g_noise = torch.Generator().manual_seed(5000 + 100 * l_idx + tr)
                saved = {}
                for name, mod in layer_mods[l_idx].items():
                    w = mod.weight.data
                    saved[name] = w.clone()
                    row_rms = w.pow(2).mean(dim=-1, keepdim=True).sqrt()
                    mod.weight.data = w + (sigma * row_rms) * torch.randn(w.shape, generator=g_noise)
                kl_trials += sum(
                    compute_logit_kl(r, model(b, use_ckpt=False)) for b, r in zip(batches, refs)
                ) / len(batches)
                for name, w_orig in saved.items():
                    layer_mods[l_idx][name].weight.data.copy_(w_orig)
            gt_kls.append(kl_trials / n_trials)

    pred_kls = [res_ckpt.predicted_r300_kl[i] for i in range(6)]
    x_arr = np.asarray(pred_kls, dtype=np.float64)
    y_arr = np.asarray(gt_kls, dtype=np.float64)
    r_lin = float(np.corrcoef(x_arr, y_arr)[0, 1])
    r_log = float(np.corrcoef(np.log(x_arr), np.log(y_arr))[0, 1])
    assert r_lin > 0.95, f"Expected linear r > 0.95 vs exact weight-pert KL, got {r_lin:.4f}"
    assert r_log > 0.95, f"Expected log r > 0.95 vs exact weight-pert KL, got {r_log:.4f}"

    # Stage summary automatically discovers Coda > Loop > Prelude without any hardcoded curve!
    assert res_ckpt.stage_summary is not None
    assert res_ckpt.stage_summary["coda"].mean_sensitivity > res_ckpt.stage_summary["loop"].mean_sensitivity
    assert res_ckpt.stage_summary["loop"].mean_sensitivity > res_ckpt.stage_summary["prelude"].mean_sensitivity

    # JSON roundtrip into quantkit LoadedSensitivityJsonProfile & direct KKT allocation
    sens_path = tmp_path / "layer_sensitivity_bwfisher.json"
    sens_path.write_text(json.dumps(res_ckpt.to_sensitivity_json(), indent=2), encoding="utf-8")
    from quantkit.core.allocator import LoadedSensitivityJsonProfile

    loaded_prof = LoadedSensitivityJsonProfile().compute(
        list(range(6)),
        ModelSpec(
            model_id="toy-loop",
            model_type="glm_loop",
            architectures=("ToyLoopedModel",),
            num_layers=6,
            quant_layers=tuple(range(6)),
            loop_layers=(2, 3),
            mtp_layers=(),
            h_dim=24,
            i_full=48,
            tp_size=1,
            i_local=48,
            num_experts=4,
            top_k=2,
            hidden_act="silu",
            swiglu_limit=None,
            base_weight_format="bf16",
            bos_token_id=None,
            eos_token_ids=(),
            pad_token_id=None,
            has_chat_template=False,
            chat_family="default",
            routed_expert_regex="",
        ),
        AllocatorPolicy(depth_profile="loaded_json", sensitivity_path=str(sens_path), layer_sens_power=1.0),
        [],
    )
    for i in range(6):
        assert abs(loaded_prof.layer_weights[i] - res_ckpt.layer_sensitivity[i]) < 1e-6

    # Direct KKT allocation allocates highest bpw to Coda, middle to Loop, lowest to Prelude
    alloc = solve_direct_rd_v41_allocation(
        None,
        [[100.0, 50.0, 25.0, 0.0] for _ in range(6)],
        [2.0, 2.5, 3.0, 3.5, 4.0],
        [0.06939, 0.03525, 0.01775, 0.00920, 0.00483],
        target_bpw=3.00,
        causal_layer_sens=res_ckpt.layer_sensitivity,
    )
    pre_bpw = sum(alloc.layer_mean_bpw[0:2]) / 2.0
    loop_bpw = sum(alloc.layer_mean_bpw[2:4]) / 2.0
    coda_bpw = sum(alloc.layer_mean_bpw[4:6]) / 2.0
    assert coda_bpw > loop_bpw > pre_bpw

    # Verify compute_ldlq_coding_gain and accumulate_output_delta_fisher primitives
    h_iso = torch.eye(16, dtype=torch.float64) * 3.0
    assert abs(compute_ldlq_coding_gain(h_iso, damp=0.05) - 1.0) < 1e-9
    v_low = torch.randn(16, 2, dtype=torch.float64)
    h_low = v_low @ v_low.T
    alpha_low = compute_ldlq_coding_gain(h_low, damp=0.05)
    assert 0.0 < alpha_low < 0.5

    g_t = torch.randn(2, 4, 8)
    dy_t = torch.randn(2, 4, 8)
    expected_dot = 0.5 * float((g_t * dy_t).sum(dim=-1).pow(2).sum().item())
    assert abs(accumulate_output_delta_fisher(g_t, dy_t) - expected_dot) < 1e-5


# ---------------------------------------------------------------------------
# 7. Adversarial Review Hardening Suites (Missing Tests 1–7)
# ---------------------------------------------------------------------------

def test_causal_attention_assistant_mask_preserves_prompt_kv_and_dense_vs_moe_parity() -> None:
    """Missing Test 1 (B1, S1, S6): causal attention with [prompt=False, response=True, pad=False]
    preserves prompt KV-cache sensitivity on both L0 and L1, zeroes trailing pad garbage, and
    matches between dense [B, T, H] and flattened routed [N_routed, H] shapes.
    """
    torch.manual_seed(2027)

    class _CausalAttnToy(torch.nn.Module):
        def __init__(self, d: int = 16, v: int = 24) -> None:
            super().__init__()
            self.l0 = torch.nn.Linear(d, d, bias=False)
            self.l1 = torch.nn.Linear(d, d, bias=False)
            self.head = torch.nn.Linear(d, v, bias=False)
            with torch.no_grad():
                self.l0.weight.mul_(1.5)
                self.l1.weight.mul_(1.5)
                self.head.weight.mul_(1.5)

        def forward(self, x: torch.Tensor, flatten_l0: bool = False) -> torch.Tensor:
            b, t, d = x.shape
            if flatten_l0:
                h0 = self.l0(x.reshape(b * t, d)).reshape(b, t, d)
            else:
                h0 = self.l0(x)
            # Strict causal attention: token 1 attends strongly to token 0 (prompt KV cache),
            # token 2 is trailing pad and never attended to by token 1.
            attn = torch.tensor(
                [[1.0, 0.0, 0.0], [0.85, 0.15, 0.0], [0.3, 0.3, 0.4]],
                dtype=x.dtype,
                device=x.device,
            )
            ctx = torch.einsum("ij,bjd->bid", attn, h0)
            h1 = ctx + self.l1(ctx)
            return self.head(h1)

    model = _CausalAttnToy()
    x_clean = torch.randn(8, 3, 16)
    x_clean[:, 2, :] = 0.0
    x_pad_garbage = x_clean.clone()
    x_pad_garbage[:, 2, :] = 100.0  # huge garbage in trailing pad token!
    valid_mask = torch.tensor([[False, True, False]] * 8)

    layer_mods = {0: {"l0": model.l0}, 1: {"l1": model.l1}}
    res_dense = compute_backward_fisher_sensitivity(
        layer_mods,
        [x_pad_garbage],
        lambda x: (model(x.detach().requires_grad_(True), flatten_l0=False), valid_mask),
        freeze_model=model,
        agg="mean",
        n_draws=64,
        seed=777,
    )
    res_clean_pad = compute_backward_fisher_sensitivity(
        layer_mods,
        [x_clean],
        lambda x: (model(x.detach().requires_grad_(True), flatten_l0=False), valid_mask),
        freeze_model=model,
        agg="mean",
        n_draws=64,
        seed=777,
    )
    res_flat = compute_backward_fisher_sensitivity(
        layer_mods,
        [x_pad_garbage],
        lambda x: (model(x.detach().requires_grad_(True), flatten_l0=True), valid_mask),
        freeze_model=model,
        agg="mean",
        n_draws=64,
        seed=777,
    )

    # Trailing pad garbage (100.0) contributes exact 0.0 because grad_out == 0 on trailing pad!
    for l_idx in (0, 1):
        assert abs(res_dense.raw_layer_fisher[l_idx] - res_clean_pad.raw_layer_fisher[l_idx]) < 1e-6
        # Dense [B, T, H] and flattened routed [N_routed, H] match identically!
        assert abs(res_dense.raw_layer_fisher[l_idx] - res_flat.raw_layer_fisher[l_idx]) < 1e-6

    # Compare against exact ground-truth single-layer row-scaled weight-perturbation KL on BOTH L0 & L1
    sigma = math.sqrt(DEFAULT_R300_CODE_MSE)
    with torch.no_grad():
        ref_logits = model(x_pad_garbage)
        gt_kls = {}
        for l_idx, mod in ((0, model.l0), (1, model.l1)):
            w_orig = mod.weight.data.clone()
            row_rms = w_orig.pow(2).mean(dim=-1, keepdim=True).sqrt()
            acc = 0.0
            n_tr = 48
            for tr in range(n_tr):
                g = torch.Generator().manual_seed(9000 + 100 * l_idx + tr)
                mod.weight.data = w_orig + (sigma * row_rms) * torch.randn(w_orig.shape, generator=g)
                acc += compute_logit_kl(ref_logits, model(x_pad_garbage), valid_mask=valid_mask)
            mod.weight.data.copy_(w_orig)
            gt_kls[l_idx] = acc / n_tr

    # L0 must NOT collapse to ~1e-14; both L0 and L1 must match ground-truth KL within 25%!
    for l_idx in (0, 1):
        pred = res_dense.predicted_r300_kl[l_idx]
        gt = gt_kls[l_idx]
        assert pred > 1e-4 and gt > 1e-4
        assert abs(pred - gt) / gt < 0.25, f"L{l_idx}: pred={pred:.6f} vs gt={gt:.6f}"

    # B2 regression: default agg="token_median" MUST ALSO preserve prompt KV-cache sensitivity on L0,
    # match dense [B, T, H] vs flattened [N_routed, H] bit-for-bit, ignore trailing pad garbage,
    # and keep BackwardFisherHookManager.matrix_sums identical to agg="mean"!
    res_med_dense = compute_backward_fisher_sensitivity(
        layer_mods,
        [x_pad_garbage],
        lambda x: (model(x.detach().requires_grad_(True), flatten_l0=False), valid_mask),
        freeze_model=model,
        n_draws=64,
        seed=777,
    )
    res_med_clean = compute_backward_fisher_sensitivity(
        layer_mods,
        [x_clean],
        lambda x: (model(x.detach().requires_grad_(True), flatten_l0=False), valid_mask),
        freeze_model=model,
        n_draws=64,
        seed=777,
    )
    res_med_flat = compute_backward_fisher_sensitivity(
        layer_mods,
        [x_pad_garbage],
        lambda x: (model(x.detach().requires_grad_(True), flatten_l0=True), valid_mask),
        freeze_model=model,
        n_draws=64,
        seed=777,
    )
    assert res_med_dense.agg == "token_median"
    for l_idx in (0, 1):
        assert abs(res_med_dense.raw_layer_fisher[l_idx] - res_med_clean.raw_layer_fisher[l_idx]) < 1e-6
        assert abs(res_med_dense.raw_layer_fisher[l_idx] - res_med_flat.raw_layer_fisher[l_idx]) < 1e-6
    # L0 must retain prompt KV sensitivity (up ~10x vs broken vm-dropping 1.56e-4 / L0/L1=0.072)
    assert res_med_dense.predicted_r300_kl[0] > 1e-3
    assert res_med_dense.raw_layer_fisher[0] > 0.5 * res_med_dense.raw_layer_fisher[1]

    # Direct manager matrix_sums parity between agg="mean" and agg="token_median" under assistant mask
    mgr_sums = {}
    for agg_mode in ("mean", "token_median"):
        with BackwardFisherHookManager(layer_mods, freeze_model=model, agg=agg_mode) as mgr:
            logits_m = model(x_pad_garbage.detach().requires_grad_(True), flatten_l0=False)
            loss_m, _ = fisher_pseudo_loss(
                logits_m, valid_mask=valid_mask, generator=torch.Generator().manual_seed(777)
            )
            loss_m.backward()
            mgr.commit_step()
            mgr_sums[agg_mode] = {lay: dict(mgr.matrix_sums[lay]) for lay in (0, 1)}
    assert abs(mgr_sums["mean"][0]["l0"] - mgr_sums["token_median"][0]["l0"]) < 1e-5
    assert abs(mgr_sums["mean"][1]["l1"] - mgr_sums["token_median"][1]["l1"]) < 1e-5

    # Verify S6: routed MoE exec counts when e0 gets 0 tokens on batch 0 and e1 gets 0 on batch 1,
    # and distinct draws across draw_idx >= 1!
    e0 = torch.nn.Linear(8, 8, bias=False)
    e1 = torch.nn.Linear(8, 8, bias=False)
    head_m = torch.nn.Linear(8, 12, bias=False)

    def _run_routed(which_expert: int) -> torch.Tensor:
        x = torch.ones(2, 4, 8, requires_grad=True)
        h = e0(x) if which_expert == 0 else e1(x)
        return head_m(h)

    res_moe = compute_backward_fisher_sensitivity(
        {0: {"e0": e0, "e1": e1}},
        [1, 0],  # batch 0 skips first_key e0 completely!
        _run_routed,
        n_draws=2,
        seed=42,
    )
    assert res_moe.layers[0].n_executions == 4  # 2 batches * 2 draws, never undercounted!
    res_1draw = compute_backward_fisher_sensitivity(
        {0: {"e0": e0, "e1": e1}}, [1, 0], _run_routed, n_draws=1, seed=42
    )
    assert res_moe.raw_layer_fisher[0] != res_1draw.raw_layer_fisher[0]


def test_neg_inf_vocab_logits_and_empty_batch_guards() -> None:
    """Missing Test 2 (S2): -inf masked vocab logits never yield NaN; empty batches raise ValueError."""
    z_ref = torch.tensor([[2.0, 0.5, float("-inf"), float("-inf")], [1.0, -0.5, 0.2, float("-inf")]])
    z_pert = z_ref.clone()
    z_pert[:, 0] += 0.3
    kl = compute_logit_kl(z_ref, z_pert)
    assert math.isfinite(kl) and kl > 0.0
    assert compute_logit_kl(z_ref, z_ref) == 0.0

    for mode in ("rademacher_sqrt_p", "categorical"):
        z_g = z_ref.clone().requires_grad_(True)
        loss, n_val = fisher_pseudo_loss(z_g, mode=mode, generator=torch.Generator().manual_seed(11))
        assert n_val == 2 and torch.isfinite(loss)
        loss.backward()
        assert z_g.grad is not None and torch.isfinite(z_g.grad).all()
        assert float(z_g.grad[0, 2].item()) == 0.0 and float(z_g.grad[0, 3].item()) == 0.0

    # Empty batch (0, V) with valid_mask=None AND all-False valid_mask both raise ValueError
    with pytest.raises(ValueError, match="zero active tokens"):
        fisher_pseudo_loss(torch.empty((0, 8), requires_grad=True), valid_mask=None)
    with pytest.raises(ValueError, match="zero active tokens"):
        fisher_pseudo_loss(
            torch.randn(2, 8, requires_grad=True),
            valid_mask=torch.zeros(2, dtype=torch.bool),
        )


def test_normalize_causal_layer_sens_strict_keys_json_strings_and_kkt_nonuniform_budget() -> None:
    """Missing Test 3 (B2, S5): reject 78-key dict on n_layers=76, support explicit layer_indices &
    JSON string keys, reject duplicate int keys, and enforce budget on non-uniform hull steps.
    """
    from bvt.jackson_allocator import _normalize_causal_layer_sens

    # 78-key dict with hot Coda L76..L77 passed for 76 MoE layers MUST fail closed!
    sens_78 = {i: (10.0 if i >= 76 else 1.0) for i in range(78)}
    with pytest.raises(ValueError, match="layer_indices"):
        _normalize_causal_layer_sens(sens_78, n_layers=76)

    # With explicit layer_indices=2..77, Coda L76..L77 are preserved accurately!
    norm_76 = _normalize_causal_layer_sens(sens_78, n_layers=76, layer_indices=list(range(2, 78)))
    assert len(norm_76) == 76
    assert norm_76[-1] > 5.0 * norm_76[0] and norm_76[-2] > 5.0 * norm_76[0]
    assert abs(sum(norm_76) / 76.0 - 1.0) < 1e-9

    # JSON string-keyed dict (as produced by BackwardFisherResult.to_sensitivity_json()) works cleanly
    str_norm = _normalize_causal_layer_sens({"0": 1.0, "1": 3.0}, n_layers=2)
    assert abs(str_norm[0] - 0.5) < 1e-9 and abs(str_norm[1] - 1.5) < 1e-9

    # Duplicate integer keys ("0" and 0) fail closed
    with pytest.raises(ValueError, match="Duplicate"):
        _normalize_causal_layer_sens({"0": 1.0, 0: 2.0}, n_layers=2)

    # S5: Non-uniform hull steps must NEVER violate target_bpw!
    res = solve_jackson_kkt_waterfill(
        layer_gains=[1.0],
        expert_energy=[[1.0]],
        rate_bpw=[1.0, 2.0, 2.5],
        rate_mse=[1.0, 0.4, 0.25],
        target_bpw=1.5,
    )
    assert res.realized_bpw <= 1.5 + 1e-9
    assert res.rate_indices == [[0]]


def test_gate3_negative_matrix_abi_defects(tmp_path: Path) -> None:
    """Missing Test 4 (B3): validate_shard_abi rejects all 6 negative ABI defect classes."""
    proto = get_protocol("bvt")
    opts = proto.parse_options({"profile": "flagship", "allow_split_w2_lut": True})
    luts = load_bvt_v4_luts()
    d2_lut = torch.from_numpy(luts["p1_8k_d2_u16"].view(np.int16).copy()).view(torch.uint16)
    d4_p1_only = torch.from_numpy(luts["p1_4k_d4_u16"].view(np.int16).copy()).view(torch.uint16)
    d4_full_np = np.concatenate([luts["p1_4k_d4_u16"], luts["p2_4k_d4_u16"]]).astype(np.uint16)
    d4_full = torch.from_numpy(d4_full_np.view(np.int16).copy()).view(torch.uint16)
    d2_sha = hashlib.sha256(luts["p1_8k_d2_u16"].tobytes()).hexdigest()
    d4_full_sha = hashlib.sha256(d4_full_np.tobytes()).hexdigest()

    def _base_meta(w1_sx: str, w2_sx: str) -> dict:
        m = {
            "tile_layout": "hyb_n32k64",
            "sign_xor_mode": w1_sx,
            "w1_sign_xor_mode": w1_sx,
            "w2_sign_xor_mode": w2_sx,
            "rate_ids": list(RATE_IDS),
            "rate_s_bits": [RATE_SBITS_FLAGSHIP[r] for r in RATE_IDS],
            "lut": {
                "tensor_name": "codebook_lut_u16",
                "lut_entries": 4096,
                "num_luts": 1,
                "sign_xor_mode": w1_sx,
                "sha256": d2_sha if w1_sx == SIGN_XOR_D2 else d4_full_sha,
            },
            "w2_lut": (
                {
                    "tensor_name": "w2_codebook_lut_u16",
                    "lut_entries": 4096,
                    "num_luts": 1,
                    "sign_xor_mode": w2_sx,
                    "sha256": d2_sha if w2_sx == SIGN_XOR_D2 else d4_full_sha,
                }
                if w1_sx != w2_sx
                else None
            ),
        }
        return m

    def _write(tag: str, tensors: dict, meta: dict) -> tuple[Path, Path]:
        st_p = tmp_path / f"{tag}.safetensors"
        mp = tmp_path / f"{tag}.json"
        st_save_file(tensors, str(st_p))
        mp.write_text(json.dumps(meta), encoding="utf-8")
        return st_p, mp

    # (a1) Vernier rate 9 in w2_expert_rates under hash_msb_d2
    st_p, mp = _write(
        "vern_under_d2",
        {
            "codebook_lut_u16": d2_lut,
            "w1_expert_rates": torch.tensor([5, 5], dtype=torch.uint8),
            "w2_expert_rates": torch.tensor([5, 9], dtype=torch.uint8),
        },
        _base_meta(SIGN_XOR_D2, SIGN_XOR_D2),
    )
    with pytest.raises(GateFailureError, match="Vernier"):
        proto.validate_shard_abi(st_p, mp, opts)

    # (a2) Vernier rate 12 under 2048-entry P1-only D4 LUT
    p1_only_sha = hashlib.sha256(luts["p1_4k_d4_u16"].tobytes()).hexdigest()
    meta_2k = _base_meta(SIGN_XOR_D4, SIGN_XOR_D4)
    meta_2k["lut"]["lut_entries"] = 2048
    meta_2k["lut"]["sha256"] = p1_only_sha
    st_p, mp = _write(
        "vern_2k_lut",
        {
            "codebook_lut_u16": d4_p1_only,
            "w1_expert_rates": torch.tensor([5, 12], dtype=torch.uint8),
            "w2_expert_rates": torch.tensor([5, 5], dtype=torch.uint8),
        },
        meta_2k,
    )
    with pytest.raises(GateFailureError, match="4096"):
        proto.validate_shard_abi(st_p, mp, opts)

    # (b) Reserved rate IDs {2, 4} rejected
    for bad_r in (2, 4):
        st_p, mp = _write(
            f"reserved_{bad_r}",
            {
                "codebook_lut_u16": d2_lut,
                "w1_expert_rates": torch.tensor([bad_r, 5], dtype=torch.uint8),
                "w2_expert_rates": torch.tensor([5, 5], dtype=torch.uint8),
            },
            _base_meta(SIGN_XOR_D2, SIGN_XOR_D2),
        )
        with pytest.raises(GateFailureError, match="reserved"):
            proto.validate_shard_abi(st_p, mp, opts)

    # (c1) Tampered meta["lut"]["sha256"] rejected
    m_bad_sha = _base_meta(SIGN_XOR_D2, SIGN_XOR_D2)
    m_bad_sha["lut"]["sha256"] = "0" * 64
    st_p, mp = _write("bad_lut_sha", {"codebook_lut_u16": d2_lut}, m_bad_sha)
    with pytest.raises(GateFailureError, match="lut.sha256"):
        proto.validate_shard_abi(st_p, mp, opts)

    # (c2) Legacy "pair_msb" inside meta["lut"]["sign_xor_mode"] rejected
    m_bad_lut_sx = _base_meta(SIGN_XOR_D2, SIGN_XOR_D2)
    m_bad_lut_sx["lut"]["sign_xor_mode"] = "pair_msb"
    st_p, mp = _write("bad_lut_sx", {"codebook_lut_u16": d2_lut}, m_bad_lut_sx)
    with pytest.raises(GateFailureError, match="lut.sign_xor_mode"):
        proto.validate_shard_abi(st_p, mp, opts)

    # (d) Non-mapping w2_lut string rejected
    m_bad_w2_lut = _base_meta(SIGN_XOR_D2, SIGN_XOR_D4)
    m_bad_w2_lut["w2_lut"] = "not_a_dict_garbage"
    st_p, mp = _write(
        "bad_w2_lut_type",
        {"codebook_lut_u16": d2_lut, "w2_codebook_lut_u16": d4_full},
        m_bad_w2_lut,
    )
    with pytest.raises(GateFailureError, match="w2_lut must be a mapping"):
        proto.validate_shard_abi(st_p, mp, opts)

    # (e) Orphan w2_codebook_lut_u16 when w1_sx == w2_sx rejected
    st_p, mp = _write(
        "orphan_w2_lut",
        {"codebook_lut_u16": d2_lut, "w2_codebook_lut_u16": d2_lut.clone()},
        _base_meta(SIGN_XOR_D2, SIGN_XOR_D2),
    )
    with pytest.raises(GateFailureError, match="orphan w2_codebook_lut_u16"):
        proto.validate_shard_abi(st_p, mp, opts)

    # (f) w1_sx != sx rejected
    m_w1_ne_sx = _base_meta(SIGN_XOR_D2, SIGN_XOR_D2)
    m_w1_ne_sx["w1_sign_xor_mode"] = SIGN_XOR_D4
    st_p, mp = _write("w1_ne_sx", {"codebook_lut_u16": d2_lut}, m_w1_ne_sx)
    with pytest.raises(GateFailureError, match="w1_sign_xor_mode"):
        proto.validate_shard_abi(st_p, mp, opts)


def test_per_matrix_explicit_role_export_mismatch_and_mixed_delta_config(tmp_path: Path, monkeypatch) -> None:
    """Missing Test 5 (B3): explicit role kwarg in encode_matrix_batch, export_layer fail-closed on
    sign_xor_mode mismatch, and quantization_config_dict across w1=D2/w2=D4, w1=D4/w2=D2, & delta=2/3.
    """
    import quantkit.protocols.bvt as bvt_mod

    proto = get_protocol("bvt")
    opts_split = proto.parse_options({"profile": "flagship", "allow_split_w2_lut": True})
    luts = load_bvt_v4_luts()

    class _DummyCtx:
        device = torch.device("cpu")
        lut_p2_g = None
        rms_p2 = None

        def __init__(self) -> None:
            self.luts = luts

    seen_modes: list[str] = []

    def _fake_encode_batch(ctx, w_list, rid, ldlq_list, **kwargs):
        seen_modes.append(kwargs["sign_xor_mode"])
        sb = ALL_RATE_SB_BYTES[rid]
        out = []
        for w in w_list:
            n, k = int(w.shape[0]), int(w.shape[1])
            out.append(
                {
                    "codes_u8": np.zeros((n // 32, k // 64, sb), dtype=np.uint8),
                    "row_scale_fp16": torch.ones((n,), dtype=torch.float16),
                }
            )
        return out

    monkeypatch.setattr(bvt_mod, "encode_batch_matrices_n32k64", _fake_encode_batch)

    mixed_lp = LayerPlan(layer_idx=3, role_rates={"w13": [5, 5], "w2": [5, 9]})
    lctx = proto.prepare_layer(3, mixed_lp, opts_split)
    assert "current_role" not in lctx.state

    w_dummy = [torch.zeros((32, 128), dtype=torch.float32)]
    # Missing role on split-LUT layer fails closed
    with pytest.raises(ValueError, match="explicit role"):
        proto.encode_matrix_batch(_DummyCtx(), w_dummy, 5, [None], layer_ctx=lctx, options=opts_split)
    # Explicit role="w13" -> D2, explicit role="w2" -> D4 (even for single-plane rate 5!)
    enc_w1 = proto.encode_matrix_batch(_DummyCtx(), w_dummy, 5, [None], role="w13", layer_ctx=lctx, options=opts_split)
    enc_w2 = proto.encode_matrix_batch(_DummyCtx(), w_dummy, 5, [None], role="w2", layer_ctx=lctx, options=opts_split)
    assert seen_modes == [SIGN_XOR_D2, SIGN_XOR_D4]
    assert enc_w1[0].metadata["sign_xor_mode"] == SIGN_XOR_D2
    assert enc_w2[0].metadata["sign_xor_mode"] == SIGN_XOR_D4

    # export_layer rejects EncodedMatrix whose metadata sign_xor_mode disagrees with layer_ctx
    spec = ModelSpec(
        model_id="test-mixed",
        model_type="glm_loop",
        architectures=("GlmLoopForCausalLM",),
        num_layers=2,
        quant_layers=(0, 1),
        loop_layers=(),
        mtp_layers=(),
        h_dim=128,
        i_full=128,
        tp_size=1,
        i_local=128,
        num_experts=2,
        top_k=1,
    )

    def _mk(rid: int, rows: int, cols: int, sx: str) -> EncodedMatrix:
        return EncodedMatrix(
            rate_id=rid,
            shape=(rows, cols),
            tensors={
                "codes_u8": torch.zeros((rows // 32, cols // 64, ALL_RATE_SB_BYTES[rid]), dtype=torch.uint8),
                "row_scale_fp16": torch.ones((rows,), dtype=torch.float16),
            },
            w_hat=torch.zeros((rows, cols)),
            w_hat_transform=torch.zeros((rows, cols)),
            metadata={"sign_xor_mode": sx, "n_k32_valid": cols // 32},
        )

    with pytest.raises(ValueError, match="sign_xor_mode"):
        proto.export_layer(
            layer_idx=0,
            block=QuantBlock(layer_idx=0, activation="silu", swiglu_limit=None),
            encoded_by_linear={
                "w13": [_mk(5, 256, 128, SIGN_XOR_D2), _mk(5, 256, 128, SIGN_XOR_D2)],
                "w2": [_mk(5, 128, 128, SIGN_XOR_D2), _mk(9, 128, 128, SIGN_XOR_D4)],  # wrong D2 on w2[0]!
            },
            tp_size=1,
            out_dir=tmp_path / "bad_export",
            layer_ctx=lctx,
            model_spec=spec,
            encode_hash="h_bad",
            options=opts_split,
        )

    # w1=D4 (delta=2 rate 12) + w2=D2 (single-plane) -> non-conflated SHAs in quantization_config_dict!
    lp_w1d4 = LayerPlan(layer_idx=0, role_rates={"w13": [12, 5], "w2": [5, 5]})
    lctx_w1d4 = proto.prepare_layer(0, lp_w1d4, opts_split)
    art_w1d4 = proto.export_layer(
        layer_idx=0,
        block=QuantBlock(layer_idx=0, activation="silu", swiglu_limit=None),
        encoded_by_linear={
            "w13": [_mk(12, 256, 128, SIGN_XOR_D4), _mk(5, 256, 128, SIGN_XOR_D4)],
            "w2": [_mk(5, 128, 128, SIGN_XOR_D2), _mk(5, 128, 128, SIGN_XOR_D2)],
        },
        tp_size=1,
        out_dir=tmp_path / "w1d4_shards",
        layer_ctx=lctx_w1d4,
        model_spec=spec,
        encode_hash="h_w1d4",
        options=opts_split,
    )
    qcfg_w1d4 = proto.quantization_config_dict([art_w1d4], {"realized_eff_bpw": 3.5}, spec, opts_split)
    assert qcfg_w1d4["lut_plane1_sha256"] == SHA256_P1_4K_D4
    assert qcfg_w1d4["lut_plane2_sha256"] == SHA256_P2_4K_D4
    assert qcfg_w1d4["w2_lut_plane1_sha256"] == SHA256_P1_8K_D2
    assert qcfg_w1d4["w2_lut_plane2_sha256"] is None
    assert qcfg_w1d4["vernier_delta"] == 2
    assert qcfg_w1d4["vernier_rate_deltas"] == {"12": 2}

    # Mixed delta=2 (L0 rate 12) + delta=3 (L1 rate 9) -> vernier_delta=None + vernier_rate_deltas map!
    lp_w2d4 = LayerPlan(layer_idx=1, role_rates={"w13": [5, 5], "w2": [9, 5]})
    lctx_w2d4 = proto.prepare_layer(1, lp_w2d4, opts_split)
    art_w2d4 = proto.export_layer(
        layer_idx=1,
        block=QuantBlock(layer_idx=1, activation="silu", swiglu_limit=None),
        encoded_by_linear={
            "w13": [_mk(5, 256, 128, SIGN_XOR_D2), _mk(5, 256, 128, SIGN_XOR_D2)],
            "w2": [_mk(9, 128, 128, SIGN_XOR_D4), _mk(5, 128, 128, SIGN_XOR_D4)],
        },
        tp_size=1,
        out_dir=tmp_path / "w2d4_shards",
        layer_ctx=lctx_w2d4,
        model_spec=spec,
        encode_hash="h_w2d4",
        options=opts_split,
    )
    qcfg_mix = proto.quantization_config_dict([art_w1d4, art_w2d4], {"realized_eff_bpw": 3.8}, spec, opts_split)
    assert qcfg_mix["vernier_delta"] is None
    assert qcfg_mix["vernier_rate_deltas"] == {"9": 3, "12": 2}
    assert qcfg_mix["lut_plane1_sha256"] == "per_layer"
    assert qcfg_mix["w2_lut_plane1_sha256"] == "per_layer"


def test_quantkit_e2e_sub_block_size_256_tp_commutation_and_fingerprint(tmp_path: Path) -> None:
    """Missing Test 6 (B5): HessianAndTransformEngine with TransformConfig(free_swiglu_sub_block_size=256)
    produces tp=1 permuted weights commuting bit-exactly (0.0) with tp=2,4,8 slicing and updates encode_hash.
    """
    from dataclasses import asdict

    from quantkit.config import RunFingerprint, TransformConfig
    from quantkit.core.protocol import QuantProtocol
    from quantkit.core.transforms import HessianAndTransformEngine
    from quantkit.core.types import (
        LayerBank,
        LayerContext,
        LinearSpec,
        QuantizedLayerArtifact,
        RatePoint,
        RuntimeCompatibility,
        TransformConstraints,
    )

    class _IdentityProto(QuantProtocol):
        name = "identity_perm_test"
        abi_version = "test_v1"

        def parse_options(self, raw_opts):
            return dict(raw_opts)

        def abi_fingerprint(self, options):
            return "fp"

        def rate_menu(self, options):
            return [RatePoint(rate_id=5, label="R300", code_bpw=3.0, n01_mse=0.01775)]

        def overhead_bpw(self, rate_id, rows, cols, options):
            return 0.0

        def transform_constraints(self, options):
            return TransformConstraints(
                n_multiple=32,
                k_multiple=128,
                allowed_free_perm_block_sizes=(128,),
                supports_hessian_ldlq=False,
                supports_row_fisher_weights=False,
                supports_scalar_beta_fold=False,
                requires_tp_sharding=True,
                scale_group_size=None,
                allows_bilinear_gauge=False,
            )

        def runtime_compatibility(self, options):
            return RuntimeCompatibility(engines=("test",), min_compute_capability=(8, 0), hf_quant_method="test")

        def create_context(self, device, cache_dir, options):
            return None

        def encode_matrix_batch(
            self, ctx, w_list, rate_id, prepped_hessians, row_weights=None, *, role=None, layer_ctx=None, options
        ):
            return [
                EncodedMatrix(
                    rate_id=rate_id,
                    shape=(int(w.shape[0]), int(w.shape[1])),
                    tensors={"w": w.detach().cpu().clone()},
                    w_hat=w.detach().clone(),
                    w_hat_transform=w.detach().clone(),
                    metadata={"role": role},
                )
                for w in w_list
            ]

        def unpack_matrix_oracle(self, ctx, encoded, *, layer_ctx=None, options):
            return encoded.w_hat_transform, encoded.w_hat

        def export_layer(self, layer_idx, block, encoded_by_linear, tp_size, out_dir, *, layer_ctx, model_spec, encode_hash, options):
            return QuantizedLayerArtifact(layer_idx, tp_size, [], [], {}, encode_hash)

        def validate_shard_abi(self, shard_path, meta_path, options):
            return None

        def quantization_config_dict(self, layer_artifacts, alloc_summary, model_spec, options):
            return {}

    torch.manual_seed(256)
    h_dim, i_full, n_exp = 128, 2048, 2
    wg = torch.randn(n_exp, i_full, h_dim)
    wu = torch.randn(n_exp, i_full, h_dim)
    wd = torch.randn(n_exp, h_dim, i_full)
    x_bank = torch.randn(64, h_dim)
    route_ids = torch.zeros(64, 1, dtype=torch.int64)
    route_ids[32:] = 1

    def _run_tp(tp_size: int) -> tuple[torch.Tensor, list[torch.Tensor], LayerContext]:
        proto = _IdentityProto()
        t_cfg = TransformConfig(
            free_swiglu_perm=True,
            free_swiglu_snake=True,
            free_swiglu_sub_block_size=256,
            output_fisher=False,
            beta_fold=False,
        )
        engine = HessianAndTransformEngine(protocol=proto, protocol_options={}, transform_cfg=t_cfg)
        spec = ModelSpec(
            model_id="test-256",
            model_type="mixtral",
            architectures=("MixtralForCausalLM",),
            num_layers=1,
            quant_layers=(0,),
            loop_layers=(),
            mtp_layers=(),
            h_dim=h_dim,
            i_full=i_full,
            tp_size=tp_size,
            i_local=i_full // tp_size,
            num_experts=n_exp,
            top_k=1,
        )
        blk = QuantBlock(
            layer_idx=0,
            linears={
                "gate": LinearSpec("gate", wg.clone(), "w13"),
                "up": LinearSpec("up", wu.clone(), "w13"),
                "down": LinearSpec("down", wd.clone(), "w2"),
            },
            activation="silu",
            swiglu_limit=None,
        )
        bank = LayerBank(layer_idx=0, x_cpu=x_bank, route_ids=route_ids)
        lp = LayerPlan(layer_idx=0, role_rates={"w13": [5, 5], "w2": [5, 5]})
        lctx = LayerContext(layer_idx=0, protocol_name=proto.name)
        res = engine.encode_swiglu_moe_block(
            ctx=None, block=blk, bank=bank, layer_plan=lp, layer_ctx=lctx, model_spec=spec, device=torch.device("cpu")
        )
        return (
            torch.stack([e.w_hat for e in res.encoded_by_linear["w13"]], dim=0),
            [e.w_hat for e in res.encoded_by_linear["w2"]],
            lctx,
        )

    w13_tp1, w2_tp1, lctx_tp1 = _run_tp(1)
    assert lctx_tp1.state["free_swiglu_sub_block_size"] == 256
    assert lctx_tp1.state["free_swiglu_perm_block_size"] == 128

    for tp in (2, 4, 8):
        w13_tp, w2_tp, _ = _run_tp(tp)
        # Bit-exact 0.0e+00 commutation on W13 (gate + up) and W2 across every TP rank!
        assert float((w13_tp1 - w13_tp).abs().max().item()) == 0.0
        i_sub = i_full // tp
        for e in range(n_exp):
            for r in range(tp):
                w2_slice_from_tp1 = w2_tp1[e][:, r * i_sub : (r + 1) * i_sub]
                assert float((w2_slice_from_tp1 - w2_tp[e * tp + r]).abs().max().item()) == 0.0

    # Verify RunFingerprint.encode_hash changes when free_swiglu_sub_block_size changes
    common = dict(
        model_digest="m",
        calib_dataset="d",
        mix_canonical={},
        sidecar_manifest_sha=None,
        tokenizer_digest="t",
        chat_template_digest="c",
        effort_map=None,
        trust_remote_code=False,
        seq_len=512,
        target_seqs=8,
        seed=1,
        adapter_name="a",
        adapter_version="1",
        protocol_name="bvt",
        protocol_abi_hash="p",
        target_bpw=3.3,
        tp=1,
        allocator_policy={},
        sensitivity_sha=None,
        protocol_options={},
        lut_digests={},
        kernel_source_sha="k",
        cuda_arch="sm_120a",
    )
    fp_none = RunFingerprint.compute(transform_config=asdict(TransformConfig()), **common)
    fp_256 = RunFingerprint.compute(transform_config=asdict(TransformConfig(free_swiglu_sub_block_size=256)), **common)
    assert fp_none.encode_hash != fp_256.encode_hash


def test_turbo_codec_fail_closed_precomp_G_and_ldlq_coding_gain_scale_invariance() -> None:
    """Missing Test 7 (B4, S2, S4, S7): fail-closed sign_xor_mode & grid_ctas, precompute_ldlq_propagation_G
    parity across K in {64,128,256}, compute_ldlq_coding_gain scale-invariance down to 1e-18 & indefinite H,
    and unpack_n32k64_to_w_hat odd n_k32_valid guard.
    """
    from bvt.turbo_codec import (
        BvtV4EncoderContext,
        encode_batch_matrices_n32k64,
        precompute_ldlq_propagation_G,
    )

    # 1) Fail-closed grid_ctas <= 0 in BvtV4EncoderContext.__init__
    with pytest.raises(ValueError, match="grid_ctas"):
        BvtV4EncoderContext(torch.device("cpu"), so_path="/nonexistent.so", grid_ctas=0)

    # 2) Fail-closed sign_xor_mode="pair_msb" in encode_batch_matrices_n32k64 (for B=2 and B=1)
    w_dummy = torch.zeros((32, 128), dtype=torch.float32)
    with pytest.raises(ValueError, match="sign_xor_mode"):
        encode_batch_matrices_n32k64(
            None, [w_dummy, w_dummy], 5, [None, None], sign_xor_mode="pair_msb"  # type: ignore[arg-type]
        )

    # 3) precompute_ldlq_propagation_G matches solve_triangular across K in {64, 128, 256} (FP32 & FP64)
    torch.manual_seed(99)
    for K in (64, 128, 256):
        for dtype in (torch.float32, torch.float64):
            A = torch.randn(3, K, K, dtype=dtype)
            H = torch.bmm(A.transpose(-1, -2), A) + 0.5 * torch.eye(K, dtype=dtype).unsqueeze(0)
            U_b = torch.linalg.cholesky(H, upper=True)
            G_b = precompute_ldlq_propagation_G(U_b)
            assert G_b.dtype == dtype and G_b.shape == (3, K - 32, K)
            err = torch.randn(3, 16, 32, dtype=dtype)
            for b in range(K // 32 - 1):
                c0, c1 = b * 32, (b + 1) * 32
                ref_u = torch.linalg.solve_triangular(
                    U_b[:, c0:c1, c0:c1].transpose(-1, -2), err.transpose(-1, -2), upper=False
                ).transpose(-1, -2)
                ref_prop = torch.bmm(ref_u, U_b[:, c0:c1, c1:])
                got_prop = torch.bmm(err, G_b[:, c0:c1, c1:])
                tol = 1e-11 if dtype == torch.float64 else 1e-4
                assert float((got_prop - ref_prop).abs().max().item()) < tol

    for bad_shape in ((2, 32, 32), (2, 48, 48), (2, 64, 128)):
        with pytest.raises(ValueError):
            precompute_ldlq_propagation_G(torch.zeros(*bad_shape))

    # 4) compute_ldlq_coding_gain: exact scale invariance down to 1e-18 * H & mildly indefinite H
    v_low = torch.randn(16, 2, dtype=torch.float64)
    h_low = v_low @ v_low.T
    alpha_1 = compute_ldlq_coding_gain(h_low, damp=0.05)
    alpha_tiny = compute_ldlq_coding_gain(1e-18 * h_low, damp=0.05)
    assert abs(alpha_1 - alpha_tiny) < 1e-12
    h_indef = h_low.clone()
    h_indef[0, 0] -= 0.02 * float(torch.diagonal(h_low).mean().item())
    alpha_indef = compute_ldlq_coding_gain(h_indef, damp=0.0)
    assert 0.0 < alpha_indef <= 1.0 and math.isfinite(alpha_indef)

    # 5) unpack_n32k64_to_w_hat rejects n_k32_valid % 4 != 0 cleanly with ValueError
    luts = load_bvt_v4_luts()
    with pytest.raises(ValueError, match="multiple of 128"):
        unpack_n32k64_to_w_hat(
            np.zeros((1, 4, ALL_RATE_SB_BYTES[5]), dtype=np.uint8),
            np.ones((32,), dtype=np.float16),
            5,
            luts=luts,
            n_k32_valid=7,
        )


# ---------------------------------------------------------------------------
# 8. Per-Token Median (`agg="token_median"`) Backward-Fisher Robustness
# ---------------------------------------------------------------------------

def test_backward_fisher_token_median_spike_invariance_vs_mean() -> None:
    """Verify default `agg="token_median"` stays invariant (< 5% vs spike-free GT, L0 < L1)
    when 1% of tokens suffer a 100,000x gradient-squared spike in Layer 0, whereas `agg="mean"`
    inverts L0 > L1 by > 100x.
    """
    torch.manual_seed(20270102)

    class _SpikeGradOnMask(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx, x: torch.Tensor, mask: torch.Tensor, grad_scale: float
        ) -> torch.Tensor:
            ctx.save_for_backward(mask)
            ctx.grad_scale = float(grad_scale)
            return x

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            (mask,) = ctx.saved_tensors
            scale = torch.where(
                mask.unsqueeze(-1),
                torch.full_like(grad_output, ctx.grad_scale),
                torch.ones_like(grad_output),
            )
            return grad_output * scale, None, None

    class _TwoLayerSpikeModel(torch.nn.Module):
        def __init__(self, d: int = 16, v: int = 24) -> None:
            super().__init__()
            self.l0 = torch.nn.Linear(d, d, bias=False)
            self.l1 = torch.nn.Linear(d, d, bias=False)
            self.head = torch.nn.Linear(d, v, bias=False)
            with torch.no_grad():
                # True sensitivity: L1 is strictly larger than L0 (~4x)
                self.l0.weight.mul_(0.55)
                self.l1.weight.mul_(1.25)
                self.head.weight.mul_(1.2)

        def forward(
            self, x: torch.Tensor, spike_mask: torch.Tensor, spike_grad_scale: float
        ) -> torch.Tensor:
            h0 = x + self.l0(x)
            if spike_grad_scale != 1.0:
                h0 = _SpikeGradOnMask.apply(h0, spike_mask, spike_grad_scale)
            h1 = h0 + self.l1(h0)
            return self.head(h1)

    model = _TwoLayerSpikeModel()
    # 400 tokens total -> 4 tokens (exact 1%) carry a 100,000x Fisher spike (grad * sqrt(1e5)) in L0
    x_batch = torch.randn(4, 100, 16)
    spike_mask = torch.zeros(4, 100, dtype=torch.bool)
    spike_mask[:, 17] = True
    assert int(spike_mask.sum().item()) == 4

    layer_mods = {0: {"l0": model.l0}, 1: {"l1": model.l1}}
    spike_grad_scale = math.sqrt(100_000.0)

    # Spike-free ground truth (default agg="token_median")
    res_gt = compute_backward_fisher_sensitivity(
        layer_mods,
        [x_batch],
        lambda x: model(x.detach().requires_grad_(True), spike_mask, 1.0),
        freeze_model=model,
        n_draws=4,
        seed=2026,
    )
    assert res_gt.agg == "token_median"
    assert res_gt.raw_layer_fisher[0] < res_gt.raw_layer_fisher[1]

    # Spiked run under default agg="token_median"
    res_med = compute_backward_fisher_sensitivity(
        layer_mods,
        [x_batch],
        lambda x: model(x.detach().requires_grad_(True), spike_mask, spike_grad_scale),
        freeze_model=model,
        n_draws=4,
        seed=2026,
    )
    # Spiked run under legacy agg="mean"
    res_mean = compute_backward_fisher_sensitivity(
        layer_mods,
        [x_batch],
        lambda x: model(x.detach().requires_grad_(True), spike_mask, spike_grad_scale),
        freeze_model=model,
        agg="mean",
        n_draws=4,
        seed=2026,
    )

    # Legacy agg="mean" catastrophically inverts L0 > L1 by > 100x!
    assert res_mean.agg == "mean"
    assert res_mean.raw_layer_fisher[0] > 100.0 * res_mean.raw_layer_fisher[1], (
        f"Expected agg='mean' inversion >100x, got L0={res_mean.raw_layer_fisher[0]:.4e}, "
        f"L1={res_mean.raw_layer_fisher[1]:.4e}"
    )
    assert res_mean.layers[0].mean_to_median_ratio is None

    # Default agg="token_median" stays strictly invariant: L0 < L1 and within < 5% of spike-free GT!
    assert res_med.agg == "token_median"
    assert res_med.raw_layer_fisher[0] < res_med.raw_layer_fisher[1]
    for lay in (0, 1):
        rel_diff = abs(res_med.raw_layer_fisher[lay] - res_gt.raw_layer_fisher[lay]) / res_gt.raw_layer_fisher[lay]
        assert rel_diff < 0.05, f"Layer {lay} token_median drifted {rel_diff:.4f} vs spike-free GT"
    # Diagnostic metadata cleanly exposes the L0 tail explosion
    assert res_med.layers[0].mean_to_median_ratio is not None
    assert res_med.layers[0].mean_to_median_ratio > 100.0
    assert res_med.layers[0].p99_to_median_ratio is not None
    assert res_med.layers[1].mean_to_median_ratio is not None
    assert res_med.layers[1].mean_to_median_ratio < 10.0


def test_backward_fisher_token_median_valid_mask_excludes_padded_tokens() -> None:
    """Verify `valid_mask` strictly excludes masked/padded tokens from the `token_median` pool."""
    torch.manual_seed(4242)
    l0 = torch.nn.Linear(12, 12, bias=False)
    l1 = torch.nn.Linear(12, 12, bias=False)
    head = torch.nn.Linear(12, 16, bias=False)
    model = torch.nn.Sequential(l0, torch.nn.SiLU(), l1, head)
    layer_mods = {0: {"l0": l0}, 1: {"l1": l1}}

    # B=1 keeps prefix Rademacher RNG draws aligned between T=4 and T=16 (75% padded!)
    x_valid = torch.randn(1, 4, 12)
    x_padded = torch.zeros(1, 16, 12)
    x_padded[:, :4, :] = x_valid
    x_padded[:, 4:, :] = 500.0
    valid_mask = torch.zeros(1, 16, dtype=torch.bool)
    valid_mask[:, :4] = True

    res_unpadded = compute_backward_fisher_sensitivity(
        layer_mods,
        [x_valid],
        lambda x: model(x.detach().requires_grad_(True)),
        freeze_model=model,
        agg="token_median",
        n_draws=2,
        seed=99,
    )
    res_padded = compute_backward_fisher_sensitivity(
        layer_mods,
        [x_padded],
        lambda x: (model(x.detach().requires_grad_(True)), valid_mask),
        freeze_model=model,
        agg="token_median",
        n_draws=2,
        seed=99,
    )

    assert res_padded.n_tokens == res_unpadded.n_tokens == 8
    for lay in (0, 1):
        assert res_padded.raw_layer_fisher[lay] > 1e-4
        rel = (
            abs(res_padded.raw_layer_fisher[lay] - res_unpadded.raw_layer_fisher[lay])
            / res_unpadded.raw_layer_fisher[lay]
        )
        assert rel < 1e-5, f"Layer {lay} padded vs unpadded token_median mismatch: rel={rel:.3e}"

    # Multi-sequence (B=2) invariance to arbitrary garbage in padded slots
    x_b2_clean = torch.zeros(2, 16, 12)
    x_b2_clean[:, :4, :] = torch.randn(2, 4, 12)
    x_b2_garbage = x_b2_clean.clone()
    x_b2_garbage[:, 4:, :] = 500.0
    vm_b2 = torch.zeros(2, 16, dtype=torch.bool)
    vm_b2[:, :4] = True

    res_b2_clean = compute_backward_fisher_sensitivity(
        layer_mods,
        [x_b2_clean],
        lambda x: (model(x.detach().requires_grad_(True)), vm_b2),
        freeze_model=model,
        agg="token_median",
        n_draws=2,
        seed=101,
    )
    res_b2_garbage = compute_backward_fisher_sensitivity(
        layer_mods,
        [x_b2_garbage],
        lambda x: (model(x.detach().requires_grad_(True)), vm_b2),
        freeze_model=model,
        agg="token_median",
        n_draws=2,
        seed=101,
    )
    for lay in (0, 1):
        assert res_b2_garbage.raw_layer_fisher[lay] > 1e-4
        assert (
            abs(res_b2_clean.raw_layer_fisher[lay] - res_b2_garbage.raw_layer_fisher[lay])
            < 1e-6
        )

    # Direct BackwardFisherHookManager check: token sample pool contains ONLY active tokens
    with BackwardFisherHookManager(layer_mods, freeze_model=model, agg="token_median") as mgr:
        logits = model(x_b2_garbage.detach().requires_grad_(True))
        loss, n_val = fisher_pseudo_loss(
            logits, valid_mask=vm_b2, generator=torch.Generator().manual_seed(7)
        )
        assert n_val == 8
        loss.backward()
        mgr.commit_step()
        assert mgr.get_matrix_token_samples(0, "l0").numel() == 8
        assert mgr.get_matrix_token_samples(1, "l1").numel() == 8


def test_backward_fisher_invalid_agg_and_json_roundtrip(tmp_path: Path) -> None:
    """Verify invalid `agg` raises ValueError fail-closed and `token_median` JSON roundtrips cleanly."""
    from quantkit.core.allocator import LoadedSensitivityJsonProfile

    torch.manual_seed(1337)
    l0 = torch.nn.Linear(16, 16, bias=False)
    l1 = torch.nn.Linear(16, 16, bias=False)
    head = torch.nn.Linear(16, 20, bias=False)
    with torch.no_grad():
        l0.weight.mul_(0.5)
        l1.weight.mul_(1.5)
    model = torch.nn.Sequential(l0, torch.nn.SiLU(), l1, head)
    layer_mods = {0: {"l0": l0}, 1: {"l1": l1}}
    x_b = torch.randn(2, 16, 16)

    with pytest.raises(ValueError, match="Unsupported agg"):
        BackwardFisherHookManager(layer_mods, agg="bogus")

    with pytest.raises(ValueError, match="Unsupported agg"):
        compute_backward_fisher_sensitivity(
            layer_mods,
            [x_b],
            lambda x: model(x.detach().requires_grad_(True)),
            freeze_model=model,
            agg="bogus",
        )

    res = compute_backward_fisher_sensitivity(
        layer_mods,
        [x_b],
        lambda x: model(x.detach().requires_grad_(True)),
        freeze_model=model,
        n_draws=2,
        seed=55,
    )
    payload = res.to_sensitivity_json()
    assert payload["method"] == "backward_fisher_weight_space_v42"
    assert payload["agg"] == "token_median"
    for lay_k in ("0", "1"):
        assert "mean_to_median_ratio" in payload["layers"][lay_k]
        assert "p99_to_median_ratio" in payload["layers"][lay_k]

    sens_p = tmp_path / "layer_sensitivity_tokmed.json"
    sens_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    spec = ModelSpec(
        model_id="toy-tokmed",
        model_type="llama",
        architectures=("LlamaForCausalLM",),
        num_layers=2,
        quant_layers=(0, 1),
        loop_layers=(),
        mtp_layers=(),
        h_dim=128,
        i_full=128,
        tp_size=1,
        i_local=128,
        num_experts=1,
        top_k=1,
    )
    prof_res = LoadedSensitivityJsonProfile().compute(
        [0, 1],
        spec,
        AllocatorPolicy(depth_profile="backward_fisher", sensitivity_path=str(sens_p)),
        [],
    )
    for lay in (0, 1):
        assert abs(prof_res.layer_weights[lay] - res.layer_sensitivity[lay]) < 1e-6

    proto = get_protocol("bvt")
    opts = proto.parse_options({})
    plan = solve_joint_kkt_allocation(
        protocol=proto,
        model_spec=spec,
        route_counts={0: [1.0], 1: [1.0]},
        target_bpw=3.0,
        policy=AllocatorPolicy(depth_profile="backward_fisher", sensitivity_path=str(sens_p)),
        protocol_options=opts,
    )
    assert plan.summary["depth_profile"] == "loaded_json"
    assert plan.realized_eff_bpw <= 3.0 + 1e-4


def test_backward_fisher_routed_moe_padding_and_cold_expert() -> None:
    """B1 & S5 regression: routed MoE [N_routed, D] with 75% uniform padding, 25% <pad>-concentrated
    routing to e0, and cold unrouted experts never collapses active experts to 0.0.
    """
    torch.manual_seed(202702)

    class _HybridDenseMoE(torch.nn.Module):
        def __init__(self, d: int = 16, v: int = 24, n_exp: int = 4) -> None:
            super().__init__()
            self.dense = torch.nn.Linear(d, d, bias=False)
            self.experts = torch.nn.ModuleList(
                [torch.nn.Linear(d, d, bias=False) for _ in range(n_exp)]
            )
            self.head = torch.nn.Linear(d, v, bias=False)
            # Clone identical weights into all experts so L0 and L1 have comparable scale
            with torch.no_grad():
                for exp in self.experts:
                    exp.weight.copy_(self.dense.weight)

        def forward(self, x: torch.Tensor, route_idx: torch.Tensor) -> torch.Tensor:
            b, t, d = x.shape
            h = x + self.dense(x)
            flat_h = h.reshape(b * t, d)
            flat_r = route_idx.reshape(b * t)
            moe_out = torch.zeros_like(flat_h)
            for e_id, exp in enumerate(self.experts):
                pos = torch.nonzero(flat_r == e_id, as_tuple=False).squeeze(-1)
                if pos.numel() > 0:
                    moe_out = moe_out.index_add(0, pos, exp(flat_h.index_select(0, pos)))
            return self.head((flat_h + moe_out).reshape(b, t, d))

    model = _HybridDenseMoE()
    layer_mods = {
        0: {"dense": model.dense},
        1: {f"e{i}": model.experts[i] for i in range(4)},
    }

    # 1) 75% uniform padding (T=32, only 8 valid tokens): router dispatches ALL tokens including pads!
    x_unpad = torch.randn(2, 8, 16)
    r_unpad = torch.arange(16).reshape(2, 8) % 4
    x_pad75 = torch.zeros(2, 32, 16)
    x_pad75[:, :8, :] = x_unpad
    x_pad75[:, 8:, :] = 25.0
    r_pad75 = torch.arange(64).reshape(2, 32) % 4
    vm_pad75 = torch.zeros(2, 32, dtype=torch.bool)
    vm_pad75[:, :8] = True

    res_unpad = compute_backward_fisher_sensitivity(
        layer_mods,
        [(x_unpad, r_unpad)],
        lambda b: model(b[0].detach().requires_grad_(True), b[1]),
        freeze_model=model,
        n_draws=4,
        seed=17,
    )
    res_pad75 = compute_backward_fisher_sensitivity(
        layer_mods,
        [(x_pad75, r_pad75)],
        lambda b: (model(b[0].detach().requires_grad_(True), b[1]), vm_pad75),
        freeze_model=model,
        n_draws=4,
        seed=17,
    )
    # Neither L1 nor any active expert collapses to 0.0 / eps!
    assert res_pad75.raw_layer_fisher[1] > 0.25 * res_unpad.raw_layer_fisher[1]
    for e_name in ("e0", "e1", "e2", "e3"):
        assert res_pad75.layers[1].matrix_fisher[e_name] > 1e-4

    # 2) 25% global padding where ALL <pad> tokens concentrate on expert e0
    x_pad25 = torch.randn(2, 16, 16)
    r_pad25 = torch.arange(32).reshape(2, 16) % 4
    r_pad25[:, 12:] = 0  # Every padded token routes strictly to e0!
    vm_pad25 = torch.zeros(2, 16, dtype=torch.bool)
    vm_pad25[:, :12] = True
    res_pad25 = compute_backward_fisher_sensitivity(
        layer_mods,
        [(x_pad25, r_pad25)],
        lambda b: (model(b[0].detach().requires_grad_(True), b[1]), vm_pad25),
        freeze_model=model,
        n_draws=4,
        seed=19,
    )
    assert res_pad25.layers[1].matrix_fisher["e0"] > 1e-4
    # e0 should remain on the same scale as e1..e3 (never zeroed out!)
    peer_mean = sum(res_pad25.layers[1].matrix_fisher[f"e{i}"] for i in (1, 2, 3)) / 3.0
    assert res_pad25.layers[1].matrix_fisher["e0"] > 0.25 * peer_mean

    # 3) Cold unrouted expert e3 (0 routed tokens) -> 0.0 cleanly; all-cold layer -> ratios are None
    r_cold = torch.arange(16).reshape(2, 8) % 3  # routes only to e0, e1, e2; e3 gets 0 tokens
    res_cold = compute_backward_fisher_sensitivity(
        layer_mods,
        [(x_unpad, r_cold)],
        lambda b: model(b[0].detach().requires_grad_(True), b[1]),
        freeze_model=model,
        n_draws=2,
        seed=23,
    )
    assert res_cold.layers[1].matrix_fisher["e3"] == 0.0
    assert res_cold.layers[1].matrix_fisher["e0"] > 1e-4

    # Layer tracking ONLY the cold expert e3 has raw_fisher == eps and None diagnostic ratios
    res_all_cold = compute_backward_fisher_sensitivity(
        {0: {"dense": model.dense}, 1: {"e3": model.experts[3]}},
        [(x_unpad, r_cold)],
        lambda b: model(b[0].detach().requires_grad_(True), b[1]),
        freeze_model=model,
        n_draws=2,
        seed=23,
    )
    assert res_all_cold.layers[1].matrix_fisher["e3"] == 0.0
    assert res_all_cold.layers[1].mean_to_median_ratio is None
    assert res_all_cold.layers[1].p99_to_median_ratio is None


def test_backward_fisher_looped_routed_moe_no_shape_coincidence() -> None:
    """B3 regression: looped routed MoE [N_routed, D] executing C0 + C1 never adds unrelated tokens
    when N_0 == N_1, has no discontinuity between N_0 == N_1 and N_0 != N_1, and preserves exact
    per-cycle sample counts across mixed batches.
    """
    torch.manual_seed(202703)
    d, v = 16, 20

    class _LoopedRoutedMoE(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.e0 = torch.nn.Linear(d, d, bias=False)
            self.e1 = torch.nn.Linear(d, d, bias=False)
            self.head = torch.nn.Linear(d, v, bias=False)

        def _moe_step(self, h: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
            b, t, dd = h.shape
            fh = h.reshape(b * t, dd)
            fr = r.reshape(b * t)
            out = torch.zeros_like(fh)
            for idx, mod in ((0, self.e0), (1, self.e1)):
                pos = torch.nonzero(fr == idx, as_tuple=False).squeeze(-1)
                if pos.numel() > 0:
                    out = out.index_add(0, pos, mod(fh.index_select(0, pos)))
            return (fh + out).reshape(b, t, dd)

        def forward(self, x: torch.Tensor, r_c0: torch.Tensor, r_c1: torch.Tensor) -> torch.Tensor:
            # Physical MoE executes Cycle 0 then Cycle 1 with independent routing
            h = self._moe_step(x, r_c0)
            h = self._moe_step(h, r_c1)
            return self.head(h)

    model = _LoopedRoutedMoE()
    layer_mods = {0: {"e0": model.e0, "e1": model.e1}}

    # 1) Mixed batches: Batch 0 has N_0 == N_1 == 5, Batch 1 has N_0 = 4, N_1 = 6
    x0 = torch.randn(1, 10, d)
    r0_c0 = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1]])
    r0_c1 = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]])
    x1 = torch.randn(1, 10, d)
    r1_c0 = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1, 1]])
    r1_c1 = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1]])

    with BackwardFisherHookManager(layer_mods, freeze_model=model, agg="token_median") as mgr:
        for xb, rc0, rc1 in ((x0, r0_c0, r0_c1), (x1, r1_c0, r1_c1)):
            logits = model(xb.detach().requires_grad_(True), rc0, rc1)
            loss, _ = fisher_pseudo_loss(logits, generator=torch.Generator().manual_seed(31))
            loss.backward()
            mgr.commit_step()
        # Exact forward-ordered per-cycle counts: C0 has 5+4=9, C1 has 5+6=11, total=20 (never 15!)
        assert mgr.get_matrix_token_samples(0, "e0", cycle=0).numel() == 9
        assert mgr.get_matrix_token_samples(0, "e0", cycle=1).numel() == 11
        assert mgr.get_matrix_token_samples(0, "e0").numel() == 20

    # 2) Heavy-tailed inputs: N_0 == N_1 (50, 50) vs N_0 = 51, N_1 = 49 has ZERO ~2x jump!
    x_ht = torch.randn(1, 100, d) * torch.exp(1.8 * torch.randn(1, 100, 1))
    r_eq_c0 = torch.zeros(1, 100, dtype=torch.long)
    r_eq_c0[:, 50:] = 1
    r_eq_c1 = torch.ones(1, 100, dtype=torch.long)
    r_eq_c1[:, 50:] = 0

    r_neq_c0 = r_eq_c0.clone()
    r_neq_c0[:, 50] = 0  # N_0 = 51
    r_neq_c1 = r_eq_c1.clone()
    r_neq_c1[:, 50] = 1  # N_1 = 49

    res_eq = compute_backward_fisher_sensitivity(
        layer_mods,
        [(x_ht, r_eq_c0, r_eq_c1)],
        lambda b: model(b[0].detach().requires_grad_(True), b[1], b[2]),
        freeze_model=model,
        n_draws=8,
        seed=55,
    )
    res_neq = compute_backward_fisher_sensitivity(
        layer_mods,
        [(x_ht, r_neq_c0, r_neq_c1)],
        lambda b: model(b[0].detach().requires_grad_(True), b[1], b[2]),
        freeze_model=model,
        n_draws=8,
        seed=55,
    )
    ratio = res_eq.layers[0].matrix_fisher["e0"] / res_neq.layers[0].matrix_fisher["e0"]
    assert 0.75 < ratio < 1.35, f"Unexpected N0==N1 vs N0!=N1 jump: ratio={ratio:.3f}"


def test_backward_fisher_numerical_safety_and_exception_cleanup() -> None:
    """S1 & S4 regression: masked-pad 0.0*inf=NaN safety, FP64 loop sum overflow safety
    (strict RFC 8259 JSON allow_nan=False), FP64 matrix_sums safety, and exception cleanup.
    """
    torch.manual_seed(202704)
    l0 = torch.nn.Linear(12, 12, bias=False)
    head = torch.nn.Linear(12, 16, bias=False)
    model = torch.nn.Sequential(l0, torch.nn.SiLU(), head)
    layer_mods = {0: {"l0": l0}}

    # 1) S1a: Masked-out trailing pad with 1e25 (x_n2 = +inf, g_w = 0.0) must NOT trigger 0*inf=NaN!
    x_clean = torch.zeros(2, 8, 12)
    x_clean[:, :4, :] = torch.randn(2, 4, 12)
    x_inf_pad = x_clean.clone()
    x_inf_pad[:, 4:, :] = 1e25  # x_n2 == +inf on padded tokens!
    vm = torch.zeros(2, 8, dtype=torch.bool)
    vm[:, :4] = True

    for agg_mode in ("token_median", "mean"):
        r_clean = compute_backward_fisher_sensitivity(
            layer_mods,
            [x_clean],
            lambda x: (model(x.detach().requires_grad_(True)), vm),
            freeze_model=model,
            agg=agg_mode,
            seed=11,
        )
        r_inf = compute_backward_fisher_sensitivity(
            layer_mods,
            [x_inf_pad],
            lambda x: (model(x.detach().requires_grad_(True)), vm),
            freeze_model=model,
            agg=agg_mode,
            seed=11,
        )
        assert math.isfinite(r_inf.raw_layer_fisher[0])
        assert abs(r_inf.raw_layer_fisher[0] - r_clean.raw_layer_fisher[0]) < 1e-6

    # 2) S1b + S1c + B3: Looped dense layer with ~2e38 FP32 spike in BOTH C0 and C1
    #    must stay finite in FP64 loop sum & matrix_sums and emit strict RFC 8259 JSON!
    class _ScaleGradMask(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, mask: torch.Tensor, s: float) -> torch.Tensor:
            ctx.save_for_backward(mask)
            ctx.s = float(s)
            return x

        @staticmethod
        def backward(ctx, g: torch.Tensor):
            (m,) = ctx.saved_tensors
            return torch.where(m.unsqueeze(-1), g * ctx.s, g), None, None

    l_loop = torch.nn.Linear(8, 8, bias=False)
    head_loop = torch.nn.Linear(8, 12, bias=False)
    with torch.no_grad():
        l_loop.weight.mul_(0.05)
    loop_mod = torch.nn.ModuleList([l_loop, head_loop])
    x_loop = torch.randn(2, 50, 8)
    x_loop[:, :5, :] *= 200.0
    s_mask = torch.zeros(2, 50, dtype=torch.bool)
    s_mask[:, :5] = True

    def _fwd_overflow_loop(x: torch.Tensor) -> torch.Tensor:
        h = x.detach().requires_grad_(True)
        h = h + l_loop(h)
        h = h + l_loop(h)
        # Single backward scale pushes BOTH C1 and C0 to ~2e38 (each finite in FP32,
        # while C0 + C1 > FLT_MAX ~ 3.4e38, proving FP64 loop sum + FP64 matrix_sums safety!)
        h = _ScaleGradMask.apply(h, s_mask, 4.0e19)
        return head_loop(h)

    res_ovf = compute_backward_fisher_sensitivity(
        {0: {"l_loop": l_loop}},
        [x_loop],
        _fwd_overflow_loop,
        freeze_model=loop_mod,
        agg="token_median",
        seed=7,
    )
    assert math.isfinite(res_ovf.raw_layer_fisher[0])
    assert res_ovf.layers[0].mean_to_median_ratio is not None
    assert math.isfinite(res_ovf.layers[0].mean_to_median_ratio)
    assert res_ovf.layers[0].p99_to_median_ratio is not None
    assert math.isfinite(res_ovf.layers[0].p99_to_median_ratio)
    payload_ovf = res_ovf.to_sensitivity_json()
    # Must serialize strictly with allow_nan=False (zero Infinity / NaN!)
    serialized = json.dumps(payload_ovf, allow_nan=False)
    assert "Infinity" not in serialized and "NaN" not in serialized

    # Verify the spike genuinely exceeds FP32 FLT_MAX in both C0+C1 loop sum and matrix_sums!
    with BackwardFisherHookManager({0: {"l_loop": l_loop}}, freeze_model=loop_mod, agg="token_median") as mgr_ovf:
        logits_ovf = _fwd_overflow_loop(x_loop)
        loss_ovf, _ = fisher_pseudo_loss(logits_ovf, generator=torch.Generator().manual_seed(7))
        loss_ovf.backward()
        mgr_ovf.commit_step()
        samp_ovf = mgr_ovf.get_matrix_token_samples(0, "l_loop")
        f32_max = float(torch.finfo(torch.float32).max)
        assert samp_ovf.dtype == torch.float64
        assert float(samp_ovf.max().item()) > f32_max
        assert math.isfinite(mgr_ovf.matrix_sums[0]["l_loop"])
        assert mgr_ovf.matrix_sums[0]["l_loop"] > f32_max

    # 3) S4: Exception mid-backward unconditionally removes hooks, restores requires_grad, clears pending state
    for p in model.parameters():
        assert p.requires_grad is True
    mgr_exc = BackwardFisherHookManager(layer_mods, freeze_model=model, agg="token_median")

    def _boom_hook(_g: torch.Tensor) -> None:
        raise RuntimeError("boom mid-backward")

    with pytest.raises(RuntimeError, match="boom mid-backward"):
        with mgr_exc:
            x_e = torch.randn(1, 4, 12, requires_grad=True)
            h_e = l0(x_e)
            h_e.register_hook(_boom_hook)
            logits_e = head(torch.nn.functional.silu(h_e))
            loss_e, _ = fisher_pseudo_loss(logits_e, generator=torch.Generator().manual_seed(3))
            loss_e.backward()

    assert mgr_exc._handles == []
    assert mgr_exc._step_records[0]["l0"] == []
    assert mgr_exc._step_mat_counts[0]["l0"] == 0
    for p in model.parameters():
        assert p.requires_grad is True

