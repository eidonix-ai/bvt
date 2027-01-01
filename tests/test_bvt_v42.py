# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for BVT v4.2 upgrades:
  1. Clean `bvt` top-level package alongside 100% backward-compatible `bvt_v41`.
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
import bvt_v41
from bvt import (
    ALL_RATE_CODE_BPW,
    ALL_RATE_IDS,
    ALL_RATE_SB_BYTES,
    BackwardFisherHookManager,
    BackwardFisherResult,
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
    accumulate_linear_weight_fisher,
    accumulate_output_delta_fisher,
    add_calibrated_relative_noise,
    apply_within_tp_swiglu_perm,
    build_within_tp_free_swiglu_perm,
    compute_backward_fisher_sensitivity,
    compute_block_causal_kl_sensitivity,
    compute_ldlq_coding_gain,
    compute_logit_kl,
    fisher_pseudo_loss,
    interpolate_block_to_layer_sensitivity,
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
from bvt_v41.turbo_codec import E4M3_F32, HYB_HADD, HYB_HMUL, K32_PERM_LIST
from quantkit.config import AllocatorPolicy
from quantkit.core.allocator import solve_joint_kkt_allocation
from quantkit.core.gates import GateFailureError, verify_gate0_matrix
from quantkit.core.protocol import get_protocol
from quantkit.core.transforms import build_within_tp_free_swiglu_perm_gpu
from quantkit.core.types import EncodedMatrix, LayerPlan, ModelSpec, QuantBlock


# ---------------------------------------------------------------------------
# 1. Clean `bvt` Package + 100% Backward Compatibility with `bvt_v41`
# ---------------------------------------------------------------------------

def test_bvt_package_exports_and_cycle_free_import_orders() -> None:
    assert bvt.__version__ == "4.2.0"
    assert bvt.compute_block_causal_kl_sensitivity is bvt_v41.compute_block_causal_kl_sensitivity
    assert bvt.solve_direct_rd_v41_allocation is bvt_v41.solve_direct_rd_v41_allocation
    assert bvt.pack_coupled_vernier_n32k64 is bvt_v41.pack_coupled_vernier_n32k64
    assert bvt.build_within_tp_free_swiglu_perm is bvt_v41.build_within_tp_free_swiglu_perm

    # Verify every symbol in bvt_v41.__all__ is also exported by top-level bvt
    missing = set(bvt_v41.__all__) - set(bvt.__all__)
    assert not missing, f"Missing bvt_v41 compat exports in bvt: {sorted(missing)}"

    # Verify zero circular import issues in fresh Python processes across all import orders
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{repo_root / 'src'}"
    for snippet in (
        "import bvt; import bvt_v41; assert bvt.VERNIER_RATE_IDS == (12, 8, 9, 10)",
        "import bvt_v41; import bvt; assert bvt_v41.DEFAULT_R300_NOISE_REL == 0.133",
        "from bvt.causal_sensitivity import compute_block_causal_kl_sensitivity; import bvt_v41",
        "from src.bvt import compute_block_causal_kl_sensitivity; from src.bvt_v41 import pack_coupled_vernier_n32k64",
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

    # Per-matrix prepare_layer & export_layer: w1 single-plane (hash_msb_d2) + w2 Vernier (R550/R600 delta=3)
    mixed_lp = LayerPlan(layer_idx=5, role_rates={"w13": [5, 5, 5, 5], "w2": [5, 9, 10, 5]})
    lctx = proto.prepare_layer(5, mixed_lp, opts)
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
        options=opts,
    )
    st_p, meta_p = art.shard_paths[0], art.meta_paths[0]
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert meta["sign_xor_mode"] == SIGN_XOR_D2
    assert meta["w1_sign_xor_mode"] == SIGN_XOR_D2
    assert meta["w2_sign_xor_mode"] == SIGN_XOR_D4
    assert meta["vernier_delta"] == 3
    assert meta["vernier_rate_deltas"] == {"9": 3, "10": 3}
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
    proto.validate_shard_abi(st_p, meta_p, opts)

    # quantization_config_dict reflects per-matrix modes & has_w2_lut=True
    qcfg = proto.quantization_config_dict([art], {"realized_eff_bpw": 4.10}, spec, opts)
    assert qcfg["w1_sign_xor_mode"] == SIGN_XOR_D2
    assert qcfg["w2_sign_xor_mode"] == SIGN_XOR_D4
    assert qcfg["vernier_delta"] == 3
    assert qcfg["has_w2_lut"] is True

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

