# SPDX-License-Identifier: Apache-2.0
"""Self-contained verification suite for the BVT v3.1 full source package."""
from __future__ import annotations

import py_compile
from pathlib import Path

import numpy as np
import torch

from src.trellis_residual.bvt_v3 import (
    BVT3_RATE_SPECS,
    compute_bvt3_byte_ledger,
    encode_bvt3_matrix,
    fwht128_torch,
    fwht512_torch,
    unpack_tile_words_to_f32_np,
    verify_exact_e2m1_bvt3,
)
from src.trellis_residual.bvt_v3_cuda import pack_bvt3_sb_bytes
from scripts.encode_bvt_v31_coupled_ldlq import (
    RATE_MENUS,
    compute_eff_rank_adaptive_damp,
    compute_hessian_eff_rank,
    compute_kl_token_weights,
    solve_bvt3_rate_allocation,
    solve_coupled_w2_bvt3,
    solve_joint_expert_gain,
    swiglu_cap10,
)

ROOT = Path(__file__).resolve().parents[1]


def test_all_python_files_compile_cleanly() -> None:
    py_files = sorted(ROOT.rglob("*.py"))
    assert len(py_files) >= 8
    for f in py_files:
        py_compile.compile(str(f), doraise=True)


def test_cuda_kernel_contains_pdl_wait_fix_and_w4a8_mma() -> None:
    cu = (ROOT / "src/trellis_residual/cuda/bvt_v3_kernels.cu").read_text()
    assert "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0" in cu
    assert "B3_PDL_WAIT();" in cu


def test_fwht_and_all_8_rates_roundtrip() -> None:
    torch.manual_seed(0)
    x = torch.randn((16, 512))
    assert (fwht128_torch(fwht128_torch(x)) - x).abs().max().item() < 1e-5
    assert (fwht512_torch(fwht512_torch(x)) - x).abs().max().item() < 1e-5

    W = torch.randn((32, 128)) * 0.05
    for rid in range(8):
        enc = encode_bvt3_matrix(W, rid, H_in=None, scale_iters=1, verify_e2m1=True)
        assert verify_exact_e2m1_bvt3(enc["Q_e2m1"])["e2m1_exact_ok"]
        q_dec = unpack_tile_words_to_f32_np(enc["tile_words_u32"], rid).reshape(32, 128)
        assert np.max(np.abs(q_dec - enc["Q_e2m1"].numpy())) == 0.0
        sb = pack_bvt3_sb_bytes(enc["tile_words_u32"], rid)
        assert len(sb) == (32 // 16) * (128 // 128) * 32 * BVT3_RATE_SPECS[rid].B


def test_ptq_helpers_and_byte_ledger() -> None:
    torch.manual_seed(1)
    m, H, I = 256, 128, 128
    X = torch.randn((m, H))
    W1 = torch.randn((2 * I, H)) * 0.05
    W2 = torch.randn((H, I)) * 0.05
    w_eff = compute_kl_token_weights(torch.ones((m,)), torch.rand((m,)) + 0.25)

    enc1 = encode_bvt3_matrix(W1, rate_id=1, H_in=None, scale_iters=1)
    gu0 = X @ W1.t()
    guq = X @ enc1["W_hat"].t()
    A0 = swiglu_cap10(gu0[:, :I], gu0[:, I:]) * w_eff[:, None]
    Aq = swiglu_cap10(guq[:, :I], guq[:, I:]) * w_eff[:, None]

    res = solve_coupled_w2_bvt3(A0, Aq, W2, w_eff, rate_id=3, eff_rank_adaptive_damp=True, accept_only_if_better=True)
    assert res["nse_cpl_val"] <= res["nse_std_val"] if res["accepted"] else res["enc_chosen"] is res["enc_std"]

    lam_low, er_low = compute_eff_rank_adaptive_damp(torch.randn((4, 64)).t() @ torch.randn((4, 64)) + 1e-6 * torch.eye(64), 0.05, n_eff=500.0, dim=64)
    lam_hi, er_hi = compute_eff_rank_adaptive_damp(torch.eye(64), 0.05, n_eff=500.0, dim=64)
    assert er_hi > 60.0 and lam_low > lam_hi

    b = solve_joint_expert_gain(torch.tensor([[10.0]], dtype=torch.float64), torch.tensor([10.5], dtype=torch.float64), gain_damp=0.01)
    assert abs(float(b[0].item()) - 1.05) < 0.01

    w1_r, w2_r, st = solve_bvt3_rate_allocation(
        np.array([4.0, 2.0, 1.0, 0.5]),
        target_bpw=2.42,
        w1_weights_per_exp=2 * I * H,
        w2_weights_per_exp=H * I,
        row_scale_bytes_per_exp=(2 * I + H) * 2,
        allowed_rates=RATE_MENUS["ldg2_4"],
    )
    ledger = compute_bvt3_byte_ledger(4, H, I, w1_r, w2_r, gated_w1=True)
    assert ledger["effective_bpw"] <= 2.42 + 1e-6
    assert ledger["total_resident_bytes"] == st["total_bytes"]
