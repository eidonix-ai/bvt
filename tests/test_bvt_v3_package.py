# SPDX-License-Identifier: Apache-2.0
"""Self-contained verification suite for BVT v3.1 / v3.2 codecs and CUDA kernel contracts."""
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
from scripts.encode_bvt import compute_hessian_eff_rank, solve_global_bvt_allocation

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
    H, I = 128, 128
    low_h = torch.randn((4, 64)).t() @ torch.randn((4, 64)) + 1e-6 * torch.eye(64)
    er_low = compute_hessian_eff_rank(low_h)
    er_hi = compute_hessian_eff_rank(torch.eye(64))
    assert er_hi > 60.0 and er_low < 10.0

    w1_r, w2_r, st = solve_global_bvt_allocation(
        codebook="e2m1",
        layers=(0,),
        importance_le=np.array([[4.0, 2.0, 1.0, 0.5]]),
        target_bpw=2.42,
        w1_weights_per_exp=2 * I * H,
        w2_weights_per_exp=H * I,
        tp_size=1,
        hidden_in=H,
        fc1_full=2 * I,
        allowed_rates=(1, 3, 5, 6),
    )
    ledger = compute_bvt3_byte_ledger(4, H, I, w1_r[0], w2_r[0], gated_w1=True)
    assert ledger["effective_bpw"] <= 2.42 + 1e-6
    assert ledger["total_resident_bytes"] == st["total_bytes"]
