# SPDX-License-Identifier: Apache-2.0
"""Self-contained verification suite for BVT v3.3 PAIR8K codec & O(S) WAVA encoder."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file as st_save_file

from scripts.pack_hf_bvt_checkpoint import (
    pack_standalone_checkpoint,
    unpack_bvt_dir_from_hf,
)
from src.trellis_residual.bvt_v32_cuda import pack_bvt32_sb_bytes
from src.trellis_residual.bvt_v33_pair8k import (
    PAIR8K_F32,
    PAIR8K_MENU,
    PAIR8K_RATE_SPECS,
    PAIR8K_RMS,
    PAIR8K_U16,
    build_canonical_pair8k_table,
    compute_pair8k_byte_ledger,
    decode_tile_words_ref_np,
    encode_bvt33_pair8k_matrix,
    get_pair8k_lut_f32,
    pack_pair8k_sb_bytes,
    pack_v_steps_to_tile_words_np,
    pair8k_sb_bytes,
    quant_blk32_pair8k_wava,
    solve_pair8k_rate_allocation,
    unpack_pair8k_sb_to_k32_np,
)
from src.trellis_residual._cuda_jit import find_nvcc as _find_nvcc
from src.trellis_residual.bvt_v33_pair8k_cuda import (
    decode_pair8k_sb_host,
    load_bvt33_pair8k_lib,
    quant_blk32_pair8k_cuda,
    unpack_pair8k_sb_cuda,
)

ROOT = Path(__file__).resolve().parents[1]


def _decode_e4m3_byte(c: int) -> float:
    sign = (c >> 7) & 1
    exp = (c >> 3) & 0xF
    man = c & 0x7
    mag = (man / 8.0) * (2.0 ** -6) if exp == 0 else (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return -mag if sign else mag


def test_canonical_pair8k_table_exact_e4m3_zero_nans() -> None:
    u16, f32 = build_canonical_pair8k_table()
    assert u16.shape == (4096,) and u16.dtype == np.uint16
    assert f32.shape == (4096, 2) and f32.dtype == np.float32
    assert np.array_equal(u16, PAIR8K_U16)
    assert np.array_equal(f32, PAIR8K_F32)
    assert np.all(np.isfinite(f32))
    assert 2.15 < PAIR8K_RMS < 2.25

    # Every packed E4M3 byte must be strictly non-NaN (code & 0x7F != 0x7F) and bit-exact in FP32 & FP16
    b0 = (u16 & 0xFF).astype(np.int32)
    b1 = (u16 >> 8).astype(np.int32)
    assert np.all((b0 & 0x7F) != 0x7F)
    assert np.all((b1 & 0x7F) != 0x7F)
    for i in range(0, 4096, 37):
        assert _decode_e4m3_byte(int(b0[i])) == float(f32[i, 0])
        assert _decode_e4m3_byte(int(b1[i])) == float(f32[i, 1])
    # Exact FP16 roundtrip (required for half2 SMEM storage inside CUDA WAVA/unpacker)
    f16_rt = torch.from_numpy(f32).to(torch.float16).float().numpy()
    assert np.max(np.abs(f16_rt - f32)) == 0.0


def test_all_5_rates_roundtrip_and_bvt32_sb_layout_parity() -> None:
    torch.manual_seed(0)
    N, K = 32, 128
    W = torch.randn((N, K), dtype=torch.float32) * 0.05

    prev_mse = float("inf")
    for rid in PAIR8K_MENU:
        sp = PAIR8K_RATE_SPECS[rid]
        enc = encode_bvt33_pair8k_matrix(
            W, rid, H_in=None, scale_iters=2, use_cuda_kernel=False
        )
        # 1. Exact circular tail-biting tile closure (s_end == s_start -> max_diff == 0.0)
        q_dec = decode_tile_words_ref_np(enc["tile_words_u32"], rid).reshape(N, K)
        assert float(np.max(np.abs(q_dec - enc["Q_e4m3"].numpy()))) == 0.0

        # 2. Super-block byte layout is bit-identical to BVT v3.2 super-block packer
        sb_p8k = enc["codes_sb"]
        sb_v32 = pack_bvt32_sb_bytes(enc["tile_words_u32"], rid)
        assert len(sb_p8k) == (N // 16) * (K // 128) * pair8k_sb_bytes(rid)
        assert np.array_equal(sb_p8k, sb_v32)

        # 3. Super-block unpack -> K32_PERM order matches W_k32_ref bit-exact
        w_k32 = unpack_pair8k_sb_to_k32_np(
            sb_p8k, rid, N, K, row_scale_fp16=enc["row_scale_fp16"]
        )
        assert float(np.max(np.abs(w_k32 - enc["W_k32_ref"].numpy()))) == 0.0

        # 4. Monotone distortion improvement across increasing bitrates
        rel_mse = float(((W - enc["W_hat"]).square().sum() / W.square().sum()).item())
        assert rel_mse < prev_mse, f"Expected monotone MSE drop at {sp.name}: {rel_mse} >= {prev_mse}"
        prev_mse = rel_mse


def test_os_wava_vs_exhaustive_o_s2_optimality_r400() -> None:
    """Verify O(S) WAVA matches exhaustive O(S^2) all-anchor circular Viterbi on S=64 (R400)."""
    torch.manual_seed(7)
    rid = 7  # R400: S=64, B=256, L=14
    sp = PAIR8K_RATE_SPECS[rid]
    N = 64
    X = torch.randn((N, 32), dtype=torch.float32) * PAIR8K_RMS
    H = torch.ones((32,), dtype=torch.float32)

    q_wava, v_wava = quant_blk32_pair8k_wava(
        X, H, rid, return_v_steps=True, top_k_fallback=8, use_cuda_kernel=False
    )
    assert v_wava is not None
    # Verify exact closure on all rows
    tw = pack_v_steps_to_tile_words_np(v_wava.numpy(), rid)
    assert float(np.max(np.abs(decode_tile_words_ref_np(tw, rid) - q_wava.numpy()))) == 0.0

    # Exhaustive O(S^2) ground truth across all 64 anchored starting states
    lut = get_pair8k_lut_f32(sp.L, torch.device("cpu"))
    S, B = sp.S, 1 << sp.k_step
    s_prev = torch.arange(S)[:, None].expand(S, B)
    v_sym = torch.arange(B)[None, :].expand(S, B)
    win = s_prev | (v_sym << sp.S_bits)
    s_next = win >> sp.k_step
    order = torch.argsort(s_next.reshape(-1), stable=True)
    in_sp = s_prev.reshape(-1)[order].view(S, B)
    in_w = win.reshape(-1)[order].view(S, B)

    xb = X.view(N, 16, 2)
    lut0, lut1 = lut[:, 0], lut[:, 1]
    opt_costs = []
    for i in range(N):
        dp = torch.full((S, S), 1e30, dtype=torch.float32)
        dp[torch.arange(S), torch.arange(S)] = 0.0
        for t in range(16):
            e_t = (lut0 - xb[i, t, 0]).square() + (lut1 - xb[i, t, 1]).square()
            cand = dp[:, in_sp] + e_t[in_w][None, :, :]
            dp = cand.min(dim=-1).values
        opt_costs.append(float(dp[torch.arange(S), torch.arange(S)].min().item()))

    wava_costs = (q_wava - X).square().sum(dim=1)
    opt_t = torch.tensor(opt_costs, dtype=torch.float32)
    exact_matches = int(((wava_costs - opt_t).abs() < 1e-4).sum().item())
    sqnr_gap_db = 10.0 * math.log10(float(wava_costs.mean().item()) / max(float(opt_t.mean().item()), 1e-12))
    assert exact_matches >= int(0.80 * N), f"Expected >=80% exact O(S^2) matches, got {exact_matches}/{N}"
    assert sqnr_gap_db < 0.05, f"O(S) WAVA gap vs exhaustive O(S^2) too large: {sqnr_gap_db:.4f} dB"


def test_h_per_row_ldlq_h512_and_hysteresis() -> None:
    torch.manual_seed(11)
    N, K = 16, 128

    # 1. Per-row diagonal Hessian weighting shifts quantization accuracy to heavy-weighted columns
    X = torch.randn((N, 32), dtype=torch.float32) * PAIR8K_RMS
    H_row = torch.full((N, 32), 1e-3, dtype=torch.float32)
    H_row[:, :4] = 100.0
    q_u, _ = quant_blk32_pair8k_wava(X, torch.ones((32,)), 3, use_cuda_kernel=False)
    q_h, v_h = quant_blk32_pair8k_wava(X, H_row, 3, return_v_steps=True, use_cuda_kernel=False)
    assert v_h is not None
    err_u = float((q_u[:, :4] - X[:, :4]).square().mean().item())
    err_h = float((q_h[:, :4] - X[:, :4]).square().mean().item())
    assert err_h < err_u

    # 2. Schmitt-trigger hysteresis monotonically suppresses flips under small perturbation
    X_pert = X + 0.15 * torch.randn_like(X)
    _, v_tau0 = quant_blk32_pair8k_wava(
        X_pert, torch.ones((32,)), 3, return_v_steps=True, prev_v_steps=v_h, hyst_tau=0.0, use_cuda_kernel=False
    )
    _, v_tau_hi = quant_blk32_pair8k_wava(
        X_pert, torch.ones((32,)), 3, return_v_steps=True, prev_v_steps=v_h, hyst_tau=2.0, use_cuda_kernel=False
    )
    assert v_tau0 is not None and v_tau_hi is not None
    flips_0 = int((v_tau0 != v_h).sum().item())
    flips_hi = int((v_tau_hi != v_h).sum().item())
    assert flips_hi < flips_0

    # 3. Non-isotropic Hessian LDLQ reduces output SSE vs identity encoding + fuse_w2_h512 works on N=512
    A = torch.randn((16, K), dtype=torch.float32)
    H_in = (A.t() @ A) / 16.0
    W = torch.randn((N, K), dtype=torch.float32) * 0.05
    enc_iso = encode_bvt33_pair8k_matrix(W, 3, H_in=None, scale_iters=2, use_cuda_kernel=False)
    enc_h = encode_bvt33_pair8k_matrix(W, 3, H_in=H_in, damp=0.03, scale_iters=2, use_cuda_kernel=False)
    sse_iso = float(((W - enc_iso["W_hat"]) @ A.t()).square().sum().item())
    sse_h = float(((W - enc_h["W_hat"]) @ A.t()).square().sum().item())
    assert sse_h < sse_iso

    W512 = torch.randn((512, 128), dtype=torch.float32) * 0.04
    enc_512 = encode_bvt33_pair8k_matrix(
        W512, 1, H_in=None, scale_iters=1, fuse_w2_h512=True, use_cuda_kernel=False
    )
    assert enc_512["fuse_w2_h512"] is True
    assert float(((W512 - enc_512["W_hat"]).square().sum() / W512.square().sum()).item()) < 0.12


def test_pair8k_allocator_ledger_and_hf_pack_compatibility(tmp_path: Path) -> None:
    E, H, I = 8, 128, 128
    imp = np.array([8.0, 5.0, 3.0, 2.0, 1.5, 1.0, 0.7, 0.4], dtype=np.float64)
    w1_r, w2_r, st = solve_pair8k_rate_allocation(
        imp,
        target_bpw=2.60,
        w1_weights_per_exp=2 * I * H,
        w2_weights_per_exp=H * I,
        row_scale_bytes_per_exp=(2 * I + H) * 2,
    )
    ledger = compute_pair8k_byte_ledger(E, H, I, w1_r, w2_r, gated_w1=True)
    assert ledger["effective_bpw"] <= 2.60 + 1e-6
    assert ledger["total_resident_bytes"] == st["total_bytes"]
    assert ledger["align_pad_bytes"] == 0

    # Verify PAIR8K shards pack/unpack cleanly with scripts/pack_hf_bvt_checkpoint.py
    base_dir = tmp_path / "base"
    bvt_dir = tmp_path / "pair8k_shards"
    out_dir = tmp_path / "hf_out"
    unpacked_dir = tmp_path / "unpacked"
    base_dir.mkdir()
    bvt_dir.mkdir()

    st_save_file(
        {
            "layers.0.attn.q_proj.weight": np.ones((4, 4), dtype=np.float16),
            "layers.0.ffn.experts.0.w1.weight": np.zeros((4, 4), dtype=np.uint8),
        },
        str(base_dir / "model-00001-of-00001.safetensors"),
    )
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": {
                    "layers.0.attn.q_proj.weight": "model-00001-of-00001.safetensors",
                    "layers.0.ffn.experts.0.w1.weight": "model-00001-of-00001.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    (base_dir / "config.json").write_text(json.dumps({"model_type": "dummy_moe"}), encoding="utf-8")

    W_demo = torch.randn((16, 128), dtype=torch.float32) * 0.05
    enc = encode_bvt33_pair8k_matrix(W_demo, 3, scale_iters=1, use_cuda_kernel=False)
    for rk in (0, 1):
        st_save_file(
            {
                "w1_codes": enc["codes_sb"],
                "w1_expert_offsets": np.array([0], dtype=np.int64),
                "w1_expert_rates": np.array([3], dtype=np.uint8),
                "w1_row_scales": enc["row_scale_fp16"].numpy()[None, :],
            },
            str(bvt_dir / f"layer_00_r{rk}.safetensors"),
        )
        (bvt_dir / f"layer_00_r{rk}.json").write_text(
            json.dumps(
                {
                    "format": "bvt_v33_pair8k",
                    "version": "3.3",
                    "layer": 0,
                    "rank": rk,
                    "num_experts": 1,
                    "hidden_in": 128,
                    "fc1_out": 16,
                    "intermediate": 128,
                    "activation": "silu",
                    "clamp_scale": 10.0,
                    "apply_h128_in": True,
                    "apply_h128_mid": True,
                    "w2_output_h512_fused": True,
                    "byte_ledger": {"total_resident_bytes": 672, "total_weights": 2048},
                }
            ),
            encoding="utf-8",
        )

    pack_standalone_checkpoint(base_model_dir=base_dir, bvt_shards_dir=bvt_dir, out_dir=out_dir)
    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["quantization_config"]["format"] == "bvt_v33_pair8k"
    assert cfg["quantization_config"]["version"] == "3.3"
    u_res = unpack_bvt_dir_from_hf(out_dir, unpacked_dir)
    assert u_res["shards_written"] == 2


def test_cuda_kernel_source_and_host_decoder_parity(tmp_path: Path) -> None:
    cu_path = ROOT / "src/trellis_residual/cuda/bvt_v33_pair8k_kernels.cu"
    cu = cu_path.read_text(encoding="utf-8")
    assert "k_pair8k_wava_blk32" in cu
    assert "k_pair8k_unpack_k32" in cu
    assert "bvt_v33_pair8k_decode_host" in cu
    assert "P8K_SHMEM uint8_t s_used[S];" in cu
    assert "h_per_row" in cu

    nvcc = _find_nvcc()
    if not Path(nvcc).is_file():
        pytest.skip("nvcc not installed; skipping compiled host/device parity check")

    lib = load_bvt33_pair8k_lib(arch="sm_120a", build_dir=str(tmp_path / "build"))
    torch.manual_seed(19)
    N, K = 32, 128
    W = torch.randn((N, K), dtype=torch.float32) * 0.05
    for rid in PAIR8K_MENU:
        enc = encode_bvt33_pair8k_matrix(W, rid, scale_iters=1, use_cuda_kernel=False)
        ref = unpack_pair8k_sb_to_k32_np(enc["codes_sb"], rid, N, K, row_scale_fp16=enc["row_scale_fp16"])
        got = decode_pair8k_sb_host(enc["codes_sb"], rid, N, K, row_scale_fp16=enc["row_scale_fp16"], lib=lib)
        assert float(np.max(np.abs(got - ref))) == 0.0

    # If a Blackwell CUDA GPU is visible, also verify live GPU WAVA + GPU unpacker bit-exactness
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 12:
        dev = torch.device("cuda:0")
        X = (torch.randn((32, 32), dtype=torch.float32) * PAIR8K_RMS).to(dev)
        H_row = (torch.rand((32, 32), dtype=torch.float32) + 0.1).to(dev)
        for rid in PAIR8K_MENU:
            q_gpu, v_gpu = quant_blk32_pair8k_cuda(X, H_row, rid, return_v_steps=True)
            assert v_gpu is not None
            tw = pack_v_steps_to_tile_words_np(v_gpu.cpu().numpy(), rid)
            assert float(np.max(np.abs(decode_tile_words_ref_np(tw, rid) - q_gpu.cpu().numpy()))) == 0.0

            enc = encode_bvt33_pair8k_matrix(W.to(dev), rid, scale_iters=1, use_cuda_kernel=True)
            got_gpu = unpack_pair8k_sb_cuda(
                torch.from_numpy(enc["codes_sb"]).to(dev),
                rid,
                N,
                K,
                row_scale_fp16=enc["row_scale_fp16"].to(dev),
            ).cpu().numpy()
            assert float(np.max(np.abs(got_gpu - enc["W_k32_ref"].cpu().numpy()))) == 0.0

        # NaN/Inf resilience & wava_revs=3 test on GPU (guards Pass-3 SMEM init)
        X_nan = X.clone()
        X_nan[0, :] = float("nan")
        X_nan[1, 0] = float("inf")
        for rid in PAIR8K_MENU:
            q_nan, v_nan = quant_blk32_pair8k_cuda(X_nan, H_row, rid, return_v_steps=True, wava_revs=3)
            assert v_nan is not None
            assert torch.isfinite(q_nan).all()
            tw = pack_v_steps_to_tile_words_np(v_nan.cpu().numpy(), rid)
            assert float(np.max(np.abs(decode_tile_words_ref_np(tw, rid) - q_nan.cpu().numpy()))) == 0.0


def test_prepare_hpack_chol_parity() -> None:
    from src.trellis_residual.bvt_v32 import encode_bvt32_matrix, prepare_bvt32_hpack_chol
    from src.trellis_residual.bvt_v33_pair8k import prepare_pair8k_hpack_chol

    torch.manual_seed(77)
    N, K = 16, 128
    W = torch.randn((N, K), dtype=torch.float32) * 0.05
    A = torch.randn((256, K), dtype=torch.float32)
    H = (A.t() @ A) / 256.0 + 0.05 * torch.eye(K)

    hc_p8k = prepare_pair8k_hpack_chol(H, K, torch.device("cpu"), damp=0.03)
    e1 = encode_bvt33_pair8k_matrix(W, 5, H_in=H, damp=0.03, scale_iters=1, use_cuda_kernel=False)
    e2 = encode_bvt33_pair8k_matrix(W, 5, hpack_chol=hc_p8k, scale_iters=1, use_cuda_kernel=False)
    assert np.array_equal(e1["codes_sb"], e2["codes_sb"])
    assert torch.equal(e1["row_scale_fp16"], e2["row_scale_fp16"])

    hc_v32 = prepare_bvt32_hpack_chol(H, K, torch.device("cpu"), damp=0.03, need_k128_inv=False)
    v1 = encode_bvt32_matrix(W, 3, H_in=H, damp=0.03, scale_iters=1, enable_delta2=False, verify_e2m1=True)
    v2 = encode_bvt32_matrix(W, 3, hpack_chol=hc_v32, scale_iters=1, enable_delta2=False, verify_e2m1=True)
    assert np.array_equal(v1["tile_words_u32"], v2["tile_words_u32"])
    assert torch.equal(v1["row_scale_fp16"], v2["row_scale_fp16"])
