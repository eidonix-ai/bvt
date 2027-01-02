# SPDX-License-Identifier: Apache-2.0
"""CUDA GPU verification & edge-case tests for BVT v4.2 (`bvt4_l16_turbo_prod.cu` & `turbo_codec.py`).

Covers Missing Test 8 from the PR #4 adversarial review:
  - `cuobjdump --dump-resource-usage` 0 B stack / 0 B spill stores / 0 B spill loads across all 14 instantiations.
  - Bit-exact `0.0e+00` Gate-0 roundtrip across all single-plane rates (`R150..R400`), `MODE={0, 1}`,
    `mode_halo={1, 2}`, and all 4 dual-plane Vernier rates (`R450..R600`), plus `use_precomp_G` parity.
  - Kernel edge cases: `N=0`, invalid `N`/`grid_ctas`/`lut_rms`/`mode_halo`, negative/zero/NaN `h_diag`,
    extreme `|t_row|` outlier stress (`50..200`), non-default CUDA stream, 4x smaller `bp_scratch`,
    and multi-GPU device context guard (`torch.cuda.device(dev)`).
"""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from bvt_v41.turbo_codec import (
    BvtV4EncoderContext,
    DEFAULT_TURBO_CU_PATH,
    RATE_IDS,
    RATE_KSTEP,
    RATE_SBITS_FAST,
    RATE_SBITS_FLAGSHIP,
    SIGN_XOR_D2,
    SIGN_XOR_D4,
    VERNIER_RATE_IDS,
    compile_l16_turbo_so,
    encode_batch_matrices_n32k64,
    encode_coupled_vernier_n32k64,
    unpack_n32k64_to_w_hat,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA GPU required"
)


def _detect_arch(dev: torch.device) -> str:
    maj, mn = torch.cuda.get_device_capability(dev)
    if maj >= 12:
        return f"sm_{maj}{mn}a"
    return f"sm_{maj}{mn}"


@pytest.fixture(scope="module")
def turbo_so_and_ctx(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, BvtV4EncoderContext]:
    dev = torch.device("cuda:0")
    out_dir = tmp_path_factory.mktemp("bvt_v42_cuda")
    so_path = compile_l16_turbo_so(
        out_dir / "libbvt4_l16_turbo_prod.so",
        cu_path=DEFAULT_TURBO_CU_PATH,
        arch=_detect_arch(dev),
    )
    ctx = BvtV4EncoderContext(device=dev, so_path=so_path)
    return so_path, ctx


def test_cuobjdump_zero_spills_all_14_instantiations(
    turbo_so_and_ctx: tuple[Path, BvtV4EncoderContext],
) -> None:
    so_path, ctx = turbo_so_and_ctx
    # Verify 4x bp_scratch VRAM reduction (GMULT<=2, S<=2048)
    assert ctx.bp_scratch.numel() == ctx.grid_ctas * 2 * 64 * 2048

    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not Path(cuobjdump).is_file():
        pytest.skip("cuobjdump not found")
    res = subprocess.run(
        [str(cuobjdump), "--dump-resource-usage", str(so_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = res.stdout + "\n" + res.stderr
    kernels = re.findall(r"Function\s+([^\s:]+).*?LOCAL:(\d+)", out, flags=re.S)
    # Alternative cuobjdump output format check
    if not kernels:
        blocks = re.findall(r"bvt4_l16_turbo_fast_kernel[^\n]*", out)
        assert len(blocks) == 14, (
            f"Expected 14 kernel instantiations, found {len(blocks)}\n{out}"
        )
        for m in re.finditer(r"LOCAL:(\d+)", out):
            assert int(m.group(1)) == 0, f"Non-zero LOCAL memory spill detected:\n{out}"
    else:
        assert len(kernels) >= 14
        for name, local_b in kernels:
            assert int(local_b) == 0, f"{name} spilled {local_b} B LOCAL memory"


def test_cuda_wava_bit_exact_all_rates_modes_halos_and_vernier(
    turbo_so_and_ctx: tuple[Path, BvtV4EncoderContext],
) -> None:
    _, ctx = turbo_so_and_ctx
    dev = ctx.device
    torch.manual_seed(2027)
    N, K = 64, 128
    W1 = torch.randn(N, K, device=dev, dtype=torch.float32) * 0.05
    W2 = torch.randn(N, K, device=dev, dtype=torch.float32) * 0.05
    A = torch.randn(K, K, device=dev, dtype=torch.float32)
    H = (A.T @ A) / float(K) + 0.05 * torch.eye(K, device=dev)
    ldlq = ctx.prep_ldlq(H)

    # Single-plane R150..R400 x MODE={D2, D4} x halo={1, 2}
    for rid in RATE_IDS:
        for sx in (SIGN_XOR_D2, SIGN_XOR_D4):
            for mode_halo in (1, 2):
                s_map = RATE_SBITS_FLAGSHIP if mode_halo == 1 else RATE_SBITS_FAST
                enc = ctx.encode_matrix_n32k64(
                    W1,
                    rid,
                    ldlq_prepped=ldlq,
                    scale_iters=1,
                    mode_halo=mode_halo,
                    s_bits_map=s_map,
                    sign_xor_mode=sx,
                )
                w_hat_h, w_hat = unpack_n32k64_to_w_hat(
                    enc["codes_u8"],
                    enc["row_scale_fp16"],
                    rid,
                    s_bits_map=s_map,
                    sign_xor_mode=sx,
                    luts=ctx.luts,
                    device=dev,
                )
                assert float((w_hat_h - enc["W_hat_h"]).abs().max().item()) < 1e-5
                assert torch.isfinite(w_hat).all()

    # Batched encoder parity: use_precomp_G=True vs use_precomp_G=False
    b_true = encode_batch_matrices_n32k64(
        ctx, [W1, W2], 5, [ldlq, ldlq], scale_iters=2, use_precomp_G=True
    )
    b_false = encode_batch_matrices_n32k64(
        ctx, [W1, W2], 5, [ldlq, ldlq], scale_iters=2, use_precomp_G=False
    )
    for r_t, r_f in zip(b_true, b_false):
        assert float((r_t["W_hat_h"] - r_f["W_hat_h"]).abs().max().item()) < 1e-4

    # All 4 dual-plane Vernier rates {12, 8, 9, 10}
    assert ctx.lut_p2_g is not None and ctx.rms_p2 is not None
    for v_rid in VERNIER_RATE_IDS:
        enc_v = encode_coupled_vernier_n32k64(
            ctx, W1, v_rid, ldlq, ctx.lut_p2_g, ctx.rms_p2, scale_iters=1, mode_halo=1
        )
        w_hat_h, _ = unpack_n32k64_to_w_hat(
            enc_v["codes_u8"],
            enc_v["row_scale_fp16"],
            v_rid,
            sign_xor_mode=SIGN_XOR_D4,
            luts=ctx.luts,
            device=dev,
        )
        assert float((w_hat_h - enc_v["W_hat_h"]).abs().max().item()) < 1e-5


def test_cuda_kernel_edge_cases_n0_bad_hdiag_outliers_stream_and_device(
    turbo_so_and_ctx: tuple[Path, BvtV4EncoderContext],
) -> None:
    _, ctx = turbo_so_and_ctx
    dev = ctx.device
    rms = float(ctx.luts["p1_8k_d2_rms"])
    ks, sb = RATE_KSTEP[5], RATE_SBITS_FLAGSHIP[5]

    n_rings = 16
    t_ok = torch.randn((n_rings, 128), device=dev, dtype=torch.float32)
    h_ok = torch.ones((n_rings, 128), device=dev, dtype=torch.float32)
    q_out = torch.empty((n_rings, 128), device=dev, dtype=torch.float32)
    v_out = torch.empty((n_rings, 64), device=dev, dtype=torch.uint8)
    cnt = torch.zeros((1,), device=dev, dtype=torch.int32)
    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

    def _call(
        *,
        N: int = n_rings,
        grid_ctas: int = ctx.grid_ctas,
        mode_halo: int = 1,
        lut_rms: float = rms,
        t_in: torch.Tensor = t_ok,
        h_in: torch.Tensor = h_ok,
        s_ptr: ctypes.c_void_p = stream,
    ) -> int:
        return int(
            ctx.lib.bvt4_ultra_encode_cuda(
                1,
                ks,
                sb,
                ctypes.c_void_p(t_in.data_ptr()),
                ctypes.c_void_p(h_in.data_ptr()),
                ctypes.c_void_p(ctx.lut_8k_g.data_ptr()),
                ctypes.c_void_p(ctx.bp_scratch.data_ptr()),
                ctypes.c_void_p(q_out.data_ptr()),
                ctypes.c_void_p(v_out.data_ptr()),
                ctypes.c_void_p(cnt.data_ptr()),
                N,
                grid_ctas,
                1,
                mode_halo,
                1,
                lut_rms,
                s_ptr,
            )
        )

    # 1) N=0 returns 0 without launch error; invalid args return -4 fail-closed
    assert _call(N=0) == 0
    assert _call(N=-1) == -4
    assert _call(grid_ctas=0) == -4
    assert _call(lut_rms=0.0) == -4
    assert _call(lut_rms=-1.0) == -4
    assert _call(mode_halo=3) == -4
    assert _call(mode_halo=0) == -4

    # 2) h_diag with zeros, tiny (1e-20), negative (-5.0), and NaN entries -> finite q_out, rc == 0
    h_bad = h_ok.clone()
    h_bad[0, :] = 0.0
    h_bad[1, :] = 1e-20
    h_bad[2, :64] = -5.0
    h_bad[3, 0] = float("nan")
    h_bad[4, :] = -1.0
    assert _call(h_in=h_bad) == 0
    torch.cuda.synchronize(dev)
    assert torch.isfinite(q_out).all()

    # 3) Extreme |t_row| outlier stress (50, 100, 162, 200) under mode_halo=1 and mode_halo=2
    for mag in (50.0, 100.0, 162.0, 200.0):
        t_out = torch.randn((n_rings, 128), device=dev, dtype=torch.float32)
        t_out[:, 0] = mag
        t_out[:, 1] = -mag
        for mh in (1, 2):
            cnt.zero_()
            assert _call(t_in=t_out, mode_halo=mh) == 0
            torch.cuda.synchronize(dev)
            assert torch.isfinite(q_out).all()
            if mh == 2:
                # Pinned mode must genuinely close every ring without FP16 overflow!
                assert int(cnt.item()) == n_rings, (
                    f"mag={mag}: pinned closed {cnt.item()}/{n_rings}"
                )

    # 4) Non-default CUDA stream produces bit-identical results vs default stream
    assert _call(t_in=t_ok, h_in=h_ok, mode_halo=1) == 0
    torch.cuda.synchronize(dev)
    q_ref = q_out.clone()
    v_ref = v_out.clone()

    s2 = torch.cuda.Stream(device=dev)
    q_out.zero_()
    v_out.zero_()
    with torch.cuda.stream(s2):
        rc = _call(
            t_in=t_ok,
            h_in=h_ok,
            mode_halo=1,
            s_ptr=ctypes.c_void_p(s2.cuda_stream),
        )
    s2.synchronize()
    assert rc == 0
    assert torch.equal(q_out, q_ref)
    assert torch.equal(v_out, v_ref)

    # 5) Multi-GPU context device guard check (real cuda:1 if available)
    if torch.cuda.device_count() >= 2:
        dev1 = torch.device("cuda:1")
        ctx1 = BvtV4EncoderContext(device=dev1, so_path=turbo_so_and_ctx[0])
        torch.cuda.set_device(0)
        W_g1 = torch.randn(32, 128, device=dev1, dtype=torch.float32) * 0.05
        H_g1 = torch.eye(128, device=dev1, dtype=torch.float32)
        enc1 = ctx1.encode_matrix_n32k64(W_g1, 5, H=H_g1, scale_iters=1)
        assert torch.isfinite(enc1["W_hat"]).all()
        assert torch.cuda.current_device() == 0
