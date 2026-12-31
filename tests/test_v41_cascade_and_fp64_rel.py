# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for BVT v4.1 cascade waterfill, FP64 relative Cholesky, LW W2, FLARE_RS_MIN, and EidoCal NUL guard."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bvt_v41 import (
    EBMoEPriorConfig,
    FLARE_RS_MIN,
    RECOMMENDED_LW_ETA_W2,
    compute_early_cascade_weights,
    eb_moe_shrink_hessian,
    eb_moe_shrink_w2_hessian,
    prepare_cholesky_fp64_rel,
    solve_direct_rd_v41_allocation,
)
from eidocal_v12.schema import compute_content_sha256, contains_nul_byte, count_logical_turns, make_row_id
from eidocal_v12.verify_eidocal_ptq import find_nul_byte_fields, verify_row_hygiene


# ---------------------------------------------------------------------------
# 1. Early-Layer Cascade Weights & Smooth Waterfill + layer_min_bpw
# ---------------------------------------------------------------------------

def test_early_cascade_weights_monotonicity_and_boundaries() -> None:
    w = compute_early_cascade_weights(40, cascade_amp=1.60, cascade_cutoff=20, cascade_power=1.2)
    assert len(w) == 40
    # Exact boundary values
    assert abs(w[0] - 1.60) < 1e-12
    assert w[19] > 0.0
    assert all(v == 0.0 for v in w[20:])
    # Strictly monotonically decreasing on 0..cutoff-1
    for i in range(19):
        assert w[i] > w[i + 1], f"Expected strict decrease at layer {i}: {w[i]} vs {w[i + 1]}"
    # Exact formula check at midpoint l=10
    assert abs(w[10] - 1.60 * (0.5 ** 1.2)) < 1e-12

    # Edge cases: empty, zero amplitude, zero cutoff, cutoff > n_layers
    assert compute_early_cascade_weights(0) == []
    assert compute_early_cascade_weights(8, cascade_amp=0.0) == [0.0] * 8
    assert compute_early_cascade_weights(8, cascade_cutoff=0) == [0.0] * 8
    w_short = compute_early_cascade_weights(5, cascade_amp=1.60, cascade_cutoff=20, cascade_power=1.2)
    assert len(w_short) == 5 and all(w_short[i] > w_short[i + 1] > 0.0 for i in range(4))

    # Input validation
    with pytest.raises(ValueError):
        compute_early_cascade_weights(-1)
    with pytest.raises(ValueError):
        compute_early_cascade_weights(10, cascade_amp=-0.1)
    with pytest.raises(ValueError):
        compute_early_cascade_weights(10, cascade_cutoff=-1)
    with pytest.raises(ValueError):
        compute_early_cascade_weights(10, cascade_power=0.0)


def test_direct_rd_cascade_prevents_early_starvation_and_honors_layer_min_bpw() -> None:
    rate_bpw = [2.0, 2.5, 3.0, 3.5, 4.0]
    rate_mse = [0.07261, 0.03636, 0.01839, 0.00934, 0.00486]
    n_layers = 40
    # Simulate frozen-route DS-4.1 pathology: early layers L00..L10 appear flat in frozen-route
    # probe while mid/late layers L20..L35 appear 3x steeper, causing early-layer starvation.
    layer_kl_curves = []
    for l_idx in range(n_layers):
        scale = 0.40 if l_idx < 12 else (1.40 if 20 <= l_idx <= 35 else 0.70)
        layer_kl_curves.append([scale * m for m in rate_mse])

    route_counts = [[float(1000 / (e + 1)) for e in range(16)] for _ in range(n_layers)]
    dspark_floors = {36: 2.35, 37: 2.45, 38: 2.45, 39: 2.50}

    # Baseline without cascade starves L00..L09 down near minimum rate (2.0 bpw)
    res_base = solve_direct_rd_v41_allocation(
        layer_kl_curves, route_counts, rate_bpw, rate_mse, target_bpw=2.55, route_exp=0.50
    )
    # 1-flag DS-4.1 cascade fix + DSpark late-layer floors
    res_casc = solve_direct_rd_v41_allocation(
        layer_kl_curves,
        route_counts,
        rate_bpw,
        rate_mse,
        target_bpw=2.55,
        route_exp=0.50,
        cascade_amp=1.60,
        cascade_cutoff=20,
        cascade_power=1.2,
        layer_min_bpw=dspark_floors,
    )

    early_base = sum(res_base.layer_target_bpw[:10]) / 10.0
    early_casc = sum(res_casc.layer_target_bpw[:10]) / 10.0
    assert early_base < 2.15, f"Baseline should starve early layers under frozen probe, got {early_base:.3f}"
    assert early_casc > early_base + 0.35, (
        f"Cascade smooth waterfill must lift L00..L09 budget substantially: {early_base:.3f} -> {early_casc:.3f}"
    )
    # Strictly monotone boost across identical-sensitivity early layers L00 > L05 > L10
    assert res_casc.layer_target_bpw[0] > res_casc.layer_target_bpw[5] > res_casc.layer_target_bpw[10]
    # Exact budget conservation
    assert abs(sum(res_casc.layer_target_bpw) / n_layers - 2.55) < 1e-6
    assert abs(res_casc.realized_bpw - 2.55) <= 0.03
    # DSpark layer_min_bpw floors strictly honored
    for lid, fl in dspark_floors.items():
        assert res_casc.layer_target_bpw[lid] >= fl - 1e-9, (
            f"Layer {lid} target {res_casc.layer_target_bpw[lid]:.4f} violated floor {fl}"
        )

    # Also verify layer_min_bpw works cleanly in default (non-smooth) convex-hull mode
    res_hull_fl = solve_direct_rd_v41_allocation(
        layer_kl_curves,
        route_counts,
        rate_bpw,
        rate_mse,
        target_bpw=2.55,
        layer_min_bpw=dspark_floors,
    )
    for lid, fl in dspark_floors.items():
        assert res_hull_fl.layer_target_bpw[lid] >= fl - 1e-9

    # Infeasible floor sum fails closed
    with pytest.raises(ValueError, match="exceeds total budget"):
        solve_direct_rd_v41_allocation(
            layer_kl_curves[:4],
            route_counts[:4],
            rate_bpw,
            rate_mse,
            target_bpw=2.20,
            layer_min_bpw={0: 3.0, 1: 3.0, 2: 3.0, 3: 3.0},
        )


# ---------------------------------------------------------------------------
# 2. Strict FP64 Relative Cholesky Scale Invariance (1e-8 .. 1e+2)
# ---------------------------------------------------------------------------

def test_prepare_cholesky_fp64_rel_scale_invariance_kimi_range() -> None:
    rng = np.random.default_rng(20261231)
    k = 32
    # Construct correlated rank-20 PSD Hessian with anisotropic diagonal and off-diagonals
    a = rng.standard_normal((20, k)) * np.linspace(0.5, 2.5, k)
    h0 = (a.T @ a) / 20.0
    h0 = h0 / float(np.mean(np.diag(h0)))  # unit mean diagonal

    ref = prepare_cholesky_fp64_rel(h0, lam_rel=0.03)
    assert ref.h_damped.dtype == np.float64
    assert ref.l_chol.dtype == np.float64
    assert ref.h_diag_norm.dtype == np.float64
    assert abs(ref.mean_diag - 1.0) < 1e-12
    assert abs(ref.effective_lam_rel - 0.03) < 1e-15
    assert np.allclose(ref.l_chol @ ref.l_chol.T, ref.h_damped, rtol=1e-13, atol=1e-14)
    assert abs(float(np.mean(ref.h_diag_norm)) - 1.0) < 1e-12

    # Exact scale invariance across 10 orders of magnitude (including Kimi L12 6.64e-7 & L36 1.69e-5!)
    for scale in (1e-8, 6.64e-7, 1.69e-5, 3.36e-4, 1e-2, 1.0, 4.44e-1, 1e2):
        res = prepare_cholesky_fp64_rel(h0 * scale, lam_rel=0.03)
        assert abs(res.mean_diag - scale) / scale < 1e-12
        assert abs(res.effective_lam_rel - 0.03) < 1e-15
        assert np.allclose(res.h_damped, ref.h_damped, rtol=1e-12, atol=1e-13), f"Failed at scale={scale}"
        assert np.allclose(res.l_chol, ref.l_chol, rtol=1e-12, atol=1e-13), f"Failed L at scale={scale}"
        assert np.allclose(res.h_diag_norm, ref.h_diag_norm, rtol=1e-12, atol=1e-13), f"Failed diag at scale={scale}"
        assert np.allclose(res.l_chol @ res.l_chol.T, res.h_damped, rtol=1e-13, atol=1e-14)

    # Prove explicitly that Kimi L12 scale (6.64e-7) is NOT swamped like a fixed 1e-5 damping floor!
    h_l12 = h0 * 6.64e-7
    res_l12 = prepare_cholesky_fp64_rel(h_l12, lam_rel=0.03)
    # Relative off-diagonal energy vs diagonal is preserved verbatim (vs collapsed by 15x under fixed 1e-5!)
    off_mask = ~np.eye(k, dtype=bool)
    off_ratio_ref = float(np.linalg.norm(ref.h_damped[off_mask]) / np.linalg.norm(np.diag(ref.h_damped)))
    off_ratio_l12 = float(np.linalg.norm(res_l12.h_damped[off_mask]) / np.linalg.norm(np.diag(res_l12.h_damped)))
    assert abs(off_ratio_l12 - off_ratio_ref) < 1e-13

    # Contrast with legacy fixed 1e-5 floor on the exact same Kimi L12 matrix -> swamps by >15x!
    h_naive_swamped = h_l12 + max(0.03 * 6.64e-7, 1e-5) * np.eye(k, dtype=np.float64)
    off_ratio_swamped = float(
        np.linalg.norm(h_naive_swamped[off_mask]) / np.linalg.norm(np.diag(h_naive_swamped))
    )
    assert off_ratio_swamped < 0.10 * off_ratio_ref, "Sanity check: fixed 1e-5 floor must swamp 6.64e-7 matrix"

    # Degenerate all-zero Hessian falls back cleanly to scaled identity without NaN
    res_zero = prepare_cholesky_fp64_rel(np.zeros((8, 8), dtype=np.float64), lam_rel=0.03)
    assert np.all(np.isfinite(res_zero.l_chol))
    assert np.allclose(res_zero.l_chol @ res_zero.l_chol.T, res_zero.h_damped, rtol=1e-13, atol=1e-14)

    # Validation guards
    with pytest.raises(ValueError):
        prepare_cholesky_fp64_rel(np.ones((4, 3)))
    with pytest.raises(ValueError):
        prepare_cholesky_fp64_rel(np.array([[1.0, float("nan")], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        prepare_cholesky_fp64_rel(h0, lam_rel=-0.01)
    with pytest.raises(ValueError):
        prepare_cholesky_fp64_rel(h0, min_trace=0.0)


# ---------------------------------------------------------------------------
# 3. FLARE_RS_MIN = 1e-7 Preserves Kimi L01..L36 Subnormal Row Scales in FP16
# ---------------------------------------------------------------------------

def test_flare_rs_min_preserves_kimi_subnormals_in_fp16() -> None:
    fp16_min_subnormal = float(np.nextafter(np.float16(0.0), np.float16(1.0)))
    assert abs(fp16_min_subnormal - 5.960464477539063e-8) < 1e-13
    assert FLARE_RS_MIN == 1e-7
    assert FLARE_RS_MIN > fp16_min_subnormal

    # Clamping at FLARE_RS_MIN stays strictly positive after float16 rounding
    rs_floor_f16 = float(np.float16(FLARE_RS_MIN))
    assert rs_floor_f16 > 0.0 and math.isfinite(rs_floor_f16)

    # Kimi-K3.1-Pro L01..L36 near-dead w1/w3 rows down to 9.88e-7 are preserved accurately in FP16
    kimi_min_row = 9.88e-7
    snapped_v41 = float(np.float16(max(kimi_min_row, FLARE_RS_MIN)))
    rel_err_v41 = abs(snapped_v41 - kimi_min_row) / kimi_min_row
    assert snapped_v41 > 0.0
    assert rel_err_v41 < 0.04, f"Expected <4% FP16 subnormal quantization error, got {rel_err_v41:.4f}"

    # Whereas legacy 1e-5 clamp inflates 9.88e-7 by >10x!
    snapped_legacy = float(np.float16(max(kimi_min_row, 1e-5)))
    assert snapped_legacy / kimi_min_row > 10.0


# ---------------------------------------------------------------------------
# 4. Ledoit-Wolf W2 Shrinkage (eta=0.28): Config Compat, PSD & Trace Preservation
# ---------------------------------------------------------------------------

def test_ledoit_wolf_w2_shrinkage_psd_and_trace_preservation() -> None:
    # Strict backward compatibility on EBMoEPriorConfig
    cfg_default = EBMoEPriorConfig()
    assert cfg_default.n0_w1 == 512.0
    assert cfg_default.n0_w2 == 256.0
    assert cfg_default.ledoit_wolf_eta == 0.0
    assert cfg_default.ledoit_wolf_eta_w2 == 0.0
    assert cfg_default.effective_lw_eta_w2() == 0.0
    assert RECOMMENDED_LW_ETA_W2 == 0.28

    # W2-only LW shrinkage leaves W1 untouched (ledoit_wolf_eta == 0.0)
    cfg_w2 = EBMoEPriorConfig(ledoit_wolf_eta_w2=RECOMMENDED_LW_ETA_W2)
    assert cfg_w2.ledoit_wolf_eta == 0.0
    assert cfg_w2.effective_lw_eta_w2() == 0.28

    # Legacy single-eta config still propagates to effective_lw_eta_w2()
    cfg_legacy = EBMoEPriorConfig(ledoit_wolf_eta=0.20)
    assert cfg_legacy.effective_lw_eta_w2() == 0.20

    # Construct rank-deficient PSD H_expert and full-rank PSD H_layer (different scales)
    rng = np.random.default_rng(77)
    d = 16
    u_exp = rng.standard_normal((4, d))  # rank 4 < 16 -> singular!
    h_exp = (u_exp.T @ u_exp) * 1e-4
    u_lay = rng.standard_normal((64, d))
    h_lay = (u_lay.T @ u_lay) * 1e-2

    h_eb = np.asarray(
        eb_moe_shrink_hessian(
            h_exp.tolist(), h_lay.tolist(), n_expert_tokens=128, prior_tokens_n0=256.0, ledoit_wolf_eta=0.0
        ),
        dtype=np.float64,
    )
    h_lw = np.asarray(
        eb_moe_shrink_hessian(
            h_exp.tolist(), h_lay.tolist(), n_expert_tokens=128, prior_tokens_n0=256.0, ledoit_wolf_eta=0.28
        ),
        dtype=np.float64,
    )

    # Exact symmetry, exact trace preservation, and strict positive definiteness!
    assert np.allclose(h_lw, h_lw.T, atol=1e-15)
    assert abs(float(np.trace(h_lw)) - float(np.trace(h_eb))) / float(np.trace(h_eb)) < 1e-13
    eig_eb = np.linalg.eigvalsh(h_eb)
    eig_lw = np.linalg.eigvalsh(h_lw)
    assert float(eig_lw[0]) > 0.0
    # Ledoit-Wolf shrinkage strictly raises min eigenvalue and improves condition number
    assert float(eig_lw[0]) > float(eig_eb[0])
    assert (float(eig_lw[-1]) / float(eig_lw[0])) < (float(eig_eb[-1]) / float(eig_eb[0]))
    # Off-diagonals scaled by exact (1 - 0.28) = 0.72
    off_mask = ~np.eye(d, dtype=bool)
    assert np.allclose(h_lw[off_mask], 0.72 * h_eb[off_mask], rtol=1e-13, atol=1e-15)

    # Specialized W2 helper with match_layer_trace=True matches H_expert trace + preserves PSD
    h_w2_tm = np.asarray(
        eb_moe_shrink_w2_hessian(
            h_exp.tolist(),
            h_lay.tolist(),
            n_expert_tokens=128.0,
            prior_tokens_n0=256.0,
            ledoit_wolf_eta_w2=0.28,
            match_layer_trace=True,
        ),
        dtype=np.float64,
    )
    assert abs(float(np.trace(h_w2_tm)) - float(np.trace(h_exp))) / float(np.trace(h_exp)) < 1e-13
    assert float(np.linalg.eigvalsh(h_w2_tm)[0]) > 0.0


# ---------------------------------------------------------------------------
# 5. EidoCal v1.2.x Embedded NUL-Byte Hygiene Guard
# ---------------------------------------------------------------------------

def _make_clean_row(
    *,
    fmt: str = "raw_text",
    domain: str = "code",
    text: str | None = "fn main() { println!(\"clean rust\"); }",
    messages: list | str | None = None,
    has_tools: bool = False,
    tools_json: str | None = None,
    context_files_json: str | None = None,
) -> dict:
    msg_for_sha = json.loads(messages) if isinstance(messages, str) else messages
    sha = compute_content_sha256(fmt=fmt, text=text, messages=msg_for_sha, tools_json=tools_json)
    return {
        "row_id": make_row_id(domain, fmt, "common-pile/stackv2_edu_filtered", sha),
        "v11_row_id": None,
        "split": "eval_diagnostics",
        "source_tier": "ood_only",
        "domain": domain,
        "sub_domain": "core",
        "format": fmt,
        "language": None if domain == "code" else "english",
        "programming_language": "rust" if domain == "code" else None,
        "n_turns": 0 if fmt == "raw_text" else count_logical_turns(msg_for_sha),
        "has_tools": has_tools,
        "length_bucket": "2k",
        "est_tokens": 64,
        "text": text,
        "messages": messages,
        "tools_json": tools_json,
        "context_files_json": context_files_json,
        "source_dataset": "common-pile/stackv2_edu_filtered",
        "source_revision": "deadbeef",
        "source_url": None,
        "license_spdx": "MIT",
        "synthetic_origin": "human",
        "lineage_group": "org/nul_test",
        "sha256": sha,
    }


def test_eidocal_nul_byte_rejection_all_payload_fields() -> None:
    assert contains_nul_byte("clean string") is False
    assert contains_nul_byte("bad\x00string") is True
    assert contains_nul_byte(b"bad\x00bytes") is True
    assert contains_nul_byte([{"role": "assistant", "content": "ok\x00bad"}]) is True
    assert contains_nul_byte([{"role": "assistant", "content": "completely clean"}]) is False

    # Clean raw_text row passes — including literal r"\u0000" escape sequence in source code!
    clean_code = _make_clean_row(text='const NUL_ESC: &str = "\\u0000";\nfn main() {}')
    assert find_nul_byte_fields(clean_code) == []
    verify_row_hygiene(clean_code)

    # 1. Embedded NUL in raw_text text field fails closed with RuntimeError
    bad_raw = _make_clean_row(text="fn main() {\x00}")
    assert find_nul_byte_fields(bad_raw) == ["text"]
    with pytest.raises(RuntimeError, match="embedded NUL byte"):
        verify_row_hygiene(bad_raw)

    # 2. Embedded NUL in chat messages[].content fails closed
    bad_msg = _make_clean_row(
        fmt="chat",
        domain="grounded_chat",
        text=None,
        messages=[
            {"role": "user", "content": "Explain checksums."},
            {"role": "assistant", "content": "A checksum verifies integrity\x00."},
        ],
    )
    assert find_nul_byte_fields(bad_msg) == ["messages"]
    with pytest.raises(RuntimeError, match="embedded NUL byte"):
        verify_row_hygiene(bad_msg)

    # 3. Embedded NUL in chat messages[].reasoning_content fails closed
    bad_rc = _make_clean_row(
        fmt="chat",
        domain="math",
        text=None,
        messages=[
            {"role": "user", "content": "Compute 2+2."},
            {"role": "assistant", "reasoning_content": "step 1\x00step 2", "content": "4"},
        ],
    )
    assert find_nul_byte_fields(bad_rc) == ["messages"]
    with pytest.raises(RuntimeError, match="embedded NUL byte"):
        verify_row_hygiene(bad_rc)

    # 4. Parquet JSON-serialized messages string with escaped \u0000 fails closed!
    bad_pq_msg = _make_clean_row(
        fmt="chat",
        domain="grounded_chat",
        text=None,
        messages=json.dumps([
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Corrupted\x00payload"},
        ]),
    )
    assert find_nul_byte_fields(bad_pq_msg) == ["messages"]
    with pytest.raises(RuntimeError, match="embedded NUL byte"):
        verify_row_hygiene(bad_pq_msg)

    # 5. Embedded NUL inside tools_json or context_files_json fails closed!
    bad_tools = _make_clean_row(
        fmt="chat",
        domain="structured_tools",
        text=None,
        messages=[{"role": "user", "content": "Call tool"}, {"role": "assistant", "content": "Done."}],
        has_tools=True,
        tools_json=json.dumps([{"name": "read\x00file", "description": "bad"}]),
    )
    assert find_nul_byte_fields(bad_tools) == ["tools_json"]
    with pytest.raises(RuntimeError, match="embedded NUL byte"):
        verify_row_hygiene(bad_tools)

    bad_ctx = _make_clean_row(
        fmt="chat",
        domain="code",
        text=None,
        messages=[{"role": "user", "content": "Inspect"}, {"role": "assistant", "content": "Inspected."}],
        context_files_json=json.dumps({"src/a.rs": "fn f() {}\x00"}),
    )
    assert find_nul_byte_fields(bad_ctx) == ["context_files_json"]
    with pytest.raises(RuntimeError, match="embedded NUL byte"):
        verify_row_hygiene(bad_ctx)


def test_quantkit_mirrors_lw_eta_w2_and_cascade_fields() -> None:
    from types import SimpleNamespace
    from quantkit.config import AllocatorPolicy, TransformConfig
    from quantkit.core.allocator import WarpedInvertedHannProfile

    tc_default = TransformConfig()
    assert tc_default.effective_lw_eta_w2() == 0.0
    tc_w2 = TransformConfig(ledoit_wolf_eta=0.0, ledoit_wolf_eta_w2=0.28)
    assert tc_w2.effective_lw_eta_w2() == 0.28
    tc_fallback = TransformConfig(ledoit_wolf_eta=0.15, ledoit_wolf_eta_w2=0.0)
    assert tc_fallback.effective_lw_eta_w2() == 0.15

    spec = SimpleNamespace(loop_layers=())
    prof = WarpedInvertedHannProfile()
    r_base = prof.compute(list(range(40)), spec, AllocatorPolicy(cascade_amp=0.0), [])
    r_casc = prof.compute(list(range(40)), spec, AllocatorPolicy(cascade_amp=1.60, cascade_cutoff=20, cascade_power=1.2), [])
    assert r_casc.layer_weights[0] > r_base.layer_weights[0]
    assert r_casc.layer_weights[2] > r_base.layer_weights[2]


def test_turbo_codec_prep_ldlq_scale_invariance_sub_1e6() -> None:
    import torch
    from bvt_v41.turbo_codec import BvtV4EncoderContext, get_k32_perm

    # Minimal dummy ctx without loading GPU .so to test CPU prep_ldlq / prep_ldlq_batch directly
    ctx = object.__new__(BvtV4EncoderContext)
    ctx.k32_perm_t, ctx.k32_inv_t = get_k32_perm(torch.device("cpu"))

    torch.manual_seed(7)
    a = torch.randn((128, 128), dtype=torch.float64)
    h_base = (a.t() @ a) / 128.0 + 0.05 * torch.eye(128, dtype=torch.float64)
    h_tiny = h_base * 6.64e-7  # Kimi-K3.1-Pro L12 post-SiTU H_mid scale

    u1, hr1, rings1 = ctx.prep_ldlq(h_base.float())
    u2, hr2, rings2 = ctx.prep_ldlq(h_tiny)
    assert torch.isfinite(u2).all() and torch.isfinite(hr2).all()
    assert torch.allclose(u1, u2, rtol=1e-4, atol=1e-4)
    assert torch.allclose(hr1, hr2, rtol=1e-4, atol=1e-4)
    for r1, r2 in zip(rings1, rings2):
        assert torch.allclose(r1, r2, rtol=1e-4, atol=1e-4)

    batch = ctx.prep_ldlq_batch([h_base.float(), h_tiny])
    assert torch.allclose(batch[0][0], batch[1][0], rtol=1e-4, atol=1e-4)
