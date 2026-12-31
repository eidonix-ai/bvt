# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for QuantKit core: bundled LUTs, eidocal_v12 CUDA safety, RunFingerprint, KKT allocator, and BVT unpack oracle."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from bvt_v41.lut_dyadic import FROZEN_V4_P1_8K_D2_SHA256
from bvt_v41.turbo_codec import (
    BvtV4EncoderContext,
    RATE_IDS,
    RATE_KSTEP,
    RATE_SBITS_FLAGSHIP,
    SHA256_P1_4K_D4,
    SHA256_P1_8K_D2,
    SHA256_P2_4K_D4,
    SIGN_XOR_D2,
    SIGN_XOR_D4,
    get_k32_perm,
    load_bvt_v4_luts,
    load_p2_4k_d4_lut,
    pack_vsteps_to_n32k64_u8,
    unpack_n32k64_to_w_hat,
)
from quantkit.config import (
    AllocatorPolicy,
    ResumeConflictError,
    RunFingerprint,
    WorkDirState,
)
from quantkit.core.allocator import LoadedSensitivityJsonProfile, solve_joint_kkt_allocation
from quantkit.core.gates import verify_gate0_matrix
from quantkit.core.protocol import get_protocol
from quantkit.core.types import EncodedMatrix, ModelSpec


def test_bundled_luts_and_fixed_lut_dyadic_sha256() -> None:
    assert len(FROZEN_V4_P1_8K_D2_SHA256) == 64
    assert FROZEN_V4_P1_8K_D2_SHA256 == SHA256_P1_8K_D2

    luts = load_bvt_v4_luts()  # default bundled path via importlib.resources
    assert luts["p1_8k_d2_sha256"] == SHA256_P1_8K_D2
    assert luts["p1_4k_d4_sha256"] == SHA256_P1_4K_D4
    assert luts["p2_4k_d4_sha256"] == SHA256_P2_4K_D4
    arr_p2, rms_p2, sha_p2 = load_p2_4k_d4_lut()
    assert arr_p2.shape == (2048,) and rms_p2 > 16.0 and sha_p2 == SHA256_P2_4K_D4


def test_eidocal_v12_import_does_not_clobber_cuda_visible_devices() -> None:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        "import os; "
        "import eidocal_v12.eidocal_mix, eidocal_v12.eval_eidocal_kld, eidocal_v12.eidocal_opd; "
        "assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0,1,2,3', os.environ.get('CUDA_VISIBLE_DEVICES')"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_prep_ldlq_batch_per_index_fp64_fallback() -> None:
    """Only failing Cholesky indices fall back to prep_ldlq(); healthy indices stay batched FP32."""
    ctx = object.__new__(BvtV4EncoderContext)
    ctx.device = torch.device("cpu")
    ctx.k32_perm_t, ctx.k32_inv_t = get_k32_perm(torch.device("cpu"))

    fallback_calls: list[int] = []
    orig_prep = BvtV4EncoderContext.prep_ldlq

    def _spy_prep(self, H):
        fallback_calls.append(int(H.shape[0]))
        return orig_prep(self, H)

    ctx.prep_ldlq = lambda h: _spy_prep(ctx, h)  # type: ignore[method-assign]

    K = 128
    eye = torch.eye(K, dtype=torch.float32)
    h_good = eye * 2.0 + 0.05
    # Negative-definite matrix triggers FP32 cholesky_ex info != 0 ONLY on index 2
    h_bad = -eye.clone()
    h_bad[0, 0] = 1.0  # positive diag_mean after jitter fallback still exercises single-matrix path
    h_bad_singular = torch.zeros((K, K), dtype=torch.float32)

    out = BvtV4EncoderContext.prep_ldlq_batch(ctx, [h_good, h_good.clone(), h_bad_singular, h_good.clone()])
    assert len(out) == 4
    assert len(fallback_calls) == 1, f"Expected exactly 1 per-index fallback, got {len(fallback_calls)}"
    for U, Hr, rings in out:
        assert U.shape == (K, K) and torch.isfinite(U).all()
        assert len(rings) == K // 32


def test_bvt_gate0_unpack_oracle_all_rates_and_post_beta_fold() -> None:
    """Bit-exact 0.0e+00 transform-domain oracle across all 6 primary + 2 Vernier rates + post-beta fold."""
    proto = get_protocol("bvt")
    opts = proto.parse_options({"profile": "flagship"})
    luts = load_bvt_v4_luts()
    rng = np.random.default_rng(77)

    # Synthetic inhomogeneous row scales [0.01..2.50]
    N, K = 64, 128
    rs_np = np.linspace(0.01, 2.50, N, dtype=np.float32).astype(np.float16)

    for rid in RATE_IDS:
        ks = RATE_KSTEP[rid]
        sb = RATE_SBITS_FLAGSHIP[rid]
        v = rng.integers(0, 1 << ks, size=(N // 32, K // 32, 8, 64), dtype=np.uint8)
        codes = pack_vsteps_to_n32k64_u8(v, rid, sb)
        w_h, w_m = unpack_n32k64_to_w_hat(
            codes, rs_np, rid, s_bits_map=RATE_SBITS_FLAGSHIP, sign_xor_mode=SIGN_XOR_D2, luts=luts
        )
        enc = EncodedMatrix(
            rate_id=rid,
            shape=(N, K),
            tensors={"codes_u8": torch.from_numpy(codes), "row_scale_fp16": torch.from_numpy(rs_np.copy())},
            w_hat=w_m,
            w_hat_transform=w_h,
            metadata={"sign_xor_mode": SIGN_XOR_D2, "n_k32_valid": K // 32},
        )
        rep = verify_gate0_matrix(proto, None, enc, options=opts, tag=f"R{rid}")
        assert rep["transform_max_abs"] == 0.0

        # Apply beta_fold and verify post-beta Gate 0 remains strictly 0.0e+00!
        enc_b = proto.apply_scalar_beta_fold(enc, 1.03125, options=opts)
        rep_b = verify_gate0_matrix(proto, None, enc_b, options=opts, tag=f"R{rid}.post_beta")
        assert rep_b["transform_max_abs"] == 0.0

    # Coupled Vernier rates 12 (4.5 bpw) and 8 (5.0 bpw)
    for v_rid, r_lo in ((12, 1), (8, 3)):
        v1 = rng.integers(0, 1 << RATE_KSTEP[3], size=(N // 32, K // 32, 8, 64), dtype=np.uint8)
        v2 = rng.integers(0, 1 << RATE_KSTEP[r_lo], size=(N // 32, K // 32, 8, 64), dtype=np.uint8)
        sb1 = pack_vsteps_to_n32k64_u8(v1, 3, RATE_SBITS_FLAGSHIP[3])
        sb2 = pack_vsteps_to_n32k64_u8(v2, r_lo, RATE_SBITS_FLAGSHIP[r_lo])
        codes_v = np.ascontiguousarray(np.concatenate([sb1, sb2], axis=-1))
        w_h, w_m = unpack_n32k64_to_w_hat(
            codes_v, rs_np, v_rid, s_bits_map=RATE_SBITS_FLAGSHIP, sign_xor_mode=SIGN_XOR_D4, luts=luts
        )
        enc_v = EncodedMatrix(
            rate_id=v_rid,
            shape=(N, K),
            tensors={"codes_u8": torch.from_numpy(codes_v), "row_scale_fp16": torch.from_numpy(rs_np.copy())},
            w_hat=w_m,
            w_hat_transform=w_h,
            metadata={"sign_xor_mode": SIGN_XOR_D4, "n_k32_valid": K // 32},
        )
        assert verify_gate0_matrix(proto, None, enc_v, options=opts, tag=f"V{v_rid}")["transform_max_abs"] == 0.0


def test_run_fingerprint_invalidation_and_dirty_workdir(tmp_path: Path) -> None:
    def _mk_fp(**over):
        base = dict(
            model_digest="m_abc",
            calib_dataset="eidonix/eidocal-ptq@v1.2.1",
            mix_canonical={"name": "default", "tokens": "4M"},
            sidecar_manifest_sha=None,
            tokenizer_digest="tok_1",
            chat_template_digest="tmpl_1",
            effort_map={"chat": "none"},
            trust_remote_code=False,
            seq_len=2048,
            target_seqs=256,
            seed=42,
            adapter_name="hf_moe",
            adapter_version="1.0",
            protocol_name="bvt",
            protocol_abi_hash="abi_1",
            target_bpw=3.30,
            tp=4,
            allocator_policy={"route_exp": 0.5},
            sensitivity_sha=None,
            transform_config={"eb_n0_w2": 256.0},
            protocol_options={"profile": "flagship"},
            lut_digests={"p1_8k_d2": SHA256_P1_8K_D2},
            kernel_source_sha="cu_1",
            cuda_arch="sm_120a",
        )
        base.update(over)
        return RunFingerprint.compute(**base)

    fp0 = _mk_fp()
    # Mutating model_digest invalidates capture_hash & downstream (not pack_hash)
    assert fp0.pack_hash == _mk_fp(model_digest="m_xyz").pack_hash
    assert fp0.capture_hash != _mk_fp(model_digest="m_xyz").capture_hash
    # Mutating chat_template or effort invalidates pack_hash
    assert fp0.pack_hash != _mk_fp(chat_template_digest="tmpl_2").pack_hash
    assert fp0.pack_hash != _mk_fp(effort_map={"chat": "high"}).pack_hash
    # Mutating lut_digests or cuda_arch invalidates encode_hash only
    fp_arch = _mk_fp(cuda_arch="sm_121a")
    assert fp0.alloc_hash == fp_arch.alloc_hash and fp0.encode_hash != fp_arch.encode_hash

    # Dirty work-dir without --resume or --force-clean must fail closed
    wdir = tmp_path / "work"
    wdir.mkdir()
    (wdir / "stray.txt").write_text("dirty")
    mgr = WorkDirState(wdir)
    with pytest.raises(ResumeConflictError):
        mgr.validate_or_initialize(fp0, resume=False, force_clean=False)

    # Clean work-dir initializes, resumes on matching hash, fails closed on mismatch, purges selectively on force_clean
    wdir2 = tmp_path / "work2"
    mgr2 = WorkDirState(wdir2)
    mgr2.validate_or_initialize(fp0, resume=False, force_clean=False)
    (wdir2 / "calib_pack.pt").write_bytes(b"pack")
    (wdir2 / "shards").mkdir()
    (wdir2 / "shards" / "layer_00_r0.safetensors").write_bytes(b"shard")

    # Exact resume passes
    mgr2.validate_or_initialize(fp0, resume=True, force_clean=False)
    # Changed cuda_arch -> encode_hash mismatch fails closed under --resume
    with pytest.raises(ResumeConflictError):
        mgr2.validate_or_initialize(fp_arch, resume=True, force_clean=False)
    # With --force-clean, shards are purged while still-valid calib_pack.pt survives!
    mgr2.validate_or_initialize(fp_arch, resume=True, force_clean=True)
    assert (wdir2 / "calib_pack.pt").is_file()
    assert not (wdir2 / "shards").exists()


def test_unified_joint_kkt_allocator_tp_shard_w2_overhead(tmp_path: Path) -> None:
    """Verify exact TP-shard W2 overhead (`16 / I_local`, 4x fix), 0% R150, c_min=0, and exact bpw bound."""
    proto = get_protocol("bvt")
    opts = proto.parse_options({"profile": "flagship"})
    spec = ModelSpec(
        model_id="synthetic-glm54",
        model_type="glm_loop",
        architectures=("GlmLoopForCausalLM",),
        num_layers=8,
        quant_layers=(1, 2, 3, 4, 5, 6, 7, 8),
        loop_layers=(3, 4, 5),
        mtp_layers=(8,),
        h_dim=6144,
        i_full=2048,
        tp_size=4,
        i_local=512,
        num_experts=16,
        top_k=4,
    )
    rng = np.random.default_rng(123)
    rc = {l: (rng.lognormal(mean=2.0, sigma=1.2, size=16) * 100.0).tolist() for l in spec.quant_layers}
    # Force one truly cold expert (0 tokens) to prove c_min=0 doesn't crash or floor-inflate
    rc[1][0] = 0.0

    policy = AllocatorPolicy(
        depth_profile="warped_hann",
        route_exp=0.50,
        c_min=0.0,
        min_rate_bpw=2.0,
        min_rate_loop_bpw=3.0,
        w2_mult=0.80,
        max_vernier_frac=0.06,
        mtp_policy="pin_r250",
    )
    plan = solve_joint_kkt_allocation(
        protocol=proto,
        model_spec=spec,
        route_counts=rc,
        target_bpw=3.30,
        policy=policy,
        protocol_options=opts,
    )
    s = plan.summary
    # Realized effective bpw (including TP-shard overhead) must never overshoot target_bpw!
    assert plan.realized_eff_bpw <= 3.30 + 1e-4
    assert plan.realized_eff_bpw >= 3.25
    # Verify exact TP-shard W2 overhead = 16 / 512 = 0.03125 (NOT 16 / 2048 = 0.0078125!)
    w2_overhead = s["w2_mean_total_bpw"] - s["w2_mean_code_bpw"]
    assert abs(w2_overhead - (16.0 / 512.0)) < 1e-5, f"Expected 16/512=0.03125, got {w2_overhead}"
    w13_overhead = s["w13_mean_total_bpw"] - s["w13_mean_code_bpw"]
    assert abs(w13_overhead - (16.0 / 6144.0)) < 1e-5
    # 0% R150 (rate_id=0) floor
    assert 0 not in s["w13_hist"] and 0 not in s["w2_hist"]
    # Loop layers obey min_rate_loop_bpw=3.0 (rate_id >= 5)
    for l in spec.loop_layers:
        assert min(plan.layers[l].role_rates["w13"]) >= 5
    # MTP layer pinned to R250 (rate_id=3)
    assert set(plan.layers[8].role_rates["w13"]) == {3}
    assert set(plan.layers[8].role_rates["w2"]) == {3}

    # Test LoadedSensitivityJsonProfile with per-layer KL curves & loop reld weights
    sens_p = tmp_path / "sens.json"
    sens_data = {
        "layers": {
            str(l): {
                "weight": 1.0 + 0.1 * l,
                "kl_by_rate_id": {"1": 0.25, "3": 0.12, "5": 0.055, "6": 0.028, "7": 0.014, "12": 0.008, "8": 0.004},
                **({"per_pass": {"loop_c0": {"rel_delta": 0.4}, "loop_c1": {"rel_delta": 0.6}}} if l in spec.loop_layers else {}),
            }
            for l in range(1, 8)
        }
    }
    sens_p.write_text(json.dumps(sens_data), encoding="utf-8")
    pol_rd = AllocatorPolicy(depth_profile="loaded_json", sensitivity_path=str(sens_p), min_rate_bpw=2.0)
    plan_rd = solve_joint_kkt_allocation(
        protocol=proto, model_spec=spec, route_counts=rc, target_bpw=3.00, policy=pol_rd, protocol_options=opts
    )
    assert plan_rd.realized_eff_bpw <= 3.00 + 1e-4
    assert plan_rd.layers[3].pass_reld_weights == (0.4, 0.6)
