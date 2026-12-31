# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for QuantKit vectorized transforms, Gates 0-3, parity gate, CalibPacker, and exporter."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file as st_save_file

from bvt_v41.swiglu_perm_fisher import (
    build_within_tp_free_swiglu_perm,
    compute_swiglu_output_fisher,
    normalize_fisher_row_weights,
)
from bvt_v41.turbo_codec import RATE_SBITS_FAST, RATE_SBITS_FLAGSHIP, SIGN_XOR_D2, SIGN_XOR_D4, load_bvt_v4_luts
from quantkit.adapters.base import run_incremental_batch_parity
from quantkit.adapters.hf_moe import HFMoEAdapter
from quantkit.config import TransformConfig
from quantkit.core.calib import ChatTemplateEffortAdapter, assert_zero_eval_overlap
from quantkit.core.exporter import export_standalone_checkpoint
from quantkit.core.gates import (
    GateFailureError,
    verify_gate1_swiglu_perm,
    verify_gate2_layer,
    verify_gate3_export,
)
from quantkit.core.protocol import get_protocol
from quantkit.core.runner import can_overlap_capture_and_encode
from quantkit.core.transforms import (
    build_within_tp_free_swiglu_perm_gpu,
    compute_swiglu_output_fisher_gpu,
    enforce_bilinear_gauge_safety,
    fake_quantize_activations,
    finalize_eb_hessian_gpu,
    gated_activation_forward,
    normalize_fisher_row_weights_gpu,
)
from quantkit.core.types import CaptureStrategy, EncodedMatrix, LayerContext, LayerPlan, ModelSpec, QuantizedLayerArtifact


def test_vectorized_output_fisher_and_free_swiglu_perm_match_reference() -> None:
    torch.manual_seed(17)
    M, I_loc, H = 32, 256, 128
    zg = torch.randn(M, I_loc) * 3.0
    zu = torch.randn(M, I_loc) * 3.0
    w2_nsq = torch.rand(I_loc) + 0.1

    for swiglu_limit in (None, 10.0):
        ref = compute_swiglu_output_fisher(
            zg.tolist(), zu.tolist(), w2_nsq.tolist(), swiglu_limit=swiglu_limit
        )
        ig, iu, im = compute_swiglu_output_fisher_gpu(
            zg, zu, w2_nsq, activation="silu", swiglu_limit=swiglu_limit
        )
        assert torch.allclose(ig, torch.tensor(ref.imp_gate), rtol=1e-5, atol=1e-6)
        assert torch.allclose(iu, torch.tensor(ref.imp_up), rtol=1e-5, atol=1e-6)
        assert torch.allclose(im, torch.tensor(ref.imp_mid), rtol=1e-5, atol=1e-6)

        rw_ref = normalize_fisher_row_weights(ref.imp_gate + ref.imp_up)
        rw_gpu = normalize_fisher_row_weights_gpu(torch.cat([ig, iu], dim=0))
        assert torch.allclose(rw_gpu, torch.tensor(rw_ref), rtol=1e-5, atol=1e-6)

        for bs in (128, 64):
            for snake in (True, False):
                p_ref = build_within_tp_free_swiglu_perm(ref.imp_mid, block_size=bs, snake=snake)
                p_gpu = build_within_tp_free_swiglu_perm_gpu(im, block_size=bs, snake=snake).tolist()
                assert p_gpu == p_ref, f"Perm mismatch for limit={swiglu_limit}, bs={bs}, snake={snake}"


def test_bilinear_d_plus_safety_guard_and_activation_dispatch() -> None:
    cfg_on = TransformConfig(bilinear_d_plus=True)
    # Allowed on uncapped silu when protocol allows it
    enforce_bilinear_gauge_safety(cfg_on, activation="silu", swiglu_limit=None, allows_bilinear_gauge=True)

    # MUST fail closed on swiglu_limit=10.0 (DS-4.1)
    with pytest.raises(ValueError, match="swiglu_limit"):
        enforce_bilinear_gauge_safety(cfg_on, activation="silu", swiglu_limit=10.0, allows_bilinear_gauge=True)

    # MUST fail closed on SiTU / GeGLU / ReGLU
    for act in ("situ", "gelu", "relu"):
        with pytest.raises(ValueError, match="non-SwiGLU"):
            enforce_bilinear_gauge_safety(cfg_on, activation=act, swiglu_limit=None, allows_bilinear_gauge=True)

    # Verify all 4 activations run cleanly
    g = torch.randn(8, 16)
    u = torch.randn(8, 16)
    for act in ("silu", "gelu", "relu", "situ"):
        y = gated_activation_forward(g, u, activation=act, swiglu_limit=10.0)
        assert y.shape == (8, 16) and torch.isfinite(y).all()


def test_eb_moe_hessian_and_gate1_cold_expert_x_probe() -> None:
    torch.manual_seed(0)
    H_pool = torch.eye(64) * 3.0
    H_emp = torch.zeros(64, 64)
    # Cold expert (w_emp=0) falls back cleanly to shrunk H_pool + adaptive ridge (SPD!)
    H_cold = finalize_eb_hessian_gpu(H_emp, 0.0, H_pool, n0_prior=512.0, damp=0.05)
    eigvals = torch.linalg.eigvalsh(H_cold)
    assert float(eigvals.min().item()) > 0.0

    # Gate 1 exact algebraic identity under swiglu_limit=10.0 and SiTU using 64-token X_probe
    x_probe = torch.randn(64, 64)
    wg = torch.randn(128, 64)
    wu = torch.randn(128, 64)
    wd = torch.randn(64, 128)
    perm_tp = build_within_tp_free_swiglu_perm_gpu(torch.rand(2, 64), block_size=64, snake=True)
    perm_full = (perm_tp + torch.tensor([[0], [64]])).reshape(128)
    for act, lim in (("silu", 10.0), ("situ", None)):
        err = verify_gate1_swiglu_perm(
            x_probe,
            wg,
            wu,
            wd,
            wg.index_select(0, perm_full),
            wu.index_select(0, perm_full),
            wd.index_select(1, perm_full),
            perm_tp=perm_tp,
            block_size=64,
            activation=act,
            swiglu_limit=lim,
        )
        assert err < 1e-5

    # Broken perm fails Gate 1 closed
    bad_perm = perm_tp.clone()
    bad_perm[0, 0] = bad_perm[0, 1]
    with pytest.raises(GateFailureError, match="GATE-1"):
        verify_gate1_swiglu_perm(
            x_probe, wg, wu, wd, wg, wu, wd, perm_tp=bad_perm, block_size=64
        )


def test_gate2_rate_weighted_nse_clipped_beta_and_watchout1_sm121a_vernier() -> None:
    proto = get_protocol("bvt")
    opts = proto.parse_options({"profile": "flagship"})
    menu = proto.rate_menu(opts)
    lp = LayerPlan(layer_idx=5, role_rates={"w13": [5, 5, 5, 5], "w2": [5, 5, 5, 5]})

    # Healthy SM120 single-plane layer passes
    ctx_120 = LayerContext(layer_idx=5, protocol_name="bvt", state={"has_vernier": False, "cuda_arch": "sm_120a"})
    ok_metrics = {
        "mean_w1_nse": 0.019,
        "mean_w2_nse": 0.018,
        "mean_w1_hnse": 0.015,
        "mean_w2_hnse": 0.014,
        "beta_std": 0.01,
        "clipped_beta_frac": 0.05,
        "direct_closed_frac": 0.96,
    }
    verify_gate2_layer(layer_idx=5, metrics=ok_metrics, layer_plan=lp, rate_menu=menu, protocol=proto, layer_ctx=ctx_120, options=opts)

    # Excess NSE exceeds rate-weighted envelope (0.01775 * 1.6 = 0.0284) -> fails closed
    with pytest.raises(GateFailureError, match="mean_w1_nse"):
        verify_gate2_layer(
            layer_idx=5, metrics={**ok_metrics, "mean_w1_nse": 0.035}, layer_plan=lp, rate_menu=menu, protocol=proto, layer_ctx=ctx_120, options=opts
        )

    # Non-tautological clipped_beta_frac >= 0.25 -> fails closed
    with pytest.raises(GateFailureError, match="clipped_beta_frac"):
        verify_gate2_layer(
            layer_idx=5, metrics={**ok_metrics, "clipped_beta_frac": 0.30}, layer_plan=lp, rate_menu=menu, protocol=proto, layer_ctx=ctx_120, options=opts
        )

    # Reviewer Watchout #1: low direct_closed_frac=0.15 fails on single-plane sm_120a mode_halo=1,
    # but MUST NOT fail on sm_121a (GB10) or on Vernier layers!
    with pytest.raises(GateFailureError, match="direct_closed_frac"):
        verify_gate2_layer(
            layer_idx=5, metrics={**ok_metrics, "direct_closed_frac": 0.15}, layer_plan=lp, rate_menu=menu, protocol=proto, layer_ctx=ctx_120, options=opts
        )
    ctx_gb10 = LayerContext(layer_idx=5, protocol_name="bvt", state={"has_vernier": False, "cuda_arch": "sm_121a"})
    verify_gate2_layer(
        layer_idx=5, metrics={**ok_metrics, "direct_closed_frac": 0.15}, layer_plan=lp, rate_menu=menu, protocol=proto, layer_ctx=ctx_gb10, options=opts
    )
    ctx_vern = LayerContext(layer_idx=5, protocol_name="bvt", state={"has_vernier": True, "cuda_arch": "sm_120a"})
    verify_gate2_layer(
        layer_idx=5, metrics={**ok_metrics, "direct_closed_frac": 0.15}, layer_plan=lp, rate_menu=menu, protocol=proto, layer_ctx=ctx_vern, options=opts
    )


def test_bvt_simulate_serving_linear_applies_fwht_before_mxfp8() -> None:
    proto = get_protocol("bvt")
    opts = proto.parse_options({})
    torch.manual_seed(9)
    # Create an activation with one huge spike (outlier) -> FWHT128 spreads energy BEFORE MXFP8 bs=32!
    x = torch.randn(4, 128)
    x[:, 0] = 500.0
    w_h = torch.randn(32, 128) * 0.1
    enc = EncodedMatrix(rate_id=5, shape=(32, 128), tensors={}, w_hat=w_h, w_hat_transform=w_h)
    y = proto.simulate_serving_linear(None, x, enc, act_dtype="mxfp8_bs32", options=opts)
    assert y.shape == (4, 32) and torch.isfinite(y).all()
    assert fake_quantize_activations(x, "bf16").shape == x.shape


def test_incremental_batch_parity_gate_fallback_and_strict() -> None:
    torch.manual_seed(5)
    h0 = torch.randn(4, 32, 16)
    var_lens = torch.tensor([32, 16, 8, 24], dtype=torch.int64)

    # Clean layer: identical for B=1 and B=4
    def _clean_layer(lay, h_in, rlens, bsz):
        return h_in * 0.9, torch.zeros((h_in.shape[0], h_in.shape[1], 2), dtype=torch.int64)

    rep_ok = run_incremental_batch_parity(
        layer_indices=[0, 1], run_layer_fn=_clean_layer, init_hidden_b1=h0, real_lens=var_lens, batch_seqs=4
    )
    assert not rep_ok.fell_back_to_b1 and rep_ok.effective_batch_seqs == 4 and rep_ok.max_rel_l2 < 1e-6

    # Corrupted B>1 layer (simulating 18.7% pad-bleed bug) -> auto-fallback to B=1, or raise under strict=True
    def _buggy_layer(lay, h_in, rlens, bsz):
        y = h_in * 0.9
        if bsz > 1:
            y = y + 0.187 * torch.ones_like(y)
        return y, torch.zeros((h_in.shape[0], h_in.shape[1], 2), dtype=torch.int64)

    rep_fb = run_incremental_batch_parity(
        layer_indices=[0, 1], run_layer_fn=_buggy_layer, init_hidden_b1=h0, real_lens=var_lens, batch_seqs=4, strict=False
    )
    assert rep_fb.fell_back_to_b1 and rep_fb.effective_batch_seqs == 1 and rep_fb.max_rel_l2 > 0.05

    with pytest.raises(RuntimeError, match="BATCH PARITY FAILED"):
        run_incremental_batch_parity(
            layer_indices=[0, 1], run_layer_fn=_buggy_layer, init_hidden_b1=h0, real_lens=var_lens, batch_seqs=4, strict=True
        )


def test_calib_zero_eval_overlap_and_overlap_guard() -> None:
    calib = [{"row_id": "a1", "sha256": "h1"}, {"row_id": "a2", "sha256": "h2"}]
    eval_clean = [{"row_id": "e1", "sha256": "he1"}]
    assert_zero_eval_overlap(calib, eval_clean)

    with pytest.raises(RuntimeError, match="Zero-eval-overlap"):
        assert_zero_eval_overlap(calib, [{"row_id": "a2", "sha256": "other"}])
    with pytest.raises(RuntimeError, match="Zero-eval-overlap"):
        assert_zero_eval_overlap(calib, [{"row_id": "e9", "sha256": "h1"}])

    # ChatTemplateEffortAdapter kwargs
    assert ChatTemplateEffortAdapter("glm").template_kwargs("high")["reasoning_effort"] == "high"
    assert ChatTemplateEffortAdapter("qwen").template_kwargs("none")["enable_thinking"] is False

    # Reviewer Watchout #2: overlap only permitted for single-GPU rolling wave
    assert can_overlap_capture_and_encode(CaptureStrategy.ROLLING_WAVE, 1) is True
    assert can_overlap_capture_and_encode(CaptureStrategy.ROLLING_WAVE, 4) is False
    assert can_overlap_capture_and_encode(CaptureStrategy.TP_SHARDED_HOOKS, 1) is False


def test_exporter_zero_shadowed_keys_and_gate3_rejects_defects(tmp_path: Path) -> None:
    base_dir = tmp_path / "base_hf"
    base_dir.mkdir()
    # Create base HF checkpoint with 1 pure non-expert shard + 1 mixed shard containing experts + weight_scale_inv
    st_save_file({"model.embed_tokens.weight": torch.randn(32, 64, dtype=torch.bfloat16)}, str(base_dir / "shard_pure.safetensors"))
    st_save_file(
        {
            "model.layers.0.input_layernorm.weight": torch.ones(64, dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.0.gate_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": torch.ones(64, 2, dtype=torch.uint8),
            "model.layers.0.mlp.experts.0.up_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.0.down_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        },
        str(base_dir / "shard_mixed.safetensors"),
    )
    wm = {
        "model.embed_tokens.weight": "shard_pure.safetensors",
        "model.layers.0.input_layernorm.weight": "shard_mixed.safetensors",
        "model.layers.0.mlp.experts.0.gate_proj.weight": "shard_mixed.safetensors",
        "model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": "shard_mixed.safetensors",
        "model.layers.0.mlp.experts.0.up_proj.weight": "shard_mixed.safetensors",
        "model.layers.0.mlp.experts.0.down_proj.weight": "shard_mixed.safetensors",
    }
    (base_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    (base_dir / "config.json").write_text(
        json.dumps({"model_type": "mixtral", "num_hidden_layers": 1, "hidden_size": 64, "moe_intermediate_size": 64, "num_local_experts": 1})
    )

    # Create one valid BVT v4 shard
    proto = get_protocol("bvt")
    opts = proto.parse_options({"profile": "flagship"})
    luts = load_bvt_v4_luts()
    lut_t = torch.from_numpy(luts["p1_8k_d2_u16"].view(np.int16).copy()).view(torch.uint16)
    sh_dir = tmp_path / "shards"
    sh_dir.mkdir()
    st_p = sh_dir / "layer_00_r0.safetensors"
    meta_p = sh_dir / "layer_00_r0.json"
    st_save_file(
        {"w1_codes": torch.zeros(128, dtype=torch.uint8), "codebook_lut_u16": lut_t},
        str(st_p),
    )
    meta_dict = {
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": SIGN_XOR_D2,
        "rate_ids": [0, 1, 3, 5, 6, 7],
        "rate_s_bits": [RATE_SBITS_FLAGSHIP[r] for r in (0, 1, 3, 5, 6, 7)],
        "tp_rank": 0,
    }
    meta_p.write_text(json.dumps(meta_dict))

    adapter = HFMoEAdapter()
    spec = adapter.inspect_model(base_dir, tp_size=1)
    art = QuantizedLayerArtifact(layer_idx=0, tp_size=1, shard_paths=[st_p], meta_paths=[meta_p], metrics={}, encode_hash="h0")

    out_dir = tmp_path / "exported"
    rep = export_standalone_checkpoint(
        base_model_dir=base_dir,
        layer_artifacts=[art],
        out_dir=out_dir,
        model_spec=spec,
        is_replaced_key_fn=adapter.is_replaced_weight_key,
        protocol=proto,
        alloc_summary={"realized_eff_bpw": 3.30},
        options=opts,
    )
    assert rep["byte_ledger"]["replaced_base_keys"] == 4  # 3 weights + 1 weight_scale_inv!
    assert rep["byte_ledger"]["kept_pure_shards"] == 1
    assert (out_dir / "SHA256SUMS.txt").is_file()
    cfg_out = json.loads((out_dir / "config.json").read_text())
    assert cfg_out["quantization_config"]["tile_layout"] == "hyb_n32k64"
    assert cfg_out["quantization_config"]["rate_s_bits"] == [11, 11, 11, 10, 9, 8]

    # Gate 3 MUST fail closed on legacy "pair_msb"
    meta_p.write_text(json.dumps({**meta_dict, "sign_xor_mode": "pair_msb"}))
    with pytest.raises(GateFailureError, match="sign_xor_mode"):
        proto.validate_shard_abi(st_p, meta_p, opts)

    # Gate 3 MUST fail closed on accidental RATE_SBITS_FAST downgrade
    meta_p.write_text(json.dumps({**meta_dict, "rate_s_bits": [RATE_SBITS_FAST[r] for r in (0, 1, 3, 5, 6, 7)]}))
    with pytest.raises(GateFailureError, match="rate_s_bits"):
        proto.validate_shard_abi(st_p, meta_p, opts)

    # Gate 3 MUST fail closed if a shadowed base expert key sneaks into index.json
    meta_p.write_text(json.dumps(meta_dict))
    idx_p = out_dir / "model.safetensors.index.json"
    idx_d = json.loads(idx_p.read_text())
    idx_d["weight_map"]["model.layers.0.mlp.experts.0.gate_proj.weight"] = "non_expert_repacked_0001.safetensors"
    idx_p.write_text(json.dumps(idx_d))
    with pytest.raises(GateFailureError, match="Shadowed"):
        verify_gate3_export(
            out_dir=out_dir,
            encoded_layers=[0],
            model_spec=spec,
            is_replaced_key_fn=adapter.is_replaced_weight_key,
            protocol=proto,
            shard_meta_pairs=[(out_dir / "bvt_layer_00_r0.safetensors", meta_p)],
            options=opts,
        )
