# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU unit tests for `quantkit bpw-survey`, `survey.py`, and `depth_profile='backward_fisher'`."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import pytest
import torch
import torch.nn as nn

from quantkit.cli import main as cli_main
from quantkit.config import AllocatorPolicy
from quantkit.core.allocator import (
    LoadedSensitivityJsonProfile,
    resolve_depth_profile,
    solve_joint_kkt_allocation,
)
from quantkit.core.protocol import QuantProtocol, get_protocol
from quantkit.core.survey import (
    DUAL_PLANE_PREFILL_SECOND_PASS_WEIGHT,
    build_auto_bpw_grid,
    compute_and_save_backward_fisher_sensitivity,
    parse_bpw_grid,
    run_bpw_survey,
)
from quantkit.core.types import (
    ModelSpec,
    RatePoint,
    RuntimeCompatibility,
    TransformConstraints,
)


def _dense_spec(
    *, tp: int = 1, n_layers: int = 8, h_dim: int = 4096, i_full: int = 8192
) -> ModelSpec:
    return ModelSpec(
        model_id="toy/dense-8L",
        model_type="llama",
        architectures=("LlamaForCausalLM",),
        num_layers=n_layers,
        quant_layers=tuple(range(n_layers)),
        h_dim=h_dim,
        i_full=i_full,
        tp_size=tp,
        i_local=i_full // tp,
        num_experts=1,
        top_k=1,
    )


def _moe_spec(
    *,
    tp: int = 1,
    n_layers: int = 8,
    num_experts: int = 8,
    h_dim: int = 4096,
    i_full: int = 2048,
) -> ModelSpec:
    return ModelSpec(
        model_id="toy/moe-8L-8E",
        model_type="qwen3_moe",
        architectures=("Qwen3MoeForCausalLM",),
        num_layers=n_layers,
        quant_layers=tuple(range(n_layers)),
        h_dim=h_dim,
        i_full=i_full,
        tp_size=tp,
        i_local=i_full // tp,
        num_experts=num_experts,
        top_k=2,
    )


def _looped_spec(*, tp: int = 4) -> ModelSpec:
    return ModelSpec(
        model_id="toy/looped-moe",
        model_type="glm_moe",
        architectures=("GlmMoeForCausalLM",),
        num_layers=11,
        quant_layers=tuple(range(1, 11)),
        loop_layers=(4, 5, 6, 7),
        mtp_layers=(10,),
        h_dim=6144,
        i_full=2048,
        tp_size=tp,
        i_local=2048 // tp,
        num_experts=8,
        top_k=2,
    )


class _SingleRateDummyProtocol(QuantProtocol):
    name = "dummy_fp8"
    abi_version = "dummy_fp8_v1"

    def parse_options(self, raw_opts: Mapping[str, Any]) -> Dict[str, Any]:
        return dict(raw_opts)

    def abi_fingerprint(self, options: Mapping[str, Any]) -> str:
        return "dummy_fp8"

    def rate_menu(self, options: Mapping[str, Any]) -> Sequence[RatePoint]:
        return [
            RatePoint(
                rate_id=0, label="FP8", code_bpw=8.0, n01_mse=0.0005, group="primary"
            )
        ]

    def overhead_bpw(
        self, rate_id: int, rows: int, cols: int, options: Mapping[str, Any]
    ) -> float:
        return 32.0 / float(cols)

    def transform_constraints(self, options: Mapping[str, Any]) -> TransformConstraints:
        return TransformConstraints(requires_tp_sharding=False)

    def runtime_compatibility(self, options: Mapping[str, Any]) -> RuntimeCompatibility:
        return RuntimeCompatibility(
            engines=("dummy",), min_compute_capability=(8, 9), hf_quant_method="fp8"
        )

    def create_context(self, device, cache_dir, options):  # pragma: no cover
        raise NotImplementedError

    def encode_matrix_batch(self, *args, **kwargs):  # pragma: no cover
        raise NotImplementedError

    def unpack_matrix_oracle(self, *args, **kwargs):  # pragma: no cover
        raise NotImplementedError

    def export_layer(self, *args, **kwargs):  # pragma: no cover
        raise NotImplementedError

    def validate_shard_abi(self, *args, **kwargs):  # pragma: no cover
        raise NotImplementedError

    def quantization_config_dict(self, *args, **kwargs):  # pragma: no cover
        raise NotImplementedError


def test_survey_dense_moe_and_looped_monotonicity_and_determinism() -> None:
    proto = get_protocol("bvt")
    opts = proto.parse_options({})
    grid = [2.5, 3.0, 3.3, 3.5, 4.0, 4.10, 4.15, 4.20, 4.50]

    # 1) Dense model (num_experts=1)
    dense_res = run_bpw_survey(
        protocol=proto,
        model_spec=_dense_spec(tp=1),
        protocol_options=opts,
        bpw_grid=grid,
        max_dual_plane_frac=0.25,
    )
    assert len(dense_res.points) == len(grid)
    assert dense_res.num_experts == 1
    assert dense_res.points[0].gap_closed_vs_baseline_pct == 0.0
    assert abs(dense_res.points[0].est_decode_bytes_ratio - 1.0) < 1e-6
    assert dense_res.points[0].marginal_gain_per_0p05_bpw is None
    for i in range(1, len(dense_res.points)):
        prev, cur = dense_res.points[i - 1], dense_res.points[i]
        assert cur.realized_eff_bpw >= prev.realized_eff_bpw - 1e-6
        assert cur.predicted_weighted_mse <= prev.predicted_weighted_mse + 1e-8
        assert cur.gap_closed_vs_baseline_pct >= prev.gap_closed_vs_baseline_pct - 1e-4
        assert (
            cur.marginal_gain_per_0p05_bpw is not None
            and cur.marginal_gain_per_0p05_bpw >= -1e-4
        )

    # 2) MoE model with strongly non-uniform route_counts
    moe_spec = _moe_spec(tp=2, num_experts=8)
    rc_moe = {
        l: [1000.0, 400.0, 150.0, 80.0, 30.0, 10.0, 3.0, 0.0]
        for l in moe_spec.quant_layers
    }
    moe_a = run_bpw_survey(
        protocol=proto,
        model_spec=moe_spec,
        protocol_options=opts,
        bpw_grid=grid,
        route_counts=rc_moe,
        max_dual_plane_frac=0.10,
    )
    moe_b = run_bpw_survey(
        protocol=proto,
        model_spec=moe_spec,
        protocol_options=opts,
        bpw_grid=list(reversed(grid)),
        route_counts=rc_moe,
        max_dual_plane_frac=0.10,
    )
    # Strict determinism regardless of input grid order
    assert moe_a.to_dict() == moe_b.to_dict()
    assert moe_a.recommendations["best_quality_speed_knee"] is not None
    assert moe_a.recommendations["best_single_plane"] is not None
    assert moe_a.recommendations["best_vram_fit"] is None
    for pt in moe_a.points:
        assert pt.dual_plane_param_frac <= 0.10 + 1e-6
        expected_pf = round(
            1.0 + DUAL_PLANE_PREFILL_SECOND_PASS_WEIGHT * pt.dual_plane_param_frac, 6
        )
        assert abs(pt.est_prefill_flop_mult - expected_pf) <= 1e-5
        assert sum(pt.w13_hist.values()) == moe_spec.num_layers * moe_spec.num_experts
        assert sum(pt.w2_hist.values()) == moe_spec.num_layers * moe_spec.num_experts

    # 3) Looped MoE model with loop_layers + mtp_layers + min_rate_loop_bpw
    loop_spec = _looped_spec(tp=4)
    loop_rc = {
        l: [500.0, 300.0, 100.0, 50.0, 20.0, 10.0, 5.0, 1.0]
        for l in loop_spec.quant_layers
    }
    loop_res = run_bpw_survey(
        protocol=proto,
        model_spec=loop_spec,
        protocol_options=opts,
        bpw_grid=[3.0, 3.3, 3.5, 4.0, 4.2],
        route_counts=loop_rc,
        max_dual_plane_frac=0.10,
        base_policy=AllocatorPolicy(min_rate_loop_bpw=3.0),
    )
    assert loop_res.loop_layers == (4, 5, 6, 7)
    assert loop_res.mtp_layers == (10,)
    assert loop_res.quant_layers == 9  # excludes MTP layer 10 from main_layers
    for i in range(1, len(loop_res.points)):
        assert (
            loop_res.points[i].predicted_weighted_mse
            <= loop_res.points[i - 1].predicted_weighted_mse + 1e-8
        )


def test_survey_single_plane_vs_constrained_and_unconstrained_dual_plane() -> None:
    proto = get_protocol("bvt")
    opts = proto.parse_options({})
    spec = _moe_spec(tp=1, n_layers=8, num_experts=8)
    rc = {
        l: [800.0, 400.0, 200.0, 100.0, 50.0, 25.0, 10.0, 5.0]
        for l in spec.quant_layers
    }
    grid = [3.0, 3.5, 4.0, 4.10, 4.25, 4.50, 5.00]

    sp = run_bpw_survey(
        protocol=proto,
        model_spec=spec,
        protocol_options=opts,
        bpw_grid=grid,
        route_counts=rc,
        max_dual_plane_frac=0.0,
    )
    small_dp = run_bpw_survey(
        protocol=proto,
        model_spec=spec,
        protocol_options=opts,
        bpw_grid=grid,
        route_counts=rc,
        max_dual_plane_frac=0.05,
    )
    full_dp = run_bpw_survey(
        protocol=proto,
        model_spec=spec,
        protocol_options=opts,
        bpw_grid=grid,
        route_counts=rc,
        max_dual_plane_frac=1.0,
    )

    # Single-plane strictly forbids dual-plane everywhere and saturates near 4.00 + overhead
    for pt in sp.points:
        assert pt.dual_plane_param_frac == 0.0
        assert pt.est_prefill_flop_mult == 1.0
    assert sp.points[-1].saturated is True
    assert sp.points[-1].realized_eff_bpw < 4.05

    # Constrained 5% DP obeys cap strictly while beating SP-only MSE above 4.0 bpw
    for pt in small_dp.points:
        assert pt.dual_plane_param_frac <= 0.05 + 1e-6
    assert small_dp.points[-1].dual_plane_param_frac > 0.0
    assert (
        small_dp.points[-1].predicted_weighted_mse
        < sp.points[-1].predicted_weighted_mse
    )

    # Unconstrained DP reaches 5.00 bpw cleanly with much lower wMSE than 5% cap
    assert full_dp.points[-1].saturated is False
    assert abs(full_dp.points[-1].realized_eff_bpw - 5.00) < 0.05
    assert full_dp.points[-1].dual_plane_param_frac > 0.10
    assert (
        full_dp.points[-1].predicted_weighted_mse
        < small_dp.points[-1].predicted_weighted_mse
    )


def test_survey_exact_tp_overhead_and_vram_kv_fit() -> None:
    proto = get_protocol("bvt")
    opts = proto.parse_options({})
    spec_tp1 = _moe_spec(tp=1, n_layers=32, num_experts=16, h_dim=4096, i_full=2048)
    spec_tp4 = _moe_spec(tp=4, n_layers=32, num_experts=16, h_dim=4096, i_full=2048)

    # At floor_bpw=2.0, exact min_feasible_bpw includes TP-sharded W2 overhead:
    # W13 ov = 16 / 4096 = 0.00390625; W2 ov = 16 / I_local (0.0078125 at TP=1 vs 0.03125 at TP=4)
    res_tp1 = run_bpw_survey(
        protocol=proto,
        model_spec=spec_tp1,
        protocol_options=opts,
        bpw_grid=[2.5, 3.0, 3.5, 4.0, 4.5],
        max_dual_plane_frac=1.0,
        gpu_vram_gb=24.0,
        vram_reserve_frac=0.10,
    )
    res_tp4 = run_bpw_survey(
        protocol=proto,
        model_spec=spec_tp4,
        protocol_options=opts,
        bpw_grid=[2.5, 3.0, 3.5, 4.0, 4.5],
        max_dual_plane_frac=1.0,
        gpu_vram_gb=6.0,
        vram_reserve_frac=0.10,
    )

    exp_ov_tp1 = (2.0 * (16.0 / 4096.0) + 1.0 * (16.0 / 2048.0)) / 3.0
    exp_ov_tp4 = (2.0 * (16.0 / 4096.0) + 1.0 * (16.0 / 512.0)) / 3.0
    assert abs((res_tp1.min_feasible_bpw - 2.0) - exp_ov_tp1) < 1e-5
    assert abs((res_tp4.min_feasible_bpw - 2.0) - exp_ov_tp4) < 1e-5
    assert res_tp4.min_feasible_bpw > res_tp1.min_feasible_bpw

    # Verify exact per_gpu_gib = total_linear_gib / tp and kv_headroom_gib = gpu_vram_gb - per_gpu_gib
    for pt in res_tp4.points:
        assert abs(pt.per_gpu_gib - pt.total_linear_gib / 4.0) < 1e-3
        assert pt.kv_headroom_gib is not None
        assert abs(pt.kv_headroom_gib - (6.0 - pt.per_gpu_gib)) < 1e-3
        assert pt.fits_vram == (pt.per_gpu_gib <= 6.0 * 0.90 + 1e-6)

    # 32L * 16E * 3 * 4096 * 2048 = 12.885B params -> at 3.0 bpw ~ 4.50 GiB total -> 1.125 GiB / GPU on TP=4 (all fit 6 GiB)
    assert res_tp4.recommendations["best_vram_fit"] is not None
    assert res_tp4.recommendations["best_vram_fit"]["target_bpw"] == 4.5

    # Tight VRAM cap: only low bpw fits
    res_tight = run_bpw_survey(
        protocol=proto,
        model_spec=spec_tp1,
        protocol_options=opts,
        bpw_grid=[2.5, 3.0, 3.5, 4.0, 4.5],
        max_dual_plane_frac=1.0,
        gpu_vram_gb=5.5,  # usable = 4.95 GiB; 3.0 bpw ~ 4.50 GiB fits, 3.5 bpw ~ 5.25 GiB does not
        vram_reserve_frac=0.10,
    )
    assert res_tight.recommendations["best_vram_fit"] is not None
    assert res_tight.recommendations["best_vram_fit"]["target_bpw"] == 3.0

    # Tiny VRAM cap: nothing fits -> best_vram_fit is None
    res_none = run_bpw_survey(
        protocol=proto,
        model_spec=spec_tp1,
        protocol_options=opts,
        bpw_grid=[2.5, 3.0],
        gpu_vram_gb=1.0,
    )
    assert res_none.recommendations["best_vram_fit"] is None


def test_auto_grid_multi_rate_and_single_rate() -> None:
    proto = get_protocol("bvt")
    opts = proto.parse_options({})
    spec = _dense_spec(tp=1)

    grid_sp = build_auto_bpw_grid(
        protocol=proto,
        model_spec=spec,
        protocol_options=opts,
        floor_bpw=2.0,
        max_dual_plane_frac=0.0,
    )
    grid_dp = build_auto_bpw_grid(
        protocol=proto,
        model_spec=spec,
        protocol_options=opts,
        floor_bpw=2.0,
        max_dual_plane_frac=0.10,
    )
    assert len(grid_sp) >= 4
    assert grid_sp == sorted(grid_sp)
    assert grid_dp[-1] > grid_sp[-1]

    # Single-rate protocol auto-grid produces 1 exact point and runs cleanly
    fp8 = _SingleRateDummyProtocol()
    res_fp8 = run_bpw_survey(
        protocol=fp8,
        model_spec=spec,
        protocol_options={},
        bpw_grid=None,
        max_dual_plane_frac=0.0,
    )
    assert len(res_fp8.points) == 1
    assert res_fp8.points[0].dual_plane_param_frac == 0.0
    assert res_fp8.recommendations["best_single_plane"] is not None


def test_cli_bpw_survey_cached_sensitivity_json_and_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model_dir = tmp_path / "toy_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_moe",
                "architectures": ["Qwen3MoeForCausalLM"],
                "num_hidden_layers": 6,
                "hidden_size": 1024,
                "moe_intermediate_size": 512,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "hidden_act": "silu",
            }
        ),
        encoding="utf-8",
    )
    sens_path = tmp_path / "layer_sensitivity.json"
    sens_path.write_text(
        json.dumps(
            {
                "method": "backward_fisher_weight_space_v42",
                "layers": {
                    str(i): {"weight": 3.0 if i in (0, 5) else 0.5} for i in range(6)
                },
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "survey_out"

    rc = cli_main(
        [
            "bpw-survey",
            "--model",
            str(model_dir),
            "--sensitivity",
            str(sens_path),
            "--depth-profile",
            "backward_fisher",
            "--tp",
            "2",
            "--bpw",
            "2.5,3.0,3.5,4.0,4.15,4.30",
            "--max-dual-plane-frac",
            "0.10",
            "--floor-bpw",
            "2.0",
            "--gpu-vram-gb",
            "16",
            "--protocol",
            "bvt",
            "--out",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["protocol"] == "bvt"
    assert payload["tp"] == 2
    assert payload["sensitivity_source"] == "loaded_json"
    assert payload["sensitivity_path"] == str(sens_path)
    assert len(payload["points"]) == 6
    assert (out_dir / "bpw_survey.json").is_file()
    saved = json.loads((out_dir / "bpw_survey.json").read_text(encoding="utf-8"))
    assert saved == payload

    # Table output mode (without --json)
    rc2 = cli_main(
        [
            "bpw-survey",
            "--model",
            str(model_dir),
            "--sensitivity",
            str(sens_path),
            "--tp",
            "2",
            "--gpu-vram-gb",
            "16",
        ]
    )
    assert rc2 == 0
    table_out = capsys.readouterr().out
    assert "BPW Survey:" in table_out
    assert "best_quality_speed_knee:" in table_out
    assert "best_vram_fit:" in table_out


def test_backward_fisher_sensitivity_hook_and_quant_reuse(tmp_path: Path) -> None:
    torch.manual_seed(7)
    vocab, hidden, inter, n_layers = 32, 16, 32, 4

    class _ToyBlock(nn.Module):
        def __init__(self, gain: float):
            super().__init__()
            self.gate_proj = nn.Linear(hidden, inter, bias=False)
            self.up_proj = nn.Linear(hidden, inter, bias=False)
            self.down_proj = nn.Linear(inter, hidden, bias=False)
            with torch.no_grad():
                self.down_proj.weight.mul_(gain)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.down_proj(
                torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
            )

    class _ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)
            # Make layer 0 and layer 3 substantially more sensitive than middle layers
            self.layers = nn.ModuleList(
                [_ToyBlock(2.5 if i in (0, 3) else 0.4) for i in range(n_layers)]
            )
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def forward(
            self, input_ids: torch.Tensor, use_cache: bool = False
        ) -> torch.Tensor:
            h = self.embed(input_ids)
            for blk in self.layers:
                h = blk(h)
            return self.lm_head(h)

    model = _ToyLM()
    calib_path = tmp_path / "calib.pt"
    input_ids = torch.randint(0, vocab, (4, 8), dtype=torch.long)
    real_lens = torch.tensor([8, 6, 8, 5], dtype=torch.long)
    torch.save({"input_ids": input_ids, "real_lens": real_lens}, calib_path)

    spec = _dense_spec(tp=1, n_layers=n_layers, h_dim=256, i_full=256)
    out_dir = tmp_path / "bf_survey"
    sens_path = compute_and_save_backward_fisher_sensitivity(
        model_spec=spec,
        calib_path=calib_path,
        out_dir=out_dir,
        model=model,
        n_draws=2,
        batch_seqs=2,
        seed=123,
    )
    assert sens_path == out_dir / "layer_sensitivity.json"
    assert sens_path.is_file()
    saved_sens = json.loads(sens_path.read_text(encoding="utf-8"))
    assert saved_sens["agg"] == "token_median"

    # Opt-in fisher_agg="mean" and fail-closed invalid fisher_agg
    sens_mean_path = compute_and_save_backward_fisher_sensitivity(
        model_spec=spec,
        calib_path=calib_path,
        out_dir=tmp_path / "bf_survey_mean",
        model=model,
        fisher_agg="mean",
        n_draws=2,
        batch_seqs=2,
        seed=123,
    )
    assert json.loads(sens_mean_path.read_text(encoding="utf-8"))["agg"] == "mean"
    with pytest.raises(ValueError, match="Unsupported fisher_agg"):
        compute_and_save_backward_fisher_sensitivity(
            model_spec=spec,
            calib_path=calib_path,
            out_dir=tmp_path / "bf_survey_bad",
            model=model,
            fisher_agg="bogus",
        )

    # Every parameter stayed frozen during backward (0 weight grads allocated) and flags restored
    for p in model.parameters():
        assert p.requires_grad is True
        assert p.grad is None

    # Reuse the exact generated JSON in BOTH bpw-survey and solve_joint_kkt_allocation
    proto = get_protocol("bvt")
    opts = proto.parse_options({})
    res = run_bpw_survey(
        protocol=proto,
        model_spec=spec,
        protocol_options=opts,
        bpw_grid=[2.5, 3.0, 3.5, 4.0],
        sensitivity_path=sens_path,
        depth_profile="backward_fisher",
        out_dir=out_dir,
    )
    assert res.sensitivity_source == "loaded_json"
    assert (out_dir / "bpw_survey.json").is_file()

    plan = solve_joint_kkt_allocation(
        protocol=proto,
        model_spec=spec,
        route_counts={l: [1.0] for l in spec.quant_layers},
        target_bpw=3.0,
        policy=AllocatorPolicy(
            depth_profile="backward_fisher",
            sensitivity_path=str(sens_path),
            layer_sens_power=1.0,
        ),
        protocol_options=opts,
    )
    assert plan.summary["depth_profile"] == "loaded_json"
    assert plan.realized_eff_bpw <= 3.0 + 1e-4


def test_fail_closed_validation_and_backward_fisher_no_silent_fallback(
    tmp_path: Path,
) -> None:
    proto = get_protocol("bvt")
    opts = proto.parse_options({})
    spec = _dense_spec(tp=1)

    # 1) depth_profile="backward_fisher" WITHOUT sensitivity_path MUST raise ValueError (no warped_hann fallback!)
    with pytest.raises(ValueError, match="bpw-survey"):
        resolve_depth_profile(
            AllocatorPolicy(depth_profile="backward_fisher", sensitivity_path=None),
            proto.rate_menu(opts),
        )

    with pytest.raises(ValueError, match="bpw-survey"):
        run_bpw_survey(
            protocol=proto,
            model_spec=spec,
            protocol_options=opts,
            bpw_grid=[3.0, 3.5],
            depth_profile="backward_fisher",
            sensitivity_path=None,
        )

    # With sensitivity_path, resolves cleanly to LoadedSensitivityJsonProfile
    sens_p = tmp_path / "s.json"
    sens_p.write_text(
        json.dumps({"layers": {str(i): {"weight": 1.0} for i in range(8)}}),
        encoding="utf-8",
    )
    prof = resolve_depth_profile(
        AllocatorPolicy(depth_profile="backward_fisher", sensitivity_path=str(sens_p)),
        proto.rate_menu(opts),
    )
    assert isinstance(prof, LoadedSensitivityJsonProfile)

    # 2) Invalid bpw inputs
    for bad_bpw in ("", "0", "-2.5", "3.0,nan", "3.0,abc", "3.0,"):
        with pytest.raises(ValueError):
            parse_bpw_grid(bad_bpw)

    with pytest.raises(ValueError, match="non-empty"):
        run_bpw_survey(
            protocol=proto, model_spec=spec, protocol_options=opts, bpw_grid=[]
        )

    with pytest.raises(ValueError, match="> 0"):
        run_bpw_survey(
            protocol=proto, model_spec=spec, protocol_options=opts, bpw_grid=[-1.0, 3.0]
        )

    # Completely infeasible grid (all below floor_bpw=3.0)
    with pytest.raises(ValueError, match="No feasible"):
        run_bpw_survey(
            protocol=proto,
            model_spec=spec,
            protocol_options=opts,
            bpw_grid=[2.0, 2.5],
            floor_bpw=3.0,
        )

    # 3) Invalid max_dual_plane_frac
    for bad_dp in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_dual_plane_frac"):
            run_bpw_survey(
                protocol=proto,
                model_spec=spec,
                protocol_options=opts,
                bpw_grid=[3.0],
                max_dual_plane_frac=bad_dp,
            )

    # 4) Invalid gpu_vram_gb & vram_reserve_frac & floor_bpw
    for bad_vram in (0.0, -16.0, float("nan")):
        with pytest.raises(ValueError, match="gpu_vram_gb"):
            run_bpw_survey(
                protocol=proto,
                model_spec=spec,
                protocol_options=opts,
                bpw_grid=[3.0],
                gpu_vram_gb=bad_vram,
            )
    with pytest.raises(ValueError, match="vram_reserve_frac"):
        run_bpw_survey(
            protocol=proto,
            model_spec=spec,
            protocol_options=opts,
            bpw_grid=[3.0],
            vram_reserve_frac=1.0,
        )
    with pytest.raises(ValueError, match="floor_bpw"):
        run_bpw_survey(
            protocol=proto,
            model_spec=spec,
            protocol_options=opts,
            bpw_grid=[3.0],
            floor_bpw=0.0,
        )
    with pytest.raises(FileNotFoundError):
        run_bpw_survey(
            protocol=proto,
            model_spec=spec,
            protocol_options=opts,
            bpw_grid=[3.0],
            sensitivity_path=tmp_path / "missing.json",
        )
    assert math.isfinite(parse_bpw_grid("3.3,2.5,3.3")[0])  # sorted deduplicated sanity


def test_b1_calib_packer_real_token_lengths_and_attention_mask(tmp_path: Path) -> None:
    """B1 regression: CalibPacker `real_token_lengths` builds valid_mask and `_default_fwd` passes attention_mask."""
    from quantkit.core.survey import _load_calib_batches

    torch.manual_seed(11)
    vocab, hidden, inter = 32, 16, 32
    seen_masks: list[torch.Tensor] = []

    class _MaskAwareLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)
            self.layers = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(hidden, inter, bias=False),
                        nn.SiLU(),
                        nn.Linear(inter, hidden, bias=False),
                    )
                    for _ in range(2)
                ]
            )
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            use_cache: bool = False,
        ) -> torch.Tensor:
            assert attention_mask is not None
            seen_masks.append(attention_mask.detach().clone())
            h = self.embed(input_ids) * attention_mask.unsqueeze(-1).to(
                dtype=torch.float32
            )
            for blk in self.layers:
                h = h + blk(h)
            return self.lm_head(h)

    ids_a = torch.randint(1, vocab, (4, 8), dtype=torch.long)
    lens = torch.tensor([8, 4, 6, 3], dtype=torch.long)
    ids_b = ids_a.clone()
    # Mutate ONLY trailing padded tokens — sensitivities must be bit-identical!
    for r, rl in enumerate(lens.tolist()):
        ids_b[r, rl:] = (ids_b[r, rl:] + 7) % vocab

    p_a = tmp_path / "pack_a.pt"
    p_b = tmp_path / "pack_b.pt"
    torch.save({"input_ids": ids_a, "real_token_lengths": lens}, p_a)
    torch.save({"input_ids": ids_b, "real_token_lengths": lens}, p_b)

    batches = _load_calib_batches(p_a, batch_seqs=2)
    assert len(batches) == 2
    assert all(vm is not None for _, vm in batches)
    assert int(batches[0][1].sum().item()) == 8 + 4
    assert int(batches[1][1].sum().item()) == 6 + 3

    model = _MaskAwareLM()
    spec = _dense_spec(tp=1, n_layers=2, h_dim=128, i_full=128)
    s_a = compute_and_save_backward_fisher_sensitivity(
        model_spec=spec,
        calib_path=p_a,
        out_dir=tmp_path / "out_a",
        model=model,
        batch_seqs=2,
        seed=42,
    )
    assert len(seen_masks) == 2
    s_b = compute_and_save_backward_fisher_sensitivity(
        model_spec=spec,
        calib_path=p_b,
        out_dir=tmp_path / "out_b",
        model=model,
        batch_seqs=2,
        seed=42,
    )
    ja = json.loads(s_a.read_text(encoding="utf-8"))
    jb = json.loads(s_b.read_text(encoding="utf-8"))
    for lay in ("0", "1"):
        assert (
            abs(ja["layers"][lay]["raw_fisher"] - jb["layers"][lay]["raw_fisher"])
            < 1e-6
        )


def test_b2_survey_and_quant_exact_allocation_parity_backward_fisher(
    tmp_path: Path,
) -> None:
    """B2 regression: `bpw-survey` (with/without base_policy) and `quantkit quant` produce identical allocations."""
    proto = get_protocol("bvt")
    opts = proto.parse_options({})
    spec = _dense_spec(tp=1, n_layers=4, h_dim=4096, i_full=8192)
    sens_p = tmp_path / "layer_sensitivity.json"
    sens_p.write_text(
        json.dumps(
            {
                "method": "backward_fisher_weight_space_v42",
                "layers": {
                    "0": {"weight": 10.0},
                    "1": {"weight": 1.0},
                    "2": {"weight": 1.0},
                    "3": {"weight": 0.1},
                },
            }
        ),
        encoding="utf-8",
    )

    survey = run_bpw_survey(
        protocol=proto,
        model_spec=spec,
        protocol_options=opts,
        bpw_grid=[3.0],
        sensitivity_path=sens_p,
        depth_profile="backward_fisher",
        max_dual_plane_frac=0.10,
    )
    survey_with_base = run_bpw_survey(
        protocol=proto,
        model_spec=spec,
        protocol_options=opts,
        bpw_grid=[3.0],
        sensitivity_path=sens_p,
        depth_profile="backward_fisher",
        max_dual_plane_frac=0.10,
        base_policy=AllocatorPolicy(min_rate_loop_bpw=3.0),
    )
    quant_plan = solve_joint_kkt_allocation(
        protocol=proto,
        model_spec=spec,
        route_counts={l: [1.0] for l in spec.quant_layers},
        target_bpw=3.0,
        policy=AllocatorPolicy(
            depth_profile="backward_fisher",
            sensitivity_path=str(sens_p),
            max_dual_plane_param_frac=0.10,
        ),
        protocol_options=opts,
    )

    pt = survey.points[0]
    pt_base = survey_with_base.points[0]
    assert pt.w13_hist == pt_base.w13_hist == quant_plan.summary["w13_hist"]
    assert pt.w2_hist == pt_base.w2_hist == quant_plan.summary["w2_hist"]
    assert abs(pt.realized_eff_bpw - quant_plan.realized_eff_bpw) < 1e-6

    # Legacy JSON without backward_fisher method still defaults to layer_sens_power=0.50
    legacy_p = tmp_path / "legacy_sens.json"
    legacy_p.write_text(
        json.dumps({"layers": {"0": 16.0, "1": 1.0, "2": 1.0, "3": 1.0}}),
        encoding="utf-8",
    )
    legacy_res = LoadedSensitivityJsonProfile().compute(
        [0, 1, 2, 3],
        spec,
        AllocatorPolicy(depth_profile="loaded_json", sensitivity_path=str(legacy_p)),
        [],
    )
    assert abs((legacy_res.layer_weights[0] / legacy_res.layer_weights[1]) - 4.0) < 1e-6


def test_b3_backward_fisher_explicit_layer_modules_kwargs_and_moe_scoping(
    tmp_path: Path,
) -> None:
    """B3 regression: explicit layer_modules, kwarg hidden_states=, unfused MoE scoping, and fused MoE fail-closed."""
    torch.manual_seed(23)
    vocab, hidden, inter = 24, 16, 24
    calib_p = tmp_path / "calib.pt"
    torch.save(
        {
            "input_ids": torch.randint(0, vocab, (2, 6), dtype=torch.long),
            "real_token_lengths": torch.tensor([6, 4]),
        },
        calib_p,
    )

    # 1) Kwarg-only decoder block + custom blocks attr (no get_input_embeddings)
    class _KwargBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(hidden, inter, bias=False)
            self.mlp.up_proj = nn.Linear(hidden, inter, bias=False)
            self.mlp.down_proj = nn.Linear(inter, hidden, bias=False)
            self.self_attn = nn.Linear(hidden, hidden, bias=False)

        def forward(self, *, hidden_states: torch.Tensor) -> torch.Tensor:
            h = hidden_states + self.self_attn(hidden_states)
            return h + self.mlp.down_proj(
                torch.nn.functional.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h)
            )

    class _KwargLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)
            self.layers = nn.ModuleList([_KwargBlock(), _KwargBlock()])
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed(input_ids)
            for blk in self.layers:
                h = blk(hidden_states=h)
            return self.lm_head(h)

    km = _KwargLM()
    spec_2l = _dense_spec(tp=1, n_layers=2, h_dim=128, i_full=128)
    s_kw = compute_and_save_backward_fisher_sensitivity(
        model_spec=spec_2l, calib_path=calib_p, out_dir=tmp_path / "kw_auto", model=km
    )
    kw_json = json.loads(s_kw.read_text(encoding="utf-8"))
    # Must scope strictly to mlp.*, excluding self_attn!
    assert all("self_attn" not in k for k in kw_json["layers"]["0"]["matrix_fisher"])
    assert any("gate_proj" in k for k in kw_json["layers"]["0"]["matrix_fisher"])

    # 2) Explicit layer_modules on a model with NO get_input_embeddings()
    explicit_mods = {
        0: {"down": km.layers[0].mlp.down_proj},
        1: {"down": km.layers[1].mlp.down_proj},
    }
    s_exp = compute_and_save_backward_fisher_sensitivity(
        model_spec=spec_2l,
        calib_path=calib_p,
        out_dir=tmp_path / "kw_explicit",
        model=km,
        layer_modules=explicit_mods,
    )
    exp_json = json.loads(s_exp.read_text(encoding="utf-8"))
    assert list(exp_json["layers"]["0"]["matrix_fisher"].keys()) == ["down"]

    # 3) Unfused MoE scopes strictly to mlp.experts.* (excluding self_attn, mlp.gate router, shared_expert)
    class _UnfusedMoEBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Linear(hidden, hidden, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(hidden, 2, bias=False)
            self.mlp.shared_expert = nn.Linear(hidden, hidden, bias=False)
            self.mlp.experts = nn.ModuleList(
                [nn.Linear(hidden, hidden, bias=False) for _ in range(2)]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x + self.self_attn(x)
            w = torch.softmax(self.mlp.gate(h), dim=-1)
            y = w[..., 0:1] * self.mlp.experts[0](h) + w[..., 1:2] * self.mlp.experts[
                1
            ](h)
            return h + self.mlp.shared_expert(h) + y

    class _UnfusedMoELM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)
            self.layers = nn.ModuleList([_UnfusedMoEBlock()])
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.layers[0](self.embed(input_ids)))

    moe_spec_1l = _moe_spec(tp=1, n_layers=1, num_experts=2, h_dim=128, i_full=128)
    s_moe = compute_and_save_backward_fisher_sensitivity(
        model_spec=moe_spec_1l,
        calib_path=calib_p,
        out_dir=tmp_path / "moe_unfused",
        model=_UnfusedMoELM(),
    )
    mf = json.loads(s_moe.read_text(encoding="utf-8"))["layers"]["0"]["matrix_fisher"]
    assert set(mf.keys()) == {"mlp.experts.0", "mlp.experts.1"}

    # 4) Fused 3D-parameter MoE (no nn.Linear under mlp.experts) MUST fail closed, never score self_attn!
    class _FusedMoEBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Linear(hidden, hidden, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(hidden, 2, bias=False)
            self.mlp.experts = nn.Module()
            self.mlp.experts.gate_up_proj = nn.Parameter(torch.randn(2, inter, hidden))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.self_attn(x)

    class _FusedMoELM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)
            self.layers = nn.ModuleList([_FusedMoEBlock()])
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.layers[0](self.embed(input_ids)))

    with pytest.raises(ValueError, match="3D nn.Parameter"):
        compute_and_save_backward_fisher_sensitivity(
            model_spec=moe_spec_1l,
            calib_path=calib_p,
            out_dir=tmp_path / "moe_fused",
            model=_FusedMoELM(),
        )


def test_b4_loaded_sensitivity_json_rejects_nan_inf_negative(tmp_path: Path) -> None:
    """B4 regression: NaN/Inf/negative sensitivity weights, kl_by_rate_id, and rel_delta fail closed."""
    spec = _looped_spec(tp=1)
    main_layers = [l for l in spec.quant_layers if l not in set(spec.mtp_layers)]
    prof = LoadedSensitivityJsonProfile()

    for bad_w in (float("nan"), float("inf"), -0.5):
        p = tmp_path / f"bad_w_{bad_w}.json"
        p.write_text(
            json.dumps(
                {
                    "layers": {
                        str(l): {"weight": bad_w if l == main_layers[0] else 1.0}
                        for l in main_layers
                    }
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="finite and >= 0"):
            prof.compute(
                main_layers,
                spec,
                AllocatorPolicy(
                    depth_profile="backward_fisher", sensitivity_path=str(p)
                ),
                [],
            )

    p_kl = tmp_path / "bad_kl.json"
    p_kl.write_text(
        json.dumps(
            {
                "layers": {
                    str(l): {
                        "weight": 1.0,
                        "kl_by_rate_id": {
                            "1": float("nan") if l == main_layers[0] else 0.1
                        },
                    }
                    for l in main_layers
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="kl_by_rate_id"):
        prof.compute(
            main_layers,
            spec,
            AllocatorPolicy(depth_profile="loaded_json", sensitivity_path=str(p_kl)),
            [],
        )

    p_reld = tmp_path / "bad_reld.json"
    p_reld.write_text(
        json.dumps(
            {
                "layers": {
                    str(l): {
                        "weight": 1.0,
                        "per_pass": {
                            "loop_c0": {"rel_delta": -0.1},
                            "loop_c1": {"rel_delta": 0.2},
                        },
                    }
                    for l in main_layers
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="rel_delta"):
        prof.compute(
            main_layers,
            spec,
            AllocatorPolicy(depth_profile="loaded_json", sensitivity_path=str(p_reld)),
            [],
        )


def test_s1_dense_1l_and_32l_saturated_and_discrete_dp_bounds() -> None:
    """S1 regression: realistic 32L dense models do not false-saturate; 1L quantizes DP bounds discretely."""
    proto = get_protocol("bvt")
    opts = proto.parse_options({})

    # 32L dense model (Llama-8B-like): normal targets 2.5..4.10 must NOT be marked saturated!
    spec_32l = _dense_spec(tp=1, n_layers=32, h_dim=4096, i_full=14336)
    res_32l = run_bpw_survey(
        protocol=proto,
        model_spec=spec_32l,
        protocol_options=opts,
        bpw_grid=[2.5, 3.0, 3.5, 4.0, 4.10, 4.50],
        max_dual_plane_frac=0.10,
    )
    by_t = {pt.target_bpw: pt for pt in res_32l.points}
    for t in (2.5, 3.0, 3.5, 4.0, 4.10):
        assert by_t[t].saturated is False, (
            f"target={t} falsely flagged saturated on 32L dense"
        )
    assert by_t[4.50].saturated is True

    # 1L dense model (total_units=3): max_dual_plane_frac=0.10 -> floor(0.3)=0 DP units -> max_feasible == primary ceiling
    spec_1l = _dense_spec(tp=1, n_layers=1, h_dim=4096, i_full=8192)
    grid_1l = build_auto_bpw_grid(
        protocol=proto,
        model_spec=spec_1l,
        protocol_options=opts,
        floor_bpw=2.0,
        max_dual_plane_frac=0.10,
    )
    res_1l = run_bpw_survey(
        protocol=proto,
        model_spec=spec_1l,
        protocol_options=opts,
        bpw_grid=grid_1l,
        max_dual_plane_frac=0.10,
    )
    assert res_1l.max_feasible_bpw < 4.01
    # No duplicate realized_eff_bpw tail points generated by continuous DP overshoot
    realized_vals = [pt.realized_eff_bpw for pt in res_1l.points]
    assert len(realized_vals) == len(set(realized_vals))


def test_s2_pareto_collinear_no_spurious_knee_and_order_independent_ties() -> None:
    """S2 regression: collinear points fall back to frontier[-1] (no 1-ULP knee); tie-breaks are order-independent."""
    from quantkit.core.survey import SurveyPoint, compute_pareto_recommendations

    def _mk(t: float, eff: float, mse: float, fits: bool = True) -> SurveyPoint:
        return SurveyPoint(
            target_bpw=t,
            realized_eff_bpw=eff,
            saturated=False,
            total_linear_gib=10.0,
            per_gpu_gib=10.0,
            kv_headroom_gib=86.0,
            fits_vram=fits,
            dual_plane_param_frac=0.0,
            est_prefill_flop_mult=1.0,
            est_decode_bytes_ratio=1.0,
            predicted_weighted_mse=mse,
            gap_closed_vs_baseline_pct=0.0,
            marginal_gain_per_0p05_bpw=None,
            w13_hist={},
            w2_hist={},
        )

    # Exactly collinear in (bpw, log(wMSE)): log(0.04), log(0.02), log(0.01)
    collinear = [_mk(2.0, 2.0, 0.04), _mk(3.0, 3.0, 0.02), _mk(4.0, 4.0, 0.01)]
    recs = compute_pareto_recommendations(collinear, gpu_vram_gb=96.0)
    assert recs["best_quality_speed_knee"]["target_bpw"] == 4.0

    # Order-independent tie-break on saturated identical (mse, eff_bpw)
    ties_fwd = [_mk(4.0, 4.0, 0.01), _mk(4.5, 4.0, 0.01)]
    ties_rev = list(reversed(ties_fwd))
    r_fwd = compute_pareto_recommendations(ties_fwd, gpu_vram_gb=96.0)
    r_rev = compute_pareto_recommendations(ties_rev, gpu_vram_gb=96.0)
    assert r_fwd == r_rev
    assert r_fwd["best_single_plane"]["target_bpw"] == 4.0
    assert r_fwd["best_vram_fit"]["target_bpw"] == 4.0


def test_s3_single_rate_infeasible_empty_primary_and_floor_exceeds_max() -> None:
    """S3 regression: single-rate skips infeasible targets & respects mtp_policy; non-primary-only & floor > max_primary."""
    spec_mtp = _looped_spec(tp=1)
    fp8 = _SingleRateDummyProtocol()

    # Single-rate excludes MTP when mtp_policy="exclude_quant"
    plan_excl = solve_joint_kkt_allocation(
        protocol=fp8,
        model_spec=spec_mtp,
        route_counts={l: [1.0] * spec_mtp.num_experts for l in spec_mtp.quant_layers},
        target_bpw=8.5,
        policy=AllocatorPolicy(mtp_policy="exclude_quant"),
        protocol_options={},
    )
    assert 10 not in plan_excl.layers

    # Single-rate survey skips infeasible targets < 8.0+ov and marks 8.5 saturated
    res_fp8 = run_bpw_survey(
        protocol=fp8,
        model_spec=_dense_spec(tp=1),
        protocol_options={},
        bpw_grid=[2.5, 4.0, 8.5],
        max_dual_plane_frac=0.0,
    )
    assert [pt.target_bpw for pt in res_fp8.points] == [8.5]
    assert res_fp8.points[0].saturated is True
    assert [s["target_bpw"] for s in res_fp8.skipped_infeasible] == [2.5, 4.0]

    # All infeasible single-rate grid fails closed
    with pytest.raises(ValueError, match="No feasible"):
        run_bpw_survey(
            protocol=fp8,
            model_spec=_dense_spec(tp=1),
            protocol_options={},
            bpw_grid=[2.5, 4.0],
        )

    # Non-primary-only multi-rate protocol must not crash with IndexError
    class _VernierOnlyProto(_SingleRateDummyProtocol):
        name = "vernier_only"

        def rate_menu(self, options: Mapping[str, Any]) -> Sequence[RatePoint]:
            return [
                RatePoint(
                    rate_id=1, label="V45", code_bpw=4.5, n01_mse=0.004, group="vernier"
                ),
                RatePoint(
                    rate_id=2, label="V50", code_bpw=5.0, n01_mse=0.002, group="vernier"
                ),
            ]

    res_vo = run_bpw_survey(
        protocol=_VernierOnlyProto(),
        model_spec=_dense_spec(tp=1),
        protocol_options={},
        bpw_grid=[4.6, 5.1],
        floor_bpw=4.5,
    )
    assert len(res_vo.points) == 2

    # floor_bpw > max_primary fails closed in both survey and allocator
    bvt_proto = get_protocol("bvt")
    bvt_opts = bvt_proto.parse_options({})
    with pytest.raises(ValueError, match="exceeds"):
        run_bpw_survey(
            protocol=bvt_proto,
            model_spec=_dense_spec(tp=1),
            protocol_options=bvt_opts,
            bpw_grid=[5.0],
            floor_bpw=5.0,
        )
    with pytest.raises(ValueError, match="exceeds"):
        solve_joint_kkt_allocation(
            protocol=bvt_proto,
            model_spec=_dense_spec(tp=1),
            route_counts={l: [1.0] for l in range(8)},
            target_bpw=5.0,
            policy=AllocatorPolicy(min_rate_bpw=5.0),
            protocol_options=bvt_opts,
        )


def test_s4_and_nits_cli_guards_sensitivity_path_and_bvt_exports(
    tmp_path: Path,
) -> None:
    """S4 + Nits regression: tp<=0 fail-closed, --calib conflicts, sensitivity_path accuracy, CLI flags & bvt exports."""
    import bvt
    from quantkit.adapters.hf_moe import HFMoEAdapter
    from quantkit.cli import build_parser

    # Nit #3: precompute_ldlq_propagation_G exported & __all__ strictly sorted
    assert hasattr(bvt, "precompute_ldlq_propagation_G")
    assert "precompute_ldlq_propagation_G" in bvt.__all__
    assert bvt.__all__ == sorted(bvt.__all__)

    # Nit #5 & #6: CLI parsers expose new flags cleanly
    ap = build_parser()
    ns_s = ap.parse_args(
        [
            "bpw-survey",
            "--model",
            str(tmp_path),
            "--max-seqs",
            "16",
            "--batch-seqs",
            "4",
            "--n-draws",
            "2",
            "--seed",
            "9",
        ]
    )
    assert (
        ns_s.max_seqs,
        ns_s.batch_seqs,
        ns_s.n_draws,
        ns_s.seed,
        ns_s.fisher_agg,
    ) == (
        16,
        4,
        2,
        9,
        "token_median",
    )
    ns_s_mean = ap.parse_args(
        ["bpw-survey", "--model", str(tmp_path), "--fisher-agg", "mean"]
    )
    assert ns_s_mean.fisher_agg == "mean"
    with pytest.raises(SystemExit):
        ap.parse_args(["bpw-survey", "--model", str(tmp_path), "--fisher-agg", "bogus"])
    ns_q = ap.parse_args(
        ["quant", "--model", str(tmp_path), "--max-dual-plane-frac", "0.10"]
    )
    assert ns_q.max_dual_plane_frac == 0.10

    # S4: tp_size < 1 fails closed in adapter & CLI
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "num_hidden_layers": 2,
                "hidden_size": 256,
                "intermediate_size": 512,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="tp_size"):
        HFMoEAdapter().inspect_model(model_dir, tp_size=0)
    with pytest.raises(ValueError, match="--tp"):
        cli_main(["bpw-survey", "--model", str(model_dir), "--tp", "0"])

    # S4: conflicting --calib with uniform/warped_hann or --sensitivity fails closed
    fake_calib = tmp_path / "c.pt"
    fake_calib.write_bytes(b"x")
    fake_sens = tmp_path / "s.json"
    fake_sens.write_text(json.dumps({"layers": {"0": 1.0, "1": 1.0}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting"):
        cli_main(
            [
                "bpw-survey",
                "--model",
                str(model_dir),
                "--calib",
                str(fake_calib),
                "--depth-profile",
                "uniform",
            ]
        )
    with pytest.raises(ValueError, match="not both"):
        cli_main(
            [
                "bpw-survey",
                "--model",
                str(model_dir),
                "--calib",
                str(fake_calib),
                "--sensitivity",
                str(fake_sens),
            ]
        )

    # S4: result.sensitivity_path tracks base_policy.sensitivity_path when loaded, None when warped_hann
    proto = get_protocol("bvt")
    opts = proto.parse_options({})
    spec = _dense_spec(tp=1, n_layers=2, h_dim=256, i_full=512)
    res_bp = run_bpw_survey(
        protocol=proto,
        model_spec=spec,
        protocol_options=opts,
        bpw_grid=[3.0],
        base_policy=AllocatorPolicy(sensitivity_path=str(fake_sens)),
        depth_profile="loaded_json",
    )
    assert res_bp.sensitivity_path == str(fake_sens)
    res_wh = run_bpw_survey(
        protocol=proto,
        model_spec=spec,
        protocol_options=opts,
        bpw_grid=[3.0],
        sensitivity_path=fake_sens,
        depth_profile="warped_hann",
    )
    assert res_wh.sensitivity_path is None

    # S1: _write_json_atomic rejects non-RFC-8259 NaN/Infinity fail-closed
    from quantkit.core.survey import _write_json_atomic

    with pytest.raises(ValueError):
        _write_json_atomic(tmp_path / "bad_inf.json", {"x": float("inf")})
    with pytest.raises(ValueError):
        _write_json_atomic(tmp_path / "bad_nan.json", {"x": float("nan")})


def test_cli_bpw_survey_forwards_fisher_agg_end_to_end(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """S5 regression: `quantkit bpw-survey --calib ... --fisher-agg` forwards exact mode end-to-end."""
    import quantkit.cli as cli_mod

    model_dir = tmp_path / "m_cli_agg"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "num_hidden_layers": 2,
                "hidden_size": 256,
                "intermediate_size": 512,
            }
        ),
        encoding="utf-8",
    )
    calib_p = tmp_path / "calib.pt"
    calib_p.write_bytes(b"placeholder")

    seen_calls: list[dict] = []

    def _fake_bf(**kwargs) -> Path:
        seen_calls.append(dict(kwargs))
        p = Path(kwargs["out_dir"]) / "layer_sensitivity.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {
                    "method": "backward_fisher_weight_space_v42",
                    "agg": kwargs["fisher_agg"],
                    "layers": {"0": {"weight": 1.0}, "1": {"weight": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        return p

    monkeypatch.setattr(
        cli_mod, "compute_and_save_backward_fisher_sensitivity", _fake_bf
    )

    # 1) Default omits --fisher-agg -> forwards fisher_agg="token_median" (and works without --out)
    rc_def = cli_main(
        [
            "bpw-survey",
            "--model",
            str(model_dir),
            "--calib",
            str(calib_p),
            "--bpw",
            "3.0",
            "--json",
        ]
    )
    assert rc_def == 0
    _ = json.loads(capsys.readouterr().out)
    assert seen_calls[-1]["fisher_agg"] == "token_median"

    # 2) Explicit --fisher-agg mean with --out forwards fisher_agg="mean" into out_dir
    out_dir = tmp_path / "out_mean"
    rc_mean = cli_main(
        [
            "bpw-survey",
            "--model",
            str(model_dir),
            "--calib",
            str(calib_p),
            "--fisher-agg",
            "mean",
            "--bpw",
            "3.0",
            "--out",
            str(out_dir),
            "--json",
        ]
    )
    assert rc_mean == 0
    _ = json.loads(capsys.readouterr().out)
    assert seen_calls[-1]["fisher_agg"] == "mean"
    assert seen_calls[-1]["out_dir"] == out_dir
    assert (out_dir / "layer_sensitivity.json").is_file()
