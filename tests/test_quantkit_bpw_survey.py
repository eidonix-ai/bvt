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
