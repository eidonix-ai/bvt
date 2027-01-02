# SPDX-License-Identifier: Apache-2.0
"""End-to-end protocol-agnostic & CLI tests for QuantKit (`protocols`, `adapters`, `doctor`, `quant --dry-run`)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from safetensors.torch import save_file as st_save_file

from quantkit.adapters.base import get_adapter
from quantkit.cli import main as cli_main
from quantkit.config import AllocatorPolicy, TransformConfig
from quantkit.core.allocator import solve_joint_kkt_allocation
from quantkit.core.exporter import export_standalone_checkpoint
from quantkit.core.gates import verify_gate0_matrix, verify_gate1_swiglu_perm, verify_gate2_layer
from quantkit.core.protocol import QuantProtocol
from quantkit.core.transforms import HessianAndTransformEngine
from quantkit.core.types import (
    EncodedMatrix,
    LayerBank,
    LayerContext,
    ModelSpec,
    QuantBlock,
    QuantizedLayerArtifact,
    RatePoint,
    RuntimeCompatibility,
    TransformConstraints,
)


class MockToyProtocol(QuantProtocol):
    """Zero-BVT-import synthetic 8-bit uniform quantizer proving QuantKit core is 100% protocol-agnostic."""

    name = "mock_toy"
    abi_version = "mock_toy_v1"

    def parse_options(self, raw_opts: Mapping[str, Any]) -> Dict[str, Any]:
        return dict(raw_opts)

    def abi_fingerprint(self, options: Mapping[str, Any]) -> str:
        return "mock_toy_abi_sha"

    def rate_menu(self, options: Mapping[str, Any]) -> Sequence[RatePoint]:
        return [
            RatePoint(rate_id=1, label="INT4", code_bpw=4.0, n01_mse=0.05),
            RatePoint(rate_id=2, label="INT8", code_bpw=8.0, n01_mse=0.002),
        ]

    def overhead_bpw(self, rate_id: int, rows: int, cols: int, options: Mapping[str, Any]) -> float:
        return 32.0 / float(cols)

    def transform_constraints(self, options: Mapping[str, Any]) -> TransformConstraints:
        return TransformConstraints(
            n_multiple=1,
            k_multiple=1,
            allowed_free_perm_block_sizes=(32,),
            supports_hessian_ldlq=False,
            supports_row_fisher_weights=False,
            supports_scalar_beta_fold=True,
            requires_tp_sharding=False,
            scale_group_size=None,
            allows_bilinear_gauge=False,
            native_serving_act_dtype="bf16",
        )

    def runtime_compatibility(self, options: Mapping[str, Any]) -> RuntimeCompatibility:
        return RuntimeCompatibility(engines=("toy-runtime",), min_compute_capability=(8, 0), hf_quant_method="mock_toy")

    def create_context(self, device: torch.device, cache_dir: Path, options: Mapping[str, Any]) -> Any:
        return {"device": device}

    def encode_matrix_batch(
        self,
        ctx: Any,
        w_list: Sequence[torch.Tensor],
        rate_id: int,
        prepped_hessians: Optional[Sequence[Any]],
        row_weights: Optional[Sequence[torch.Tensor]] = None,
        *,
        role: Optional[str] = None,
        layer_ctx: Optional[LayerContext] = None,
        options: Mapping[str, Any],
    ) -> List[EncodedMatrix]:
        qmax = 7 if rate_id == 1 else 127
        out: List[EncodedMatrix] = []
        for w in w_list:
            wf = w.float()
            sc = (wf.abs().amax(dim=1).clamp_min(1e-8) / float(qmax)).to(torch.float32)
            q = torch.round(wf / sc[:, None]).clamp(-qmax, qmax).to(torch.int8)
            w_hat = q.float() * sc[:, None]
            out.append(
                EncodedMatrix(
                    rate_id=rate_id,
                    shape=(int(w.shape[0]), int(w.shape[1])),
                    tensors={"q_int8": q.cpu(), "row_scale_f32": sc.cpu()},
                    w_hat=w_hat,
                    w_hat_transform=w_hat.clone(),
                )
            )
        return out

    def unpack_matrix_oracle(
        self, ctx: Any, encoded: EncodedMatrix, *, layer_ctx: Optional[LayerContext] = None, options: Mapping[str, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        w = encoded.tensors["q_int8"].float() * encoded.tensors["row_scale_f32"].float()[:, None]
        return w, w

    def apply_scalar_beta_fold(self, encoded: EncodedMatrix, beta: float, *, options: Mapping[str, Any]) -> EncodedMatrix:
        encoded.tensors["row_scale_f32"] = (encoded.tensors["row_scale_f32"].float() * float(beta)).contiguous()
        w_h, w_m = self.unpack_matrix_oracle(None, encoded, options=options)
        encoded.w_hat_transform = w_h
        encoded.w_hat = w_m
        return encoded

    def export_layer(
        self,
        layer_idx: int,
        block: QuantBlock,
        encoded_by_linear: Mapping[str, Sequence[EncodedMatrix]],
        tp_size: int,
        out_dir: Path,
        *,
        layer_ctx: LayerContext,
        model_spec: ModelSpec,
        encode_hash: str,
        options: Mapping[str, Any],
    ) -> QuantizedLayerArtifact:
        out_dir.mkdir(parents=True, exist_ok=True)
        tensors = {
            f"mock_l{layer_idx}_w13_e{e}_q": enc.tensors["q_int8"]
            for e, enc in enumerate(encoded_by_linear["w13"])
        }
        tensors.update(
            {
                f"mock_l{layer_idx}_w2_e{e}_q": enc.tensors["q_int8"]
                for e, enc in enumerate(encoded_by_linear["w2"])
            }
        )
        st_p = out_dir / f"layer_{layer_idx:02d}_r0.safetensors"
        meta_p = out_dir / f"layer_{layer_idx:02d}_r0.json"
        st_save_file(tensors, str(st_p), metadata={"quantkit_encode_hash": encode_hash})
        meta_p.write_text(json.dumps({"protocol": self.name, "tp_rank": 0, "layer": layer_idx}))
        return QuantizedLayerArtifact(
            layer_idx=layer_idx, tp_size=1, shard_paths=[st_p], meta_paths=[meta_p], metrics={}, encode_hash=encode_hash
        )

    def validate_shard_abi(self, shard_path: Path, meta_path: Path, options: Mapping[str, Any]) -> None:
        meta = json.loads(meta_path.read_text())
        assert meta["protocol"] == self.name

    def quantization_config_dict(
        self,
        layer_artifacts: Sequence[QuantizedLayerArtifact],
        alloc_summary: Mapping[str, Any],
        model_spec: ModelSpec,
        options: Mapping[str, Any],
    ) -> Dict[str, Any]:
        return {"quant_method": "mock_toy", "effective_bpw": alloc_summary.get("realized_eff_bpw")}


def _create_toy_hf_moe(model_dir: Path, *, glm_loop: bool = False) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    h, i_full, n_e = 128, 256, 2
    tensors = {"model.embed_tokens.weight": torch.randn(32, h, dtype=torch.bfloat16)}
    n_layers = 4
    for l in range(n_layers):
        tensors[f"model.layers.{l}.input_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        for e in range(n_e):
            tensors[f"model.layers.{l}.mlp.experts.{e}.gate_proj.weight"] = torch.randn(i_full, h, dtype=torch.bfloat16) * 0.1
            tensors[f"model.layers.{l}.mlp.experts.{e}.up_proj.weight"] = torch.randn(i_full, h, dtype=torch.bfloat16) * 0.1
            tensors[f"model.layers.{l}.mlp.experts.{e}.down_proj.weight"] = torch.randn(h, i_full, dtype=torch.bfloat16) * 0.1
    st_save_file(tensors, str(model_dir / "model-00001-of-00001.safetensors"))
    wm = {k: "model-00001-of-00001.safetensors" for k in tensors}
    (model_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}, indent=2))
    cfg = {
        "model_type": "glm_loop" if glm_loop else "mixtral",
        "architectures": ["GlmLoopForCausalLM"] if glm_loop else ["MixtralForCausalLM"],
        "num_hidden_layers": n_layers,
        "hidden_size": h,
        "moe_intermediate_size": i_full,
        "num_local_experts": n_e,
        "num_experts_per_tok": 1,
        "hidden_act": "silu",
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    if glm_loop:
        cfg["loop_start_layer"] = 1
        cfg["loop_end_layer"] = 3
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2))


def test_core_e2e_with_mock_toy_protocol_zero_bvt(tmp_path: Path) -> None:
    """Full pipeline (Alloc -> Transform -> Gates 0-2 -> Export -> Gate 3) with zero BVT code."""
    model_dir = tmp_path / "toy_hf"
    _create_toy_hf_moe(model_dir)
    proto = MockToyProtocol()
    opts = proto.parse_options({})
    adapter = get_adapter("hf_moe")
    spec = adapter.inspect_model(model_dir, tp_size=1)

    rc = {l: [120.0, 0.0] for l in spec.quant_layers}  # expert 1 is cold (0 tokens)!
    plan = solve_joint_kkt_allocation(
        protocol=proto,
        model_spec=spec,
        route_counts=rc,
        target_bpw=7.5,
        policy=AllocatorPolicy(depth_profile="warped_hann", min_rate_bpw=4.0),
        protocol_options=opts,
    )

    engine = HessianAndTransformEngine(
        protocol=proto, protocol_options=opts, transform_cfg=TransformConfig()
    )
    ctx = proto.create_context(torch.device("cpu"), tmp_path, opts)
    shards_dir = tmp_path / "shards"
    arts = []
    for l in spec.quant_layers:
        lp = plan.layer_plan(l)
        lctx = proto.prepare_layer(l, lp, opts)
        block = adapter.load_layer_block(model_dir, spec, l, torch.device("cpu"))
        bank = LayerBank(
            layer_idx=l,
            x_cpu=torch.randn(128, spec.h_dim, dtype=torch.bfloat16),
            route_ids=torch.zeros((128, 1), dtype=torch.int64),  # all routed to expert 0 -> expert 1 is cold!
        )
        res = engine.encode_swiglu_moe_block(
            ctx=ctx,
            block=block,
            bank=bank,
            layer_plan=lp,
            layer_ctx=lctx,
            model_spec=spec,
            device=torch.device("cpu"),
            gate0_fn=verify_gate0_matrix,
            gate1_fn=verify_gate1_swiglu_perm,
        )
        assert res.gate0_checked_pairs >= 4
        assert res.gate1_max_rel_l2 < 1e-5
        verify_gate2_layer(
            layer_idx=l, metrics=res.metrics, layer_plan=lp, rate_menu=proto.rate_menu(opts), protocol=proto, layer_ctx=lctx, options=opts, nse_envelope_mult=3.0
        )
        arts.append(
            proto.export_layer(
                l, block, res.encoded_by_linear, 1, shards_dir, layer_ctx=lctx, model_spec=spec, encode_hash="eh_toy", options=opts
            )
        )

    out_dir = tmp_path / "out_toy"
    rep = export_standalone_checkpoint(
        base_model_dir=model_dir,
        layer_artifacts=arts,
        out_dir=out_dir,
        model_spec=spec,
        is_replaced_key_fn=adapter.is_replaced_weight_key,
        protocol=proto,
        alloc_summary=plan.summary,
        options=opts,
    )
    assert rep["byte_ledger"]["replaced_base_keys"] == 4 * 2 * 3
    assert (out_dir / "SHA256SUMS.txt").is_file()


def test_quantkit_cli_subcommands_and_glm_loop_autodetect(tmp_path: Path, capsys) -> None:
    toy_glm = tmp_path / "toy_glm"
    _create_toy_hf_moe(toy_glm, glm_loop=True)

    assert cli_main(["protocols", "--json"]) == 0
    out_p = json.loads(capsys.readouterr().out)
    assert any(r["name"] == "bvt" for r in out_p)

    assert cli_main(["protocols", "--describe", "bvt"]) == 0
    desc = json.loads(capsys.readouterr().out)
    assert desc["abi_version"] == "bvt_v4_n32k64"
    assert desc["default_options"]["profile"] == "flagship"

    assert cli_main(["adapters", "--model", str(toy_glm), "--tp", "2"]) == 0
    ad_out = json.loads(capsys.readouterr().out)
    assert ad_out["adapter"] == "glm_loop"
    assert ad_out["model_spec"]["i_local"] == 128
    assert ad_out["model_spec"]["loop_layers"] == [1, 2]

    assert cli_main(["doctor", "--model", str(toy_glm), "--tp", "2"]) == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["bundled_bvt_luts_ok"] is True
    assert doc_out["model_check"]["adapter"] == "glm_loop"

    assert cli_main(
        [
            "quant",
            "--protocol=bvt",
            "--model", str(toy_glm),
            "--tp=2",
            "--target-bpw=3.30",
            "--work-dir", str(tmp_path / "work_dry"),
            "--out", str(tmp_path / "out_dry"),
            "--dry-run",
        ]
    ) == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["dry_run"] is True
    assert dry_out["protocol"] == "bvt"
    assert dry_out["adapter"] == "glm_loop"
    assert dry_out["allocation_summary"]["realized_eff_bpw"] <= 3.30 + 1e-4
