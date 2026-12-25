# SPDX-License-Identifier: Apache-2.0
"""Unit tests for unified `scripts/encode_bvt.py` and 5.00-6.00 bpw Vernier dual-plane PAIR8K."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file as st_save_file

from scripts.encode_bvt import (
    CODEBOOK_MENUS,
    DEFAULT_CODEBOOK,
    _slice_stacked_w1_sb,
    detect_moe_layout,
    encode_single_layer,
    format_codebook_table,
    load_hf_weight_map,
    load_layer_experts_raw_cpu,
    resolve_codebook_name,
    solve_global_bvt_allocation,
)
from scripts.pack_hf_bvt_checkpoint import pack_standalone_checkpoint
from src.trellis_residual.bvt_v33_pair8k import (
    PAIR8K_FULL_MENU,
    PAIR8K_RATE_SPECS,
    encode_bvt33_pair8k_matrix,
    unpack_pair8k_sb_to_k32_np,
)


def test_pair8k_dual_plane_500_to_600_bpw_roundtrip_and_sqnr() -> None:
    """Verify bit-exact encode/pack/unpack (max_diff == 0.0) & high SQNR for 5.00, 5.50, 6.00 bpw."""
    torch.manual_seed(7)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    W = torch.randn((32, 128), device=dev, dtype=torch.float32) * 0.08
    min_sqnr = {8: 25.0, 9: 28.0, 10: 30.5}
    for rid in (8, 9, 10):
        sp = PAIR8K_RATE_SPECS[rid]
        assert sp.is_dual2
        enc = encode_bvt33_pair8k_matrix(W, rid, scale_iters=1, top_k_fallback=4)
        assert enc["codes_sb"].nbytes == (32 // 16) * (128 // 128) * sp.sb_bytes
        dec_cpu = unpack_pair8k_sb_to_k32_np(
            enc["codes_sb"], rid, 32, 128, row_scale_fp16=enc["row_scale_fp16"]
        )
        max_diff = float(np.max(np.abs(dec_cpu - enc["W_k32_ref"].cpu().numpy())))
        assert max_diff == 0.0, f"Dual-plane rid={rid} CPU unpack diff={max_diff}"
        if dev.type == "cuda":
            from src.trellis_residual.bvt_v33_pair8k_cuda import (
                decode_pair8k_sb_host,
                unpack_pair8k_sb_cuda,
            )
            dec_gpu = unpack_pair8k_sb_cuda(
                torch.from_numpy(enc["codes_sb"]).to(dev),
                rid, 32, 128,
                row_scale_fp16=enc["row_scale_fp16"].to(dev),
            )
            assert float((dec_gpu - enc["W_k32_ref"]).abs().max().item()) == 0.0
            dec_host = decode_pair8k_sb_host(
                enc["codes_sb"], rid, 32, 128, row_scale_fp16=enc["row_scale_fp16"]
            )
            assert float(np.max(np.abs(dec_host - enc["W_k32_ref"].cpu().numpy()))) == 0.0
        sqnr = 10.0 * math.log10(float((W ** 2).mean().item()) / float(((W - enc["W_hat"]) ** 2).mean().item()))
        assert sqnr >= min_sqnr[rid], f"rid={rid} ({sp.name}) SQNR={sqnr:.2f} dB < {min_sqnr[rid]} dB"


def test_unified_encode_bvt_end_to_end_and_hf_pack(tmp_path: Path) -> None:
    """Verify auto-detection, 2-6 bpw global allocation, stacked-W1 slicing, and standalone HF pack."""
    torch.manual_seed(11)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = tmp_path / "base_hf"
    out_dir = tmp_path / "bvt_shards"
    hf_dir = tmp_path / "standalone_hf"
    base_dir.mkdir()
    out_dir.mkdir()

    E, H, I, TP = 2, 128, 256, 2
    tensors = {"model.embed_tokens.weight": np.ones((16, H), dtype=np.float16)}
    for e in range(E):
        for p, shape in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
            k = f"model.layers.0.mlp.experts.{e}.{p}.weight"
            tensors[k] = (np.random.default_rng(100 + e).standard_normal(shape) * 0.05).astype(np.float16)
    st_save_file(tensors, str(base_dir / "model-00001-of-00001.safetensors"))
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (base_dir / "config.json").write_text(json.dumps({"model_type": "dummy_moe"}), encoding="utf-8")

    wmap = load_hf_weight_map(base_dir)
    layout = detect_moe_layout(base_dir, wmap)
    assert layout.moe_layers == (0,)
    assert layout.num_experts == E and layout.hidden_in == H and layout.inter_full == I and layout.gated

    # Test global allocator at both 3.30 bpw and 5.50 bpw (dual-plane!)
    imp = np.array([[2.0, 1.0]], dtype=np.float64)
    w1_r, w2_r, st55 = solve_global_bvt_allocation(
        codebook="e4m3_pair8k",
        layers=(0,),
        importance_le=imp,
        target_bpw=5.50,
        w1_weights_per_exp=2 * I * H,
        w2_weights_per_exp=H * I,
        tp_size=TP,
        hidden_in=H,
        fc1_full=2 * I,
        allowed_rates=PAIR8K_FULL_MENU,
    )
    assert st55["effective_bpw"] <= 5.50 + 1e-6
    assert any(int(r) >= 8 for r in list(w1_r[0]) + list(w2_r[0]))

    # Encode single layer with e4m3_pair8k (including a 6.00 bpw expert!) and pack into standalone HF
    raw_w = load_layer_experts_raw_cpu(layout, 0, base_dir, wmap, [0, 1])
    rec = encode_single_layer(
        layout=layout,
        layer_idx=0,
        raw_weights=raw_w,
        w1_rates=np.array([5, 10], dtype=np.uint8),
        w2_rates=np.array([6, 10], dtype=np.uint8),
        out_dir=out_dir,
        device=dev,
        codebook="e4m3_pair8k",
        tp_size=TP,
        calib_dir=None,
        damp_w1=0.05,
        damp_w2=0.08,
        scale_iters=1,
        wava_revs=2,
        top_k_fallback=4,
        use_wava_v32=False,
        max_experts=E,
    )
    assert rec["codebook"] == "e4m3_pair8k" and len(rec["shards"]) == TP
    pack_res = pack_standalone_checkpoint(
        base_model_dir=base_dir,
        bvt_shards_dir=out_dir,
        out_dir=hf_dir,
        bvt_key_template=layout.bvt_key_template,
    )
    assert pack_res["bvt_shards"] == TP
    cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["quantization_config"]["quant_method"] == "bvt"
    assert cfg["quantization_config"]["codebook"] == "e4m3_pair8k"
    assert "Martin Vit" in cfg["quantization_config"]["codebook_contributors"]
    assert cfg["quantization_config"]["format"] == "bvt_v33_pair8k"


def test_codebook_registry_default_legacy_and_attribution() -> None:
    """Verify sane default codebook, friendly aliases, legacy status, and contributor attribution."""
    spec_def = resolve_codebook_name(None)
    assert spec_def.canonical == DEFAULT_CODEBOOK == "e4m3_pair8k"
    assert "RECOMMENDED" in spec_def.status
    assert "Martin Vit" in spec_def.contributors
    assert resolve_codebook_name("fp8").canonical == "e4m3_pair8k"
    assert resolve_codebook_name("pair8k").canonical == "e4m3_pair8k"

    spec_leg = resolve_codebook_name("fp4-legacy")
    assert spec_leg.canonical == "e2m1"
    assert "LEGACY" in spec_leg.status
    assert "Derek Yates" in spec_leg.contributors
    assert resolve_codebook_name("e2m1").canonical == "e2m1"

    tbl = format_codebook_table()
    assert "RECOMMENDED" in tbl and "LEGACY" in tbl and "Martin Vit" in tbl


def test_qad_io_roundtrip_from_standalone_hf(tmp_path: Path) -> None:
    """Verify Stage-2 QAD safetensors load -> update -> export roundtrip (exact weight reconstruction)."""
    from src.trellis_residual.qad_io import export_bvt_layer_from_qad, load_bvt_layer_for_qad

    torch.manual_seed(29)
    base_dir = tmp_path / "base_hf"
    out_dir = tmp_path / "bvt_shards"
    hf_dir = tmp_path / "standalone_hf"
    qad_shards = tmp_path / "qad_shards"
    qad_hf = tmp_path / "qad_standalone_hf"
    base_dir.mkdir()
    out_dir.mkdir()

    E, H, I, TP = 2, 128, 256, 2
    tensors = {"model.embed_tokens.weight": np.ones((16, H), dtype=np.float16)}
    for e in range(E):
        for p, shape in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
            tensors[f"model.layers.0.mlp.experts.{e}.{p}.weight"] = (
                np.random.default_rng(200 + e).standard_normal(shape) * 0.05
            ).astype(np.float16)
    st_save_file(tensors, str(base_dir / "model-00001-of-00001.safetensors"))
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}),
        encoding="utf-8",
    )
    (base_dir / "config.json").write_text(json.dumps({"model_type": "dummy_moe"}), encoding="utf-8")

    wmap = load_hf_weight_map(base_dir)
    layout = detect_moe_layout(base_dir, wmap)
    raw_w = load_layer_experts_raw_cpu(layout, 0, base_dir, wmap, [0, 1])
    encode_single_layer(
        layout=layout, layer_idx=0, raw_weights=raw_w,
        w1_rates=np.array([5, 7], dtype=np.uint8), w2_rates=np.array([6, 10], dtype=np.uint8),
        out_dir=out_dir, device=torch.device("cpu"), codebook="e4m3_pair8k", tp_size=TP,
        calib_dir=None, damp_w1=0.05, damp_w2=0.08, scale_iters=1,
        wava_revs=2, top_k_fallback=2, use_wava_v32=False, max_experts=E,
    )
    pack_standalone_checkpoint(
        base_model_dir=base_dir, bvt_shards_dir=out_dir, out_dir=hf_dir,
        bvt_key_template=layout.bvt_key_template,
    )

    state = load_bvt_layer_for_qad(hf_dir, layer_idx=0, device="cpu")
    assert state["codebook"] == "e4m3_pair8k"
    assert state["w1_hat"].shape == (E, 2 * I, H)
    assert state["w2_hat"].shape == (E, H, I)

    # Simulate a small QAD gradient update and re-export -> repack standalone HF
    w1_qad = state["w1_hat"] * 1.01
    w2_qad = state["w2_hat"] * 0.99
    shards = export_bvt_layer_from_qad(
        w1_updated=w1_qad, w2_updated=w2_qad, layer_state=state, out_dir=qad_shards, device="cpu", top_k_fallback=2
    )
    assert len(shards) == TP
    pack_res = pack_standalone_checkpoint(
        base_model_dir=base_dir, bvt_shards_dir=qad_shards, out_dir=qad_hf,
        bvt_key_template=layout.bvt_key_template,
    )
    assert pack_res["bvt_shards"] == TP
    state2 = load_bvt_layer_for_qad(qad_hf, layer_idx=0, device="cpu")
    assert float((state2["w1_hat"] - w1_qad).norm() / w1_qad.norm()) < 0.15
    assert float((state2["w2_hat"] - w2_qad).norm() / w2_qad.norm()) < 0.15
