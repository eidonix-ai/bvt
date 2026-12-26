# SPDX-License-Identifier: Apache-2.0
"""Unit tests for standalone Hugging Face BVT safetensors pack/unpack."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file as st_save_file

from scripts.pack_hf_bvt_checkpoint import (
    pack_standalone_checkpoint,
    plan_standalone_checkpoint,
    unpack_bvt_dir_from_hf,
)


def _make_dummy_base_and_bvt(tmp_path: Path) -> tuple[Path, Path]:
    base_dir = tmp_path / "base_hf"
    bvt_dir = tmp_path / "bvt_shards"
    base_dir.mkdir()
    bvt_dir.mkdir()

    # Pure non-expert shard (e.g., Engram / embeddings)
    engram_w = np.arange(32, dtype=np.float16).reshape(4, 8)
    st_save_file({"engram.table.weight": engram_w}, str(base_dir / "model-00001-of-00002.safetensors"))

    # Mixed shard (shared_experts + attention preserved; routed experts.0/1 replaced!)
    shared_w = np.ones((4, 4), dtype=np.float16) * 2.0
    attn_w = np.ones((4, 4), dtype=np.float16) * 3.0
    routed_0 = np.zeros((4, 4), dtype=np.uint8)
    routed_1 = np.ones((4, 4), dtype=np.uint8)
    st_save_file(
        {
            "layers.0.attn.q_proj.weight": attn_w,
            "layers.0.ffn.shared_experts.w1.weight": shared_w,
            "layers.0.ffn.experts.0.w1.weight": routed_0,
            "layers.0.ffn.experts.1.w1.weight": routed_1,
        },
        str(base_dir / "model-00002-of-00002.safetensors"),
    )
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": {
                    "engram.table.weight": "model-00001-of-00002.safetensors",
                    "layers.0.attn.q_proj.weight": "model-00002-of-00002.safetensors",
                    "layers.0.ffn.shared_experts.w1.weight": "model-00002-of-00002.safetensors",
                    "layers.0.ffn.experts.0.w1.weight": "model-00002-of-00002.safetensors",
                    "layers.0.ffn.experts.1.w1.weight": "model-00002-of-00002.safetensors",
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (base_dir / "config.json").write_text(json.dumps({"model_type": "dummy_moe"}), encoding="utf-8")
    (base_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}), encoding="utf-8")

    # Dummy BVT v3.2 TP2 shards for layer 0 (r0, r1)
    for rk in (0, 1):
        tensors = {
            "w1_codes": np.full((64,), rk + 1, dtype=np.uint8),
            "w1_expert_offsets": np.array([0, 32], dtype=np.int64),
            "w1_expert_rates": np.array([1, 2], dtype=np.uint8),
            "w1_row_scales": np.ones((2, 16), dtype=np.float16),
            "w1_sfb_delta": np.zeros((1,), dtype=np.uint8),
        }
        st_save_file(tensors, str(bvt_dir / f"layer_00_r{rk}.safetensors"))
        (bvt_dir / f"layer_00_r{rk}.json").write_text(
            json.dumps(
                {
                    "format": "bvt_v32",
                    "version": "3.2",
                    "layer": 0,
                    "rank": rk,
                    "num_experts": 2,
                    "hidden_in": 128,
                    "fc1_out": 16,
                    "intermediate": 128,
                    "activation": "silu",
                    "clamp_scale": 10.0,
                    "apply_h128_in": True,
                    "apply_h128_mid": True,
                    "w2_output_h512_fused": True,
                    "byte_ledger": {"total_resident_bytes": 1210, "total_weights": 4000},
                }
            ),
            encoding="utf-8",
        )
    return base_dir, bvt_dir


def test_pack_and_unpack_standalone_hf_checkpoint(tmp_path: Path) -> None:
    base_dir, bvt_dir = _make_dummy_base_and_bvt(tmp_path)
    out_dir = tmp_path / "standalone_hf"

    plan = plan_standalone_checkpoint(base_model_dir=base_dir, bvt_shards_dir=bvt_dir)
    assert plan["replaced_routed_keys"] == 2
    assert plan["preserved_non_expert_keys"] == 3
    assert plan["pure_non_expert_shards"] == ["model-00001-of-00002.safetensors"]
    assert plan["mixed_shards"] == ["model-00002-of-00002.safetensors"]
    assert plan["effective_bpw"] == 2.42

    res = pack_standalone_checkpoint(
        base_model_dir=base_dir,
        bvt_shards_dir=bvt_dir,
        out_dir=out_dir,
    )
    assert res["pure_non_expert_shards"] == 1
    assert res["repacked_non_expert_shards"] == 1
    assert res["bvt_shards"] == 2

    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["quantization_config"]["quant_method"] == "bvt"
    assert cfg["quantization_config"]["effective_bpw"] == 2.42
    assert (out_dir / "tokenizer.json").is_file()
    assert (out_dir / "SHA256SUMS.txt").is_file()

    idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    # Shared experts & Engram preserved; routed experts replaced!
    assert "engram.table.weight" in wm
    assert "layers.0.ffn.shared_experts.w1.weight" in wm
    assert "layers.0.ffn.experts.0.w1.weight" not in wm
    assert "layers.0.ffn.bvt_tp2_r0.w1_codes" in wm
    assert "layers.0.ffn.bvt_tp2_r1.w1_codes" in wm

    # Zero-re-encode unpack roundtrip back to `--bvt-experts-dir` layout
    unpacked_dir = tmp_path / "unpacked_bvt"
    u_res = unpack_bvt_dir_from_hf(out_dir, unpacked_dir)
    assert u_res["shards_written"] == 2
    for rk in (0, 1):
        with safe_open(str(unpacked_dir / f"layer_00_r{rk}.safetensors"), framework="numpy") as f:
            assert np.array_equal(f.get_tensor("w1_codes"), np.full((64,), rk + 1, dtype=np.uint8))
        meta = json.loads((unpacked_dir / f"layer_00_r{rk}.json").read_text(encoding="utf-8"))
        assert meta["format"] == "bvt_v32"
        assert "w1_codes" in meta["tensor_sha256"]


def test_pack_bf16_fp8_nested_language_model_prefix(tmp_path: Path) -> None:
    """Verify BF16 + FP8_E4M3 mixed shards and `model.language_model.layers.` prefix round-trip."""
    import torch
    from safetensors.torch import save_file as st_save_pt

    base_dir = tmp_path / "base_glm"
    bvt_dir = tmp_path / "bvt_glm"
    out_dir = tmp_path / "packed_glm"
    base_dir.mkdir()
    bvt_dir.mkdir()

    attn_bf16 = torch.randn(4, 4, dtype=torch.bfloat16)
    attn_fp8 = torch.randn(4, 32, dtype=torch.float32).to(torch.float8_e4m3fn)
    attn_sc = torch.full((4, 1), 127, dtype=torch.uint8)
    routed_fp8 = torch.zeros(4, 32, dtype=torch.float8_e4m3fn)
    st_save_pt(
        {
            "model.language_model.layers.3.self_attn.q_a_proj.weight": attn_fp8,
            "model.language_model.layers.3.self_attn.q_a_proj.weight_scale_inv": attn_sc,
            "model.language_model.layers.3.input_layernorm.weight": attn_bf16,
            "model.language_model.layers.3.mlp.experts.0.gate_proj.weight": routed_fp8,
        },
        str(base_dir / "model-00001-of-00001.safetensors"),
    )
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": {
                    "model.language_model.layers.3.self_attn.q_a_proj.weight": "model-00001-of-00001.safetensors",
                    "model.language_model.layers.3.self_attn.q_a_proj.weight_scale_inv": "model-00001-of-00001.safetensors",
                    "model.language_model.layers.3.input_layernorm.weight": "model-00001-of-00001.safetensors",
                    "model.language_model.layers.3.mlp.experts.0.gate_proj.weight": "model-00001-of-00001.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    (base_dir / "config.json").write_text(json.dumps({"model_type": "glm_loop"}), encoding="utf-8")

    st_save_file(
        {"w1_codes": np.ones((32,), dtype=np.uint8), "w1_row_scales": np.ones((1, 4), dtype=np.float16)},
        str(bvt_dir / "layer_03_r0.safetensors"),
    )
    (bvt_dir / "layer_03_r0.json").write_text(
        json.dumps(
            {
                "format": "bvt_v33_pair8k",
                "version": "3.3",
                "codebook": "e4m3_pair8k",
                "layer": 3,
                "rank": 0,
                "num_experts": 1,
                "hidden_in": 128,
                "fc1_out": 4,
                "intermediate": 128,
                "byte_ledger": {"total_resident_bytes": 412, "total_weights": 1000},
            }
        ),
        encoding="utf-8",
    )

    res = pack_standalone_checkpoint(base_model_dir=base_dir, bvt_shards_dir=bvt_dir, out_dir=out_dir)
    assert res["repacked_non_expert_shards"] == 1
    idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    assert "model.language_model.layers.3.mlp.bvt_tp1_r0.w1_codes" in wm
    assert "model.language_model.layers.3.mlp.experts.0.gate_proj.weight" not in wm
    repacked_file = out_dir / wm["model.language_model.layers.3.self_attn.q_a_proj.weight"]
    with safe_open(str(repacked_file), framework="pt") as f:
        assert f.get_tensor("model.language_model.layers.3.self_attn.q_a_proj.weight").dtype == torch.float8_e4m3fn
        assert torch.equal(f.get_tensor("model.language_model.layers.3.input_layernorm.weight"), attn_bf16)

    # PAIR8K packing automatically embeds and validates canonical `codebook_lut_u16` (`bvt_pair_e4m3_v1`)
    from trellis_residual.bvt_v33_pair8k import (
        PAIR8K_LUT_SHA256,
        PAIR8K_U16,
        validate_codebook_lut_u16,
        validate_pair8k_lut_u16,
    )

    lut_key = "model.language_model.layers.3.mlp.bvt_tp1_r0.codebook_lut_u16"
    assert lut_key in wm
    with safe_open(str(out_dir / wm[lut_key]), framework="numpy") as f:
        lut = f.get_tensor(lut_key)
        assert lut.dtype == np.uint16 and lut.shape == (4096,)
        assert np.array_equal(lut, PAIR8K_U16)
    mf = json.loads((out_dir / "bvt_manifest.json").read_text(encoding="utf-8"))
    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert mf["codec_contract"] == "bvt_pair_e4m3_v1"
    assert mf["lut"]["tensor_name"] == "codebook_lut_u16"
    assert mf["lut"]["lut_entries"] == 4096 and mf["lut"]["num_luts"] == 1
    assert mf["lut"]["sha256"] == PAIR8K_LUT_SHA256
    assert mf["pair8k_lut_sha256"] == PAIR8K_LUT_SHA256
    assert cfg["quantization_config"]["codec_contract"] == "bvt_pair_e4m3_v1"
    assert cfg["quantization_config"]["lut"]["sha256"] == PAIR8K_LUT_SHA256
    assert cfg["quantization_config"]["pair8k_lut_sha256"] == PAIR8K_LUT_SHA256

    # Fail-closed rejection of OCP FP8 E4M3 NaN/Inf bytes (0x7F / 0xFF) & 2D per-rate LUT acceptance
    bad = PAIR8K_U16.copy()
    bad[0] = np.uint16(0x007F)
    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_pair8k_lut_u16(bad)
    bad2 = PAIR8K_U16.copy()
    bad2[7] = np.uint16(0xFF00)
    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_pair8k_lut_u16(bad2)
    per_rate = np.stack([PAIR8K_U16 for _ in range(8)], axis=0)
    assert validate_codebook_lut_u16(per_rate).shape == (8, 4096)


def test_save_bvt_shard_embeds_codebook_lut_u16_and_r150_roundtrip(tmp_path: Path) -> None:
    """Verify `save_bvt_shard` emits `codebook_lut_u16` (`bvt_pair_e4m3_v1`) and R150 (B=12, 384 B/SB) packs/unpacks bit-exact."""
    import torch

    from trellis_residual.bvt_v32 import unpermute_lane128_to_k32
    from trellis_residual.bvt_v33_pair8k import (
        PAIR8K_LUT_SHA256,
        PAIR8K_RATE_SPECS,
        PAIR8K_U16,
        decode_tile_words_ref_np,
        pack_pair8k_sb_bytes,
        pack_v_steps_to_tile_words_np,
        unpack_pair8k_sb_to_k32_np,
    )
    from trellis_residual.shard_io import save_bvt_shard

    # Bit-exact R150 (rate_id=0, B=12, sb_bytes=384, k_step=3, L=11, S_bits=8) round-trip
    assert PAIR8K_RATE_SPECS[0].B == 12 and PAIR8K_RATE_SPECS[0].sb_bytes == 384
    rng = np.random.default_rng(150)
    v_steps = rng.integers(0, 8, size=(16, 4, 16), dtype=np.uint8)
    words = pack_v_steps_to_tile_words_np(v_steps, rate_id=0)
    sb = pack_pair8k_sb_bytes(words, rate_id=0)
    assert sb.shape == (384,)
    ref_k32 = unpermute_lane128_to_k32(torch.from_numpy(decode_tile_words_ref_np(words, rate_id=0).reshape(16, 128))).numpy()
    got = unpack_pair8k_sb_to_k32_np(sb, rate_id=0, N=16, K=128)
    assert np.array_equal(ref_k32, got)

    st_path, meta_path, ledger = save_bvt_shard(
        out_dir=tmp_path,
        layer_idx=3,
        rank=0,
        codebook="e4m3_pair8k",
        codebook_status="RECOMMENDED",
        codebook_contributors="test",
        w1_slabs=[np.zeros((384 * 2,), dtype=np.uint8)],
        w1_scales=np.ones((1, 32), dtype=np.float16),
        w1_rates=np.array([0], dtype=np.uint8),
        w2_slabs=[np.zeros((384,), dtype=np.uint8)],
        w2_scales=np.ones((1, 16), dtype=np.float16),
        w2_rates=np.array([0], dtype=np.uint8),
        hidden_in=128,
        inter_local=16,
        gated=True,
        activation="swiglu",
        clamp_scale=0.0,
    )
    with safe_open(str(st_path), framework="numpy") as f:
        lut = f.get_tensor("codebook_lut_u16")
        assert lut.dtype == np.uint16 and lut.shape == (4096,)
        assert np.array_equal(lut, PAIR8K_U16)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["codec_contract"] == "bvt_pair_e4m3_v1"
    assert meta["lut"]["tensor_name"] == "codebook_lut_u16"
    assert meta["lut"]["sha256"] == PAIR8K_LUT_SHA256
    assert meta["pair8k_lut_sha256"] == PAIR8K_LUT_SHA256
    assert ledger["lut_bytes"] == 8192


def test_pack_mistral_consolidated_preserves_mtp_and_detects_params_clamp(tmp_path: Path) -> None:
    """Verify consolidated.safetensors.index.json + params.json + tekken.json + MTP expert preservation."""
    from scripts.encode_bvt import detect_moe_layout, load_hf_weight_map
    from trellis_residual.shard_io import save_bvt_shard

    base = tmp_path / "base_mistral5"
    shards = tmp_path / "bvt_shards"
    out = tmp_path / "packed_hf"
    base.mkdir()
    shards.mkdir()

    # Base Mistral5-like consolidated checkpoint (ungated layers.5.experts.* + mtp_layers.0.experts.*)
    st_save_file(
        {
            "tok_embeddings.weight": np.zeros((16, 128), dtype=np.float16),
            "layers.5.experts.0.w1.weight": np.zeros((16, 64), dtype=np.uint8),
            "layers.5.experts.0.w1.weight_scale": np.ones((16, 4), dtype=np.uint8),
            "layers.5.experts.0.w2.weight": np.zeros((128, 8), dtype=np.uint8),
            "layers.5.experts.0.w2.weight_scale": np.ones((128, 1), dtype=np.uint8),
            "mtp_layers.0.experts.0.w1.weight": np.ones((16, 64), dtype=np.uint8),
            "mtp_layers.0.experts.0.w2.weight": np.ones((128, 8), dtype=np.uint8),
        },
        str(base / "consolidated-00001-of-00001.safetensors"),
    )
    wm = {
        k: "consolidated-00001-of-00001.safetensors"
        for k in (
            "tok_embeddings.weight",
            "layers.5.experts.0.w1.weight",
            "layers.5.experts.0.w1.weight_scale",
            "layers.5.experts.0.w2.weight",
            "layers.5.experts.0.w2.weight_scale",
            "mtp_layers.0.experts.0.w1.weight",
            "mtp_layers.0.experts.0.w2.weight",
        )
    }
    (base / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wm}, indent=2) + "\n", encoding="utf-8"
    )
    (base / "params.json").write_text(
        json.dumps({"n_layers": 92, "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0}) + "\n",
        encoding="utf-8",
    )
    (base / "tekken.json").write_text('{"config": {"version": "v13"}}\n', encoding="utf-8")

    # Verify encode_bvt layout detection on params.json without config.json
    wmap_loaded = load_hf_weight_map(base)
    layout = detect_moe_layout(base, wmap_loaded)
    assert layout.gated is False
    assert layout.activation == "clamped_relu2"
    assert layout.clamp_scale == 16.0
    assert layout.moe_layers == (5,)
    assert layout.hidden_in == 128 and layout.inter_full == 16

    save_bvt_shard(
        out_dir=shards,
        layer_idx=5,
        rank=0,
        codebook="e4m3_pair8k",
        codebook_status="RECOMMENDED",
        codebook_contributors="test",
        w1_slabs=[np.zeros((384,), dtype=np.uint8)],
        w1_scales=np.ones((1, 16), dtype=np.float16),
        w1_rates=np.array([0], dtype=np.uint8),
        w2_slabs=[np.zeros((384,), dtype=np.uint8)],
        w2_scales=np.ones((1, 128), dtype=np.float16),
        w2_rates=np.array([0], dtype=np.uint8),
        hidden_in=128,
        inter_local=16,
        gated=False,
        activation="clamped_relu2",
        clamp_scale=16.0,
    )

    pack_standalone_checkpoint(base_model_dir=base, bvt_shards_dir=shards, out_dir=out)
    assert (out / "params.json").is_file()
    assert (out / "tekken.json").is_file()
    assert (out / "model.safetensors.index.json").is_file()
    assert (out / "consolidated.safetensors.index.json").is_file()

    packed_wm = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    # Backbone routed layer 5 replaced by BVT tensors; MTP experts strictly preserved!
    assert "layers.5.experts.0.w1.weight" not in packed_wm
    assert "layers.5.bvt_tp1_r0.w1_codes" in packed_wm
    assert "layers.5.bvt_tp1_r0.codebook_lut_u16" in packed_wm
    assert "mtp_layers.0.experts.0.w1.weight" in packed_wm
    assert "mtp_layers.0.experts.0.w2.weight" in packed_wm
