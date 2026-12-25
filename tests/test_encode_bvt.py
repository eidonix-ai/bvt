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
    assert spec_def.max_bpw == 4.00  # canonical 2.00-4.00 bpw unless --experimental-dual2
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


def test_qad_io_roundtrip_h512_and_direct_codes(tmp_path: Path) -> None:
    """Verify Stage-2 QAD safetensors load/export with H512 fusion, direct code export, and H_mid."""
    from src.trellis_residual.bvt_v32 import fuse_w2_h512_left
    from src.trellis_residual.qad_io import (
        export_bvt_layer_codes,
        export_bvt_layer_from_qad,
        load_bvt_layer_for_qad,
    )
    from src.trellis_residual.shard_io import save_bvt_shard, slice_stacked_w1_sb

    torch.manual_seed(29)
    base_dir = tmp_path / "base_hf"
    out_dir = tmp_path / "bvt_shards"
    hf_dir = tmp_path / "standalone_hf"
    qad_direct = tmp_path / "qad_direct_shards"
    qad_direct_hf = tmp_path / "qad_direct_hf"
    qad_reenc = tmp_path / "qad_reenc_shards"
    qad_reenc_hf = tmp_path / "qad_reenc_hf"
    base_dir.mkdir()
    out_dir.mkdir()

    # Use H=512 so w2_output_h512_fused=True is exercised end-to-end!
    E, H, I, TP = 2, 512, 256, 2
    I_local = I // TP
    tensors = {"model.embed_tokens.weight": np.ones((16, H), dtype=np.float16)}
    w1_ref = []
    w2_ref = []
    for e in range(E):
        rng = np.random.default_rng(200 + e)
        wg = (rng.standard_normal((I, H)) * 0.05).astype(np.float32)
        wu = (rng.standard_normal((I, H)) * 0.05).astype(np.float32)
        wd = (rng.standard_normal((H, I)) * 0.05).astype(np.float32)
        w1_ref.append(torch.from_numpy(np.concatenate([wg, wu], axis=0)))
        w2_ref.append(torch.from_numpy(wd))
        for p, arr in (("gate_proj", wg), ("up_proj", wu), ("down_proj", wd)):
            tensors[f"model.layers.0.mlp.experts.{e}.{p}.weight"] = arr.astype(np.float16)
    st_save_file(tensors, str(base_dir / "model-00001-of-00001.safetensors"))
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}),
        encoding="utf-8",
    )
    (base_dir / "config.json").write_text(json.dumps({"model_type": "dummy_moe"}), encoding="utf-8")

    # Encode layer 0 with w2_output_h512_fused=True!
    r_w1_slabs = [[] for _ in range(TP)]
    r_w2_slabs = [[] for _ in range(TP)]
    r_w1_rs = [np.empty((E, 2 * I_local), dtype=np.float16) for _ in range(TP)]
    r_w2_rs = [np.empty((E, H), dtype=np.float16) for _ in range(TP)]
    w1_rates = np.array([5, 7], dtype=np.uint8)
    w2_rates = np.array([6, 7], dtype=np.uint8)
    for e in range(E):
        e1 = encode_bvt33_pair8k_matrix(w1_ref[e], int(w1_rates[e]), scale_iters=1, top_k_fallback=2)
        s1, rs1 = slice_stacked_w1_sb(
            e1["codes_sb"], e1["row_scale_fp16"].numpy(),
            PAIR8K_RATE_SPECS[int(w1_rates[e])].sb_bytes, True, I, H, TP,
        )
        for r in range(TP):
            r_w1_slabs[r].append(s1[r])
            r_w1_rs[r][e] = rs1[r]
            w2_r = w2_ref[e][:, r * I_local : (r + 1) * I_local].contiguous()
            e2 = encode_bvt33_pair8k_matrix(w2_r, int(w2_rates[e]), scale_iters=1, fuse_w2_h512=True, top_k_fallback=2)
            r_w2_slabs[r].append(e2["codes_sb"])
            r_w2_rs[r][e] = e2["row_scale_fp16"].numpy()
    for r in range(TP):
        save_bvt_shard(
            out_dir=out_dir, layer_idx=0, rank=r, codebook="e4m3_pair8k",
            codebook_status="RECOMMENDED (default)", codebook_contributors="Martin Vit (@voipmonitor)",
            w1_slabs=r_w1_slabs[r], w1_scales=r_w1_rs[r], w1_rates=w1_rates,
            w2_slabs=r_w2_slabs[r], w2_scales=r_w2_rs[r], w2_rates=w2_rates,
            hidden_in=H, inter_local=I_local, gated=True, activation="silu",
            clamp_scale=0.0, w2_output_h512_fused=True,
        )
    pack_standalone_checkpoint(
        base_model_dir=base_dir, bvt_shards_dir=out_dir, out_dir=hf_dir,
        bvt_key_template="model.layers.{layer}.mlp.bvt_tp{tp}_r{rank}.{tensor}",
    )

    # 1. Verify load_bvt_layer_for_qad UN-FUSES H512 back to true model-space W2!
    state = load_bvt_layer_for_qad(hf_dir, layer_idx=0, device="cpu")
    assert state["w2_output_h512_fused"] is True
    w2_stack = torch.stack(w2_ref, dim=0)
    # Must match model-space W2 (NOT rotated H512 @ W2!)
    err_model_space = float((state["w2_hat"] - w2_stack).norm() / w2_stack.norm())
    w2_rot_stack = torch.stack([fuse_w2_h512_left(w) for w in w2_ref], dim=0)
    err_wrong_rot = float((state["w2_hat"] - w2_rot_stack).norm() / w2_stack.norm())
    assert err_model_space < 0.15 and err_model_space * 5.0 < err_wrong_rot

    # 2. Verify lossless direct discrete-code export (0.0 diff!)
    export_bvt_layer_codes(
        w1_slabs_by_rank=r_w1_slabs, w1_scales_by_rank=r_w1_rs,
        w2_slabs_by_rank=r_w2_slabs, w2_scales_by_rank=r_w2_rs,
        layer_state=state, out_dir=qad_direct,
    )
    pack_standalone_checkpoint(
        base_model_dir=base_dir, bvt_shards_dir=qad_direct, out_dir=qad_direct_hf,
        bvt_key_template="model.layers.{layer}.mlp.bvt_tp{tp}_r{rank}.{tensor}",
    )
    state_direct = load_bvt_layer_for_qad(qad_direct_hf, layer_idx=0, device="cpu")
    assert state_direct["w2_output_h512_fused"] is True
    assert float((state_direct["w2_hat"] - state["w2_hat"]).abs().max().item()) == 0.0

    # 3. Verify curvature-aware continuous export preserves H512 & accepts H_mid
    h_mid = [[torch.eye(I_local) for _ in range(TP)] for _ in range(E)]
    w1_qad = state["w1_hat"] * 1.01
    w2_qad = state["w2_hat"] * 0.99
    export_bvt_layer_from_qad(
        w1_updated=w1_qad, w2_updated=w2_qad, layer_state=state, out_dir=qad_reenc,
        device="cpu", top_k_fallback=2, H_in=torch.eye(H), H_mid=h_mid,
    )
    pack_standalone_checkpoint(
        base_model_dir=base_dir, bvt_shards_dir=qad_reenc, out_dir=qad_reenc_hf,
        bvt_key_template="model.layers.{layer}.mlp.bvt_tp{tp}_r{rank}.{tensor}",
    )
    state_reenc = load_bvt_layer_for_qad(qad_reenc_hf, layer_idx=0, device="cpu")
    assert state_reenc["w2_output_h512_fused"] is True
    assert float((state_reenc["w2_hat"] - w2_qad).norm() / w2_qad.norm()) < 0.15
