#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pack a Frozen BVT v5 PURE (`bvt_v5_n32k64`, `HYB-INT8`, `bvt_pair_int8_v1`) Step-0 PTQ or QAD v2 checkpoint
into a 100% FLARE-ready (`feat/bvt5-hyb-int8` `detect_bvt_checkpoint`-verified) standalone directory
with canonical `bvt_manifest.json`, patched `config.json`, and **unit-RMS FP16 `row_scales`** (ZERO FP16 subnormals!).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, "/data/bvt4_ds41_245bpw/scripts")
sys.path.insert(0, "/data/bvt5_research")
sys.path.insert(0, "/data/kimi31_rooftop/hyperflare-inference-stock")
sys.path.insert(0, "/data/bvt5_research/flare_stack_bvt5/flashinfer")
sys.path.insert(0, "/data/bvt5_research/flare_stack_bvt5/flashinfer/flashinfer/experimental")
sys.path.insert(0, "/data/bvt5_research/flare_stack_bvt5/flare-recipes")
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from bvt5_codec import (
    CANON_INT8_LUT_RMS,
    CANON_INT8_LUT_SHA256,
)
from pack_bvt4_qad_checkpoint import (
    DEFAULT_PRE_CARRIER,
    DEFAULT_SNAP_1214,
    SHARD_TENSOR_KEYS,
    ensure_clean_pre_carrier,
)


def write_flare_bvt5_sidecars(
    ptq_sidecar_dir: Path,
    out_sidecar_dir: Path,
    *,
    s0_dir: Path | None = None,
    s1_dir: Path | None = None,
    ep_world: int = 16,
    qad_stage: str = "qad_v2_continuous_opd",
) -> list[dict]:
    """Write FLARE-ready BVT v5 PURE (`HYB-INT8`) sidecars preserving unit-RMS FP16 `row_scales`!"""
    out_sidecar_dir.mkdir(parents=True, exist_ok=True)
    is_qad = (s0_dir is not None and s1_dir is not None)
    exp_dir_0 = (s0_dir / "trellismx_experts") if s0_dir is not None else None
    exp_dir_1 = (s1_dir / "trellismx_experts") if s1_dir is not None else None

    t0 = time.perf_counter()
    tot_bytes = 0
    shards_manifest: list[dict] = []
    lut_meta = {
        "name": "P1_INT8_8K_D2",
        "alphabet": "int8",
        "tensor_name": "pair8k_lut_u16",
        "dtype": "u7x2_int8",
        "lut_entries": 4096,
        "num_luts": 1,
        "sign_xor_mode": "hash_msb_d2",
        "rms": round(float(CANON_INT8_LUT_RMS), 8),
        "sha256": CANON_INT8_LUT_SHA256,
    }
    lut_json = json.dumps(lut_meta, sort_keys=True)

    for layer in range(40):
        w1_rs_qad = [[], []]
        w2_rs_qad = [[], []]
        if is_qad:
            assert exp_dir_0 is not None and exp_dir_1 is not None
            for r_ep in range(ep_world):
                p = (exp_dir_0 if layer < 20 else exp_dir_1) / f"layer-{layer:03d}-rank-{r_ep:02d}.pt"
                rec = torch.load(p, map_location="cpu", weights_only=False)
                pk = rec["bvt32_packed"]
                for tp_r in (0, 1):
                    w1_rs_qad[tp_r].append(pk[f"w1_rs_r{tp_r}"].to(torch.float16))
                    w2_rs_qad[tp_r].append(pk[f"w2_rs_r{tp_r}"].to(torch.float16))

        for tp_r in (0, 1):
            src_p = ptq_sidecar_dir / f"layer-{layer:03d}-rank-{tp_r}.safetensors"
            with safe_open(str(src_p), framework="pt", device="cpu") as fh:
                meta = dict(fh.metadata() or {})
                assert meta.get("codec_token") == "HYB-INT8"
                assert meta.get("alphabet") == "int8"
                assert meta.get("tile_layout") == "hyb_n32k64"
                assert meta.get("sign_xor_mode") == "hash_msb_d2"
                assert meta.get("lut_plane1_sha256") == CANON_INT8_LUT_SHA256
                tensors = {k: fh.get_tensor(k) for k in fh.keys()}

            if is_qad:
                flare_w1_rs = torch.cat(w1_rs_qad[tp_r], dim=0).to(torch.float16).contiguous()
                flare_w2_rs = torch.cat(w2_rs_qad[tp_r], dim=0).to(torch.float16).contiguous()
            else:
                flare_w1_rs = tensors["w1_row_scales"].to(torch.float16).contiguous()
                flare_w2_rs = tensors["w2_row_scales"].to(torch.float16).contiguous()

            assert flare_w1_rs.shape == tensors["w1_row_scales"].shape
            assert flare_w2_rs.shape == tensors["w2_row_scales"].shape
            assert torch.isfinite(flare_w1_rs.float()).all() and (flare_w1_rs.float() > 0).all()
            assert torch.isfinite(flare_w2_rs.float()).all() and (flare_w2_rs.float() > 0).all()
            # Carbon Trap #1 guard: confirm ZERO FP16 subnormals!
            assert float(flare_w1_rs.float().min().item()) > 1e-4, f"L{layer} W1 subnormal risk!"
            assert float(flare_w2_rs.float().min().item()) > 1e-4, f"L{layer} W2 subnormal risk!"

            tensors["w1_row_scales"] = flare_w1_rs
            tensors["w2_row_scales"] = flare_w2_rs
            meta["codec_contract"] = "bvt_pair_int8_v1"
            meta["codec_token"] = "HYB-INT8"
            meta["alphabet"] = "int8"
            meta["activation_quant"] = "per_token_int8"
            meta["row_scale_domain"] = "unit_rms_fp16"
            meta["activation"] = "silu"
            meta["gated"] = "1"
            meta["clamp_scale"] = "10.0"
            meta["w2_output_h512_fused"] = "0"
            meta["lut_plane1_rms"] = f"{CANON_INT8_LUT_RMS:.8f}"
            meta["lut"] = lut_json
            meta["qad_stage"] = qad_stage

            fname = f"layer-{layer:03d}-rank-{tp_r}.safetensors"
            dst_p = out_sidecar_dir / fname
            tmp_p = dst_p.with_suffix(".safetensors.tmp")
            save_file(tensors, str(tmp_p), metadata=meta)
            os.replace(tmp_p, dst_p)
            os.chmod(dst_p, 0o644)
            tot_bytes += dst_p.stat().st_size

            res_bytes = sum(
                tensors[k].numel() * tensors[k].element_size()
                for k in SHARD_TENSOR_KEYS
                if k != "pair8k_lut_u16"
            )
            shards_manifest.append({
                "layer": int(layer),
                "rank": int(tp_r),
                "file": f"{out_sidecar_dir.name}/{fname}",
                "key_mapping": {k: k for k in SHARD_TENSOR_KEYS},
                "meta": {
                    "byte_ledger": {
                        "total_resident_bytes": int(res_bytes),
                        "lut_bytes": 8192,
                    },
                },
            })

    print(
        f"[PackBVT5] Wrote 40L x 2 FLARE-ready BVT v5 PURE (HYB-INT8, unit_rms_fp16) sidecars "
        f"({tot_bytes/(1024**3):.2f} GiB total, {tot_bytes/2/(1024**3):.2f} GiB/GPU) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return shards_manifest


def build_bvt5_manifest(alloc: dict, shards_manifest: list[dict], *, qad_stage: str, qad_step: int, model_name: str) -> dict:
    return {
        "schema": "bvt_hf_standalone_v1",
        "codec_contract": "bvt_pair_int8_v1",
        "format": "bvt_v5_n32k64",
        "codebook": "hyb_int8",
        "codec_token": "HYB-INT8",
        "alphabet": "int8",
        "activation_quant": "per_token_int8",
        "row_scale_domain": "unit_rms_fp16",
        "tp_degree": 2,
        "layers": list(range(40)),
        "ranks": [0, 1],
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_name": model_name,
        "base_model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "qad_stage": qad_stage,
        "qad_step": int(qad_step),
        "calibration_dataset": "EidoCal-PTQ v1.1.1+ (44214fd6f54c, BOS-clean mix_E 55/20/25, 1,046,313 real tokens)",
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2",
        "D": 64,
        "blk_K": 32,
        "rate_ids": list(alloc["rate_ids"]),
        "rate_k_step": list(alloc["rate_k_step"]),
        "rate_s_bits": list(alloc["rate_s_bits"]),
        "schedule_name": "FLAGSHIP_PTQ" if alloc.get("schedule") == "flagship" else "FAST_PTQ",
        "lut_plane1_sha256": CANON_INT8_LUT_SHA256,
        "lut_plane1_rms": f"{CANON_INT8_LUT_RMS:.8f}",
        "codebook_lut_sha256": CANON_INT8_LUT_SHA256,
        "lut": {
            "name": "P1_INT8_8K_D2",
            "alphabet": "int8",
            "tensor_name": "pair8k_lut_u16",
            "dtype": "u7x2_int8",
            "lut_entries": 4096,
            "num_luts": 1,
            "smem_bytes": 8192,
            "sign_xor_mode": "hash_msb_d2",
            "rms": round(float(CANON_INT8_LUT_RMS), 8),
            "sha256": CANON_INT8_LUT_SHA256,
        },
        "apply_h128_in": True,
        "apply_h128_mid": True,
        "w2_output_h512_fused": False,
        "gated": True,
        "activation": "silu",
        "clamp_scale": 10.0,
        "swiglu_perm": "within_tp2_rr9",
        "h_per_row_w1": True,
        "num_experts": 384,
        "hidden_in": 5120,
        "intermediate": 1152,
        "global_intermediate": 2304,
        "target_bpw": float(alloc["target_bpw"]),
        "effective_bpw": float(alloc["effective_bpw"]),
        "code_bpw": float(alloc["code_bpw"]),
        "total_routed_bytes": int(alloc["total_routed_bytes"]),
        "moe_gib_per_gpu": float(alloc["moe_gib_per_gpu"]),
        "w1_hist": dict(alloc["w1_hist"]),
        "w2_hist": dict(alloc["w2_hist"]),
        "layer_bpw": list(alloc["layer_bpw"]),
        "shards": shards_manifest,
    }


def write_patched_config_json(src_cfg_path: Path, dst_cfg_path: Path) -> None:
    cfg = json.loads(src_cfg_path.read_text(encoding="utf-8"))
    cfg["quantization_config"] = {
        "quant_method": "bvt",
        "codec_contract": "bvt_pair_int8_v1",
        "format": "bvt_v5_n32k64",
        "codebook": "hyb_int8",
        "alphabet": "int8",
        "tp_degree": 2,
        "bvt_manifest": "bvt_manifest.json",
        "codebook_lut_sha256": CANON_INT8_LUT_SHA256,
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
    }
    dst_cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("ptq", "qad"), required=True)
    ap.add_argument("--pre-carrier", type=Path, default=DEFAULT_PRE_CARRIER)
    ap.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAP_1214)
    ap.add_argument("--ptq-sidecar-dir", type=Path, required=True)
    ap.add_argument("--alloc-json", type=Path, required=True)
    ap.add_argument("--model-name", type=str, default="")
    ap.add_argument("--stage0-ckpt", type=Path, default=None)
    ap.add_argument("--stage1-ckpt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ep-world", type=int, default=16)
    ap.add_argument("--copy-files", action="store_true")
    args = ap.parse_args()

    ensure_clean_pre_carrier(args.pre_carrier, args.snapshot_dir)
    alloc = json.loads(args.alloc_json.read_text())
    bpw_tag = f"{float(alloc['target_bpw']):.2f}bpw"
    model_name = args.model_name or (
        f"DeepSeek-V4.1-Flash-1214-BVT5-HYB-INT8-{bpw_tag}" + ("-QADv2" if args.mode == "qad" else "")
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sc_out = out_dir / "trellismx_bvt5_hyb_int8_n32k64_tp2"

    def _link_or_copy(src: Path, dst: Path) -> None:
        if dst.is_symlink() or dst.exists():
            dst.unlink() if dst.is_symlink() or dst.is_file() else shutil.rmtree(dst)
        if args.copy_files:
            shutil.copytree(src, dst) if src.is_dir() else shutil.copy2(src, dst)
        else:
            os.symlink(src.resolve(), dst)

    if args.mode == "ptq":
        for item in args.pre_carrier.iterdir():
            if item.name in ("config.json", "bvt_manifest.json") or item.name.startswith("trellismx_"):
                continue
            _link_or_copy(item, out_dir / item.name)
        write_patched_config_json(args.pre_carrier / "config.json", out_dir / "config.json")
        shards_m = write_flare_bvt5_sidecars(args.ptq_sidecar_dir, sc_out, qad_stage="ptq_step0")
        man = build_bvt5_manifest(alloc, shards_m, qad_stage="ptq_step0", qad_step=0, model_name=model_name)
        (out_dir / "bvt_manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    else:
        assert args.stage0_ckpt is not None and args.stage1_ckpt is not None
        shards_m = write_flare_bvt5_sidecars(
            args.ptq_sidecar_dir, sc_out, s0_dir=args.stage0_ckpt, s1_dir=args.stage1_ckpt, ep_world=args.ep_world,
        )
        m0 = json.loads((args.stage0_ckpt / "meta_stage0.json").read_text())
        m1 = json.loads((args.stage1_ckpt / "meta_stage1.json").read_text())
        assert int(m0["step"]) == int(m1["step"])
        step = int(m0["step"])

        merged: dict[str, torch.Tensor] = {}
        for p in (
            args.stage0_ckpt / "stage0_carriers_and_norms.safetensors",
            args.stage1_ckpt / "stage1_carriers_and_norms.safetensors",
        ):
            with safe_open(str(p), framework="pt", device="cpu") as f:
                for k in f.keys():
                    assert k not in merged
                    t = f.get_tensor(k)
                    if t.is_floating_point():
                        assert torch.isfinite(t.float()).all()
                    if k.endswith(".scale") and t.dtype == torch.uint8:
                        t = t.view(torch.float8_e8m0fnu)
                    merged[k] = t.contiguous()

        idx_pre = json.loads((args.pre_carrier / "model.safetensors.index.json").read_text())
        wm_pre: dict[str, str] = idx_pre["weight_map"]
        assert not (set(merged.keys()) - set(wm_pre.keys()))

        for item in args.pre_carrier.iterdir():
            if item.name in ("config.json", "model.safetensors.index.json", "model-qad-merged.safetensors", "bvt_manifest.json") or item.name.startswith("trellismx_"):
                continue
            _link_or_copy(item, out_dir / item.name)
        write_patched_config_json(args.pre_carrier / "config.json", out_dir / "config.json")

        merged_shard = out_dir / "model-qad-merged.safetensors"
        tmp_shard = merged_shard.with_suffix(".safetensors.tmp")
        save_file(merged, str(tmp_shard), metadata={"qad_step": str(step), "format": "bvt5-hyb-int8-n32k64-qadv2"})
        os.replace(tmp_shard, merged_shard)
        os.chmod(merged_shard, 0o644)

        new_wm = dict(wm_pre)
        for k in merged.keys():
            new_wm[k] = "model-qad-merged.safetensors"
        new_idx = dict(idx_pre)
        new_idx["weight_map"] = new_wm
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(new_idx, indent=2) + "\n")

        man = build_bvt5_manifest(alloc, shards_m, qad_stage="qad_v2_continuous_opd", qad_step=step, model_name=model_name)
        (out_dir / "bvt_manifest.json").write_text(json.dumps(man, indent=2) + "\n")

    from hyperflare_recipes.components.bvt_moe import detect_bvt_checkpoint, estimate_bvt_rank_bytes
    src = detect_bvt_checkpoint(out_dir, expected_layers=tuple(range(40)), world_size=2)
    assert src is not None and src.lut_sha256 == CANON_INT8_LUT_SHA256
    est_gib = estimate_bvt_rank_bytes(src, rank=0) / (1024**3)
    print(f"[FLARE BVT5 detect_bvt_checkpoint PASS] {model_name} | contract={src.codec_contract} tp={src.tp_degree} lut_sha={src.lut_sha256[:12]}.. | resident/GPU={est_gib:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
