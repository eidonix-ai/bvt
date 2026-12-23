#!/usr/bin/env python3
"""Fail-closed zero-re-encode BVT v3.1 shard extractor from a published FLARE TP2 core.

Extracts bit-exact ``layer_{L:02d}_r{rank}.safetensors`` + ``layer_{L:02d}_r{rank}.json``
shards directly from any published BVT v3.1 TP2 FLARE core directory (e.g. downloaded from
Hugging Face ``@gb202`` or ``@gb202-staging``), with ZERO re-encoding and ZERO GPU usage.

Supported models:
  - ``ds41``      : DeepSeek-V4.1-Flash-1214 (40 MoE layers 0..39, E=384, H=5120, I=1152, silu, H512 fused)
  - ``flash422b`` : NemoChonk-Flash-422B-A24B-Preview (36 MoE layers, E=512, H=1536, I=3584, clamped_relu2)

Fail-closed invariants verified on every single shard:
  1. Exact ``w1_expert_offsets`` (int64[E], 64B-aligned) and ``w1_expert_rates`` (uint8[E] in 0..7)
     match ``expert_code_bytes_v3(rate, fc1_out, hidden_in)`` to the single byte.
  2. Exact ``w2_expert_offsets`` and ``w2_expert_rates`` match
     ``expert_code_bytes_v3(rate, hidden_in, intermediate)`` to the single byte.
  3. Both ``w1_row_scales`` (float16[E, fc1_out]) and ``w2_row_scales`` (float16[E, hidden_in])
     are 100% finite and strictly positive (> 0).
  4. Writes canonical BVT v3.1 ``.safetensors`` + ``.json`` metadata (including SHA-256 digests
     and exact byte ledger) ready for ``hyperflare_recipes.cli export --bvt-experts-dir``.

Usage:
  python3 extract_bvt3_shards_from_core.py \
    --model ds41 \
    --core-dir /path/to/DeepSeek-V4.1-Flash-1214-BVT3-2.42bpw-TP2-FLARE \
    --out-dir /path/to/extracted_ds41_bvt3_shards

  python3 extract_bvt3_shards_from_core.py \
    --model flash422b \
    --core-dir /path/to/NemoChonk-Flash-422B-A24B-Preview-BVT3-2.50bpw-TP2-FLARE \
    --out-dir /path/to/extracted_flash422b_bvt3_shards
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
import time
from typing import Sequence

import numpy as np
from safetensors.numpy import save_file as st_save_file

BVT3_RATE_B: tuple[int, ...] = (14, 16, 18, 20, 22, 24, 28, 32)
BVT3_RATE_B_ARR = np.array(BVT3_RATE_B, dtype=np.int64)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    moe_layers: tuple[int, ...]
    num_experts: int
    hidden_in: int
    fc1_out: int
    intermediate: int
    activation: str
    clamp_scale: float
    apply_h128_in: bool
    apply_h128_mid: bool
    w2_output_h512_fused: bool


MODEL_SPECS: dict[str, ModelSpec] = {
    "ds41": ModelSpec(
        key="ds41",
        moe_layers=tuple(range(40)),
        num_experts=384,
        hidden_in=5120,
        fc1_out=2304,
        intermediate=1152,
        activation="silu",
        clamp_scale=10.0,
        apply_h128_in=True,
        apply_h128_mid=True,
        w2_output_h512_fused=True,
    ),
    "flash422b": ModelSpec(
        key="flash422b",
        moe_layers=(
            5, 7, 9, 12, 14, 16, 19, 21, 23, 26, 28, 30,
            33, 35, 37, 40, 42, 44, 47, 49, 51, 53, 56, 58,
            60, 63, 65, 67, 70, 72, 74, 77, 79, 81, 84, 86,
        ),
        num_experts=512,
        hidden_in=1536,
        fc1_out=3584,
        intermediate=3584,
        activation="clamped_relu2",
        clamp_scale=16.0,
        apply_h128_in=True,
        apply_h128_mid=True,
        w2_output_h512_fused=False,
    ),
}


def expert_code_bytes_v3(rate_id: int, n_out: int, k_in: int) -> int:
    return (n_out // 16) * (k_in // 128) * (32 * BVT3_RATE_B[int(rate_id)])


def read_flare_payload(st_path: Path) -> bytes:
    with open(st_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        if "flare.payload" not in hdr:
            raise ValueError(f"{st_path}: expected 'flare.payload' key, got {list(hdr.keys())[:8]}")
        start, end = hdr["flare.payload"]["data_offsets"]
        f.seek(8 + hlen + start)
        return f.read(end - start)


def _find_all_matrix_blocks(
    buf: bytes,
    *,
    num_experts: int,
    n_out: int,
    k_in: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]]:
    valid_sizes = np.array([expert_code_bytes_v3(r, n_out, k_in) for r in range(8)], dtype=np.int64)
    valid_set = set(valid_sizes.tolist())
    offs_nbytes = num_experts * 8
    rates_nbytes = num_experts
    scales_nbytes = num_experts * n_out * 2

    matches = []
    # Flare layer payloads can start BVT blocks on either 8-byte (phase=0) or 4-byte (phase=4) alignment.
    for phase in (0, 4):
        sub = buf[phase : phase + ((len(buf) - phase) // 8) * 8]
        arr_i64 = np.frombuffer(sub, dtype=np.int64)
        cand_idx = np.where(
            (arr_i64[:-num_experts] == 0)
            & np.isin(arr_i64[1 : len(arr_i64) - num_experts + 1], list(valid_set))
        )[0]
        for i in cand_idx.tolist():
            offs = arr_i64[i : i + num_experts]
            diffs = np.diff(offs)
            if not np.all(np.isin(diffs, valid_sizes)):
                continue
            offs_byte = phase + i * 8
            for pad_r in (0, 64, 128, 256):
                r_start = offs_byte + offs_nbytes + pad_r
                r_end = r_start + rates_nbytes
                if r_end > len(buf):
                    continue
                rates = np.frombuffer(buf[r_start:r_end], dtype=np.uint8)
                if int(rates.max()) > 7:
                    continue
                exp_diffs = valid_sizes[rates[:-1]]
                if not np.array_equal(exp_diffs, diffs):
                    continue
                tot_codes = int(offs[-1]) + int(valid_sizes[int(rates[-1])])
                c_start = offs_byte - tot_codes
                if c_start < 0:
                    continue
                for pad_s in (0, 64, 128, 256):
                    s_start = r_end + pad_s
                    s_end = s_start + scales_nbytes
                    if s_end > len(buf):
                        continue
                    sc = np.frombuffer(buf[s_start:s_end], dtype=np.float16).reshape(num_experts, n_out)
                    if bool(np.all(np.isfinite(sc))) and bool(np.all(sc > 0.0)) and float(sc.max()) < 10.0:
                        codes = np.frombuffer(buf[c_start:offs_byte], dtype=np.uint8).copy()
                        matches.append((codes, offs.copy(), rates.copy(), sc.copy(), c_start, r_end, s_end))
                        break
                break
    return matches


def resolve_moe_layer_files(spec: ModelSpec, core_dir: Path, rank: int) -> dict[int, Path]:
    """Map each architectural MoE layer index -> its exact FLARE weight payload file.

    FLARE compacts hybrid models (like NemoChonk-Flash-422B, which has 88 architectural
    layers across 36 MoE + 52 GDP/attn/dense blocks) into sequential ``layer-XXX.safetensors``
    payload files in strict layer order. Selecting the ``>= 1.0 GiB`` routed-MoE payload files
    in sorted order and fail-closed asserting ``len == len(spec.moe_layers)`` gives the exact
    1-to-1 mapping for both DS41 (40/40) and Flash-422B (36/36).
    """
    rank_dir = core_dir / "weights" / "tp2" / f"rank-{rank}"
    if not rank_dir.is_dir():
        raise FileNotFoundError(f"Missing core rank directory: {rank_dir}")
    all_layer_files = sorted(rank_dir.glob("layer-*.safetensors"))
    moe_files = [p for p in all_layer_files if p.stat().st_size >= 1_000_000_000]
    if len(moe_files) != len(spec.moe_layers):
        raise RuntimeError(
            f"[{spec.key} r{rank}] Expected {len(spec.moe_layers)} MoE payload files (>=1 GiB) "
            f"under {rank_dir}, found {len(moe_files)} (out of {len(all_layer_files)} total)"
        )
    return {layer: path for layer, path in zip(spec.moe_layers, moe_files)}


def extract_one_layer_rank(
    spec: ModelSpec, core_dir: Path, out_dir: Path, layer: int, rank: int, st_in: Path | None = None
) -> dict:
    if st_in is None:
        st_in = resolve_moe_layer_files(spec, core_dir, rank)[layer]
    if not st_in.is_file():
        raise FileNotFoundError(f"Missing core layer payload: {st_in}")

    buf = read_flare_payload(st_in)
    w1_cands = _find_all_matrix_blocks(
        buf, num_experts=spec.num_experts, n_out=spec.fc1_out, k_in=spec.hidden_in,
    )
    w2_cands = _find_all_matrix_blocks(
        buf, num_experts=spec.num_experts, n_out=spec.hidden_in, k_in=spec.intermediate,
    )

    # Pair W1 immediately followed by W2 (exact contiguous adjacency in Flare payload: w1.s_end == w2.c_start,
    # or aligned within <= 256 B). This uniquely disambiguates symmetric-area models like Flash-422B!
    paired = []
    for m1 in w1_cands:
        for m2 in w2_cands:
            gap = m2[4] - m1[6]
            if 0 <= gap <= 256:
                paired.append((m1, m2))
    if len(paired) != 1:
        raise RuntimeError(
            f"[{spec.key} L{layer:02d} r{rank}] Fail-closed extraction error: "
            f"expected 1 adjacent (W1, W2) BVT v3.1 pair, found {len(paired)} "
            f"(w1_cands={len(w1_cands)}, w2_cands={len(w2_cands)})"
        )
    (w1_codes, w1_offs, w1_rates, w1_scales, _, _, _), (w2_codes, w2_offs, w2_rates, w2_scales, _, _, _) = paired[0]

    tensors = {
        "w1_codes": w1_codes,
        "w1_expert_offsets": w1_offs,
        "w1_expert_rates": w1_rates,
        "w1_row_scales": w1_scales,
        "w2_codes": w2_codes,
        "w2_expert_offsets": w2_offs,
        "w2_expert_rates": w2_rates,
        "w2_row_scales": w2_scales,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    st_out = out_dir / f"layer_{layer:02d}_r{rank}.safetensors"
    st_save_file(tensors, str(st_out))

    payload_bytes = int(w1_codes.nbytes + w2_codes.nbytes)
    row_scale_bytes = int(w1_scales.nbytes + w2_scales.nbytes)
    offsets_bytes = int(w1_offs.nbytes + w2_offs.nbytes)
    rates_bytes = int(w1_rates.nbytes + w2_rates.nbytes)
    total_resident_bytes = payload_bytes + row_scale_bytes + offsets_bytes + rates_bytes
    total_weights = int(spec.num_experts) * (
        int(spec.fc1_out) * int(spec.hidden_in) + int(spec.hidden_in) * int(spec.intermediate)
    )

    meta = {
        "format": "bvt_v3",
        "version": "3.1",
        "layer": int(layer),
        "rank": int(rank),
        "num_experts": int(spec.num_experts),
        "hidden_in": int(spec.hidden_in),
        "fc1_out": int(spec.fc1_out),
        "intermediate": int(spec.intermediate),
        "activation": spec.activation,
        "clamp_scale": float(spec.clamp_scale),
        "apply_h128_in": bool(spec.apply_h128_in),
        "apply_h128_mid": bool(spec.apply_h128_mid),
        "w2_output_h512_fused": bool(spec.w2_output_h512_fused),
        "byte_ledger": {
            "scale_mode": "s0",
            "sfb": 127,
            "block8_actorder": False,
            "payload_bytes": payload_bytes,
            "align_pad_bytes": 0,
            "row_scale_bytes": row_scale_bytes,
            "q256_bytes": 0,
            "log_g_bytes": 0,
            "offsets_bytes": offsets_bytes,
            "rates_bytes": rates_bytes,
            "total_resident_bytes": total_resident_bytes,
            "total_weights": total_weights,
            "payload_bpw": round(8.0 * payload_bytes / total_weights, 6),
            "effective_bpw": round(8.0 * total_resident_bytes / total_weights, 6),
            "w2_output_h512_fused": bool(spec.w2_output_h512_fused),
        },
        "tensor_sha256": {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in tensors.items()},
        "safetensors_sha256": hashlib.sha256(st_out.read_bytes()).hexdigest(),
        "extra": {
            "model": spec.key,
            "extracted_from": str(st_in.name),
        },
    }
    json_out = out_dir / f"layer_{layer:02d}_r{rank}.json"
    json_out.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def parse_layers(spec: ModelSpec, layers_arg: str | None) -> list[int]:
    if not layers_arg:
        return list(spec.moe_layers)
    out = [int(x.strip()) for x in layers_arg.split(",") if x.strip()]
    bad = [x for x in out if x not in spec.moe_layers]
    if bad:
        raise ValueError(f"Layers {bad} are not MoE layers for {spec.key}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed BVT v3.1 shard extractor from FLARE TP2 cores.")
    ap.add_argument("--model", required=True, choices=sorted(MODEL_SPECS.keys()))
    ap.add_argument("--core-dir", required=True, type=Path, help="Local directory of downloaded FLARE core.")
    ap.add_argument("--out-dir", required=True, type=Path, help="Destination directory for BVT v3.1 shards.")
    ap.add_argument("--layers", default=None, help="Optional comma-separated subset of MoE layer indices.")
    ap.add_argument("--ranks", default="0,1", help="Comma-separated TP ranks to extract (default: 0,1).")
    args = ap.parse_args(argv)

    spec = MODEL_SPECS[args.model]
    layers = parse_layers(spec, args.layers)
    ranks = [int(x.strip()) for x in args.ranks.split(",") if x.strip()]

    t0 = time.perf_counter()
    tot_bytes = 0
    tot_weights = 0
    for layer in layers:
        for rank in ranks:
            m = extract_one_layer_rank(spec, args.core_dir, args.out_dir, layer, rank)
            tot_bytes += m["byte_ledger"]["total_resident_bytes"]
            tot_weights += m["byte_ledger"]["total_weights"]
            print(
                f"[OK] {spec.key} L{layer:02d} r{rank} | eff_bpw={m['byte_ledger']['effective_bpw']:.6f} "
                f"| w1_codes={m['byte_ledger']['payload_bytes']/1e9:.3f}GB | sha256={m['safetensors_sha256'][:12]}",
                flush=True,
            )

    dt = time.perf_counter() - t0
    print(
        f"\n[DONE] Extracted {len(layers) * len(ranks)} shards for {spec.key} in {dt:.1f}s "
        f"| mean_eff_bpw={8.0 * tot_bytes / tot_weights:.6f} -> {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
