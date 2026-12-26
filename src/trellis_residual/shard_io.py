# SPDX-License-Identifier: Apache-2.0
"""Shared super-block byte packer and canonical BVT shard I/O (`src/trellis_residual/`)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from safetensors.numpy import save_file as st_save_file


def _pack_lane_words_to_sb_bytes_cuda(tile_words: torch.Tensor, B: int) -> np.ndarray:
    """GPU-accelerated bit-exact super-block byte packer (~250x faster than CPU NumPy)."""
    assert tile_words.ndim == 3 and tile_words.shape[2] == 4, f"Expected [N, K//32, 4], got {tuple(tile_words.shape)}"
    N, n_blk32, _ = tile_words.shape
    K = n_blk32 * 32
    assert N % 16 == 0 and K % 128 == 0, f"Expected N%16==0, K%128==0, got {(N, K)}"
    n_n16, n_k128 = N // 16, K // 128
    sb_b = 32 * int(B)

    # Keep unsigned 32-bit values in int64 to avoid signed right-shift sign extension
    w64 = tile_words.detach().to(torch.int64) & 0xFFFFFFFF
    arr = (
        w64.reshape(n_n16, 2, 8, n_k128, 4, 4)
        .permute(0, 3, 1, 2, 4, 5)
        .contiguous()
        .reshape(n_n16, n_k128, 2, 32, 4)
    )
    a = arr[:, :, 0, :, :]
    b = arr[:, :, 1, :, :]

    out = torch.empty((n_n16, n_k128, sb_b), device=tile_words.device, dtype=torch.uint8)

    def _u32_bytes(t64: torch.Tensor) -> torch.Tensor:
        return t64.to(torch.int32).contiguous().view(torch.uint8).reshape(n_n16, n_k128, -1)

    def _u16_bytes(t64: torch.Tensor) -> torch.Tensor:
        return t64.to(torch.int16).contiguous().view(torch.uint8).reshape(n_n16, n_k128, -1)

    if B == 12:
        out[:, :, 0:256] = _u32_bytes(torch.stack([a[..., 0], b[..., 0]], dim=-1))
        out[:, :, 256:384] = _u32_bytes((a[..., 1] & 0xFFFF) | ((b[..., 1] & 0xFFFF) << 16))
    elif B == 14:
        out[:, :, 0:256] = _u32_bytes(torch.stack([a[..., 0], b[..., 0]], dim=-1))
        out[:, :, 256:384] = _u32_bytes((a[..., 1] & 0xFFFF) | ((b[..., 1] & 0xFFFF) << 16))
        out[:, :, 384:448] = _u16_bytes(((a[..., 1] >> 16) & 0xFF) | (((b[..., 1] >> 16) & 0xFF) << 8))
    else:
        out[:, :, 0:512] = _u32_bytes(torch.stack([a[..., 0], a[..., 1], b[..., 0], b[..., 1]], dim=-1))
        if B == 16:
            pass
        elif B == 18:
            out[:, :, 512:576] = _u16_bytes((a[..., 2] & 0xFF) | ((b[..., 2] & 0xFF) << 8))
        elif B == 20:
            out[:, :, 512:640] = _u32_bytes((a[..., 2] & 0xFFFF) | ((b[..., 2] & 0xFFFF) << 16))
        elif B == 22:
            out[:, :, 512:640] = _u32_bytes((a[..., 2] & 0xFFFF) | ((b[..., 2] & 0xFFFF) << 16))
            out[:, :, 640:704] = _u16_bytes(((a[..., 2] >> 16) & 0xFF) | (((b[..., 2] >> 16) & 0xFF) << 8))
        elif B == 24:
            out[:, :, 512:768] = _u32_bytes(torch.stack([a[..., 2], b[..., 2]], dim=-1))
        elif B == 28:
            out[:, :, 512:768] = _u32_bytes(torch.stack([a[..., 2], b[..., 2]], dim=-1))
            out[:, :, 768:896] = _u32_bytes((a[..., 3] & 0xFFFF) | ((b[..., 3] & 0xFFFF) << 16))
        elif B == 32:
            out[:, :, 512:1024] = _u32_bytes(torch.stack([a[..., 2], a[..., 3], b[..., 2], b[..., 3]], dim=-1))
        else:
            raise ValueError(f"Unsupported BVT lane byte width B={B}")
    return np.ascontiguousarray(out.reshape(-1).cpu().numpy())


def pack_lane_words_to_sb_bytes(tile_words_u32: np.ndarray | torch.Tensor, B: int) -> np.ndarray:
    """Pack `[N, K//32, 4]` uint32 circular lane words into coalesced `(N16, K128)` super-block bytes.

    Shared bit-exact layout across `BVT v3.1`, `BVT v3.2`, and `BVT v3.3 PAIR8K` for all
    single-plane lane byte widths `B in {14, 16, 18, 20, 22, 24, 28, 32}` (`sb_bytes = 32 * B`).
    """
    if isinstance(tile_words_u32, torch.Tensor):
        if tile_words_u32.is_cuda:
            return _pack_lane_words_to_sb_bytes_cuda(tile_words_u32, int(B))
        w_u32 = tile_words_u32.detach().cpu().numpy().astype(np.uint32, copy=False)
    else:
        w_u32 = np.asarray(tile_words_u32, dtype=np.uint32)

    assert w_u32.ndim == 3 and w_u32.shape[2] == 4, f"Expected [N, K//32, 4], got {w_u32.shape}"
    N, n_blk32, _ = w_u32.shape
    K = n_blk32 * 32
    assert N % 16 == 0 and K % 128 == 0, f"Expected N%16==0, K%128==0, got {(N, K)}"
    n_n16, n_k128 = N // 16, K // 128
    sb_b = 32 * int(B)

    arr = np.ascontiguousarray(
        w_u32.reshape(n_n16, 2, 8, n_k128, 4, 4).transpose(0, 3, 1, 2, 4, 5)
    ).reshape(n_n16, n_k128, 2, 32, 4)
    a = arr[:, :, 0, :, :]
    b = arr[:, :, 1, :, :]

    out = np.zeros((n_n16, n_k128, sb_b), dtype=np.uint8)
    if B == 12:
        out[:, :, 0:256] = np.stack([a[..., 0], b[..., 0]], axis=-1).astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 256)
        m16 = (a[..., 1] & 0xFFFF) | ((b[..., 1] & 0xFFFF) << 16)
        out[:, :, 256:384] = m16.astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 128)
    elif B == 14:
        out[:, :, 0:256] = np.stack([a[..., 0], b[..., 0]], axis=-1).astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 256)
        m16 = (a[..., 1] & 0xFFFF) | ((b[..., 1] & 0xFFFF) << 16)
        out[:, :, 256:384] = m16.astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 128)
        h8 = ((a[..., 1] >> 16) & 0xFF) | (((b[..., 1] >> 16) & 0xFF) << 8)
        out[:, :, 384:448] = h8.astype(np.uint16).view(np.uint8).reshape(n_n16, n_k128, 64)
    else:
        out[:, :, 0:512] = np.stack([a[..., 0], a[..., 1], b[..., 0], b[..., 1]], axis=-1).astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 512)
        if B == 16:
            pass
        elif B == 18:
            e8 = (a[..., 2] & 0xFF) | ((b[..., 2] & 0xFF) << 8)
            out[:, :, 512:576] = e8.astype(np.uint16).view(np.uint8).reshape(n_n16, n_k128, 64)
        elif B == 20:
            e16 = (a[..., 2] & 0xFFFF) | ((b[..., 2] & 0xFFFF) << 16)
            out[:, :, 512:640] = e16.astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 128)
        elif B == 22:
            e16 = (a[..., 2] & 0xFFFF) | ((b[..., 2] & 0xFFFF) << 16)
            e8 = ((a[..., 2] >> 16) & 0xFF) | (((b[..., 2] >> 16) & 0xFF) << 8)
            out[:, :, 512:640] = e16.astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 128)
            out[:, :, 640:704] = e8.astype(np.uint16).view(np.uint8).reshape(n_n16, n_k128, 64)
        elif B == 24:
            out[:, :, 512:768] = np.stack([a[..., 2], b[..., 2]], axis=-1).astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 256)
        elif B == 28:
            out[:, :, 512:768] = np.stack([a[..., 2], b[..., 2]], axis=-1).astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 256)
            h16 = (a[..., 3] & 0xFFFF) | ((b[..., 3] & 0xFFFF) << 16)
            out[:, :, 768:896] = h16.astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 128)
        elif B == 32:
            out[:, :, 512:1024] = np.stack([a[..., 2], a[..., 3], b[..., 2], b[..., 3]], axis=-1).astype(np.uint32).view(np.uint8).reshape(n_n16, n_k128, 512)
        else:
            raise ValueError(f"Unsupported BVT lane byte width B={B}")
    return np.ascontiguousarray(out.reshape(-1))


def slice_stacked_w1_sb(
    codes_sb: np.ndarray,
    row_scales: np.ndarray,
    sb_bytes: int,
    gated: bool,
    inter_full: int,
    hidden_in: int,
    tp_size: int,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Slice stacked `[2*I_full, H]` (or `[I_full, H]`) super-blocks into `tp_size` rank slabs (bit-exact)."""
    n_k128 = hidden_in // 128
    i_local = inter_full // tp_size
    n16_local = i_local // 16
    if gated:
        sb = codes_sb.reshape(2 * (inter_full // 16), n_k128, sb_bytes)
        n16_full = inter_full // 16
        g_sb, u_sb = sb[:n16_full], sb[n16_full:]
        g_rs, u_rs = row_scales[:inter_full], row_scales[inter_full:]
        slabs_out, rs_out = [], []
        for r in range(tp_size):
            a0, a1 = r * n16_local, (r + 1) * n16_local
            r0, r1 = r * i_local, (r + 1) * i_local
            slabs_out.append(np.ascontiguousarray(np.concatenate([g_sb[a0:a1], u_sb[a0:a1]], axis=0).reshape(-1)))
            rs_out.append(np.ascontiguousarray(np.concatenate([g_rs[r0:r1], u_rs[r0:r1]], axis=0)))
        return slabs_out, rs_out
    sb = codes_sb.reshape(inter_full // 16, n_k128, sb_bytes)
    slabs_out, rs_out = [], []
    for r in range(tp_size):
        a0, a1 = r * n16_local, (r + 1) * n16_local
        r0, r1 = r * i_local, (r + 1) * i_local
        slabs_out.append(np.ascontiguousarray(sb[a0:a1].reshape(-1)))
        rs_out.append(np.ascontiguousarray(row_scales[r0:r1]))
    return slabs_out, rs_out


def save_bvt_shard(
    *,
    out_dir: Path,
    layer_idx: int,
    rank: int,
    codebook: str,
    codebook_status: str,
    codebook_contributors: str,
    w1_slabs: List[np.ndarray],
    w1_scales: np.ndarray,
    w1_rates: np.ndarray,
    w2_slabs: List[np.ndarray],
    w2_scales: np.ndarray,
    w2_rates: np.ndarray,
    hidden_in: int,
    inter_local: int,
    gated: bool,
    activation: str,
    clamp_scale: float,
    w2_output_h512_fused: bool = False,
    apply_h128_in: bool = True,
    apply_h128_mid: bool = True,
    pair8k_lut_u16: np.ndarray | None = None,
    extra_meta: Dict[str, Any] | None = None,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Save canonical `layer_XX_rY.{safetensors,json}` directly compatible with `pack_hf_bvt_checkpoint.py`."""
    E = len(w1_slabs)
    fc1_local = 2 * inter_local if gated else inter_local
    w1_offs = np.zeros((E,), dtype=np.int64)
    w2_offs = np.zeros((E,), dtype=np.int64)
    cur1, cur2 = 0, 0
    for e in range(E):
        w1_offs[e] = cur1
        cur1 += int(w1_slabs[e].nbytes)
        w2_offs[e] = cur2
        cur2 += int(w2_slabs[e].nbytes)

    w1_codes = np.ascontiguousarray(np.concatenate(w1_slabs, axis=0), dtype=np.uint8)
    w2_codes = np.ascontiguousarray(np.concatenate(w2_slabs, axis=0), dtype=np.uint8)
    w1_rates_u8 = np.ascontiguousarray(w1_rates, dtype=np.uint8)
    w2_rates_u8 = np.ascontiguousarray(w2_rates, dtype=np.uint8)
    w1_rs_f16 = np.ascontiguousarray(w1_scales, dtype=np.float16)
    w2_rs_f16 = np.ascontiguousarray(w2_scales, dtype=np.float16)

    tensors = {
        "w1_codes": w1_codes,
        "w1_expert_offsets": w1_offs,
        "w1_expert_rates": w1_rates_u8,
        "w1_row_scales": w1_rs_f16,
        "w2_codes": w2_codes,
        "w2_expert_offsets": w2_offs,
        "w2_expert_rates": w2_rates_u8,
        "w2_row_scales": w2_rs_f16,
    }
    lut_bytes = 0
    lut_sha256: str | None = None
    lut_meta: Dict[str, Any] | None = None
    if codebook == "e4m3_pair8k":
        from .bvt_v33_pair8k import PAIR8K_U16, validate_codebook_lut_u16

        lut_arr = validate_codebook_lut_u16(PAIR8K_U16 if pair8k_lut_u16 is None else pair8k_lut_u16)
        tensors["codebook_lut_u16"] = lut_arr
        lut_bytes = int(lut_arr.nbytes)
        lut_sha256 = hashlib.sha256(lut_arr.tobytes()).hexdigest()
        lut_meta = {
            "tensor_name": "codebook_lut_u16",
            "lut_entries": int(lut_arr.shape[-1]),
            "num_luts": 1 if lut_arr.ndim == 1 else int(lut_arr.shape[0]),
            "sign_xor_mode": "pair_msb",
            "sha256": lut_sha256,
        }

    st_path = out_dir / f"layer_{layer_idx:02d}_r{rank}.safetensors"
    meta_path = out_dir / f"layer_{layer_idx:02d}_r{rank}.json"
    st_save_file(tensors, str(st_path))

    tensor_sha256 = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in tensors.items()}
    total_weights = E * (fc1_local * hidden_in + hidden_in * inter_local)
    payload_bytes = int(w1_codes.nbytes + w2_codes.nbytes)
    row_scale_bytes = int(w1_rs_f16.nbytes + w2_rs_f16.nbytes)
    meta_bytes = int(w1_offs.nbytes + w2_offs.nbytes + w1_rates_u8.nbytes + w2_rates_u8.nbytes)
    total_resident = payload_bytes + row_scale_bytes + meta_bytes
    fmt = "bvt_v33_pair8k" if codebook == "e4m3_pair8k" else "bvt_v32"
    ledger = {
        "format": fmt,
        "codebook": codebook,
        "num_experts": E,
        "hidden_in": hidden_in,
        "fc1_out": fc1_local,
        "intermediate": inter_local,
        "total_weights": int(total_weights),
        "payload_bytes": payload_bytes,
        "align_pad_bytes": 0,
        "row_scale_bytes": row_scale_bytes,
        "lut_bytes": lut_bytes,
        "total_resident_bytes": total_resident,
        "code_bpw": round(8.0 * payload_bytes / total_weights, 6),
        "effective_bpw": round(8.0 * total_resident / total_weights, 6),
    }

    meta_payload = {
        **({"codec_contract": "bvt_pair_e4m3_v1"} if codebook == "e4m3_pair8k" else {}),
        "format": fmt,
        "version": "3.3" if codebook == "e4m3_pair8k" else "3.2",
        "codebook": codebook,
        "codebook_status": codebook_status,
        "codebook_contributors": codebook_contributors,
        "layer": int(layer_idx),
        "rank": int(rank),
        "num_experts": E,
        "hidden_in": hidden_in,
        "fc1_out": fc1_local,
        "intermediate": inter_local,
        "activation": activation,
        "clamp_scale": float(clamp_scale),
        "apply_h128_in": bool(apply_h128_in),
        "apply_h128_mid": bool(apply_h128_mid),
        "w2_output_h512_fused": bool(w2_output_h512_fused),
        "enable_delta2": False,
        "sfb": 127,
        **({"lut": lut_meta, "pair8k_lut_sha256": lut_sha256} if lut_meta is not None and lut_sha256 is not None else {}),
        "byte_ledger": ledger,
        "tensor_sha256": tensor_sha256,
        **(extra_meta or {}),
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
    return st_path, meta_path, ledger
