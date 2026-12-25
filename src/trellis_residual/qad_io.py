# SPDX-License-Identifier: Apache-2.0
"""Stage-2 QAD I/O Helpers: Load & Export Standalone BVT Safetensors (`e4m3_pair8k` & `e2m1`).

Bridges Stage-1 standalone Hugging Face BVT safetensors checkpoints directly into
PyTorch / STE-QAD training loops and exports either:
  1. Direct discrete STE-QAD trellis codes (`export_bvt_layer_codes`, zero re-quantization!), or
  2. Curvature-aware re-encoded continuous weights (`export_bvt_layer_from_qad`, accepting
     optional per-expert `H_in` and `H_mid` Hessians and preserving `w2_output_h512_fused`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from safetensors import safe_open

from .bvt_v32 import (
    BVT32_RATE_SPECS,
    K32_PERM,
    encode_bvt32_matrix,
    fuse_w2_h512_left,
    fwht128_torch,
    prepare_bvt32_hpack_chol,
)
from .bvt_v32_cuda import load_bvt32_lib, pack_bvt32_from_enc
from .bvt_v33_pair8k import (
    encode_bvt33_pair8k_matrix,
    pair8k_sb_bytes,
    prepare_pair8k_hpack_chol,
    unpack_pair8k_sb_to_k32_np,
)
from .bvt_v33_pair8k_cuda import unpack_pair8k_sb_cuda
from .shard_io import save_bvt_shard, slice_stacked_w1_sb

_INV_K32_PERM = np.argsort(K32_PERM).astype(np.int64)


def _unpermute_k32_to_h128(q_k32: torch.Tensor) -> torch.Tensor:
    N, K = int(q_k32.shape[0]), int(q_k32.shape[1])
    inv = torch.from_numpy(_INV_K32_PERM).to(device=q_k32.device)
    return q_k32.reshape(N, K // 32, 32).index_select(-1, inv).reshape(N, K)


def _unpack_one_matrix(
    *,
    codes: np.ndarray,
    rate_id: int,
    row_scales: np.ndarray,
    N: int,
    K: int,
    codebook: str,
    device: torch.device,
    apply_h128: bool = True,
    fuse_w2_h512: bool = False,
) -> torch.Tensor:
    """Unpack one expert matrix (`[N, K]`) from BVT super-blocks back into true model-space FP32."""
    if codebook == "e4m3_pair8k":
        if device.type == "cuda":
            q_k32 = unpack_pair8k_sb_cuda(
                torch.from_numpy(codes).to(device),
                int(rate_id),
                N,
                K,
                row_scale_fp16=torch.from_numpy(row_scales).to(device),
            )
        else:
            q_k32 = torch.from_numpy(
                unpack_pair8k_sb_to_k32_np(codes, int(rate_id), N, K, row_scale_fp16=row_scales)
            ).to(device)
    else:
        lib = load_bvt32_lib()
        c_np = np.ascontiguousarray(codes, dtype=np.uint8)
        rs_np = np.ascontiguousarray(row_scales, dtype=np.float16)
        out = np.empty((N, K), dtype=np.float32)
        lib.bvt_v32_decode_host(
            c_np.ctypes.data,
            0,
            int(rate_id),
            rs_np.view(np.uint16).ctypes.data,
            out.ctypes.data,
            int(N),
            int(K),
        )
        q_k32 = torch.from_numpy(out).to(device)

    w_rot = _unpermute_k32_to_h128(q_k32)
    w_work = fwht128_torch(w_rot) if apply_h128 else w_rot
    # H512 is involutive (H512 @ H512 = I), so left-multiplying recovers true model-space W2!
    return fuse_w2_h512_left(w_work) if fuse_w2_h512 else w_work


@torch.no_grad()
def load_bvt_layer_for_qad(
    hf_bvt_dir: Path | str,
    layer_idx: int,
    *,
    device: torch.device | str = "cpu",
    expert_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Load one MoE layer from a standalone HF BVT safetensors directory for STE-QAD warm-start.

    Reconstructs true model-space TP-merged continuous weights (`w1_hat [E, FC1_full, H]`,
    `w2_hat [E, H, I_full]`, un-fusing `H512` when `w2_output_h512_fused=True`) alongside
    per-expert rates, TP metadata, and codebook attribution.
    """
    dev = torch.device(device)
    root = Path(hf_bvt_dir)
    manifest = json.loads((root / "bvt_manifest.json").read_text(encoding="utf-8"))
    codebook = manifest.get("codebook") or ("e4m3_pair8k" if "pair8k" in str(manifest.get("format", "")) else "e2m1")
    tp_degree = int(manifest["tp_degree"])

    layer_shards = sorted(
        [s for s in manifest["shards"] if int(s["layer"]) == int(layer_idx)],
        key=lambda s: int(s["rank"]),
    )
    if len(layer_shards) != tp_degree:
        raise FileNotFoundError(
            f"Expected {tp_degree} TP shards for layer {layer_idx} in {root / 'bvt_manifest.json'}, found {len(layer_shards)}"
        )

    meta0 = layer_shards[0]["meta"]
    E_full = int(meta0["num_experts"])
    H = int(meta0["hidden_in"])
    I_local = int(meta0["intermediate"])
    FC1_local = int(meta0["fc1_out"])
    gated = FC1_local == 2 * I_local
    I_full = I_local * tp_degree
    FC1_full = FC1_local * tp_degree
    apply_h128_in = bool(meta0.get("apply_h128_in", True))
    apply_h128_mid = bool(meta0.get("apply_h128_mid", True))
    w2_output_h512_fused = bool(meta0.get("w2_output_h512_fused", False))

    ids = list(range(E_full)) if expert_ids is None else [int(e) for e in expert_ids]
    n_sel = len(ids)

    w1_gate_parts: List[List[torch.Tensor]] = [[] for _ in range(n_sel)]
    w1_up_parts: List[List[torch.Tensor]] = [[] for _ in range(n_sel)]
    w2_parts: List[List[torch.Tensor]] = [[] for _ in range(n_sel)]
    w1_rates_out: Optional[np.ndarray] = None
    w2_rates_out: Optional[np.ndarray] = None

    for sh in layer_shards:
        km = sh["key_mapping"]
        with safe_open(str(root / sh["file"]), framework="numpy") as f:
            w1_codes = f.get_tensor(km["w1_codes"])
            w1_offs = f.get_tensor(km["w1_expert_offsets"])
            w1_rates = f.get_tensor(km["w1_expert_rates"])
            w1_rs = f.get_tensor(km["w1_row_scales"])
            w2_codes = f.get_tensor(km["w2_codes"])
            w2_offs = f.get_tensor(km["w2_expert_offsets"])
            w2_rates = f.get_tensor(km["w2_expert_rates"])
            w2_rs = f.get_tensor(km["w2_row_scales"])

        if w1_rates_out is None:
            w1_rates_out = np.array([int(w1_rates[e]) for e in ids], dtype=np.uint8)
            w2_rates_out = np.array([int(w2_rates[e]) for e in ids], dtype=np.uint8)

        for pos, e in enumerate(ids):
            o1_0 = int(w1_offs[e])
            o1_1 = int(w1_offs[e + 1]) if (e + 1 < E_full) else int(w1_codes.nbytes)
            o2_0 = int(w2_offs[e])
            o2_1 = int(w2_offs[e + 1]) if (e + 1 < E_full) else int(w2_codes.nbytes)

            w1_r = _unpack_one_matrix(
                codes=w1_codes[o1_0:o1_1],
                rate_id=int(w1_rates[e]),
                row_scales=w1_rs[e],
                N=FC1_local,
                K=H,
                codebook=codebook,
                device=dev,
                apply_h128=apply_h128_in,
                fuse_w2_h512=False,
            )
            w2_r = _unpack_one_matrix(
                codes=w2_codes[o2_0:o2_1],
                rate_id=int(w2_rates[e]),
                row_scales=w2_rs[e],
                N=H,
                K=I_local,
                codebook=codebook,
                device=dev,
                apply_h128=apply_h128_mid,
                fuse_w2_h512=w2_output_h512_fused,
            )
            if gated:
                w1_gate_parts[pos].append(w1_r[:I_local])
                w1_up_parts[pos].append(w1_r[I_local:])
            else:
                w1_up_parts[pos].append(w1_r)
            w2_parts[pos].append(w2_r)

    w1_list = []
    w2_list = []
    for pos in range(n_sel):
        if gated:
            w1_e = torch.cat([torch.cat(w1_gate_parts[pos], dim=0), torch.cat(w1_up_parts[pos], dim=0)], dim=0)
        else:
            w1_e = torch.cat(w1_up_parts[pos], dim=0)
        w1_list.append(w1_e)
        w2_list.append(torch.cat(w2_parts[pos], dim=1))

    return {
        "layer": int(layer_idx),
        "codebook": codebook,
        "codebook_status": meta0.get("codebook_status", "RECOMMENDED (default)" if codebook == "e4m3_pair8k" else "LEGACY (v3.2)"),
        "codebook_contributors": meta0.get(
            "codebook_contributors",
            "Martin Vit (@voipmonitor) [PAIR8K & O(S) WAVA]; Derek Yates (@yatesdr / Eidonix)"
            if codebook == "e4m3_pair8k"
            else "Derek Yates (@yatesdr / Eidonix)",
        ),
        "tp_degree": tp_degree,
        "gated": gated,
        "hidden_in": H,
        "inter_full": I_full,
        "inter_local": I_local,
        "fc1_full": FC1_full,
        "activation": meta0.get("activation", "silu"),
        "clamp_scale": float(meta0.get("clamp_scale", 0.0)),
        "apply_h128_in": apply_h128_in,
        "apply_h128_mid": apply_h128_mid,
        "w2_output_h512_fused": w2_output_h512_fused,
        "expert_ids": ids,
        "w1_rates": w1_rates_out,
        "w2_rates": w2_rates_out,
        "w1_hat": torch.stack(w1_list, dim=0),  # [n_sel, FC1_full, H]
        "w2_hat": torch.stack(w2_list, dim=0),  # [n_sel, H, I_full]
    }


def export_bvt_layer_codes(
    *,
    w1_slabs_by_rank: Sequence[List[np.ndarray]],
    w1_scales_by_rank: Sequence[np.ndarray],
    w2_slabs_by_rank: Sequence[List[np.ndarray]],
    w2_scales_by_rank: Sequence[np.ndarray],
    layer_state: Dict[str, Any],
    out_dir: Path | str,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Direct, lossless export of pre-encoded discrete STE-QAD trellis codes + FP16 row scales.

    Preferred QAD export path: writes the exact discrete super-blocks and scales that STE-QAD
    trained against with zero lossy re-quantization, preserving `w2_output_h512_fused` and
    all layer metadata.
    """
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tp_size = int(layer_state["tp_degree"])
    w1_rates = np.asarray(layer_state["w1_rates"], dtype=np.uint8)
    w2_rates = np.asarray(layer_state["w2_rates"], dtype=np.uint8)

    shards = []
    for r in range(tp_size):
        st_p, meta_p, ledger = save_bvt_shard(
            out_dir=out_p,
            layer_idx=int(layer_state["layer"]),
            rank=r,
            codebook=str(layer_state["codebook"]),
            codebook_status=str(layer_state.get("codebook_status", "")),
            codebook_contributors=str(layer_state.get("codebook_contributors", "")),
            w1_slabs=w1_slabs_by_rank[r],
            w1_scales=w1_scales_by_rank[r],
            w1_rates=w1_rates,
            w2_slabs=w2_slabs_by_rank[r],
            w2_scales=w2_scales_by_rank[r],
            w2_rates=w2_rates,
            hidden_in=int(layer_state["hidden_in"]),
            inter_local=int(layer_state["inter_local"]),
            gated=bool(layer_state["gated"]),
            activation=str(layer_state.get("activation", "silu")),
            clamp_scale=float(layer_state.get("clamp_scale", 0.0)),
            w2_output_h512_fused=bool(layer_state.get("w2_output_h512_fused", False)),
            apply_h128_in=bool(layer_state.get("apply_h128_in", True)),
            apply_h128_mid=bool(layer_state.get("apply_h128_mid", True)),
            extra_meta={"stage": "qad_direct_codes", **(extra_meta or {})},
        )
        shards.append({"rank": r, "safetensors": str(st_p), "meta_json": str(meta_p), "byte_ledger": ledger})
    return shards


@torch.no_grad()
def export_bvt_layer_from_qad(
    *,
    w1_updated: torch.Tensor,          # [E, FC1_full, H]
    w2_updated: torch.Tensor,          # [E, H, I_full]
    layer_state: Dict[str, Any],
    out_dir: Path | str,
    device: torch.device | str = "cpu",
    scale_iters: int = 1,
    top_k_fallback: int = 4,
    wava_revs: int = 2,
    H_in: Optional[torch.Tensor | Sequence[Optional[torch.Tensor]]] = None,
    H_mid: Optional[Sequence[Sequence[Optional[torch.Tensor]]]] = None,
) -> List[Dict[str, Any]]:
    """Re-encode continuous QAD weights back into canonical TP-sharded BVT shards.

    Supports optional shared or per-expert `H_in` and per-expert/per-rank `H_mid` (`[E][tp]`)
    Hessians for curvature-preserving LDLQ re-encoding, and preserves `w2_output_h512_fused`.
    For zero-loss export of discrete QAD codes already quantized during training, use
    `export_bvt_layer_codes()` instead.
    """
    dev = torch.device(device)
    codebook = str(layer_state["codebook"])
    tp_size = int(layer_state["tp_degree"])
    gated = bool(layer_state["gated"])
    H = int(layer_state["hidden_in"])
    I_full = int(layer_state["inter_full"])
    I_local = int(layer_state["inter_local"])
    FC1_local = 2 * I_local if gated else I_local
    apply_h128_in = bool(layer_state.get("apply_h128_in", True))
    apply_h128_mid = bool(layer_state.get("apply_h128_mid", True))
    fuse_w2_h512 = bool(layer_state.get("w2_output_h512_fused", False))
    E = int(w1_updated.shape[0])
    w1_rates = np.asarray(layer_state["w1_rates"], dtype=np.uint8)
    w2_rates = np.asarray(layer_state["w2_rates"], dtype=np.uint8)

    def _prep_chol(H_mat: Optional[torch.Tensor], K_dim: int, apply_h128: bool) -> Dict[str, Any]:
        damp = 0.03 if H_mat is not None else 0.0
        if codebook == "e4m3_pair8k":
            return prepare_pair8k_hpack_chol(H_mat, K_dim, dev, damp=damp, apply_h128=apply_h128)
        return prepare_bvt32_hpack_chol(H_mat, K_dim, dev, damp=damp, apply_h128=apply_h128, need_k128_inv=False)

    per_exp_h_in = isinstance(H_in, (list, tuple))
    shared_chol1 = None if per_exp_h_in else _prep_chol(H_in, H, apply_h128_in)  # type: ignore[arg-type]
    chol2_id = _prep_chol(None, I_local, apply_h128_mid)

    r_w1_slabs: List[List[np.ndarray]] = [[] for _ in range(tp_size)]
    r_w2_slabs: List[List[np.ndarray]] = [[] for _ in range(tp_size)]
    r_w1_scales = [np.empty((E, FC1_local), dtype=np.float16) for _ in range(tp_size)]
    r_w2_scales = [np.empty((E, H), dtype=np.float16) for _ in range(tp_size)]

    for e in range(E):
        rid1, rid2 = int(w1_rates[e]), int(w2_rates[e])
        w1_e = w1_updated[e].to(device=dev, dtype=torch.float32)
        w2_e = w2_updated[e].to(device=dev, dtype=torch.float32)
        chol1 = _prep_chol(H_in[e], H, apply_h128_in) if per_exp_h_in else shared_chol1  # type: ignore[index]
        if codebook == "e4m3_pair8k":
            enc1 = encode_bvt33_pair8k_matrix(
                w1_e, rate_id=rid1, hpack_chol=chol1, damp=0.0,
                scale_iters=scale_iters, apply_h128=apply_h128_in,
                wava_revs=wava_revs, top_k_fallback=top_k_fallback,
            )
            w1_codes_full = enc1["codes_sb"]
            w1_rs_full = enc1["row_scale_fp16"].cpu().numpy()
            sb_b1 = pair8k_sb_bytes(rid1)
        else:
            enc1 = encode_bvt32_matrix(
                w1_e, rate_id=rid1, hpack_chol=chol1, damp=0.0,
                scale_iters=scale_iters, apply_h128=apply_h128_in,
                enable_delta2=False, final_h_scale=True, verify_e2m1=False,
            )
            pk1 = pack_bvt32_from_enc(enc1)
            w1_codes_full = pk1["codes"]
            w1_rs_full = pk1["row_scale_fp16"].numpy()
            sb_b1 = int(BVT32_RATE_SPECS[rid1].B) * 32

        slabs1, rs1 = slice_stacked_w1_sb(w1_codes_full, w1_rs_full, sb_b1, gated, I_full, H, tp_size)
        for r in range(tp_size):
            r_w1_slabs[r].append(slabs1[r])
            r_w1_scales[r][e] = rs1[r]

            w2_r = w2_e[:, r * I_local : (r + 1) * I_local].contiguous()
            h_mid_er = H_mid[e][r] if (H_mid is not None and H_mid[e][r] is not None) else None
            chol2 = _prep_chol(h_mid_er, I_local, apply_h128_mid) if h_mid_er is not None else chol2_id
            if codebook == "e4m3_pair8k":
                enc2 = encode_bvt33_pair8k_matrix(
                    w2_r, rate_id=rid2, hpack_chol=chol2, damp=0.0,
                    scale_iters=scale_iters, apply_h128=apply_h128_mid,
                    fuse_w2_h512=fuse_w2_h512, wava_revs=wava_revs, top_k_fallback=top_k_fallback,
                )
                r_w2_slabs[r].append(enc2["codes_sb"])
                r_w2_scales[r][e] = enc2["row_scale_fp16"].cpu().numpy()
            else:
                enc2 = encode_bvt32_matrix(
                    w2_r, rate_id=rid2, hpack_chol=chol2, damp=0.0,
                    scale_iters=scale_iters, apply_h128=apply_h128_mid,
                    fuse_w2_h512=fuse_w2_h512, enable_delta2=False, final_h_scale=True, verify_e2m1=False,
                )
                pk2 = pack_bvt32_from_enc(enc2)
                r_w2_slabs[r].append(pk2["codes"])
                r_w2_scales[r][e] = pk2["row_scale_fp16"].numpy()

    return export_bvt_layer_codes(
        w1_slabs_by_rank=r_w1_slabs,
        w1_scales_by_rank=r_w1_scales,
        w2_slabs_by_rank=r_w2_slabs,
        w2_scales_by_rank=r_w2_scales,
        layer_state=layer_state,
        out_dir=out_dir,
        extra_meta={"stage": "qad_reencoded", "scale_iters": scale_iters, "top_k_fallback": top_k_fallback},
    )


__all__ = ["export_bvt_layer_codes", "export_bvt_layer_from_qad", "load_bvt_layer_for_qad"]
