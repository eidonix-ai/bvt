# SPDX-License-Identifier: Apache-2.0
"""Python Packer & Blackwell CUDA Runner for BVT v3 (Zero-SMEM, 0 LDS, 0 popc, 0 SHFL, 0 SFB).

Bridges REAL encoded circular Viterbi trellis outputs from `src/trellis_residual/bvt_v3.py`
into the Zero-SMEM Blackwell `e4m3 x e2m1` QMMA + 3-stage `DS41-LAYER-MEGA` CUDA engine in
`src/trellis_residual/cuda/bvt_v3_kernels.cu`.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from ._cuda_jit import compile_and_load_cuda_so
from .bvt_v3 import (
    BVT3_RATE_SPECS,
    RATE_ID_MAP,
    RATE_ID_TO_B,
    RATE_ID_TO_NAME,
    detect_cuda_arch,
    encode_bvt3_matrix,
    pack_u_steps_to_tile_words_np,
    rate_sb_bytes,
)
from .shard_io import pack_lane_words_to_sb_bytes


def _configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp, ci, csz = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
    lib.bvt_v3_scratch_bytes.argtypes = [ci, ci, ci, ci, ci]
    lib.bvt_v3_scratch_bytes.restype = csz
    lib.bvt_v3_encode_blk32_device.argtypes = [vp, vp, ci, vp, vp, ci, vp]
    lib.bvt_v3_encode_blk32_device.restype = ci
    lib.bvt_v3_unpack_device.argtypes = [vp, ci, vp, vp, ci, ci, vp]
    lib.bvt_v3_unpack_device.restype = ci
    lib.bvt_v3_decode_host.argtypes = [vp, ci, vp, vp, ci, ci]
    lib.bvt_v3_decode_host.restype = None
    lib.bvt_v3_moe_forward.argtypes = [
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp,
        vp, csz,
        ci, ci, ci, ci, ci,
        ci, ci, ci, ci, ci, ci, ci,
        vp,
    ]
    lib.bvt_v3_moe_forward.restype = ci
    return lib


_LOADED_LIBS: Dict[str, ctypes.CDLL] = {}


def load_bvt3_lib(
    so_path: Optional[str] = None,
    *,
    arch: Optional[str] = None,
    build_dir: Optional[str] = None,
) -> ctypes.CDLL:
    """Load (or compile if needed) the BVT v3 CUDA shared library."""
    return compile_and_load_cuda_so(
        cu_src=Path(__file__).resolve().parent / "cuda" / "bvt_v3_kernels.cu",
        lib_prefix="libbvt_v3",
        env_so_vars=("BVT_V3_SO",),
        env_build_dir_var="BVT_V3_BUILD_DIR",
        default_build_dir="/tmp/bvt_v3_build",
        configure_fn=_configure_lib,
        cache=_LOADED_LIBS,
        so_path=so_path,
        arch=arch,
        default_arch="sm_121a",
        detect_arch_fn=detect_cuda_arch,
        build_dir=build_dir,
    )


def pack_bvt3_sb_bytes(tile_words_u32: np.ndarray | torch.Tensor, rate_id: int) -> np.ndarray:
    """Pack `[N, K//32, 4]` uint32 lane-tile circular bitstreams into coalesced `(N16, K128)` SB bytes."""
    return pack_lane_words_to_sb_bytes(tile_words_u32, RATE_ID_TO_B[int(rate_id)])


def pack_bvt3_from_enc(enc: Dict[str, Any]) -> Dict[str, Any]:
    """Convert an `encode_bvt3_matrix` dict into CUDA-ready coalesced super-block tensors."""
    rate_id = int(enc["rate_id"])
    codes_sb = pack_bvt3_sb_bytes(enc["tile_words_u32"], rate_id)
    rs_fp16 = enc["row_scale_fp16"].detach().cpu().to(torch.float16).contiguous()
    return {
        "codes": codes_sb,
        "row_scale_fp16": rs_fp16,
        "rate_id": rate_id,
        "W_k32_ref": enc["W_k32_ref"].detach().cpu().float(),
    }


def make_real_encoded_bvt3_template(
    N: int,
    K: int,
    rate_id: int,
    device: torch.device,
    *,
    seed: int = 42,
    scale_iters: int = 1,
    fuse_w2_h512: bool = False,
) -> Dict[str, Any]:
    """Encode a real Gaussian weight matrix with `encode_bvt3_matrix` into exact CUDA super-blocks."""
    g = torch.Generator(device=device).manual_seed(seed)
    W = torch.randn((N, K), device=device, dtype=torch.float32, generator=g) * 0.05
    enc = encode_bvt3_matrix(
        W,
        rate_id,
        H_in=None,
        scale_iters=scale_iters,
        apply_h128=True,
        fuse_w2_h512=fuse_w2_h512,
        qmma_col_order=True,
        verify_e2m1=True,
    )
    return pack_bvt3_from_enc(enc)


class BVT3MoEBank:
    """GPU weight bank & runner for BVT v3 MoE (DS41 SwiGLU + Flash-422B clamped_relu2 + DS41-LAYER-MEGA).

    - Per-expert-matrix rates `w1_rates[eid]` and `w2_rates[eid]` (0 warp divergence!)
    - Strictly `s0` (`sfb=127` constant): allocates `0 B` for `q256` and `0 B` for `log_g`!
    - Zero alignment padding (`align_pad_bytes == 0`): every super-block is `32 * B` bytes (64B-aligned!).
    """

    def __init__(
        self,
        lib: ctypes.CDLL,
        device: torch.device,
        *,
        num_e: int,
        hidden: int,
        inter: int,
        top_k: int = 6,
        act_type: int = 1,  # 1=SwiGLU cap10 (DS41), 0=clamped_relu2 (Flash-422B)
        w1_rates: Optional[Sequence[int]] = None,
        w2_rates: Optional[Sequence[int]] = None,
        build_cpu_ref: bool = False,
        real_encode: bool = True,
        max_m: int = 8192,
        seed: int = 1234,
        w1_packed_list: Optional[List[Dict[str, Any]]] = None,
        w2_packed_list: Optional[List[Dict[str, Any]]] = None,
    ):
        self.lib = lib
        self.device = device
        self.E = int(num_e)
        self.H = int(hidden)
        self.I = int(inter)
        self.act_type = int(act_type)
        self.FC1 = (2 * self.I) if self.act_type == 1 else self.I
        self.top_k = int(top_k)

        def _default_rates() -> List[int]:
            if self.E == 384:
                # Exact 2.3503 bpw LIL Tr3 / DS41 mix: 60 x BVT3_300 (5) + 149 x BVT3_250 (3) + 175 x BVT3_200 (1)
                return [5] * 60 + [3] * 149 + [1] * (384 - 60 - 149)
            return [e % 8 for e in range(self.E)]

        r1_list = [int(r) for r in (w1_rates if w1_rates is not None else _default_rates())]
        r2_list = [int(r) for r in (w2_rates if w2_rates is not None else r1_list)]
        assert len(r1_list) == self.E and len(r2_list) == self.E

        def build_mat(
            N: int,
            K: int,
            s_seed: int,
            rates_in: List[int],
            packed_list: Optional[List[Dict[str, Any]]],
        ):
            n_n16, n_k128 = N // 16, K // 128
            rates_np = np.array(rates_in, dtype=np.uint8)
            offs = np.zeros(self.E, dtype=np.int64)
            cur = 0
            for e in range(self.E):
                r = int(rates_np[e]) if packed_list is None else int(packed_list[e]["rate_id"])
                rates_np[e] = r
                offs[e] = cur
                eb = n_n16 * n_k128 * rate_sb_bytes(r)
                assert eb % 64 == 0
                cur += eb

            rs_np = np.empty((self.E, N), dtype=np.float16)
            ref_w = np.empty((self.E, N, K), dtype=np.float32) if build_cpu_ref else None

            if packed_list is not None:
                codes_np = np.zeros((cur,), dtype=np.uint8)
                for e in range(self.E):
                    pk = packed_list[e]
                    c_arr = pk["codes"]
                    codes_np[offs[e] : offs[e] + c_arr.size] = c_arr
                    rs_np[e] = pk["row_scale_fp16"].detach().cpu().numpy().astype(np.float16)
                    if build_cpu_ref and ref_w is not None:
                        lib.bvt_v3_decode_host(
                            c_arr.ctypes.data, int(rates_np[e]),
                            rs_np[e].view(np.uint16).ctypes.data,
                            ref_w[e].ctypes.data, N, K,
                        )
                codes_t = torch.from_numpy(codes_np).to(device)
            elif build_cpu_ref:
                codes_np = np.zeros((cur,), dtype=np.uint8)
                for e in range(self.E):
                    r = int(rates_np[e])
                    pk = make_real_encoded_bvt3_template(N, K, r, device, seed=s_seed + e * 31 + 1)
                    c_arr = pk["codes"]
                    codes_np[offs[e] : offs[e] + c_arr.size] = c_arr
                    rs_np[e] = pk["row_scale_fp16"].numpy()
                    assert ref_w is not None
                    lib.bvt_v3_decode_host(
                        c_arr.ctypes.data, r,
                        rs_np[e].view(np.uint16).ctypes.data,
                        ref_w[e].ctypes.data, N, K,
                    )
                codes_t = torch.from_numpy(codes_np).to(device)
            else:
                tmpl_c: Dict[int, torch.Tensor] = {}
                tmpl_rs: Dict[int, np.ndarray] = {}
                for r in sorted(set(int(x) for x in rates_np)):
                    if real_encode:
                        pk = make_real_encoded_bvt3_template(N, K, r, device, seed=s_seed + r * 97 + 3, scale_iters=1)
                        tmpl_c[r] = torch.from_numpy(pk["codes"]).to(device)
                        tmpl_rs[r] = pk["row_scale_fp16"].numpy()
                    else:
                        rng = np.random.default_rng(s_seed + r * 97 + 3)
                        sp = BVT3_RATE_SPECS[r]
                        max_u = (1 << sp.k_step) if sp.k_step > 0 else 65536
                        u_st = rng.integers(0, max_u, size=(N, K // 32, 8), dtype=np.uint32)
                        tw = pack_u_steps_to_tile_words_np(u_st, r)
                        tmpl_c[r] = torch.from_numpy(pack_bvt3_sb_bytes(tw, r)).to(device)
                        tmpl_rs[r] = rng.uniform(0.02, 0.06, size=(N,)).astype(np.float16)

                codes_t = torch.empty((cur,), dtype=torch.uint8, device=device)
                for e in range(self.E):
                    r = int(rates_np[e])
                    t = tmpl_c[r]
                    codes_t[offs[e] : offs[e] + t.numel()].copy_(t)
                    rs_np[e] = tmpl_rs[r]

            payload_exact = sum(n_n16 * n_k128 * rate_sb_bytes(int(r)) for r in rates_np)
            align_pad = int(cur) - int(payload_exact)
            return (
                codes_t,
                torch.from_numpy(offs).to(device),
                torch.from_numpy(rates_np.copy()).to(device),
                torch.from_numpy(rs_np).to(device),
                ref_w,
                {"payload_bytes": int(payload_exact), "align_pad_bytes": int(align_pad)},
            )

        self.w1_c, self.w1_o, self.w1_r, self.w1_rs, self.w1_ref, self._w1_meta = build_mat(
            self.FC1, self.H, seed + 11, r1_list, w1_packed_list
        )
        self.w2_c, self.w2_o, self.w2_r, self.w2_rs, self.w2_ref, self._w2_meta = build_mat(
            self.H, self.I, seed + 29, r2_list, w2_packed_list
        )
        sbytes = int(lib.bvt_v3_scratch_bytes(max_m, self.top_k, self.E, self.H, self.I))
        self.scratch = torch.empty((sbytes,), dtype=torch.uint8, device=device)

    def byte_ledger(self) -> Dict[str, Any]:
        """Exact integer byte ledger matching resident GPU buffers (0 B q256, 0 B log_g, 0 B pad)."""
        def _nbytes(t: torch.Tensor) -> int:
            return int(t.numel() * t.element_size())

        payload_bytes = self._w1_meta["payload_bytes"] + self._w2_meta["payload_bytes"]
        align_pad_bytes = self._w1_meta["align_pad_bytes"] + self._w2_meta["align_pad_bytes"]
        codes_bytes = _nbytes(self.w1_c) + _nbytes(self.w2_c)
        assert codes_bytes == payload_bytes + align_pad_bytes
        row_scale_bytes = _nbytes(self.w1_rs) + _nbytes(self.w2_rs)
        offsets_bytes = _nbytes(self.w1_o) + _nbytes(self.w2_o)
        rates_bytes = _nbytes(self.w1_r) + _nbytes(self.w2_r)
        total_resident_bytes = codes_bytes + row_scale_bytes + offsets_bytes + rates_bytes
        total_weights = self.E * (self.FC1 * self.H + self.H * self.I)
        return {
            "scale_mode": "s0",
            "num_experts": self.E,
            "hidden": self.H,
            "inter": self.I,
            "act_type": self.act_type,
            "total_weights": int(total_weights),
            "payload_bytes": int(payload_bytes),
            "align_pad_bytes": int(align_pad_bytes),
            "codes_buffer_bytes": int(codes_bytes),
            "row_scale_bytes": int(row_scale_bytes),
            "q256_bytes": 0,
            "log_g_bytes": 0,
            "offsets_bytes": int(offsets_bytes),
            "rates_bytes": int(rates_bytes),
            "total_resident_bytes": int(total_resident_bytes),
            "payload_bpw": round(8.0 * payload_bytes / total_weights, 6),
            "effective_bpw": round(8.0 * total_resident_bytes / total_weights, 6),
            "s0_skips_q256_and_log_g": True,
        }

    def forward(
        self,
        x_bf16: Optional[torch.Tensor],
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        y_out: torch.Tensor,
        *,
        prepacked_a: Optional[torch.Tensor] = None,
        prepacked_sf: Optional[torch.Tensor] = None,
        apply_h128_in: bool = True,
        apply_h128_mid: bool = True,
        per_route_out: bool = False,
        route_out_fp16: bool = False,
        enable_pdl: bool = True,
        force_regime: int = -1,
    ) -> None:
        M = int(topk_ids.shape[0])
        stream = torch.cuda.current_stream(self.device).cuda_stream
        rc = self.lib.bvt_v3_moe_forward(
            self.w1_c.data_ptr(), self.w1_o.data_ptr(), self.w1_r.data_ptr(), self.w1_rs.data_ptr(),
            self.w2_c.data_ptr(), self.w2_o.data_ptr(), self.w2_r.data_ptr(), self.w2_rs.data_ptr(),
            0 if x_bf16 is None else x_bf16.data_ptr(),
            0 if prepacked_a is None else prepacked_a.data_ptr(),
            0 if prepacked_sf is None else prepacked_sf.data_ptr(),
            topk_ids.data_ptr(), topk_weights.data_ptr(), y_out.data_ptr(),
            self.scratch.data_ptr(), self.scratch.numel(),
            M, self.top_k, self.E, self.H, self.I,
            self.act_type,
            int(apply_h128_in), int(apply_h128_mid), int(per_route_out), int(route_out_fp16),
            int(enable_pdl), int(force_regime),
            stream,
        )
        if rc != 0:
            raise RuntimeError(
                f"bvt_v3_moe_forward failed rc={rc} (M={M}, regime={force_regime}, act_type={self.act_type})"
            )


__all__ = [
    "BVT3MoEBank",
    "RATE_ID_MAP",
    "RATE_ID_TO_B",
    "RATE_ID_TO_NAME",
    "load_bvt3_lib",
    "make_real_encoded_bvt3_template",
    "pack_bvt3_from_enc",
    "pack_bvt3_sb_bytes",
    "rate_sb_bytes",
]
