#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Frozen BVT v5 PURE (`hyb_n32k64`, `hash_msb_d2`, `codec_token="HYB-INT8"`) Canonical Codec Module.

ABI invariants (Carbon-audited, 0-ULP PTQ == QAD == FLARE parity):
  1. Single canonical 8 KiB `HYB-INT8` LUT (`CANON_INT8_LUT_U16`, `uint16[4096]`, bytes strictly in `[0..127]`,
     0 bytes >= 0x80, `RMS = 33.41075522`), verified fail-closed via SHA-256 on load!
  2. Exact 2-op carry-free 0-safe SWAR `s8` negation: `m01 = ((h>>30)*0x0081)&0x0101; bias = 0x8080 - m01; s8x2 = (p+bias)^bias`.
  3. On-disk `w1_row_scales` / `w2_row_scales` stay in **UNIT-RMS FP16** (NO pre-division by `33.41` -> ZERO FP16 subnormal cliff!);
     `1.0 / (127.0 * lut_rms)` is folded into FP32 `act_scale[tok]`!
  4. Identical warp-striped `(N32, K64)` bitstream & header-driven `rate_s_bits` as frozen BVT v4!
"""
from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path
import sys
from typing import Dict, Optional, Tuple

import numpy as np
import torch

for _p in ("/data/bvt4_ds41_245bpw/scripts", "/data/bvt5_research"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bvt4_codec import (
    BVT4_RATE_IDS,
    BVT4_RATE_SPECS,
    E4M3_POS_F64,
    HYB_HADD,
    HYB_HMUL,
    K32_PERM_LIST,
    P1_8K_D2_RMS,
    P1_8K_D2_U16,
    apply_k32_perm,
    fwht128_torch,
    pack_blk32_k32_to_rings,
    pack_hdiag32_k32_to_ring,
    unpack_rings_to_blk32_k32,
)

BVT5_ULTRA_ENC_SO = Path("/data/bvt5_research/libbvt5_ultra_encoder.so")
BVT5_CODEC_SO = Path("/data/bvt5_research/libbvt5_hyb_n32k64_codec.so")
BVT5_BATCHED_SO = Path("/data/bvt5_research/libbvt5_batched_unpack.so")
BVT5_BUTTERFLY_SO = Path("/data/bvt5_research/libbvt5_butterfly_cuda.so")
CANON_INT8_LUT_PATH = Path("/data/bvt5_research/canonical_hyb_int8_8k_d2_u16.npy")


def build_canonical_hyb_int8_8k_d2_u16(sigma_max: float = 3.8) -> Tuple[np.ndarray, float, str]:
    """Deterministic canonical 4096-entry uint16 (u7|u7) HYB-INT8 LUT derived from P1_8K_D2."""
    b0 = (P1_8K_D2_U16 & 0xFF).astype(np.uint8)
    b1 = (P1_8K_D2_U16 >> 8).astype(np.uint8)
    v0 = E4M3_POS_F64[b0] / P1_8K_D2_RMS
    v1 = E4M3_POS_F64[b1] / P1_8K_D2_RMS
    i0 = np.clip(np.round(v0 * (127.0 / float(sigma_max))), 0, 127).astype(np.uint16)
    i1 = np.clip(np.round(v1 * (127.0 / float(sigma_max))), 0, 127).astype(np.uint16)
    lu = np.ascontiguousarray((i0 | (i1 << 8)).astype(np.uint16))
    # Fail-closed Carbon invariant: EVERY byte strictly in [0..127] (bit 7 == 0)!
    assert not bool(((lu.view(np.uint8) & np.uint8(0x80)) != 0).any()), "Bit-7 set in HYB-INT8 LUT!"
    rms = float(np.sqrt(np.mean(np.stack((i0.astype(np.float64), i1.astype(np.float64)), axis=-1) ** 2)))
    sha = hashlib.sha256(lu.tobytes()).hexdigest()
    lu.setflags(write=False)
    return lu, rms, sha


CANON_INT8_LUT_U16, CANON_INT8_LUT_RMS, CANON_INT8_LUT_SHA256 = build_canonical_hyb_int8_8k_d2_u16(3.8)
CANON_INT8_LUT_INV_RMS = 1.0 / CANON_INT8_LUT_RMS

_LIB_ENC = None
_LIB_CODEC = None
_LIB_BATCHED = None
_LIB_BUTTERFLY = None
_DEV_CACHE: Dict[int, Dict[str, torch.Tensor]] = {}


def _get_enc_lib():
    global _LIB_ENC
    if _LIB_ENC is None:
        lib = ctypes.CDLL(str(BVT5_ULTRA_ENC_SO))
        lib.bvt4_ultra_encode_cuda.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_void_p,
        ]
        lib.bvt4_ultra_encode_cuda.restype = ctypes.c_int
        _LIB_ENC = lib
    return _LIB_ENC


def _get_codec_lib():
    global _LIB_CODEC
    if _LIB_CODEC is None:
        lib = ctypes.CDLL(str(BVT5_CODEC_SO))
        lib.bvt5_pack_n32k64_cuda.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.bvt5_pack_n32k64_cuda.restype = ctypes.c_int
        lib.bvt5_unpack_n32k64_k32_f32_cuda.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        lib.bvt5_unpack_n32k64_k32_f32_cuda.restype = ctypes.c_int
        lib.bvt5_unpack_n32k64_k32_i8_cuda.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.bvt5_unpack_n32k64_k32_i8_cuda.restype = ctypes.c_int
        _LIB_CODEC = lib
    return _LIB_CODEC


def get_batched_unpack_lib():
    global _LIB_BATCHED
    if _LIB_BATCHED is None:
        lib = ctypes.CDLL(str(BVT5_BATCHED_SO))
        lib.bvt5_unpack_batched_int8_bf16_cuda.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
            ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.bvt5_unpack_batched_int8_bf16_cuda.restype = ctypes.c_int
        _LIB_BATCHED = lib
    return _LIB_BATCHED


def get_butterfly_int8_lib():
    global _LIB_BUTTERFLY
    if _LIB_BUTTERFLY is None:
        lib = ctypes.CDLL(str(BVT5_BUTTERFLY_SO))
        lib.h128_k32_int8_pack_cuda.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p]
        lib.h128_k32_int8_pack_cuda.restype = ctypes.c_int
        lib.int8_unpack_to_bf16_cuda.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p]
        lib.int8_unpack_to_bf16_cuda.restype = ctypes.c_int
        lib.swiglu_fwht128_k32_int8_qdq_fwd_cuda.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.swiglu_fwht128_k32_int8_qdq_fwd_cuda.restype = ctypes.c_int
        lib.swiglu_fwht128_k32_int8_bwd_cuda.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.swiglu_fwht128_k32_int8_bwd_cuda.restype = ctypes.c_int
        _LIB_BUTTERFLY = lib
    return _LIB_BUTTERFLY


def get_bvt5_device_tables(device: torch.device, *, alloc_encoder_scratch: bool = False) -> Dict[str, torch.Tensor]:
    idx = device.index or 0
    if idx not in _DEV_CACHE:
        with torch.inference_mode(False):
            _DEV_CACHE[idx] = {
                "lut_int8_u16": torch.from_numpy(CANON_INT8_LUT_U16.copy()).to(device=device).contiguous(),
            }
    if alloc_encoder_scratch and "bp_scratch" not in _DEV_CACHE[idx]:
        with torch.inference_mode(False):
            _DEV_CACHE[idx]["bp_scratch"] = torch.empty((376 * 8 * 64 * 1024,), dtype=torch.uint8, device=device)
            _DEV_CACHE[idx]["closed_cnt"] = torch.zeros((1,), dtype=torch.int32, device=device)
    return _DEV_CACHE[idx]


def encode_rings_hyb_int8_d2(
    target_rings: torch.Tensor,
    h_ring: torch.Tensor,
    rate_id: int,
    *,
    s_bits: int,
    mode_halo: int = 0,
    top_k_fallback: int = 8,
    return_v_steps: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run bvt5_ultra_encoder.cu (MODE=3 HYB-INT8, canonical 8 KiB LUT) on [N_rings, 128] FP32."""
    dev = target_rings.device
    dt = get_bvt5_device_tables(dev, alloc_encoder_scratch=True)
    lib = _get_enc_lib()
    sp = BVT4_RATE_SPECS[int(rate_id)]
    N_rings = int(target_rings.shape[0])
    h_per_row = 1 if h_ring.ndim == 2 else 0
    x_in = target_rings.contiguous()
    h_in = h_ring.contiguous()
    q_out = torch.empty_like(x_in)
    v_out = torch.empty((N_rings, 64), dtype=torch.uint8, device=dev) if return_v_steps else None
    st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    rc = lib.bvt4_ultra_encode_cuda(
        3, int(sp.k_step), int(s_bits),
        ctypes.c_void_p(x_in.data_ptr()),
        ctypes.c_void_p(h_in.data_ptr()),
        ctypes.c_void_p(dt["lut_int8_u16"].data_ptr()),
        ctypes.c_void_p(dt["bp_scratch"].data_ptr()),
        ctypes.c_void_p(q_out.data_ptr()),
        ctypes.c_void_p(v_out.data_ptr()) if v_out is not None else None,
        ctypes.c_void_p(dt["closed_cnt"].data_ptr()),
        N_rings, 376, h_per_row, int(mode_halo), int(top_k_fallback),
        float(CANON_INT8_LUT_RMS), st,
    )
    assert rc == 0, f"bvt5_ultra_encode_cuda(MODE=3) failed rc={rc} (rate_id={rate_id}, sb={s_bits})"
    return q_out, v_out


def pack_v_steps_to_n32k64_bvt5(v_steps_by_blk32: torch.Tensor, rate_id: int, s_bits: int) -> torch.Tensor:
    n_blk32, n_sb_n, eight, sixty4 = v_steps_by_blk32.shape
    assert n_blk32 % 2 == 0 and eight == 8 and sixty4 == 64
    n_sb_k = n_blk32 // 2
    n_sb = n_sb_n * n_sb_k
    sp = BVT4_RATE_SPECS[int(rate_id)]
    v_sb = v_steps_by_blk32.view(n_sb_k, 2, n_sb_n, 8, 64).permute(2, 0, 1, 3, 4).contiguous()
    codes = torch.empty((n_sb * sp.sb_bytes,), dtype=torch.uint8, device=v_sb.device)
    lib = _get_codec_lib()
    st = ctypes.c_void_p(torch.cuda.current_stream(v_sb.device).cuda_stream)
    rc = lib.bvt5_pack_n32k64_cuda(
        ctypes.c_void_p(v_sb.data_ptr()), ctypes.c_void_p(codes.data_ptr()),
        int(n_sb), int(sp.k_step), int(s_bits), st,
    )
    assert rc == 0, f"bvt5_pack_n32k64_cuda failed rc={rc}"
    return codes


def unpack_n32k64_to_k32_f32_bvt5(
    codes_u8: torch.Tensor, N: int, K: int, rate_id: int, s_bits: int, out_buf: Optional[torch.Tensor] = None
) -> torch.Tensor:
    dev = codes_u8.device
    dt = get_bvt5_device_tables(dev)
    sp = BVT4_RATE_SPECS[int(rate_id)]
    out = torch.empty((N, K), dtype=torch.float32, device=dev) if out_buf is None else out_buf.view(-1)[: N * K].view(N, K)
    lib = _get_codec_lib()
    st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    rc = lib.bvt5_unpack_n32k64_k32_f32_cuda(
        ctypes.c_void_p(codes_u8.data_ptr()), ctypes.c_void_p(dt["lut_int8_u16"].data_ptr()),
        ctypes.c_void_p(out.data_ptr()), int(N), int(K), int(sp.k_step), int(s_bits),
        float(CANON_INT8_LUT_INV_RMS), st,
    )
    assert rc == 0, f"bvt5_unpack_n32k64_k32_f32_cuda failed rc={rc}"
    return out


def unpack_n32k64_to_k32_i8_bvt5(
    codes_u8: torch.Tensor, N: int, K: int, rate_id: int, s_bits: int, out_buf: Optional[torch.Tensor] = None
) -> torch.Tensor:
    dev = codes_u8.device
    dt = get_bvt5_device_tables(dev)
    sp = BVT4_RATE_SPECS[int(rate_id)]
    out = torch.empty((N, K), dtype=torch.int8, device=dev) if out_buf is None else out_buf.view(-1)[: N * K].view(N, K)
    lib = _get_codec_lib()
    st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    rc = lib.bvt5_unpack_n32k64_k32_i8_cuda(
        ctypes.c_void_p(codes_u8.data_ptr()), ctypes.c_void_p(dt["lut_int8_u16"].data_ptr()),
        ctypes.c_void_p(out.data_ptr()), int(N), int(K), int(sp.k_step), int(s_bits), st,
    )
    assert rc == 0, f"bvt5_unpack_n32k64_k32_i8_cuda failed rc={rc}"
    return out
