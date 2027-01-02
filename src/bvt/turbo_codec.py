#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Frozen BVT v4 (N32, K64) Exact L=16 TURBO Codec, Batched Encoder Driver & GPU Bit-Packer.

Conforms strictly to spec/BVT_V4_ABI.md (zero wire-ABI or L=16 downgrade):
  - tile_layout = "hyb_n32k64" (SB_BYTES = 128 * k_step, exact 128 B alignment)
  - sign_xor_mode = "hash_msb_d2" (single-plane 8 KiB) | "pair_msb_swap" (coupled Vernier 4+4 KiB)
  - rate_ids    = [0, 1, 3, 5, 6, 7]
  - rate_k_step = [3, 4, 5, 6, 7, 8]
  - rate_s_bits = [11, 11, 11, 10, 9, 8] (Flagship exact L=16)
  - Bit-exact PyTorch GPU bit-packer `pack_vsteps_to_n32k64_u8_gpu` (~21x faster than CPU NumPy)
  - FP32-first `prep_ldlq()` with automatic FP64 fallback (~11.5x faster on SM120)
  - Hybrid SM120 Exact L=16 TURBO WAVA CUDA kernel (`cuda/bvt4_l16_turbo_prod.cu`):
      CTA-cooperative precomputed 14-bit signed FP16 error-table SMEM, pure FP16 DP,
      register-tiled s_next for R150..R400, and both `mode_halo=1` (80+64 halo+fb)
      and `mode_halo=2` (two-sided 16+16+64 pinned closure).
"""
from __future__ import annotations

import ctypes
import hashlib
import importlib.resources as importlib_resources
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from .eb_moe_gauge import FLARE_RS_MIN

FROZEN_ABI_SPEC = "bvt_v4_n32k64"
TILE_LAYOUT_N32K64 = "hyb_n32k64"
SIGN_XOR_D2 = "hash_msb_d2"
SIGN_XOR_D4 = "pair_msb_swap"

SHA256_P1_8K_D2 = "40a285275c54999379474637b900bf8081a1001f2f65405637095329caec1a49"
SHA256_P1_4K_D4 = "89f771da9c057f05b4fc1fd51ef0327caac5baf1d6a39e3d2789d0491471be62"
SHA256_P2_4K_D4 = "2ec820ec4ae21ffd6eaf35b538dfb589439a5ac2c83f9a317ebc5fdb1c9e7bb4"

RATE_IDS = (0, 1, 3, 5, 6, 7)
RATE_KSTEP = {0: 3, 1: 4, 3: 5, 5: 6, 6: 7, 7: 8}
RATE_SBITS_FLAGSHIP = {0: 11, 1: 11, 3: 11, 5: 10, 6: 9, 7: 8}
RATE_SBITS_FAST = {0: 11, 1: 11, 3: 10, 5: 10, 6: 9, 7: 8}
RATE_SB_BYTES = {r: 128 * ks for r, ks in RATE_KSTEP.items()}
RATE_CODE_BPW = {0: 1.5, 1: 2.0, 3: 2.5, 5: 3.0, 6: 3.5, 7: 4.0}


@dataclass(frozen=True)
class VernierRateSpec:
    """Canonical dual-plane coupled UE8M0 Vernier superblock specification (`hyb_n32k64`)."""

    rate_id: int
    name: str
    code_bpw: float
    r_hi: int
    r_lo: int
    delta: int
    sfb_lo: int
    scale: float
    sb_bytes: int


VERNIER_RATE_SPECS: Dict[int, VernierRateSpec] = {
    12: VernierRateSpec(12, "R450_DUAL2", 4.5, r_hi=3, r_lo=1, delta=2, sfb_lo=125, scale=0.25, sb_bytes=1152),
    8: VernierRateSpec(8, "R500_DUAL2", 5.0, r_hi=3, r_lo=3, delta=2, sfb_lo=125, scale=0.25, sb_bytes=1280),
    9: VernierRateSpec(9, "R550_DUAL2", 5.5, r_hi=5, r_lo=3, delta=3, sfb_lo=124, scale=0.125, sb_bytes=1408),
    10: VernierRateSpec(10, "R600_DUAL2", 6.0, r_hi=5, r_lo=5, delta=3, sfb_lo=124, scale=0.125, sb_bytes=1536),
}
VERNIER_RATE_IDS = (12, 8, 9, 10)
ALL_RATE_IDS = (0, 1, 3, 5, 6, 7, 12, 8, 9, 10)
ALL_RATE_CODE_BPW: Dict[int, float] = {
    **RATE_CODE_BPW,
    **{r: sp.code_bpw for r, sp in VERNIER_RATE_SPECS.items()},
}
ALL_RATE_SB_BYTES: Dict[int, int] = {
    **RATE_SB_BYTES,
    **{r: sp.sb_bytes for r, sp in VERNIER_RATE_SPECS.items()},
}
RATE_N01_MSE: Dict[int, float] = {
    0: 0.13745,
    1: 0.06939,
    3: 0.03525,
    5: 0.01775,
    6: 0.00920,
    7: 0.00483,
    12: 0.00259,
    8: 0.00132,
    9: 0.00067,
    10: 0.00034,
}

# 128B cache-line chunk striping schedule per k_step: (out_u32_start, out_u32_end, lane_w_start, lane_w_end)
_KSTEP_STRIPE_SCHEDULE: Dict[int, Tuple[Tuple[int, int, int, int], ...]] = {
    3: ((0, 64, 0, 2), (64, 96, 2, 3)),
    4: ((0, 128, 0, 4),),
    5: ((0, 128, 0, 4), (128, 160, 4, 5)),
    6: ((0, 128, 0, 4), (128, 192, 4, 6)),
    7: ((0, 128, 0, 4), (128, 192, 4, 6), (192, 224, 6, 7)),
    8: ((0, 128, 0, 4), (128, 256, 4, 8)),
}


def _validate_sign_xor_mode(sign_xor_mode: str) -> bool:
    """Validate fail-closed `sign_xor_mode` and return `True` for `SIGN_XOR_D2`, `False` for `SIGN_XOR_D4`."""
    if sign_xor_mode == SIGN_XOR_D2:
        return True
    if sign_xor_mode == SIGN_XOR_D4:
        return False
    raise ValueError(
        f"Unsupported sign_xor_mode={sign_xor_mode!r}; expected {SIGN_XOR_D2!r} or {SIGN_XOR_D4!r}"
    )

HYB_HMUL = 0x61C86A4D
HYB_HADD = 0x85EBCA6B

# Exact E4M3FN byte -> float32 table
def _build_e4m3_f32_table() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sgn = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 15 and man == 7:
            lut[b] = 0.0
        elif exp == 0:
            lut[b] = sgn * (man / 8.0) * (2.0 ** -6)
        else:
            lut[b] = sgn * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return lut

E4M3_F32 = _build_e4m3_f32_table()

# K32_PERM matching production PrepA & QMMA m16n8k32
K32_PERM_LIST = []
for _t4 in range(4):
    K32_PERM_LIST.extend(list(range(_t4 * 4, _t4 * 4 + 4)))
    K32_PERM_LIST.extend(list(range(16 + _t4 * 4, 16 + _t4 * 4 + 4)))

_H128_CACHE: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}
_K32_CACHE: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}


def get_h128(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (device, dtype)
    if key not in _H128_CACHE:
        H = torch.tensor([[1.0]], dtype=torch.float64)
        for _ in range(7):
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        _H128_CACHE[key] = (H / math.sqrt(128.0)).to(device=device, dtype=dtype).contiguous()
    return _H128_CACHE[key]


def fwht128_torch(X: torch.Tensor) -> torch.Tensor:
    """Apply normalized orthogonal FWHT128 along the last dimension (preserving FP64 inputs)."""
    orig_shape = X.shape
    if orig_shape[-1] % 128 != 0:
        raise ValueError(f"fwht128_torch requires last dimension % 128 == 0, got {orig_shape[-1]}")
    work_dtype = torch.float64 if X.dtype == torch.float64 else torch.float32
    H = get_h128(X.device, dtype=work_dtype)
    return (X.to(dtype=work_dtype).reshape(-1, 128) @ H).reshape(orig_shape)



# Exact 128-elem PrepA / DecW2 permutation matching b3_k32_perm_warp4 (applied ONCE after FWHT128!)
def _build_k32_perm_128_idx() -> list[int]:
    idx = [0] * 128
    for lane in range(32):
        block = lane >> 3
        word = lane & 7
        src_lo = (block << 3) | (word & 4) | ((word & 1) ^ ((word >> 2) & 1))
        src_hi = src_lo | 2
        if (word & 2) == 0:
            vals = (src_lo * 4 + 0, src_lo * 4 + 1, src_hi * 4 + 0, src_hi * 4 + 1)
        else:
            vals = (src_lo * 4 + 2, src_lo * 4 + 3, src_hi * 4 + 2, src_hi * 4 + 3)
        for j, s_i in enumerate(vals):
            idx[lane * 4 + j] = s_i
    return idx

K32_PERM_128_LIST = _build_k32_perm_128_idx()
_K32_128_CACHE: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}


def get_k32_perm_128(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    if device not in _K32_128_CACHE:
        p = torch.tensor(K32_PERM_128_LIST, dtype=torch.long, device=device)
        inv = torch.argsort(p)
        _K32_128_CACHE[device] = (p, inv)
    return _K32_128_CACHE[device]


def fwht128_k32perm_torch(X: torch.Tensor) -> torch.Tensor:
    """Apply FWHT128 -> K32_PERM ONCE along last dim (exact PrepA/DecW2 hardware coordinates)."""
    Y = fwht128_torch(X)
    p128, _ = get_k32_perm_128(Y.device)
    orig = Y.shape
    return Y.reshape(-1, 128)[:, p128].reshape(orig)


def inv_fwht128_k32perm_torch(Y: torch.Tensor) -> torch.Tensor:
    """Inverse of fwht128_k32perm_torch: K32_PERM^{-1} -> FWHT128 along last dim."""
    _, inv128 = get_k32_perm_128(Y.device)
    orig = Y.shape
    if orig[-1] % 128 != 0:
        raise ValueError(f"inv_fwht128_k32perm_torch requires last dimension % 128 == 0, got {orig[-1]}")
    work_dtype = torch.float64 if Y.dtype == torch.float64 else torch.float32
    Z = Y.to(dtype=work_dtype).reshape(-1, 128)[:, inv128].reshape(orig)
    return fwht128_torch(Z)


def get_k32_perm(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    if device not in _K32_CACHE:
        p = torch.tensor(K32_PERM_LIST, dtype=torch.long, device=device)
        inv = torch.argsort(p)
        _K32_CACHE[device] = (p, inv)
    return _K32_CACHE[device]


def _e4m3_lut_rms(lut_u16: np.ndarray) -> float:
    b0 = (lut_u16 & 0xFF).astype(np.int32)
    b1 = ((lut_u16 >> 8) & 0xFF).astype(np.int32)
    vals = np.concatenate([E4M3_F32[b0], E4M3_F32[b1]]).astype(np.float64)
    return float(np.sqrt(np.mean(vals * vals)))


def _assert_no_e4m3_nan(lut_u16: np.ndarray, name: str) -> None:
    u8 = lut_u16.view(np.uint8)
    if bool(np.any((u8 & 0x7F) == 0x7F)):
        raise ValueError(f"E4M3 NaN byte detected in {name}!")


DEFAULT_TURBO_CU_PATH = Path(__file__).resolve().parent / "cuda" / "bvt4_l16_turbo_prod.cu"


def default_luts_dir() -> Path:
    """Resolve bundled canonical BVT v4 LUT directory (`src/bvt/luts/`)."""
    try:
        res = importlib_resources.files(__package__ or "bvt").joinpath("luts")
        p = Path(str(res))
        if p.is_dir():
            return p
    except Exception:
        pass
    return Path(__file__).resolve().parent / "luts"


def compile_l16_turbo_so(
    out_so: str | Path,
    *,
    cu_path: str | Path = DEFAULT_TURBO_CU_PATH,
    arch: str = "sm_120a",
    nvcc: Optional[str] = None,
    extra_include_dirs: Tuple[str | Path, ...] = (),
) -> Path:
    """Compile `cuda/bvt4_l16_turbo_prod.cu` into a shared library `.so` for `BvtV4EncoderContext`."""
    nvcc_bin = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if not nvcc_bin:
        raise FileNotFoundError("nvcc not found on PATH; pass nvcc=... or set NVCC env var")
    out_p = Path(out_so)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(nvcc_bin), "-O3", f"-arch={arch}"]
    for inc in extra_include_dirs:
        cmd.append(f"-I{inc}")
    cmd += ["-shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(out_p)]
    subprocess.run(cmd, check=True)
    return out_p


def load_bvt_v4_luts(luts_dir: str | Path | None = None) -> Dict[str, Any]:
    ld = Path(luts_dir) if luts_dir is not None else default_luts_dir()
    p1_8k = np.load(ld / "canonical_hyb_8k_d2_u16.npy").astype(np.uint16, copy=False)
    p1_4k = np.load(ld / "canonical_hyb_4k_d4_u16.npy").astype(np.uint16, copy=False)
    _assert_no_e4m3_nan(p1_8k, "P1_8K_D2")
    _assert_no_e4m3_nan(p1_4k, "P1_4K_D4")
    sha_8k = hashlib.sha256(p1_8k.tobytes()).hexdigest()
    sha_4k = hashlib.sha256(p1_4k.tobytes()).hexdigest()
    if sha_8k != SHA256_P1_8K_D2:
        raise ValueError(f"P1_8K_D2 SHA-256 mismatch: {sha_8k} != {SHA256_P1_8K_D2}")
    if sha_4k != SHA256_P1_4K_D4:
        raise ValueError(f"P1_4K_D4 SHA-256 mismatch: {sha_4k} != {SHA256_P1_4K_D4}")
    out: Dict[str, Any] = {
        "p1_8k_d2_u16": p1_8k,
        "p1_8k_d2_rms": _e4m3_lut_rms(p1_8k),
        "p1_8k_d2_sha256": sha_8k,
        "p1_4k_d4_u16": p1_4k,
        "p1_4k_d4_rms": _e4m3_lut_rms(p1_4k),
        "p1_4k_d4_sha256": sha_4k,
    }
    p2_path = ld / "canonical_p2_4k_d4_u16.npy"
    if p2_path.is_file():
        p2_4k, p2_rms, p2_sha = load_p2_4k_d4_lut(p2_path)
        out["p2_4k_d4_u16"] = p2_4k
        out["p2_4k_d4_rms"] = p2_rms
        out["p2_4k_d4_sha256"] = p2_sha
    return out


def load_bvt4_ultra_lib(so_path: str | Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    lib.bvt4_ultra_encode_cuda.argtypes = [
        ctypes.c_int,     # mode (1=HYB_8K_D2, 0=HYB_4K_D4)
        ctypes.c_int,     # k_step
        ctypes.c_int,     # s_bits
        ctypes.c_void_p,  # target
        ctypes.c_void_p,  # h_diag
        ctypes.c_void_p,  # g_lut_u16
        ctypes.c_void_p,  # g_bp_scratch
        ctypes.c_void_p,  # q_out
        ctypes.c_void_p,  # v_out
        ctypes.c_void_p,  # direct_closed_cnt
        ctypes.c_int,     # N
        ctypes.c_int,     # grid_ctas
        ctypes.c_int,     # h_per_row
        ctypes.c_int,     # mode_halo
        ctypes.c_int,     # top_k_fallback
        ctypes.c_float,   # lut_rms
        ctypes.c_void_p,  # stream
    ]
    lib.bvt4_ultra_encode_cuda.restype = ctypes.c_int
    return lib


def pack_vsteps_to_n32k64_u8(
    v_blocks: np.ndarray,
    rate_id: int,
    s_bits: int | None = None,
) -> np.ndarray:
    """Vectorized bit-exact packer from `bvt4_l16_turbo_prod.cu` `v_out` -> frozen (N32, K64) superblocks.

    v_blocks: uint8 array of shape [n_n32, n_k32, 8, 64] (n_k32 must be even; pads odd k32_b with 0).
    For each 64-pair ring, `bvt4_l16_turbo_prod.cu` places v[p] at bit p*k_step with win(p) covering
    [(p*k_step - s_bits) .. (p*k_step + k_step - 1)] mod (64*k_step).
    Rotating the circular 64*k_step bitstream LEFT by s_bits aligns win(p) to start at bit p*k_step,
    matching the frozen `bvt_v4_n32k64` decoder `_extract_n32k64_win` BIT-FOR-BIT (0.000e+00).
    Returns contiguous uint8 array of shape [n_n32, (n_k32+1)//2, 128*k_step].
    """
    k_step = RATE_KSTEP[int(rate_id)]
    if s_bits is None:
        s_bits = RATE_SBITS_FLAGSHIP[int(rate_id)]
    if v_blocks.ndim != 4 or v_blocks.shape[2] != 8 or v_blocks.shape[3] != 64:
        raise ValueError(f"Expected v_blocks shape [n_n32, n_k32, 8, 64], got {v_blocks.shape}")
    n_n32, n_k32, _, _ = v_blocks.shape
    if n_k32 % 2 != 0:
        pad = np.zeros((n_n32, 1, 8, 64), dtype=np.uint8)
        v_blocks = np.concatenate([v_blocks, pad], axis=1)
        n_k32 += 1
    n_k64 = n_k32 // 2
    n_rings = n_n32 * n_k32 * 8
    ring_bits = 64 * k_step
    n_u16 = 4 * k_step  # 64*k_step / 16

    # Flatten rings to [n_rings, 64] uint64 and pack into [n_rings, n_u16] uint16 via exact bit shifts
    # Break into 64-bit chunks (max ring_bits = 512 = 8 uint64 words) for full vectorization!
    v_flat = (v_blocks.reshape(n_rings, 64).astype(np.uint64)) & np.uint64((1 << k_step) - 1)
    n_u64 = (ring_bits + 63) // 64
    words = np.zeros((n_rings, n_u64), dtype=np.uint64)
    # Place each pair p at rotated bit position ((p * k_step + s_bits) % ring_bits)
    # (rotating circular bitstream LEFT by s_bits moves bit b -> (b + s_bits) % ring_bits!)
    for p in range(64):
        b_dst = (p * k_step + s_bits) % ring_bits
        # Handle wrap-around across ring_bits boundary (at most 1 pair wraps!)
        if b_dst + k_step <= ring_bits:
            w_idx = b_dst >> 6
            sh = b_dst & 63
            vp = v_flat[:, p]
            words[:, w_idx] |= vp << np.uint64(sh)
            if sh + k_step > 64:
                words[:, w_idx + 1] |= vp >> np.uint64(64 - sh)
        else:
            lo_bits = ring_bits - b_dst
            vp = v_flat[:, p]
            vp_lo = vp & np.uint64((1 << lo_bits) - 1)
            vp_hi = vp >> np.uint64(lo_bits)
            # Low part goes at b_dst .. ring_bits-1
            w_idx = b_dst >> 6
            sh = b_dst & 63
            words[:, w_idx] |= vp_lo << np.uint64(sh)
            if sh + lo_bits > 64:
                words[:, w_idx + 1] |= vp_lo >> np.uint64(64 - sh)
            # High part wraps to bit 0 .. hi_bits-1
            words[:, 0] |= vp_hi

    # View [n_rings, n_u64] u64 as [n_rings, n_u64 * 4] u16, slice [:n_u16]
    u16_all = words.view(np.uint16)[:, :n_u16]  # [n_rings, 4*k_step]
    # Reshape to [n_n32, n_k64, 2 (a/b), 8 (r8), 4 (t4), k_step]
    u16_ab = u16_all.reshape(n_n32, n_k64, 2, 8, 4, k_step)
    # Transpose to [n_n32, n_k64, 8 (r8), 4 (t4), 2 (a/b), k_step] -> [n_n32, n_k64, 32 (lane), 2*k_step] u16
    lane_u16 = u16_ab.transpose(0, 1, 3, 4, 2, 5).reshape(n_n32, n_k64, 32, 2 * k_step)
    # Pair consecutive u16 -> u32: [n_n32, n_k64, 32, k_step] u32
    lane_w = (
        lane_u16[..., 0::2].astype(np.uint32)
        | (lane_u16[..., 1::2].astype(np.uint32) << np.uint32(16))
    )

    # Stripe across 128B cache-line chunks matching frozen `hyb_n32k64` coalesced vector loads
    sched = _KSTEP_STRIPE_SCHEDULE.get(k_step)
    if sched is None:
        raise ValueError(f"Unsupported k_step={k_step}")
    sb_u32 = 32 * k_step
    out_u32 = np.empty((n_n32, n_k64, sb_u32), dtype=np.uint32)
    for o0, o1, l0, l1 in sched:
        out_u32[:, :, o0:o1] = lane_w[:, :, :, l0:l1].reshape(n_n32, n_k64, o1 - o0)
    return np.ascontiguousarray(out_u32.view(np.uint8))



@torch.no_grad()
def pack_vsteps_to_n32k64_u8_gpu(v_blocks_g: torch.Tensor, rate_id: int, s_bits: int) -> np.ndarray:
    """Bit-exact PyTorch GPU packer (21x faster than CPU NumPy, verified bit-identical across all 6 rates).
    v_blocks_g: [B, n_n32, n_k32, 8, 64] uint8 on GPU -> [B, n_n32, n_k64, sb_bytes] uint8 on CPU.
    """
    k_step = RATE_KSTEP[int(rate_id)]
    if v_blocks_g.ndim != 5 or v_blocks_g.shape[3] != 8 or v_blocks_g.shape[4] != 64:
        raise ValueError(f"Expected v_blocks_g shape [B, n_n32, n_k32, 8, 64], got {tuple(v_blocks_g.shape)}")
    B, n_n32, n_k32, _, _ = v_blocks_g.shape
    if n_k32 % 2 == 1:
        pad = torch.zeros((B, n_n32, 1, 8, 64), dtype=torch.uint8, device=v_blocks_g.device)
        v_blocks_g = torch.cat([v_blocks_g, pad], dim=2)
        n_k32 += 1
    n_k64 = n_k32 // 2
    n_rings = B * n_n32 * n_k32 * 8
    ring_bits = 64 * k_step
    n_u16 = 4 * k_step
    n_u64 = (ring_bits + 63) // 64
    mask = (1 << k_step) - 1
    v_flat = v_blocks_g.reshape(n_rings, 64).to(torch.int64) & mask
    words = torch.zeros((n_rings, n_u64), dtype=torch.int64, device=v_blocks_g.device)
    for p in range(64):
        b_dst = (p * k_step + s_bits) % ring_bits
        vp = v_flat[:, p]
        if b_dst + k_step <= ring_bits:
            w_idx = b_dst >> 6
            sh = b_dst & 63
            words[:, w_idx] |= (vp << sh)
            if sh + k_step > 64:
                words[:, w_idx + 1] |= (vp >> (64 - sh))
        else:
            lo_bits = ring_bits - b_dst
            vp_lo = vp & ((1 << lo_bits) - 1)
            vp_hi = vp >> lo_bits
            w_idx = b_dst >> 6
            sh = b_dst & 63
            words[:, w_idx] |= (vp_lo << sh)
            if sh + lo_bits > 64:
                words[:, w_idx + 1] |= (vp_lo >> (64 - sh))
            words[:, 0] |= vp_hi

    u16_all = words.view(torch.uint16)[:, :n_u16]
    u16_ab = u16_all.reshape(B, n_n32, n_k64, 2, 8, 4, k_step)
    lane_u16 = u16_ab.permute(0, 1, 2, 4, 5, 3, 6).contiguous().reshape(B, n_n32, n_k64, 32, 2 * k_step)
    lane_w = lane_u16.view(torch.uint32)
    sched = _KSTEP_STRIPE_SCHEDULE.get(k_step)
    if sched is None:
        raise ValueError(f"Unsupported k_step={k_step}")
    sb_u32 = 32 * k_step
    out_u32 = torch.empty((B, n_n32, n_k64, sb_u32), dtype=torch.uint32, device=v_blocks_g.device)
    for o0, o1, l0, l1 in sched:
        out_u32[:, :, :, o0:o1] = lane_w[:, :, :, :, l0:l1].reshape(B, n_n32, n_k64, o1 - o0)
    return np.ascontiguousarray(out_u32.view(torch.uint8).cpu().numpy())


class BvtV4EncoderContext:
    """Reusable per-GPU context (scratch buffers + LUT tensors + CUDA stream)."""

    def __init__(
        self,
        device: torch.device,
        so_path: str | Path,
        luts_dir: str | Path | None = None,
        grid_ctas: int | None = None,
    ):
        self.device = device
        if grid_ctas is None:
            if device.type == "cuda" and torch.cuda.is_available():
                self.grid_ctas = int(torch.cuda.get_device_properties(device).multi_processor_count)
            else:
                self.grid_ctas = 188
        else:
            self.grid_ctas = int(grid_ctas)
        if self.grid_ctas <= 0:
            raise ValueError(f"grid_ctas must be positive, got {self.grid_ctas}")
        self.lib = load_bvt4_ultra_lib(so_path)
        self.luts = load_bvt_v4_luts(luts_dir)
        self.lut_8k_g = torch.from_numpy(self.luts["p1_8k_d2_u16"].view(np.int16)).to(device=device).view(torch.uint16).contiguous()
        self.lut_4k_g = torch.from_numpy(self.luts["p1_4k_d4_u16"].view(np.int16)).to(device=device).view(torch.uint16).contiguous()
        if "p2_4k_d4_u16" in self.luts:
            self.lut_p2_g: Optional[torch.Tensor] = (
                torch.from_numpy(self.luts["p2_4k_d4_u16"].view(np.int16))
                .to(device=device)
                .view(torch.uint16)
                .contiguous()
            )
            self.rms_p2: Optional[float] = float(self.luts["p2_4k_d4_rms"])
        else:
            self.lut_p2_g = None
            self.rms_p2 = None
        # Safe scratch for CTA-cooperative kernel (GMULT <= 2, S <= 2048 -> grid_ctas * 2 * 64 * 2048 bytes)
        self.bp_scratch = torch.empty((self.grid_ctas * 2 * 64 * 2048,), dtype=torch.uint8, device=device)
        self.cnt = torch.zeros((1,), dtype=torch.int32, device=device)
        self.k32_perm_t, self.k32_inv_t = get_k32_perm(device)

    def prep_ldlq(self, H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Strict trace-normalized LDLQ Cholesky prep (zero fixed 1e-5/1e-6 floor).

        Normalizes `Hr` by `max(mean(diag(Hr)), 1e-30)` in FP64 BEFORE Cholesky so that
        LDLQ error propagation and row-scale polish remain strictly scale-invariant across
        extreme Hessian dynamic ranges (e.g. Kimi-K3.1-Pro L12 post-SiTU `H_mid ~ 6.64e-7`).
        """
        Hd = H.double()
        mean_diag = float(torch.diagonal(Hd).mean().item())
        tr_safe = max(mean_diag, 1e-30)
        H_unit_d = Hd / tr_safe
        Hr_unit_d = fwht128_k32perm_torch(fwht128_k32perm_torch(H_unit_d).t()).t()
        Hr_unit_d = 0.5 * (Hr_unit_d + Hr_unit_d.t())
        Hr_unit_f = Hr_unit_d.float()
        L_f, info1 = torch.linalg.cholesky_ex(Hr_unit_f)
        if int(info1.item()) == 0:
            U_f, info2 = torch.linalg.cholesky_ex(torch.cholesky_inverse(L_f), upper=True)
        else:
            info2 = info1
        if int(info1.item()) == 0 and int(info2.item()) == 0 and torch.isfinite(U_f).all():
            U = U_f
            Hr = Hr_unit_f
        else:
            L = None
            eye_d = torch.eye(H.shape[0], device=H.device, dtype=torch.float64)
            for extra_rel in (0.0, 1e-4, 1e-3, 1e-2, 5e-2, 1.5e-1, 5e-1, 1.0):
                cand = Hr_unit_d if extra_rel == 0.0 else (Hr_unit_d + extra_rel * eye_d)
                L_c, info_c = torch.linalg.cholesky_ex(cand)
                if int(info_c.item()) == 0 and bool(torch.isfinite(L_c).all()):
                    L = L_c
                    Hr_unit_d = cand
                    break
            if L is None:
                Hr_unit_d = eye_d
                L = eye_d
            U = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True).float()
            Hr = Hr_unit_d.float()
        K = H.shape[0]
        n_blk = K // 32
        h_rings = []
        for b in range(n_blk):
            d = torch.diagonal(U[b * 32 : (b + 1) * 32, b * 32 : (b + 1) * 32]).clamp_min(1e-6)
            w_k = 1.0 / (d * d)
            h_rings.append(w_k[self.k32_perm_t].view(4, 1, 8).expand(4, 4, 8).contiguous().view(128))
        return U, Hr.float(), h_rings

    def prep_ldlq_batch(self, H_list: list[torch.Tensor]) -> list[Tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]]:
        """Batched trace-normalized FP32-first LDLQ Cholesky with per-index strict FP64 fallback."""
        B = len(H_list)
        if B == 1:
            return [self.prep_ldlq(H_list[0])]
        # Normalize each Hessian in FP64 BEFORE casting to FP32 so sub-1e-6 Hessians never underflow!
        H_unit_list = []
        for h in H_list:
            hd = h.double()
            tr_safe = max(float(torch.diagonal(hd).mean().item()), 1e-30)
            H_unit_list.append((hd / tr_safe).float())
        H_b = torch.stack(H_unit_list, dim=0)
        Hr_b = fwht128_k32perm_torch(fwht128_k32perm_torch(H_b).transpose(-1, -2)).transpose(-1, -2)
        Hr_b = 0.5 * (Hr_b + Hr_b.transpose(-1, -2))
        L_b, info1 = torch.linalg.cholesky_ex(Hr_b)
        bad1 = info1 != 0
        if bool(bad1.all().item()):
            return [self.prep_ldlq(h) for h in H_list]
        # Replace failed Cholesky slots with identity so cholesky_inverse succeeds cleanly on good indices
        if bool(bad1.any().item()):
            eye = torch.eye(H_b.shape[-1], device=H_b.device, dtype=torch.float32)
            L_safe = torch.where(bad1[:, None, None], eye.unsqueeze(0), L_b)
        else:
            L_safe = L_b
        U_b, info2 = torch.linalg.cholesky_ex(torch.cholesky_inverse(L_safe), upper=True)
        finite_ok = torch.isfinite(U_b).all(dim=(-1, -2))
        bad_mask = bad1 | (info2 != 0) | (~finite_ok)

        K = H_b.shape[-1]
        n_blk = K // 32
        diag_u = torch.diagonal(U_b, dim1=-2, dim2=-1).clamp_min(1e-6)
        wk_all = (1.0 / (diag_u * diag_u)).view(B, n_blk, 32)[:, :, self.k32_perm_t]
        wk_rings = wk_all.view(B, n_blk, 4, 1, 8).expand(B, n_blk, 4, 4, 8).contiguous().view(B, n_blk, 128)

        bad_indices = set(bad_mask.nonzero(as_tuple=False).reshape(-1).cpu().tolist()) if bool(bad_mask.any().item()) else set()
        out: list[Tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]] = []
        for i in range(B):
            if i in bad_indices:
                out.append(self.prep_ldlq(H_list[i]))
            else:
                out.append((U_b[i], Hr_b[i], [wk_rings[i, b] for b in range(n_blk)]))
        return out

    def encode_matrix_n32k64(
        self,
        W: torch.Tensor,
        rate_id: int,
        H: torch.Tensor | None = None,
        ldlq_prepped: Tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]] | None = None,
        *,
        scale_iters: int = 2,
        mode_halo: int = 1,
        s_bits_map: Dict[int, int] = RATE_SBITS_FLAGSHIP,
        sign_xor_mode: str = SIGN_XOR_D2,
    ) -> Dict[str, Any]:
        """Encode W [N, K] into frozen (N32, K64) superblocks with exact blk_K=32 LDLQ.

        Returns dict with:
          - codes_u8: np.ndarray [N//32, K//64, SB_BYTES] uint8
          - row_scale_fp16: torch.Tensor [N] float16 (on CPU)
          - W_hat: torch.Tensor [N, K] float32 (on device, inverse-FWHT128 reconstructed from exact FP16 row_scale)
          - W_hat_h: torch.Tensor [N, K] float32 (on device, FWHT128 domain reconstructed from exact FP16 row_scale)
          - direct_closed_frac: float
        """
        dev = self.device
        N, K = int(W.shape[0]), int(W.shape[1])
        if N % 32 != 0 or K % 64 != 0:
            raise ValueError(f"Shape ({N}, {K}) must satisfy N%32==0 and K%64==0")
        ks = RATE_KSTEP[int(rate_id)]
        sb = int(s_bits_map[int(rate_id)])
        is_d2 = _validate_sign_xor_mode(sign_xor_mode)
        mode = 1 if is_d2 else 0
        lut_g = self.lut_8k_g if is_d2 else self.lut_4k_g
        lut_rms = float(self.luts["p1_8k_d2_rms"] if is_d2 else self.luts["p1_4k_d4_rms"])

        if ldlq_prepped is not None:
            U, Hr, h_rings = ldlq_prepped
        else:
            if H is None:
                raise ValueError("Provide either ldlq_prepped or H")
            U, Hr, h_rings = self.prep_ldlq(H.to(dev))

        W_h = fwht128_k32perm_torch(W.to(dev, dtype=torch.float32))
        n_n32 = N // 32
        n_blk = K // 32
        s = W_h.pow(2).mean(dim=1).sqrt().clamp_min(1e-8)
        Q_unit = torch.empty_like(W_h)
        Q_scaled = torch.empty_like(W_h)
        v_all_g = torch.empty((n_blk, n_n32 * 8, 64), dtype=torch.uint8, device=dev)
        Q_r = torch.empty((n_n32 * 8, 128), dtype=torch.float32, device=dev)

        n_rings_tot = n_blk * n_n32 * 8
        with torch.cuda.device(dev):
            stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
            for it in range(scale_iters):
                is_last = (it == scale_iters - 1)
                if is_last:
                    self.cnt.zero_()
                W_work = W_h.clone()
                for b in range(n_blk):
                    c0, c1 = b * 32, (b + 1) * 32
                    B_sc = W_work[:, c0:c1] / s[:, None]
                    R_in = B_sc[:, self.k32_perm_t].view(n_n32, 4, 8, 4, 8).permute(0, 2, 3, 1, 4).contiguous().view(-1, 128)
                    v_ptr = ctypes.c_void_p(v_all_g[b].data_ptr()) if is_last else None
                    rc = self.lib.bvt4_ultra_encode_cuda(
                        mode, ks, sb,
                        ctypes.c_void_p(R_in.data_ptr()),
                        ctypes.c_void_p(h_rings[b].data_ptr()),
                        ctypes.c_void_p(lut_g.data_ptr()),
                        ctypes.c_void_p(self.bp_scratch.data_ptr()),
                        ctypes.c_void_p(Q_r.data_ptr()),
                        v_ptr,
                        ctypes.c_void_p(self.cnt.data_ptr()) if is_last else None,
                        n_n32 * 8, self.grid_ctas, 0, int(mode_halo), 1, lut_rms, stream,
                    )
                    if rc != 0:
                        raise RuntimeError(f"bvt4_ultra_encode_cuda failed rc={rc}")
                    Qp = Q_r.view(n_n32, 8, 4, 4, 8).permute(0, 3, 1, 2, 4).contiguous().view(N, 32)[:, self.k32_inv_t]
                    Q_unit[:, c0:c1] = Qp
                    Q_blk = Qp * s[:, None]
                    Q_scaled[:, c0:c1] = Q_blk
                    if b + 1 < n_blk:
                        err = W_work[:, c0:c1] - Q_blk
                        err_u = torch.linalg.solve_triangular(U[c0:c1, c0:c1].t(), err.t(), upper=False).t()
                        W_work[:, c1:] -= err_u @ U[c0:c1, c1:]
                QH = Q_scaled @ Hr
                ratio = ((W_h * QH).sum(dim=1) / (Q_scaled * QH).sum(dim=1).clamp_min(1e-12)).clamp(0.5, 2.0)
                s = s * ratio

        # Exact hardware row_scale_fp16 = clamp_min(s / lut_rms, FLARE_RS_MIN) in FP16!
        # Reconstruct exact W_hat_h = (Q_unit * lut_rms) * row_scale_fp16 so bit-exact roundtrip == 0.0!
        rs_fp16_g = (s / lut_rms).clamp_min(FLARE_RS_MIN).to(torch.float16)
        W_hat_h = (Q_unit * lut_rms) * rs_fp16_g.float()[:, None]
        W_hat = inv_fwht128_k32perm_torch(W_hat_h)
        direct_closed_frac = float(self.cnt.item()) / float(max(n_rings_tot, 1))

        # Pack v_all_g [n_blk, n_n32*8, 64] -> [n_n32, n_blk, 8, 64] -> N32K64 superblocks
        v_g_ord = v_all_g.view(1, n_blk, n_n32, 8, 64).permute(0, 2, 1, 3, 4).contiguous()
        codes_u8 = pack_vsteps_to_n32k64_u8_gpu(v_g_ord, rate_id=int(rate_id), s_bits=sb)[0]
        return {
            "codes_u8": codes_u8,
            "row_scale_fp16": rs_fp16_g.cpu(),
            "W_hat": W_hat,
            "W_hat_h": W_hat_h,
            "direct_closed_frac": direct_closed_frac,
        }


def precompute_ldlq_propagation_G(U_b: torch.Tensor) -> torch.Tensor:
    """Precompute G_b [B, K-32, K] where G_b[:, b*32:(b+1)*32, (b+1)*32:] = U_bb^{-1} @ U_{b, b+1:}.

    Replaces (K//32 - 1) inner-loop `solve_triangular` calls per scale iteration with a single
    batched triangular inversion + batched GEMM before the column loop.
    """
    if U_b.ndim != 3 or U_b.shape[1] != U_b.shape[2]:
        raise ValueError(f"U_b must have shape [B, K, K], got {tuple(U_b.shape)}")
    B, K, _ = U_b.shape
    if K < 64 or K % 32 != 0:
        raise ValueError(f"precompute_ldlq_propagation_G requires K >= 64 and K % 32 == 0, got K={K}")
    n_blk = K // 32
    n_m1 = n_blk - 1
    dev = U_b.device
    U_blk = U_b[:, :-32, :].view(B, n_m1, 32, n_blk, 32)
    idx_b = torch.arange(n_m1, device=dev)
    U_diag = U_blk[:, idx_b, :, idx_b, :].transpose(0, 1).contiguous()
    eye32 = torch.eye(32, device=dev, dtype=U_b.dtype).view(1, 1, 32, 32).expand(B, n_m1, 32, 32)
    U_diag_inv = torch.linalg.solve_triangular(U_diag, eye32, upper=True)
    return torch.bmm(
        U_diag_inv.reshape(B * n_m1, 32, 32),
        U_b[:, :-32, :].reshape(B * n_m1, 32, K),
    ).reshape(B, K - 32, K)


def encode_batch_matrices_n32k64(
    ctx: BvtV4EncoderContext,
    W_list: list[torch.Tensor],
    rate_id: int,
    ldlq_list: list[Tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]],
    row_w_list: list[torch.Tensor] | None = None,
    *,
    scale_iters: int = 2,
    mode_halo: int = 1,
    s_bits_map: Dict[int, int] = RATE_SBITS_FLAGSHIP,
    sign_xor_mode: str = SIGN_XOR_D2,
    use_precomp_G: bool = True,
) -> list[Dict[str, Any]]:
    """Bit-exact batched same-rate (N32, K64) encoder using h_per_row=1 for 100% 188-SM saturation.

    All W in W_list must share shape [N, K] and rate_id, while each matrix keeps its own
    per-expert Hessian (U_i, Hr_i, h_rings_i) and optional Output-Fisher row weights `row_w_list[i]` (`[N]`)!
    """
    B = len(W_list)
    if B < 1:
        raise ValueError("W_list must be non-empty")
    is_d2 = _validate_sign_xor_mode(sign_xor_mode)
    if B == 1 and row_w_list is None:
        return [ctx.encode_matrix_n32k64(
            W_list[0], rate_id, ldlq_prepped=ldlq_list[0],
            scale_iters=scale_iters, mode_halo=mode_halo,
            s_bits_map=s_bits_map, sign_xor_mode=sign_xor_mode,
        )]
    dev = ctx.device
    N, K = int(W_list[0].shape[0]), int(W_list[0].shape[1])
    if N % 32 != 0 or K % 64 != 0:
        raise ValueError(f"Shape ({N}, {K}) must satisfy N%32==0 and K%64==0")
    ks = RATE_KSTEP[int(rate_id)]
    sb = int(s_bits_map[int(rate_id)])
    mode = 1 if is_d2 else 0
    lut_g = ctx.lut_8k_g if is_d2 else ctx.lut_4k_g
    lut_rms = float(ctx.luts["p1_8k_d2_rms"] if is_d2 else ctx.luts["p1_4k_d4_rms"])

    n_n32 = N // 32
    n_blk = K // 32
    n_rings_one = n_n32 * 8
    n_rings_batch = B * n_rings_one

    W_h = torch.stack([fwht128_k32perm_torch(w.to(dev, dtype=torch.float32)) for w in W_list], dim=0)  # [B, N, K]
    U_b = torch.stack([x[0] for x in ldlq_list], dim=0)   # [B, K, K]
    Hr_b = torch.stack([x[1] for x in ldlq_list], dim=0)  # [B, K, K]

    # Build h_diag_batch[b]: [B * n_rings_one, 128] (optionally modulated by per-row Output-Fisher weights!)
    h_batch = []
    if row_w_list is not None:
        if len(row_w_list) != B:
            raise ValueError(f"row_w_list length {len(row_w_list)} != batch size {B}")
        rw_b = torch.stack([rw.to(dev, dtype=torch.float32) for rw in row_w_list], dim=0)  # [B, N]
        rw_ring = (
            rw_b.view(B, n_n32, 4, 8)
            .permute(0, 1, 3, 2)
            .contiguous()
            .view(B, n_rings_one, 1, 4, 1)
        )
        for b in range(n_blk):
            hb = torch.stack([x[2][b] for x in ldlq_list], dim=0).view(B, 1, 4, 4, 8)
            h_batch.append((hb * rw_ring).contiguous().view(n_rings_batch, 128))
    else:
        for b in range(n_blk):
            hb = torch.stack([x[2][b] for x in ldlq_list], dim=0)  # [B, 128]
            h_batch.append(hb[:, None, :].expand(B, n_rings_one, 128).contiguous().view(n_rings_batch, 128))

    s = W_h.pow(2).mean(dim=2).sqrt().clamp_min(1e-8)  # [B, N]
    Q_unit = torch.empty_like(W_h)
    Q_scaled = torch.empty_like(W_h)
    v_all_g = torch.empty((n_blk, n_rings_batch, 64), dtype=torch.uint8, device=dev)
    Q_r = torch.empty((n_rings_batch, 128), dtype=torch.float32, device=dev)

    G_b = precompute_ldlq_propagation_G(U_b) if use_precomp_G else None
    n_rings_tot = n_blk * n_rings_batch
    with torch.cuda.device(dev):
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        for it in range(scale_iters):
            is_last = (it == scale_iters - 1)
            if is_last:
                ctx.cnt.zero_()
            W_work = W_h.clone()
            s_u = s[:, :, None]
            inv_s_u = 1.0 / s_u
            for b in range(n_blk):
                c0, c1 = b * 32, (b + 1) * 32
                B_sc = W_work[:, :, c0:c1] * inv_s_u  # [B, N, 32]
                R_in = (
                    B_sc[:, :, ctx.k32_perm_t]
                    .view(B, n_n32, 4, 8, 4, 8)
                    .permute(0, 1, 3, 4, 2, 5)
                    .contiguous()
                    .view(n_rings_batch, 128)
                )
                v_ptr = ctypes.c_void_p(v_all_g[b].data_ptr()) if is_last else None
                rc = ctx.lib.bvt4_ultra_encode_cuda(
                    mode, ks, sb,
                    ctypes.c_void_p(R_in.data_ptr()),
                    ctypes.c_void_p(h_batch[b].data_ptr()),
                    ctypes.c_void_p(lut_g.data_ptr()),
                    ctypes.c_void_p(ctx.bp_scratch.data_ptr()),
                    ctypes.c_void_p(Q_r.data_ptr()),
                    v_ptr,
                    ctypes.c_void_p(ctx.cnt.data_ptr()) if is_last else None,
                    n_rings_batch, ctx.grid_ctas, 1, int(mode_halo), 1, lut_rms, stream,
                )
                if rc != 0:
                    raise RuntimeError(f"bvt4_ultra_encode_cuda(batch) failed rc={rc}")
                Qp = (
                    Q_r.view(B, n_n32, 8, 4, 4, 8)
                    .permute(0, 1, 4, 2, 3, 5)
                    .contiguous()
                    .view(B, N, 32)[:, :, ctx.k32_inv_t]
                )
                Q_unit[:, :, c0:c1] = Qp
                Q_blk = Qp * s_u
                Q_scaled[:, :, c0:c1] = Q_blk
                if b + 1 < n_blk:
                    err = W_work[:, :, c0:c1] - Q_blk  # [B, N, 32]
                    if G_b is not None:
                        W_work[:, :, c1:].baddbmm_(err, G_b[:, c0:c1, c1:], beta=1.0, alpha=-1.0)
                    else:
                        err_u = torch.linalg.solve_triangular(
                            U_b[:, c0:c1, c0:c1].transpose(-1, -2),
                            err.transpose(-1, -2),
                            upper=False,
                        ).transpose(-1, -2)
                        W_work[:, :, c1:] -= torch.bmm(err_u, U_b[:, c0:c1, c1:])
            QH = torch.bmm(Q_scaled, Hr_b)
            ratio = ((W_h * QH).sum(dim=2) / (Q_scaled * QH).sum(dim=2).clamp_min(1e-12)).clamp(0.5, 2.0)
            s = s * ratio

    rs_fp16_g = (s / lut_rms).clamp_min(FLARE_RS_MIN).to(torch.float16)  # [B, N]
    W_hat_h = (Q_unit * lut_rms) * rs_fp16_g.float()[:, :, None]
    W_hat = inv_fwht128_k32perm_torch(W_hat_h)
    direct_closed_frac = float(ctx.cnt.item()) / float(max(n_rings_tot, 1))

    # Pack v_all_g [n_blk, B, n_n32, 8, 64] -> GPU bit-pack [B, n_n32, n_k64, sb_bytes] in ~60 ms!
    v_g_ord = v_all_g.view(n_blk, B, n_n32, 8, 64).permute(1, 2, 0, 3, 4).contiguous()
    codes_all = pack_vsteps_to_n32k64_u8_gpu(v_g_ord, rate_id=int(rate_id), s_bits=sb)
    rs_cpu = rs_fp16_g.cpu()
    results = []
    for i in range(B):
        results.append({
            "codes_u8": codes_all[i],
            "row_scale_fp16": rs_cpu[i],
            "W_hat": W_hat[i],
            "W_hat_h": W_hat_h[i],
            "direct_closed_frac": direct_closed_frac,
        })
    return results


def load_p2_4k_d4_lut(p2_npy: str | Path | None = None) -> Tuple[np.ndarray, float, str]:
    p2_path = Path(p2_npy) if p2_npy is not None else (default_luts_dir() / "canonical_p2_4k_d4_u16.npy")
    arr = np.load(p2_path).astype(np.uint16, copy=False)
    _assert_no_e4m3_nan(arr, "P2_4K_D4")
    sha = hashlib.sha256(arr.tobytes()).hexdigest()
    if sha != SHA256_P2_4K_D4:
        raise ValueError(f"P2_4K_D4 SHA-256 mismatch: {sha} != {SHA256_P2_4K_D4}")
    return arr, _e4m3_lut_rms(arr), sha


def pack_coupled_vernier_n32k64(
    v1_blocks: np.ndarray,
    v2_blocks: np.ndarray,
    rate_id: int,
    *,
    s_bits_map: Dict[int, int] = RATE_SBITS_FLAGSHIP,
) -> np.ndarray:
    """Bit-exact CPU packer for all 4 canonical dual-plane Vernier rates (`12, 8, 9, 10`).

    Packs plane-1 `v1_blocks` (`[n_n32, n_k32, 8, 64]`) at `spec.r_hi` and plane-2 `v2_blocks`
    at `spec.r_lo`, concatenating them along the superblock byte axis into
    `[n_n32, (n_k32 + 1) // 2, spec.sb_bytes]`:
      - `12: R450_DUAL2` (`R250 + R200`, `1152 B/SB`, `delta=2`, `sfb_lo=125`)
      - ` 8: R500_DUAL2` (`R250 + R250`, `1280 B/SB`, `delta=2`, `sfb_lo=125`)
      - ` 9: R550_DUAL2` (`R300 + R250`, `1408 B/SB`, `delta=3`, `sfb_lo=124`)
      - `10: R600_DUAL2` (`R300 + R300`, `1536 B/SB`, `delta=3`, `sfb_lo=124`)
    """
    rid = int(rate_id)
    if rid not in VERNIER_RATE_SPECS:
        raise ValueError(f"Unsupported Vernier rate_id={rate_id}; expected one of {VERNIER_RATE_IDS}")
    spec = VERNIER_RATE_SPECS[rid]
    sb_hi = pack_vsteps_to_n32k64_u8(v1_blocks, rate_id=spec.r_hi, s_bits=int(s_bits_map[spec.r_hi]))
    sb_lo = pack_vsteps_to_n32k64_u8(v2_blocks, rate_id=spec.r_lo, s_bits=int(s_bits_map[spec.r_lo]))
    out = np.ascontiguousarray(np.concatenate([sb_hi, sb_lo], axis=-1))
    if out.shape[-1] != spec.sb_bytes:
        raise ValueError(f"Packed Vernier SB bytes {out.shape[-1]} != expected {spec.sb_bytes}")
    return out


@torch.no_grad()
def pack_coupled_vernier_n32k64_gpu(
    v1_blocks_g: torch.Tensor,
    v2_blocks_g: torch.Tensor,
    rate_id: int,
    *,
    s_bits_map: Dict[int, int] = RATE_SBITS_FLAGSHIP,
) -> np.ndarray:
    """Bit-exact PyTorch CPU/GPU batched packer for all 4 canonical dual-plane Vernier rates (`12, 8, 9, 10`).

    Inputs: `[B, n_n32, n_k32, 8, 64]` uint8 -> `[B, n_n32, n_k64, spec.sb_bytes]` uint8 on CPU.
    """
    rid = int(rate_id)
    if rid not in VERNIER_RATE_SPECS:
        raise ValueError(f"Unsupported Vernier rate_id={rate_id}; expected one of {VERNIER_RATE_IDS}")
    spec = VERNIER_RATE_SPECS[rid]
    sb_hi = pack_vsteps_to_n32k64_u8_gpu(v1_blocks_g, rate_id=spec.r_hi, s_bits=int(s_bits_map[spec.r_hi]))
    sb_lo = pack_vsteps_to_n32k64_u8_gpu(v2_blocks_g, rate_id=spec.r_lo, s_bits=int(s_bits_map[spec.r_lo]))
    out = np.ascontiguousarray(np.concatenate([sb_hi, sb_lo], axis=-1))
    if out.shape[-1] != spec.sb_bytes:
        raise ValueError(f"Packed Vernier SB bytes {out.shape[-1]} != expected {spec.sb_bytes}")
    return out


def encode_coupled_vernier_n32k64(
    ctx: BvtV4EncoderContext,
    W: torch.Tensor,
    rate_id: int,
    ldlq_prepped: Tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]],
    lut_p2_g: torch.Tensor,
    rms_p2: float,
    row_w: torch.Tensor | None = None,
    *,
    scale_iters: int = 2,
    mode_halo: int = 1,
    s_bits_map: Dict[int, int] = RATE_SBITS_FLAGSHIP,
) -> Dict[str, Any]:
    """Coupled per-block (blk_K=32, N32K64) 2-plane hardware UE8M0 Vernier across all 4 rates.

    Supports all 4 canonical dual-plane Vernier rates with `sign_xor_mode="pair_msb_swap"` and
    `[P1_4K_D4 (89f771da...) | P2_4K_D4 (2ec820ec...)]`:
      - `12: R450_DUAL2` (`R250 + R200`, `1152 B/SB`, `delta=2`, `sfb_lo=125`, `scale=0.25`)
      - ` 8: R500_DUAL2` (`R250 + R250`, `1280 B/SB`, `delta=2`, `sfb_lo=125`, `scale=0.25`)
      - ` 9: R550_DUAL2` (`R300 + R250`, `1408 B/SB`, `delta=3`, `sfb_lo=124`, `scale=0.125`)
      - `10: R600_DUAL2` (`R300 + R300`, `1536 B/SB`, `delta=3`, `sfb_lo=124`, `scale=0.125`)
    and optional per-row Output-Fisher weights `row_w` (`[N]`, using `h_per_row=1`).
    """
    rid = int(rate_id)
    if rid not in VERNIER_RATE_SPECS:
        raise ValueError(f"Unsupported Vernier rate_id={rate_id}; expected one of {VERNIER_RATE_IDS}")
    spec = VERNIER_RATE_SPECS[rid]
    r_hi, r_lo = spec.r_hi, spec.r_lo
    ks1, sb1 = RATE_KSTEP[r_hi], int(s_bits_map[r_hi])
    ks2, sb2 = RATE_KSTEP[r_lo], int(s_bits_map[r_lo])

    dev = ctx.device
    N, K = int(W.shape[0]), int(W.shape[1])
    if N % 32 != 0 or K % 64 != 0:
        raise ValueError(f"Shape ({N}, {K}) must satisfy N%32==0 and K%64==0")
    U, Hr, h_rings = ldlq_prepped
    rms1 = float(ctx.luts["p1_4k_d4_rms"])
    p2_scale = spec.scale * (float(rms_p2) / rms1)  # exact hardware 2^(-delta) scale ratio

    W_h = fwht128_k32perm_torch(W.to(dev, dtype=torch.float32))
    n_n32 = N // 32
    n_blk = K // 32
    n_rings = n_n32 * 8
    use_h_per_row = 1 if row_w is not None else 0
    if row_w is not None:
        rw_ring = (
            row_w.to(dev, dtype=torch.float32)
            .view(n_n32, 4, 8)
            .permute(0, 2, 1)
            .contiguous()
            .view(n_rings, 1, 4, 1)
        )
        h_eff_rings = [
            (h_rings[b].view(1, 4, 4, 8) * rw_ring).contiguous().view(n_rings, 128)
            for b in range(n_blk)
        ]
    else:
        h_eff_rings = h_rings

    s = W_h.pow(2).mean(dim=1).sqrt().clamp_min(1e-8)
    Q_unit = torch.empty_like(W_h)
    Q_scaled = torch.empty_like(W_h)
    v1_g = torch.empty((n_blk, n_rings, 64), dtype=torch.uint8, device=dev)
    v2_g = torch.empty((n_blk, n_rings, 64), dtype=torch.uint8, device=dev)
    Q1_r = torch.empty((n_rings, 128), dtype=torch.float32, device=dev)
    Q2_r = torch.empty((n_rings, 128), dtype=torch.float32, device=dev)

    with torch.cuda.device(dev):
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        for it in range(scale_iters):
            is_last = (it == scale_iters - 1)
            W_work = W_h.clone()
            for b in range(n_blk):
                c0, c1 = b * 32, (b + 1) * 32
                B_sc = W_work[:, c0:c1] / s[:, None]
                R1 = B_sc[:, ctx.k32_perm_t].view(n_n32, 4, 8, 4, 8).permute(0, 2, 3, 1, 4).contiguous().view(-1, 128)
                rc1 = ctx.lib.bvt4_ultra_encode_cuda(
                    0, ks1, sb1,
                    ctypes.c_void_p(R1.data_ptr()), ctypes.c_void_p(h_eff_rings[b].data_ptr()),
                    ctypes.c_void_p(ctx.lut_4k_g.data_ptr()), ctypes.c_void_p(ctx.bp_scratch.data_ptr()),
                    ctypes.c_void_p(Q1_r.data_ptr()),
                    ctypes.c_void_p(v1_g[b].data_ptr()) if is_last else None,
                    None, n_rings, ctx.grid_ctas, use_h_per_row, int(mode_halo), 1, rms1, stream,
                )
                if rc1 != 0:
                    raise RuntimeError(f"Vernier P1 encode failed rc={rc1}")
                R2 = ((R1 - Q1_r) / p2_scale).contiguous()
                rc2 = ctx.lib.bvt4_ultra_encode_cuda(
                    0, ks2, sb2,
                    ctypes.c_void_p(R2.data_ptr()), ctypes.c_void_p(h_eff_rings[b].data_ptr()),
                    ctypes.c_void_p(lut_p2_g.data_ptr()), ctypes.c_void_p(ctx.bp_scratch.data_ptr()),
                    ctypes.c_void_p(Q2_r.data_ptr()),
                    ctypes.c_void_p(v2_g[b].data_ptr()) if is_last else None,
                    None, n_rings, ctx.grid_ctas, use_h_per_row, int(mode_halo), 1, float(rms_p2), stream,
                )
                if rc2 != 0:
                    raise RuntimeError(f"Vernier P2 encode failed rc={rc2}")
                Q_comb_r = Q1_r + p2_scale * Q2_r
                Qp = Q_comb_r.view(n_n32, 8, 4, 4, 8).permute(0, 3, 1, 2, 4).contiguous().view(N, 32)[:, ctx.k32_inv_t]
                Q_unit[:, c0:c1] = Qp
                Q_blk = Qp * s[:, None]
                Q_scaled[:, c0:c1] = Q_blk
                if b + 1 < n_blk:
                    err = W_work[:, c0:c1] - Q_blk
                    err_u = torch.linalg.solve_triangular(U[c0:c1, c0:c1].t(), err.t(), upper=False).t()
                    W_work[:, c1:] -= err_u @ U[c0:c1, c1:]
            QH = Q_scaled @ Hr
            ratio = ((W_h * QH).sum(dim=1) / (Q_scaled * QH).sum(dim=1).clamp_min(1e-12)).clamp(0.5, 2.0)
            s = s * ratio

    rs_fp16_g = (s / rms1).clamp_min(FLARE_RS_MIN).to(torch.float16)
    W_hat_h = (Q_unit * rms1) * rs_fp16_g.float()[:, None]
    W_hat = inv_fwht128_k32perm_torch(W_hat_h)

    v1_ord = v1_g.view(1, n_blk, n_n32, 8, 64).permute(0, 2, 1, 3, 4).contiguous()
    v2_ord = v2_g.view(1, n_blk, n_n32, 8, 64).permute(0, 2, 1, 3, 4).contiguous()
    codes_u8 = pack_coupled_vernier_n32k64_gpu(v1_ord, v2_ord, rate_id=rid, s_bits_map=s_bits_map)[0]
    return {
        "codes_u8": codes_u8,
        "row_scale_fp16": rs_fp16_g.cpu(),
        "W_hat": W_hat,
        "W_hat_h": W_hat_h,
        "delta": spec.delta,
        "sfb_lo": spec.sfb_lo,
    }


def _unpack_single_plane_n32k64_raw_f32(
    codes_u8: np.ndarray,
    rate_id: int,
    s_bits: int,
    lut_u16: np.ndarray,
    sign_xor_mode: str,
    n_k32_valid: Optional[int] = None,
) -> np.ndarray:
    """Bit-exact CPU reference unpack of one (N32, K64) plane into transform-domain [N, K] float32 (unscaled)."""
    _validate_sign_xor_mode(sign_xor_mode)
    ks = RATE_KSTEP[int(rate_id)]
    sb_bytes = RATE_SB_BYTES[int(rate_id)]
    arr = np.ascontiguousarray(codes_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != sb_bytes:
        raise ValueError(f"Expected [n_n32, n_k64, {sb_bytes}], got {arr.shape}")
    n_n32, n_k64, _ = arr.shape
    out_u32 = arr.view(np.uint32)
    sched = _KSTEP_STRIPE_SCHEDULE.get(ks)
    if sched is None:
        raise ValueError(f"Unsupported k_step={ks}")
    lane_w = np.empty((n_n32, n_k64, 32, ks), dtype=np.uint32)
    for o0, o1, l0, l1 in sched:
        lane_w[:, :, :, l0:l1] = out_u32[:, :, o0:o1].reshape(n_n32, n_k64, 32, l1 - l0)

    lane_u16 = np.empty((n_n32, n_k64, 32, 2 * ks), dtype=np.uint16)
    lane_u16[..., 0::2] = (lane_w & np.uint32(0xFFFF)).astype(np.uint16)
    lane_u16[..., 1::2] = (lane_w >> np.uint32(16)).astype(np.uint16)
    u16_ab = lane_u16.reshape(n_n32, n_k64, 8, 4, 2, ks).transpose(0, 1, 4, 2, 3, 5)
    n_k32_full = n_k64 * 2
    n_k32 = n_k32_full if n_k32_valid is None else int(n_k32_valid)
    u16_rings = np.ascontiguousarray(u16_ab.reshape(n_n32, n_k32_full, 8, 4 * ks)[:, :n_k32])

    n_rings = n_n32 * n_k32 * 8
    ring_bits = 64 * ks
    win_len = int(s_bits) + ks
    win_mask = np.uint32((1 << win_len) - 1)
    # Build uint64 word array per ring for exact uint32 circular window extraction
    n_u64 = (ring_bits + 63) // 64
    u16_pad = np.zeros((n_rings, n_u64 * 4), dtype=np.uint16)
    u16_pad[:, : 4 * ks] = u16_rings.reshape(n_rings, 4 * ks)
    words = u16_pad.view(np.uint64)

    q_ring = np.empty((n_rings, 128), dtype=np.float32)
    lut = np.asarray(lut_u16, dtype=np.uint16)
    for p in range(64):
        b0 = p * ks
        if b0 + win_len <= ring_bits:
            w_idx = b0 >> 6
            sh = b0 & 63
            lo = (words[:, w_idx] >> np.uint64(sh)).astype(np.uint64)
            if sh + win_len > 64:
                hi = words[:, w_idx + 1] << np.uint64(64 - sh)
                win = (lo | hi).astype(np.uint32) & win_mask
            else:
                win = lo.astype(np.uint32) & win_mask
        else:
            lo_bits = ring_bits - b0
            w_idx = b0 >> 6
            sh = b0 & 63
            part_lo = (words[:, w_idx] >> np.uint64(sh)).astype(np.uint64)
            if sh + lo_bits > 64:
                part_lo |= words[:, w_idx + 1] << np.uint64(64 - sh)
            part_lo &= np.uint64((1 << lo_bits) - 1)
            part_hi = words[:, 0] << np.uint64(lo_bits)
            win = (part_lo | part_hi).astype(np.uint32) & win_mask

        h = (win.astype(np.uint64) * np.uint64(HYB_HMUL) + np.uint64(HYB_HADD)).astype(np.uint32)
        if sign_xor_mode == SIGN_XOR_D2:
            raw_u16 = lut[(h >> np.uint32(18)) & np.uint32(0xFFF)]
            b_lo = (raw_u16 & np.uint16(0xFF)).astype(np.uint8)
            b_hi = ((raw_u16 >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
        else:
            raw_u16 = lut[(h >> np.uint32(18)) & np.uint32(0x7FF)]
            b0_r = (raw_u16 & np.uint16(0xFF)).astype(np.uint8)
            b1_r = ((raw_u16 >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
            swap = (h & np.uint32(0x20000000)) != 0
            b_lo = np.where(swap, b1_r, b0_r)
            b_hi = np.where(swap, b0_r, b1_r)
        s0 = ((h >> np.uint32(23)) & np.uint32(0x80)).astype(np.uint8)
        s1 = ((h >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
        q_ring[:, 2 * p] = E4M3_F32[b_lo ^ s0]
        q_ring[:, 2 * p + 1] = E4M3_F32[b_hi ^ s1]

    # Unpermute [n_n32, n_k32, 8 (r8), 4 (t4), 4 (r4), 8 (lane8)] -> [N, K] via inverse K32_PERM
    N = n_n32 * 32
    K = n_k32 * 32
    k32_inv = np.argsort(np.asarray(K32_PERM_LIST, dtype=np.int64))
    blocks = (
        q_ring.reshape(n_n32, n_k32, 8, 4, 4, 8)
        .transpose(0, 4, 2, 1, 3, 5)
        .reshape(N, n_k32, 32)[:, :, k32_inv]
        .reshape(N, K)
    )
    return np.ascontiguousarray(blocks, dtype=np.float32)


def unpack_n32k64_to_w_hat(
    codes_u8: np.ndarray,
    row_scale_fp16: torch.Tensor | np.ndarray,
    rate_id: int,
    *,
    s_bits_map: Dict[int, int] = RATE_SBITS_FLAGSHIP,
    sign_xor_mode: str = SIGN_XOR_D2,
    luts: Optional[Dict[str, Any]] = None,
    n_k32_valid: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gate-0 bit-exact unpack oracle returning `(W_hat_h, W_hat)` across all 10 BVT v4/v4.2 rates."""
    luts_d = luts if luts is not None else load_bvt_v4_luts()
    rid = int(rate_id)
    if rid in VERNIER_RATE_SPECS:
        if sign_xor_mode != SIGN_XOR_D4:
            raise ValueError(f"Vernier rate_id={rid} requires sign_xor_mode={SIGN_XOR_D4!r}, got {sign_xor_mode!r}")
        spec = VERNIER_RATE_SPECS[rid]
        if codes_u8.ndim != 3 or codes_u8.shape[2] != spec.sb_bytes:
            raise ValueError(
                f"Vernier rate_id={rid} ({spec.name}) expects [n_n32, n_k64, {spec.sb_bytes}], got {codes_u8.shape}"
            )
        sb_hi = RATE_SB_BYTES[spec.r_hi]
        q1 = _unpack_single_plane_n32k64_raw_f32(
            codes_u8[:, :, :sb_hi], spec.r_hi, int(s_bits_map[spec.r_hi]), luts_d["p1_4k_d4_u16"], SIGN_XOR_D4, n_k32_valid
        )
        q2 = _unpack_single_plane_n32k64_raw_f32(
            codes_u8[:, :, sb_hi:], spec.r_lo, int(s_bits_map[spec.r_lo]), luts_d["p2_4k_d4_u16"], SIGN_XOR_D4, n_k32_valid
        )
        q_raw = q1 + np.float32(spec.scale) * q2
    elif rid in RATE_KSTEP:
        lut_arr = luts_d["p1_8k_d2_u16"] if sign_xor_mode == SIGN_XOR_D2 else luts_d["p1_4k_d4_u16"]
        q_raw = _unpack_single_plane_n32k64_raw_f32(
            codes_u8, rid, int(s_bits_map[rid]), lut_arr, sign_xor_mode, n_k32_valid
        )
    else:
        raise ValueError(f"Unsupported rate_id={rid}; expected one of {ALL_RATE_IDS}")

    dev = device or torch.device("cpu")
    rs = (
        row_scale_fp16.to(device=dev, dtype=torch.float16)
        if isinstance(row_scale_fp16, torch.Tensor)
        else torch.from_numpy(np.asarray(row_scale_fp16, dtype=np.float16)).to(device=dev)
    )
    w_hat_h = torch.from_numpy(q_raw).to(device=dev, dtype=torch.float32) * rs.float()[:, None]
    if w_hat_h.shape[1] % 128 != 0:
        raise ValueError(
            f"unpack_n32k64_to_w_hat requires valid K={w_hat_h.shape[1]} "
            f"(n_k32_valid={w_hat_h.shape[1] // 32}) to be a multiple of 128 for inverse FWHT128"
        )
    w_hat = inv_fwht128_k32perm_torch(w_hat_h)
    return w_hat_h, w_hat
