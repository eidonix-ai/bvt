# SPDX-License-Identifier: Apache-2.0
"""BVT v3.3 PAIR8K — Single-Plane E4M3 x E4M3 8 KiB Pair-LUT Circular Tail-Biting Trellis Codec
with O(S) Wrap-Around Viterbi (WAVA) + Parallel All-S Closure Guarantee.

All 5 rates are 100% single-plane, exact circular tail-biting (s_end == s_start, zero free bits,
zero per-block scale bytes, constant sfb = 127) and bit-identical in (N=16, K=128) super-block
byte layout to BVT v3.2 (512, 640, 768, 896, 1024 B/SB):

  rate_id | name     | bpw  | B  | sb_bytes | k_step | L  | S   | N(0,1) MSE | SQNR     | vs BVT v3.2
  --------|----------|------|----|----------|--------|----|-----|------------|----------|------------------
     1    | P8K_R200 | 2.00 | 16 |   512 B  |   4    | 12 | 256 |  0.074871  | 11.26 dB |  -3.9% MSE
     3    | P8K_R250 | 2.50 | 20 |   640 B  |   5    | 13 | 256 |  0.037795  | 14.23 dB | -11.0% MSE
     5    | P8K_R300 | 3.00 | 24 |   768 B  |   6    | 14 | 256 |  0.019071  | 17.20 dB | -17.5% MSE
     6    | P8K_R350 | 3.50 | 28 |   896 B  |   7    | 14 | 128 |  0.009812  | 20.08 dB | -37.2% MSE
     7    | P8K_R400 | 4.00 | 32 |  1024 B  |   8    | 14 |  64 |  0.005145  | 22.89 dB | -18.1% vs DUAL2 (1 MMA)
"""
from __future__ import annotations

import hashlib
import heapq
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .bvt_v32 import (
    BVT32_KADD,
    BVT32_KMIX,
    QMMA_LANE128_TO_H128,
    fuse_w2_h512_left,
    fwht128_torch,
    permute_h128_to_lane128,
    unpermute_lane128_to_h128,
    unpermute_lane128_to_k32,
)
from .shard_io import pack_lane_words_to_sb_bytes

# =============================================================================
# 1. Rate Specifications & Canonical 8 KiB E4M3 x E4M3 Pair-LUT
# =============================================================================


@dataclass(frozen=True)
class Pair8kRateSpec:
    rate_id: int
    name: str
    B: int              # bytes per 64-weight warp lane (sb_bytes = 32 * B)
    bpw: float          # payload bits per weight (0 extra scale bytes, sfb = 127)
    k_step: int         # bits advanced per 2-weight trellis step (16 steps = 32 weights)
    L: int              # trellis window width in bits (L = S_bits + k_step)
    S_bits: int         # state overlap bits (S = 2^S_bits states)
    g_nom: float        # nominal unit-RMS scale factor (1 / PAIR8K_RMS)
    n01_mse: float      # verified N(0,1) normalized MSE
    is_dual2: bool = False  # True for Vernier dual-plane W_hi + 2^-dual_shift * W_lo
    hi_rate: int = -1       # high-plane single-plane rate_id when is_dual2=True
    lo_rate: int = -1       # low-plane single-plane rate_id when is_dual2=True
    dual_shift: int = 0     # hardware UE8M0 shift (sfb_lo = 127 - dual_shift)

    @property
    def S(self) -> int:
        return 1 << self.S_bits

    @property
    def sb_bytes(self) -> int:
        return 32 * self.B


PAIR8K_RATE_SPECS: Dict[int, Pair8kRateSpec] = {
    0:  Pair8kRateSpec(0,  "P8K_R150",       12, 1.50, 3, 11, 8, 0.4545, 0.145000),
    1:  Pair8kRateSpec(1,  "P8K_R200",       16, 2.00, 4, 12, 8, 0.4545, 0.074871),
    3:  Pair8kRateSpec(3,  "P8K_R250",       20, 2.50, 5, 13, 8, 0.4545, 0.037795),
    5:  Pair8kRateSpec(5,  "P8K_R300",       24, 3.00, 6, 14, 8, 0.4545, 0.019071),
    6:  Pair8kRateSpec(6,  "P8K_R350",       28, 3.50, 7, 14, 7, 0.4545, 0.009812),
    7:  Pair8kRateSpec(7,  "P8K_R400",       32, 4.00, 8, 14, 6, 0.4545, 0.005145),
    # Vernier dual-plane E4M3 + 2^-shift * E4M3 (zero extra scale bytes, same 8 KiB Pair-LUT!)
    8:  Pair8kRateSpec(8,  "P8K_R500_DUAL2", 40, 5.00, 6, 14, 8, 0.4545, 0.001430, True, 5, 1, 3),
    9:  Pair8kRateSpec(9,  "P8K_R550_DUAL2", 44, 5.50, 7, 14, 7, 0.4545, 0.000735, True, 6, 1, 3),
    10: Pair8kRateSpec(10, "P8K_R600_DUAL2", 48, 6.00, 8, 14, 6, 0.4545, 0.000385, True, 7, 1, 4),
}
PAIR8K_MENU: Tuple[int, ...] = (1, 3, 5, 6, 7)
PAIR8K_LOW_RATE_MENU: Tuple[int, ...] = (0, 1, 3, 5, 6, 7)
PAIR8K_FULL_MENU: Tuple[int, ...] = (1, 3, 5, 6, 7, 8, 9, 10)


def pair8k_sb_bytes(rate_id: int) -> int:
    """Exact 64B-aligned code super-block size for `(N=16, K=128)` = `32 * B` bytes."""
    return PAIR8K_RATE_SPECS[int(rate_id)].sb_bytes


def _all_pos_e4m3() -> Tuple[np.ndarray, np.ndarray]:
    """All 127 finite non-negative OCP FP8 E4M3 magnitudes and byte codes (zero NaNs)."""
    vals: List[float] = []
    codes: List[int] = []
    for code in range(127):
        exp = (code >> 3) & 0xF
        man = code & 0x7
        v = (man / 8.0) * (2.0 ** -6) if exp == 0 else (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
        codes.append(code)
    return np.array(vals, dtype=np.float64), np.array(codes, dtype=np.uint8)


def build_canonical_pair8k_table() -> Tuple[np.ndarray, np.ndarray]:
    """Build the deterministic 4,096-entry E4M3 x E4M3 pair table (8 KiB SMEM, 0 reachable NaNs).

    Uses a 128-point Gaussian quantile magnitude alphabet snapped to exact finite E4M3 codes
    (RMS = 2.2) indexed via the standard 32-bit BVT 1-IMAD linear hash on 12-bit windows.
    Higher-rate L=13 and L=14 windows reuse the exact same 8 KiB table via sign-bit XOR on bits 12..13.
    """
    e4m3_vals, e4m3_codes = _all_pos_e4m3()
    i = np.arange(128, dtype=np.float64)
    u = (i + 0.5) / 128.0
    q = (math.sqrt(2.0) * torch.erfinv(torch.tensor(u, dtype=torch.float64))).numpy()
    q = q / np.sqrt(np.mean(q ** 2)) * 2.2
    idx = np.argmin(np.abs(e4m3_vals[None, :] - q[:, None]), axis=1)
    pal_f32 = e4m3_vals[idx].astype(np.float32)
    pal_u8 = e4m3_codes[idx].astype(np.uint8)

    s12 = np.arange(4096, dtype=np.uint32)
    h12 = (
        (s12.astype(np.uint64) * np.uint64(BVT32_KMIX) + np.uint64(BVT32_KADD))
        & np.uint64(0xFFFFFFFF)
    ).astype(np.uint32)
    b0 = (h12 >> np.uint32(16)) & np.uint32(0xFF)
    b1 = (h12 >> np.uint32(24)) & np.uint32(0xFF)
    m0, s0 = b0 & 0x7F, (b0 >> 7).astype(np.uint8)
    m1, s1 = b1 & 0x7F, (b1 >> 7).astype(np.uint8)

    c0 = (pal_u8[m0] | (s0 << 7)).astype(np.uint16)
    c1 = (pal_u8[m1] | (s1 << 7)).astype(np.uint16)
    pair_u16 = (c0 | (c1 << np.uint16(8))).astype(np.uint16)

    pair_f32 = np.empty((4096, 2), dtype=np.float32)
    pair_f32[:, 0] = np.where(s0 != 0, -pal_f32[m0], pal_f32[m0])
    pair_f32[:, 1] = np.where(s1 != 0, -pal_f32[m1], pal_f32[m1])
    return pair_u16, pair_f32


def validate_codebook_lut_u16(lut_u16: np.ndarray) -> np.ndarray:
    """Fail-closed validation for a `bvt_pair_e4m3_v1` codebook LUT (`uint16[lut_entries]` or `[num_luts, lut_entries]`).

    Requires power-of-two `lut_entries in [16, 16384]` (32 B .. 32 KiB) and zero OCP FP8 E4M3 NaN/Inf bytes (0x7F/0xFF).
    """
    arr = np.ascontiguousarray(lut_u16)
    if arr.dtype != np.uint16 or arr.ndim not in (1, 2):
        raise ValueError(
            f"codebook_lut_u16 must be 1D or 2D uint16; got dtype={arr.dtype}, shape={arr.shape}"
        )
    lut_entries = int(arr.shape[-1])
    if lut_entries < 16 or lut_entries > 16384 or (lut_entries & (lut_entries - 1)) != 0:
        raise ValueError(
            f"codebook_lut_u16 lut_entries must be a power of 2 in [16, 16384]; got {lut_entries}"
        )
    if arr.ndim == 2 and int(arr.shape[0]) < 1:
        raise ValueError(f"codebook_lut_u16 num_luts must be >= 1; got {arr.shape[0]}")
    lo = arr & np.uint16(0xFF)
    hi = (arr >> np.uint16(8)) & np.uint16(0xFF)
    if bool(((lo & np.uint16(0x7F)) == np.uint16(0x7F)).any() or ((hi & np.uint16(0x7F)) == np.uint16(0x7F)).any()):
        raise ValueError("codebook_lut_u16 contains forbidden OCP FP8 E4M3 NaN/Inf byte (0x7F or 0xFF)")
    return arr


def validate_pair8k_lut_u16(lut_u16: np.ndarray) -> np.ndarray:
    """Fail-closed validation for an 8 KiB `pair8k_lut_u16` (`uint16[4096]`, 0 E4M3 NaN/Inf bytes)."""
    arr = validate_codebook_lut_u16(lut_u16)
    if arr.shape != (4096,):
        raise ValueError(
            f"pair8k_lut_u16 must have dtype=uint16 and shape=(4096,); got dtype={arr.dtype}, shape={arr.shape}"
        )
    return arr


PAIR8K_U16, PAIR8K_F32 = build_canonical_pair8k_table()
PAIR8K_U16 = validate_pair8k_lut_u16(PAIR8K_U16)
PAIR8K_LUT_SHA256: str = hashlib.sha256(PAIR8K_U16.tobytes()).hexdigest()
PAIR8K_RMS: float = float(np.sqrt(np.mean(PAIR8K_F32 ** 2)))  # ~2.2002

_LUT_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}
_TRANS_CACHE: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_CUDA_ENC_TRIED: bool = False
_CUDA_ENC_FN: Any = None


def _try_get_cuda_enc_fn() -> Any:
    global _CUDA_ENC_TRIED, _CUDA_ENC_FN
    if not _CUDA_ENC_TRIED:
        _CUDA_ENC_TRIED = True
        try:
            from .bvt_v33_pair8k_cuda import load_bvt33_pair8k_lib, quant_blk32_pair8k_cuda

            load_bvt33_pair8k_lib()
            _CUDA_ENC_FN = quant_blk32_pair8k_cuda
        except Exception:
            _CUDA_ENC_FN = None
    return _CUDA_ENC_FN


def get_pair8k_lut_f32(L: int, device: torch.device) -> torch.Tensor:
    """Return `[2^L, 2]` FP32 lookup table expanding the 8 KiB Pair-LUT via bits 12..13 sign XOR."""
    key = (int(L), str(device))
    if key in _LUT_CACHE:
        return _LUT_CACHE[key]
    n = 1 << int(L)
    s = np.arange(n, dtype=np.uint32)
    idx = s & np.uint32(0xFFF)
    out = PAIR8K_F32[idx].copy()
    if L == 13:
        flip = ((s >> 12) & 1) != 0
        out[flip, 0] = -out[flip, 0]
        out[flip, 1] = -out[flip, 1]
    elif L == 14:
        f0 = ((s >> 12) & 1) != 0
        f1 = ((s >> 13) & 1) != 0
        out[f0, 0] = -out[f0, 0]
        out[f1, 1] = -out[f1, 1]
    t = torch.from_numpy(out).to(device=device, dtype=torch.float32).contiguous()
    _LUT_CACHE[key] = t
    return t


def _get_viterbi_tables(rate_id: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (int(rate_id), str(device))
    if key in _TRANS_CACHE:
        return _TRANS_CACHE[key]
    sp = PAIR8K_RATE_SPECS[int(rate_id)]
    S, B, s_bits, k = sp.S, 1 << sp.k_step, sp.S_bits, sp.k_step
    s_prev = torch.arange(S, dtype=torch.long)[:, None].expand(S, B)
    v_sym = torch.arange(B, dtype=torch.long)[None, :].expand(S, B)
    win = s_prev | (v_sym << s_bits)
    s_next = win >> k
    order = torch.argsort(s_next.reshape(-1), stable=True)
    in_s_prev = s_prev.reshape(-1)[order].view(S, B).to(device=device, dtype=torch.long).contiguous()
    in_win = win.reshape(-1)[order].view(S, B).to(device=device, dtype=torch.long).contiguous()
    in_v = v_sym.reshape(-1)[order].view(S, B).to(device=device, dtype=torch.long).contiguous()
    _TRANS_CACHE[key] = (in_s_prev, in_win, in_v)
    return in_s_prev, in_win, in_v


# =============================================================================
# 2. Bit-Exact Circular Bitstream Packer, Super-Block Packer & CPU Decoders
# =============================================================================


def pack_v_steps_to_tile_words_torch(v_steps: torch.Tensor, rate_id: int) -> torch.Tensor:
    """Bit-exact GPU/Torch circular bitstream packer (`[..., 16]` uint8 -> `[..., 4]` int32/u32 bits)."""
    sp = PAIR8K_RATE_SPECS[int(rate_id)]
    v = v_steps.to(torch.int64)
    lead = v.shape[:-1]
    assert v.shape[-1] == 16, f"Expected [..., 16] step symbols, got {tuple(v.shape)}"
    total_bits = 4 * sp.B
    k = sp.k_step
    s_bits = sp.S_bits
    mask = (1 << k) - 1
    w = [torch.zeros(lead, device=v.device, dtype=torch.int64) for _ in range(4)]

    for t in range(16):
        val = v[..., t] & mask
        bit_pos = (t * k + s_bits) % total_bits
        if bit_pos + k <= total_bits:
            w_idx = bit_pos // 32
            b_off = bit_pos % 32
            w[w_idx] = w[w_idx] | ((val << b_off) & 0xFFFFFFFF)
            if b_off + k > 32:
                w[w_idx + 1] = w[w_idx + 1] | (val >> (32 - b_off))
        else:
            n_lo = total_bits - bit_pos
            lo_val = val & ((1 << n_lo) - 1)
            hi_val = val >> n_lo
            w_idx = bit_pos // 32
            b_off = bit_pos % 32
            w[w_idx] = w[w_idx] | ((lo_val << b_off) & 0xFFFFFFFF)
            if b_off + n_lo > 32:
                w[w_idx + 1] = w[w_idx + 1] | (lo_val >> (32 - b_off))
            w[0] = w[0] | (hi_val & 0xFFFFFFFF)
    return torch.stack(w, dim=-1).to(torch.int32)


def pack_v_steps_to_tile_words_np(v_steps: np.ndarray, rate_id: int) -> np.ndarray:
    """Pack `[..., 16]` step symbols `v[t]` -> `[..., 4]` uint32 words (circular tail-biting exact)."""
    sp = PAIR8K_RATE_SPECS[int(rate_id)]
    v = np.asarray(v_steps, dtype=np.uint64)
    lead = v.shape[:-1]
    assert v.shape[-1] == 16, f"Expected [..., 16] step symbols, got {v.shape}"
    total_bits = 4 * sp.B
    k = sp.k_step
    s_bits = sp.S_bits
    mask = np.uint64((1 << k) - 1)
    words = np.zeros((*lead, 4), dtype=np.uint32)

    for t in range(16):
        val = v[..., t] & mask
        bit_pos = (t * k + s_bits) % total_bits
        if bit_pos + k <= total_bits:
            w_idx = bit_pos // 32
            b_off = bit_pos % 32
            words[..., w_idx] |= ((val << np.uint64(b_off)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            if b_off + k > 32:
                words[..., w_idx + 1] |= (val >> np.uint64(32 - b_off)).astype(np.uint32)
        else:
            n_lo = total_bits - bit_pos
            lo_val = val & np.uint64((1 << n_lo) - 1)
            hi_val = val >> np.uint64(n_lo)
            w_idx = bit_pos // 32
            b_off = bit_pos % 32
            words[..., w_idx] |= ((lo_val << np.uint64(b_off)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            if b_off + n_lo > 32:
                words[..., w_idx + 1] |= (lo_val >> np.uint64(32 - b_off)).astype(np.uint32)
            words[..., 0] |= (hi_val & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    return words


def decode_tile_words_ref_np(words: np.ndarray, rate_id: int) -> np.ndarray:
    """Bit-exact CPU reference tile decoder (`[..., 4]` uint32 -> `[..., 32]` FP32)."""
    sp = PAIR8K_RATE_SPECS[int(rate_id)]
    w = np.asarray(words, dtype=np.uint64)
    lead = w.shape[:-1]
    total_bits = 4 * sp.B
    k, L = sp.k_step, sp.L
    l_mask = np.uint64((1 << L) - 1)
    lut = get_pair8k_lut_f32(L, torch.device("cpu")).numpy()
    out = np.empty((*lead, 32), dtype=np.float32)
    for t in range(16):
        bit_pos = t * k
        if bit_pos + L <= total_bits:
            w_idx, b_off = bit_pos // 32, bit_pos % 32
            win = w[..., w_idx] >> np.uint64(b_off)
            if b_off + L > 32:
                win = win | (w[..., w_idx + 1] << np.uint64(32 - b_off))
            win = (win & l_mask).astype(np.int64)
        else:
            n_lo = total_bits - bit_pos
            w_idx, b_off = bit_pos // 32, bit_pos % 32
            lo = w[..., w_idx] >> np.uint64(b_off)
            if b_off + n_lo > 32:
                lo = lo | (w[..., w_idx + 1] << np.uint64(32 - b_off))
            lo = lo & np.uint64((1 << n_lo) - 1)
            hi = w[..., 0] & np.uint64((1 << (L - n_lo)) - 1)
            win = (lo | (hi << np.uint64(n_lo))).astype(np.int64)
        pair = lut[win]
        out[..., 2 * t] = pair[..., 0]
        out[..., 2 * t + 1] = pair[..., 1]
    return out


def pack_pair8k_sb_bytes(tile_words_u32: np.ndarray | torch.Tensor, rate_id: int) -> np.ndarray:
    """Pack `[N, K//32, 4]` (or `[2, N, K//32, 4]` for Vernier dual-plane) into `(N16, K128)` super-blocks."""
    rid = int(rate_id)
    sp = PAIR8K_RATE_SPECS[rid]
    if sp.is_dual2:
        assert tile_words_u32.ndim == 4 and tile_words_u32.shape[0] == 2 and tile_words_u32.shape[3] == 4, (
            f"Expected [2, N, K//32, 4] for dual-plane rate_id={rid}, got {tuple(tile_words_u32.shape)}"
        )
        N, n_blk32 = int(tile_words_u32.shape[1]), int(tile_words_u32.shape[2])
        n_sb = (N // 16) * (n_blk32 // 4)
        sb_hi = pack_pair8k_sb_bytes(tile_words_u32[0], sp.hi_rate).reshape(n_sb, pair8k_sb_bytes(sp.hi_rate))
        sb_lo = pack_pair8k_sb_bytes(tile_words_u32[1], sp.lo_rate).reshape(n_sb, pair8k_sb_bytes(sp.lo_rate))
        return np.ascontiguousarray(np.concatenate([sb_hi, sb_lo], axis=1).reshape(-1))
    return pack_lane_words_to_sb_bytes(tile_words_u32, sp.B)


def unpack_pair8k_sb_to_k32_np(
    codes_sb: np.ndarray | torch.Tensor,
    rate_id: int,
    N: int,
    K: int,
    *,
    row_scale_fp16: Optional[np.ndarray | torch.Tensor] = None,
) -> np.ndarray:
    """Bit-exact CPU unpacker from `(N16, K128)` super-block bytes -> FP32 `[N, K]` in `K32_PERM` order."""
    if isinstance(codes_sb, torch.Tensor):
        raw = codes_sb.detach().cpu().numpy().astype(np.uint8, copy=False)
    else:
        raw = np.asarray(codes_sb, dtype=np.uint8)
    assert N % 16 == 0 and K % 128 == 0
    sp = PAIR8K_RATE_SPECS[int(rate_id)]
    n_n16, n_k128 = N // 16, K // 128
    if sp.is_dual2:
        n_sb = n_n16 * n_k128
        sb_hi_b = pair8k_sb_bytes(sp.hi_rate)
        sb_lo_b = pair8k_sb_bytes(sp.lo_rate)
        sb_all = np.ascontiguousarray(raw).reshape(n_sb, sb_hi_b + sb_lo_b)
        q_hi = unpack_pair8k_sb_to_k32_np(sb_all[:, :sb_hi_b], sp.hi_rate, N, K, row_scale_fp16=None)
        q_lo = unpack_pair8k_sb_to_k32_np(sb_all[:, sb_hi_b:], sp.lo_rate, N, K, row_scale_fp16=None)
        q_k32 = q_hi + np.float32(2.0 ** (-sp.dual_shift)) * q_lo
        if row_scale_fp16 is not None:
            if isinstance(row_scale_fp16, torch.Tensor):
                rs = row_scale_fp16.detach().cpu().to(torch.float16).float().numpy()
            else:
                rs = np.asarray(row_scale_fp16, dtype=np.float16).astype(np.float32)
            q_k32 = q_k32 * rs[:, None]
        return q_k32
    B = sp.B
    sb = np.ascontiguousarray(raw).reshape(n_n16, n_k128, 32 * B)

    a = np.zeros((n_n16, n_k128, 32, 4), dtype=np.uint32)
    b = np.zeros((n_n16, n_k128, 32, 4), dtype=np.uint32)
    if B == 12:
        v0 = sb[:, :, 0:256].view(np.uint32).reshape(n_n16, n_k128, 32, 2)
        m16 = sb[:, :, 256:384].view(np.uint32).reshape(n_n16, n_k128, 32)
        a[..., 0], b[..., 0] = v0[..., 0], v0[..., 1]
        a[..., 1] = m16 & 0xFFFF
        b[..., 1] = m16 >> 16
    else:
        v0 = sb[:, :, 0:512].view(np.uint32).reshape(n_n16, n_k128, 32, 4)
        a[..., 0], a[..., 1], b[..., 0], b[..., 1] = v0[..., 0], v0[..., 1], v0[..., 2], v0[..., 3]
        if B == 20:
            e16 = sb[:, :, 512:640].view(np.uint32).reshape(n_n16, n_k128, 32)
            a[..., 2] = e16 & 0xFFFF
            b[..., 2] = e16 >> 16
        elif B == 24:
            v1 = sb[:, :, 512:768].view(np.uint32).reshape(n_n16, n_k128, 32, 2)
            a[..., 2], b[..., 2] = v1[..., 0], v1[..., 1]
        elif B == 28:
            v1 = sb[:, :, 512:768].view(np.uint32).reshape(n_n16, n_k128, 32, 2)
            h16 = sb[:, :, 768:896].view(np.uint32).reshape(n_n16, n_k128, 32)
            a[..., 2], b[..., 2] = v1[..., 0], v1[..., 1]
            a[..., 3] = h16 & 0xFFFF
            b[..., 3] = h16 >> 16
        elif B == 32:
            v1 = sb[:, :, 512:1024].view(np.uint32).reshape(n_n16, n_k128, 32, 4)
            a[..., 2], a[..., 3], b[..., 2], b[..., 3] = v1[..., 0], v1[..., 1], v1[..., 2], v1[..., 3]

    # Reconstruct [n_n16, 2, 8, n_k128, 4, 4] -> [N, K//32, 4] tile words
    ab = np.stack([a, b], axis=2).reshape(n_n16, n_k128, 2, 8, 4, 4)
    tw = np.ascontiguousarray(ab.transpose(0, 2, 3, 1, 4, 5)).reshape(N, K // 32, 4)
    q_lane = decode_tile_words_ref_np(tw, int(rate_id)).reshape(N, K)
    q_k32 = unpermute_lane128_to_k32(torch.from_numpy(q_lane)).numpy()
    if row_scale_fp16 is not None:
        if isinstance(row_scale_fp16, torch.Tensor):
            rs = row_scale_fp16.detach().cpu().to(torch.float16).float().numpy()
        else:
            rs = np.asarray(row_scale_fp16, dtype=np.float16).astype(np.float32)
        q_k32 = q_k32 * rs[:, None]
    return q_k32


# =============================================================================
# 3. O(S) Circular Tail-Biting WAVA Encoder (PyTorch CPU/GPU + CUDA Dispatch)
# =============================================================================


def _normalize_h_diag(h_diag32: torch.Tensor, N: int, dev: torch.device) -> torch.Tensor:
    """Normalize diagonal Hessian weights into [0, 1] so DP costs never overflow FP32."""
    hd = h_diag32.detach().to(device=dev, dtype=torch.float32).clamp(min=0.0)
    if hd.ndim == 2:
        assert hd.shape == (N, 32), f"Expected h_diag32 shape ({N}, 32), got {tuple(hd.shape)}"
        row_max = hd.amax(dim=1, keepdim=True)
        valid = torch.isfinite(row_max) & (row_max > 0.0)
        return torch.where(valid, hd / row_max.clamp(min=1e-30), torch.ones_like(hd))
    assert hd.numel() == 32, f"Expected h_diag32 shape (32,) or ({N}, 32), got {tuple(hd.shape)}"
    hd = hd.reshape(32)
    h_max = hd.amax()
    if torch.isfinite(h_max) and float(h_max.item()) > 0.0:
        return hd / h_max
    return torch.ones_like(hd)


@torch.no_grad()
def quant_blk32_pair8k_wava(
    target_blk32: torch.Tensor,
    h_diag32: torch.Tensor,
    rate_id: int,
    *,
    return_v_steps: bool = False,
    prev_v_steps: Optional[torch.Tensor] = None,
    hyst_tau: float = 0.0,
    top_k_fallback: int = 8,
    wava_revs: int = 2,
    use_cuda_kernel: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """O(S) Wrap-Around Viterbi (WAVA) + Top-K Exact Closed-Cycle Guarantee (`s_end == s_start`).

    Solves 32-weight circular tail-biting tiles (`D=16` steps, `S in {64, 128, 256}` states) in
    `O(S)` memory and `O(S * B * D)` compute instead of `O(S^2)` all-pairs DP, while guaranteeing
    100% exact circular closure (`roundtrip max_diff == 0.0`) across all 5 PAIR8K rates.

    Supports both shared `h_diag32 [32]` and per-row `h_diag32 [N, 32]` (for batched QAD updates),
    plus optional Schmitt-trigger hysteresis (`prev_v_steps`, `hyst_tau`).
    """
    rid = int(rate_id)
    if rid not in PAIR8K_RATE_SPECS:
        raise ValueError(f"Unsupported PAIR8K rate_id={rid}; expected one of {PAIR8K_FULL_MENU}")

    dev = target_blk32.device
    N = int(target_blk32.shape[0])
    sp = PAIR8K_RATE_SPECS[rid]
    if sp.is_dual2:
        if N == 0:
            q_empty = torch.empty((0, 32), device=dev, dtype=torch.float32)
            v_empty = torch.empty((0, 2, 16), device=dev, dtype=torch.uint8) if return_v_steps else None
            return q_empty, v_empty
        pv_hi = prev_v_steps[:, 0, :] if (prev_v_steps is not None and prev_v_steps.ndim == 3) else None
        pv_lo = prev_v_steps[:, 1, :] if (prev_v_steps is not None and prev_v_steps.ndim == 3) else None
        q_hi, v_hi = quant_blk32_pair8k_wava(
            target_blk32, h_diag32, sp.hi_rate,
            return_v_steps=return_v_steps, prev_v_steps=pv_hi, hyst_tau=hyst_tau,
            top_k_fallback=top_k_fallback, wava_revs=wava_revs, use_cuda_kernel=use_cuda_kernel,
        )
        scale_lo = float(1 << sp.dual_shift)
        q_lo, v_lo = quant_blk32_pair8k_wava(
            scale_lo * (target_blk32 - q_hi), h_diag32, sp.lo_rate,
            return_v_steps=return_v_steps, prev_v_steps=pv_lo, hyst_tau=hyst_tau,
            top_k_fallback=top_k_fallback, wava_revs=wava_revs, use_cuda_kernel=use_cuda_kernel,
        )
        q_tot = q_hi + (1.0 / scale_lo) * q_lo
        v_tot = torch.stack([v_hi, v_lo], dim=1) if (return_v_steps and v_hi is not None and v_lo is not None) else None
        return q_tot, v_tot

    if N == 0:
        q_empty = torch.empty((0, 32), device=dev, dtype=torch.float32)
        v_empty = torch.empty((0, 16), device=dev, dtype=torch.uint8) if return_v_steps else None
        return q_empty, v_empty

    if use_cuda_kernel and target_blk32.is_cuda:
        cuda_fn = _try_get_cuda_enc_fn()
        if cuda_fn is not None:
            return cuda_fn(
                target_blk32,
                h_diag32,
                rid,
                return_v_steps=return_v_steps,
                prev_v_steps=prev_v_steps,
                hyst_tau=hyst_tau,
                wava_revs=wava_revs,
                top_k_fallback=top_k_fallback,
            )

    sp = PAIR8K_RATE_SPECS[rid]
    S, B = sp.S, 1 << sp.k_step
    lut = get_pair8k_lut_f32(sp.L, dev)
    in_sp, in_w, in_v = _get_viterbi_tables(rid, dev)
    lut0, lut1 = lut[:, 0], lut[:, 1]
    lut0_sq, lut1_sq = lut0 * lut0, lut1 * lut1

    hd_norm = _normalize_h_diag(h_diag32, N, dev)
    h_per_row = hd_norm.ndim == 2
    h_pairs_shared = None if h_per_row else hd_norm.view(16, 2)
    h_mean = float(hd_norm.mean().clamp(min=1e-8).item())
    use_hyst = prev_v_steps is not None and hyst_tau > 0.0
    hyst_bonus = float(hyst_tau) * h_mean

    Q_out = torch.empty((N, 32), device=dev, dtype=torch.float32)
    V_out = torch.empty((N, 16), device=dev, dtype=torch.uint8) if return_v_steps else None
    chunk = 1024 if (S * B) <= 8192 else 512

    for i0 in range(0, N, chunk):
        i1 = min(i0 + chunk, N)
        C = i1 - i0
        xb = target_blk32[i0:i1].float().view(C, 16, 2)
        pv = prev_v_steps[i0:i1].to(device=dev, dtype=torch.long) if use_hyst else None
        h_chunk = hd_norm[i0:i1].view(C, 16, 2) if h_per_row else None

        edges = torch.empty((16, C, 1 << sp.L), device=dev, dtype=torch.float32)
        for t in range(16):
            if h_per_row:
                assert h_chunk is not None
                h0 = h_chunk[:, t, 0:1]
                h1 = h_chunk[:, t, 1:2]
                x0 = xb[:, t, 0:1]
                x1 = xb[:, t, 1:2]
                edges[t] = (
                    h0 * lut0_sq[None, :]
                    + h1 * lut1_sq[None, :]
                    - 2.0 * ((h0 * x0) * lut0[None, :] + (h1 * x1) * lut1[None, :])
                )
            else:
                assert h_pairs_shared is not None
                h0, h1 = h_pairs_shared[t, 0], h_pairs_shared[t, 1]
                eb = (h0 * lut0_sq + h1 * lut1_sq).unsqueeze(0)
                wt = torch.stack((-2.0 * h0 * lut0, -2.0 * h1 * lut1), dim=0)
                edges[t] = eb + xb[:, t, :] @ wt

        dp = torch.zeros((C, S), device=dev, dtype=torch.float32)
        bp = torch.empty((16, C, S), device=dev, dtype=torch.int16)
        for rev in range(max(1, int(wava_revs))):
            last_rev = rev == max(1, int(wava_revs)) - 1
            for t in range(16):
                e_t = edges[t]
                cand = dp[:, in_sp] + e_t[:, in_w]
                if use_hyst:
                    assert pv is not None
                    match = in_v[None, :, :] == pv[:, t][:, None, None]
                    cand.sub_(match.float() * hyst_bonus)
                dp_new, best_b = cand.min(dim=-1)
                dp = dp_new - dp_new.amin(dim=-1, keepdim=True)
                if last_rev:
                    bp[t] = best_b.to(torch.int16)

        # Parallel all-S closure verification across every candidate ending state
        ar_c = torch.arange(C, device=dev)[:, None]
        cur_all = torch.arange(S, device=dev, dtype=torch.long)[None, :].expand(C, S).clone()
        cyc_cost_all = torch.zeros((C, S), device=dev, dtype=torch.float32)
        for t in range(15, -1, -1):
            bi_all = bp[t, ar_c, cur_all].long()
            w_all = in_w[cur_all, bi_all]
            cyc_cost_all.add_(edges[t, ar_c, w_all])
            if use_hyst:
                assert pv is not None
                v_all = in_v[cur_all, bi_all]
                cyc_cost_all.sub_((v_all == pv[:, t:t + 1]).float() * hyst_bonus)
            cur_all = in_sp[cur_all, bi_all]

        closed_mask = cur_all == torch.arange(S, device=dev, dtype=torch.long)[None, :]
        cyc_cost_valid = torch.where(closed_mask, cyc_cost_all, torch.full_like(cyc_cost_all, 1e30))
        best_s_closed = cyc_cost_valid.argmin(dim=-1)
        row_has_closed = closed_mask.any(dim=-1)

        ar = torch.arange(C, device=dev)
        cur = best_s_closed.clone()
        w_seq = torch.empty((C, 16), device=dev, dtype=torch.long)
        v_seq = torch.empty((C, 16), device=dev, dtype=torch.long)
        for t in range(15, -1, -1):
            bi = bp[t, ar, cur].long()
            w_seq[:, t] = in_w[cur, bi]
            v_seq[:, t] = in_v[cur, bi]
            cur = in_sp[cur, bi]

        bad_idx = torch.where(~row_has_closed)[0]
        if bad_idx.numel() > 0:
            K_try = max(1, min(S, int(top_k_fallback)))
            nb = int(bad_idx.numel())
            top_s = torch.topk(dp[bad_idx], K_try, dim=-1, largest=False).indices
            fb_sub = max(1, 2048 // K_try)
            for fb0 in range(0, nb, fb_sub):
                fb1 = min(fb0 + fb_sub, nb)
                b_sl = bad_idx[fb0:fb1]
                ns = fb1 - fb0
                M = ns * K_try
                s0 = top_s[fb0:fb1].reshape(-1)
                ar_m = torch.arange(M, device=dev)
                dp_a = torch.full((M, S), 1e30, device=dev, dtype=torch.float32)
                dp_a[ar_m, s0] = 0.0
                bp_a = torch.empty((16, M, S), device=dev, dtype=torch.int16)
                pv_sub = pv[b_sl] if use_hyst else None
                for t in range(16):
                    e_sub = edges[t, b_sl]
                    e_m = e_sub[:, None, :].expand(ns, K_try, -1).reshape(M, -1)
                    cand = dp_a[:, in_sp] + e_m[:, in_w]
                    if use_hyst:
                        assert pv_sub is not None
                        pv_m = pv_sub[:, t][:, None].expand(ns, K_try).reshape(M)
                        match = in_v[None, :, :] == pv_m[:, None, None]
                        cand.sub_(match.float() * hyst_bonus)
                    dp_a, best_b = cand.min(dim=-1)
                    bp_a[t] = best_b.to(torch.int16)
                cyc_cost = dp_a[ar_m, s0].view(ns, K_try)
                best_k = cyc_cost.argmin(dim=-1)
                best_m = torch.arange(ns, device=dev) * K_try + best_k
                cur_b = s0[best_m].clone()
                wb = torch.empty((ns, 16), device=dev, dtype=torch.long)
                vb = torch.empty((ns, 16), device=dev, dtype=torch.long)
                for t in range(15, -1, -1):
                    bi = bp_a[t, best_m, cur_b].long()
                    wb[:, t] = in_w[cur_b, bi]
                    vb[:, t] = in_v[cur_b, bi]
                    cur_b = in_sp[cur_b, bi]
                w_seq[b_sl] = wb
                v_seq[b_sl] = vb

        Q_out[i0:i1] = lut[w_seq].reshape(C, 32)
        if return_v_steps:
            assert V_out is not None
            V_out[i0:i1] = v_seq.to(torch.uint8)

    return Q_out, V_out


# =============================================================================
# 4. Block-32 LDLQ Matrix Encoder, Rate Allocator & Byte Ledger
# =============================================================================


@torch.no_grad()
def prepare_pair8k_hpack_chol(
    H_in: Optional[torch.Tensor],
    K: int,
    device: torch.device,
    *,
    damp: float = 0.03,
    apply_h128: bool = True,
    qmma_col_order: bool = True,
) -> Dict[str, torch.Tensor]:
    """Precompute damped rotated Hessian, Cholesky factor, and batched 32x32 block inverses.

    Reusable across TP ranks sharing `H_in` (replaces 192 sequential Python triangular solves
    with 1 batched CUDA solve and avoids redundant Cholesky factorizations).
    """
    if H_in is not None:
        H0 = 0.5 * (H_in.to(device=device, dtype=torch.float32) + H_in.to(device=device, dtype=torch.float32).t())
        H_rot = fwht128_torch(fwht128_torch(H0).t()).t() if apply_h128 else H0
        diag_mean = torch.diagonal(H_rot).mean().clamp(min=1e-6)
        if damp > 0.0:
            H_rot = H_rot + (damp * diag_mean) * torch.eye(K, device=device, dtype=torch.float32)
    else:
        H_rot = torch.eye(K, device=device, dtype=torch.float32)

    if qmma_col_order:
        perm_full = (
            torch.arange(K // 128, device=device)[:, None] * 128
            + torch.from_numpy(QMMA_LANE128_TO_H128).to(device)[None, :]
        ).reshape(-1)
        H_enc = H_rot.index_select(0, perm_full).index_select(1, perm_full)
    else:
        H_enc = H_rot

    try:
        L_chol = torch.linalg.cholesky(H_enc)
    except torch.linalg.LinAlgError:
        dm = torch.diagonal(H_enc).mean().clamp(min=1e-6)
        H_enc = H_enc + (0.05 * dm) * torch.eye(K, device=device, dtype=torch.float32)
        L_chol = torch.linalg.cholesky(H_enc)

    L_diag = torch.diagonal(L_chol).clamp(min=1e-6)
    h_diag = L_diag * L_diag
    n_blk32 = K // 32
    eye32 = torch.eye(32, device=device, dtype=torch.float32).expand(n_blk32, 32, 32)
    L_blks = L_chol.view(n_blk32, 32, n_blk32, 32).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
    L_blk_inv = torch.linalg.solve_triangular(L_blks, eye32, upper=False)
    return {
        "H_enc": H_enc,
        "L_chol": L_chol,
        "h_diag": h_diag,
        "L_blk_inv": L_blk_inv,
    }


@torch.no_grad()
def encode_bvt33_pair8k_matrix(
    W: torch.Tensor,
    rate_id: int,
    *,
    H_in: Optional[torch.Tensor] = None,
    hpack_chol: Optional[Dict[str, torch.Tensor]] = None,
    damp: float = 0.03,
    scale_iters: int = 2,
    apply_h128: bool = True,
    fuse_w2_h512: bool = False,
    qmma_col_order: bool = True,
    wava_revs: int = 2,
    top_k_fallback: int = 8,
    use_cuda_kernel: bool = True,
    return_tile_words: bool = True,
) -> Dict[str, Any]:
    """Encode `W [N, K]` into bit-exact `BVT v3.3 PAIR8K` super-blocks + FP16 row scales.

    Applies FWHT128 rotation, optional left-fused H512 for DS41 W2, static Blackwell `m16n8k32`
    lane permutation, Block-32 LDLQ error feedback with O(S) circular tail-biting WAVA, and
    closed-form Hessian-weighted FP16 `row_scale` refinement after every iteration (incl. final).
    """
    rid = int(rate_id)
    sp = PAIR8K_RATE_SPECS[rid]
    dev = W.device
    Wf = W.to(dtype=torch.float32)
    N, K = Wf.shape
    assert N % 16 == 0 and K % 128 == 0, f"Expected N%16==0, K%128==0, got {(N, K)}"

    W_work = fuse_w2_h512_left(Wf) if fuse_w2_h512 else Wf
    W_rot = fwht128_torch(W_work) if apply_h128 else W_work.clone()
    W_enc = permute_h128_to_lane128(W_rot) if qmma_col_order else W_rot

    if hpack_chol is None:
        hpack_chol = prepare_pair8k_hpack_chol(
            H_in, K, dev, damp=damp, apply_h128=apply_h128, qmma_col_order=qmma_col_order
        )
    H_enc = hpack_chol["H_enc"]
    L_chol = hpack_chol["L_chol"]
    h_diag = hpack_chol["h_diag"]
    L_blk_inv = hpack_chol["L_blk_inv"]
    n_blk32 = K // 32

    h_w = h_diag / h_diag.mean().clamp(min=1e-12)
    rms = (W_enc.pow(2) * h_w[None, :]).mean(dim=1).sqrt().clamp(min=1e-8)
    row_scale = (rms * (sp.g_nom / 0.94)).to(torch.float16).float().clamp(min=1e-6)

    Q_best = torch.empty_like(W_enc)
    W_ldlq_enc = torch.empty_like(W_enc)
    if sp.is_dual2:
        v_best = torch.empty((N, n_blk32, 2, 16), device=dev, dtype=torch.uint8)
    else:
        v_best = torch.empty((N, n_blk32, 16), device=dev, dtype=torch.uint8)

    n_iters = max(1, int(scale_iters))
    for it in range(n_iters):
        acc_res = torch.zeros((N, K), device=dev, dtype=torch.float32)
        last_it = it == n_iters - 1
        for b in range(n_blk32 - 1, -1, -1):
            c0, c1 = 32 * b, 32 * b + 32
            w_t = W_enc[:, c0:c1] + acc_res[:, c0:c1] @ L_blk_inv[b]
            target = w_t / row_scale[:, None]
            q_b, v_b = quant_blk32_pair8k_wava(
                target,
                h_diag[c0:c1],
                rid,
                return_v_steps=last_it,
                wava_revs=wava_revs,
                top_k_fallback=top_k_fallback,
                use_cuda_kernel=use_cuda_kernel,
            )
            if last_it and v_b is not None:
                v_best[:, b] = v_b
                W_ldlq_enc[:, c0:c1] = w_t
            Q_best[:, c0:c1] = q_b
            err_b = W_enc[:, c0:c1] - q_b * row_scale[:, None]
            if b > 0:
                acc_res[:, :c0].addmm_(err_b, L_chol[c0:c1, :c0])

        # Closed-form Hessian-weighted optimal row scale after every iteration (including final).
        QH = Q_best @ H_enc
        num = (W_enc * QH).sum(dim=1)
        den = (Q_best * QH).sum(dim=1).clamp(min=1e-12)
        rs_opt = (num / den).clamp(min=1e-6)
        rs_opt = torch.where(den < 1e-10, row_scale, rs_opt)
        row_scale = rs_opt.to(torch.float16).float().clamp(min=1e-6)

    if v_best.is_cuda:
        if sp.is_dual2:
            tw_hi_t = pack_v_steps_to_tile_words_torch(v_best[:, :, 0, :], sp.hi_rate)
            tw_lo_t = pack_v_steps_to_tile_words_torch(v_best[:, :, 1, :], sp.lo_rate)
            tw_t = torch.stack([tw_hi_t, tw_lo_t], dim=0)
        else:
            tw_t = pack_v_steps_to_tile_words_torch(v_best, rid)
        codes_sb = pack_pair8k_sb_bytes(tw_t, rid)
        tile_words_u32 = tw_t.cpu().numpy().view(np.uint32) if return_tile_words else None
    else:
        v_np = v_best.cpu().numpy()
        if sp.is_dual2:
            tw_hi = pack_v_steps_to_tile_words_np(v_np[:, :, 0, :], sp.hi_rate)
            tw_lo = pack_v_steps_to_tile_words_np(v_np[:, :, 1, :], sp.lo_rate)
            tile_words_u32 = np.stack([tw_hi, tw_lo], axis=0)
        else:
            tile_words_u32 = pack_v_steps_to_tile_words_np(v_np, rid)
        codes_sb = pack_pair8k_sb_bytes(tile_words_u32, rid)

    row_scale_fp16 = row_scale.to(torch.float16).contiguous()
    W_hat_enc = Q_best * row_scale_fp16.float()[:, None]
    W_hat_rot = unpermute_lane128_to_h128(W_hat_enc) if qmma_col_order else W_hat_enc
    W_hat_work = fwht128_torch(W_hat_rot) if apply_h128 else W_hat_rot
    W_hat = fuse_w2_h512_left(W_hat_work) if fuse_w2_h512 else W_hat_work
    W_k32_ref = unpermute_lane128_to_k32(W_hat_enc) if qmma_col_order else W_hat_enc

    return {
        "rate_id": rid,
        "B": sp.B,
        "tile_words_u32": tile_words_u32,
        "codes_sb": codes_sb,
        "row_scale_fp16": row_scale_fp16,
        "Q_e4m3": Q_best,
        "W_ldlq_enc": W_ldlq_enc,
        "W_hat": W_hat,
        "W_k32_ref": W_k32_ref,
        "fuse_w2_h512": bool(fuse_w2_h512),
    }


def compute_pair8k_byte_ledger(
    E: int,
    H: int,
    I: int,
    w1_rates: Sequence[int],
    w2_rates: Sequence[int],
    *,
    gated_w1: bool = True,
) -> Dict[str, Any]:
    """Exact resident GPU byte ledger for BVT v3.3 PAIR8K (codes + FP16 s0 + meta; 0 block scales)."""
    FC1 = 2 * I if gated_w1 else I
    assert len(w1_rates) == E and len(w2_rates) == E
    assert FC1 % 16 == 0 and H % 128 == 0 and I % 128 == 0

    w1_sb_cnt = (FC1 // 16) * (H // 128)
    w2_sb_cnt = (H // 16) * (I // 128)
    w1_payload = sum(w1_sb_cnt * pair8k_sb_bytes(int(r)) for r in w1_rates)
    w2_payload = sum(w2_sb_cnt * pair8k_sb_bytes(int(r)) for r in w2_rates)
    payload_bytes = w1_payload + w2_payload
    row_scale_bytes = E * (FC1 + H) * 2
    offsets_bytes = E * 8 * 2
    rates_bytes = E * 1 * 2
    total_bytes = payload_bytes + row_scale_bytes + offsets_bytes + rates_bytes
    total_weights = E * (FC1 * H + H * I)
    return {
        "format": "bvt_v33_pair8k",
        "scale_mode": "s0_only",
        "sfb": 127,
        "num_experts": int(E),
        "hidden": int(H),
        "inter": int(I),
        "gated_w1": bool(gated_w1),
        "total_weights": int(total_weights),
        "payload_bytes": int(payload_bytes),
        "align_pad_bytes": 0,
        "row_scale_bytes": int(row_scale_bytes),
        "offsets_bytes": int(offsets_bytes),
        "rates_bytes": int(rates_bytes),
        "total_resident_bytes": int(total_bytes),
        "code_bpw": round(8.0 * payload_bytes / total_weights, 6),
        "effective_bpw": round(8.0 * total_bytes / total_weights, 6),
    }


def solve_pair8k_rate_allocation(
    importance: np.ndarray,
    *,
    target_bpw: float,
    w1_weights_per_exp: int,
    w2_weights_per_exp: int,
    row_scale_bytes_per_exp: int,
    meta_bytes_per_exp: int = 18,
    allowed_rates: Sequence[int] = PAIR8K_MENU,
    w2_importance_mult: float = 0.70,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Exact convex-hull marginal-distortion-per-byte water-filling over BVT v3.3 PAIR8K rates."""
    imp = np.asarray(importance, dtype=np.float64).reshape(-1)
    n_exp = imp.size
    imp = np.maximum(imp, np.mean(imp) * 0.05 + 1e-12)
    pts = sorted((PAIR8K_RATE_SPECS[int(r)].bpw, PAIR8K_RATE_SPECS[int(r)].n01_mse, int(r)) for r in set(allowed_rates))
    assert len(pts) >= 1

    hull: List[Tuple[float, float, int]] = []
    for p in pts:
        while len(hull) >= 2:
            x1, y1, _ = hull[-2]
            x2, y2, _ = hull[-1]
            x3, y3, _ = p
            if (y2 - y1) * (x3 - x2) >= (y3 - y2) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append(p)
    hr = [p[2] for p in hull]
    hb = [p[0] for p in hull]
    hm = [p[1] for p in hull]

    total_w = n_exp * (w1_weights_per_exp + w2_weights_per_exp)
    budget_bytes = int(math.floor(total_w * float(target_bpw) / 8.0))
    overhead_bytes = n_exp * (row_scale_bytes_per_exp + meta_bytes_per_exp)
    code_budget = budget_bytes - overhead_bytes

    w1_idx = np.zeros(n_exp, dtype=np.int32)
    w2_idx = np.zeros(n_exp, dtype=np.int32)
    cur_code_bytes = int(round(total_w * hb[0] / 8.0))
    heap: List[Tuple[float, int, int, int, int]] = []

    def _push(proj: int, e: int, idx: int) -> None:
        if idx + 1 >= len(hr):
            return
        w_cnt = w1_weights_per_exp if proj == 0 else w2_weights_per_exp
        mult = 1.0 if proj == 0 else w2_importance_mult
        db = int(round(w_cnt * (hb[idx + 1] - hb[idx]) / 8.0))
        dg = imp[e] * mult * (hm[idx] - hm[idx + 1])
        heapq.heappush(heap, (-dg / max(db, 1), proj, e, idx + 1, db))

    for e in range(n_exp):
        _push(0, e, 0)
        _push(1, e, 0)

    while heap:
        _, proj, e, nxt, db = heapq.heappop(heap)
        if cur_code_bytes + db > code_budget:
            continue
        cur_code_bytes += db
        if proj == 0:
            w1_idx[e] = nxt
        else:
            w2_idx[e] = nxt
        _push(proj, e, nxt)

    w1_rates = np.array([hr[i] for i in w1_idx], dtype=np.uint8)
    w2_rates = np.array([hr[i] for i in w2_idx], dtype=np.uint8)
    total_res = cur_code_bytes + overhead_bytes
    stats = {
        "target_bpw": float(target_bpw),
        "code_bpw": round(8.0 * cur_code_bytes / total_w, 6),
        "effective_bpw": round(8.0 * total_res / total_w, 6),
        "code_bytes": int(cur_code_bytes),
        "overhead_bytes": int(overhead_bytes),
        "total_bytes": int(total_res),
        "budget_bytes": int(budget_bytes),
        "hull_rates": hr,
        "w1_hist": {PAIR8K_RATE_SPECS[int(k)].name: int(v) for k, v in zip(*np.unique(w1_rates, return_counts=True))},
        "w2_hist": {PAIR8K_RATE_SPECS[int(k)].name: int(v) for k, v in zip(*np.unique(w2_rates, return_counts=True))},
    }
    return w1_rates, w2_rates, stats


__all__ = [
    "PAIR8K_F32",
    "PAIR8K_FULL_MENU",
    "PAIR8K_MENU",
    "PAIR8K_LOW_RATE_MENU",
    "validate_codebook_lut_u16",
    "PAIR8K_RATE_SPECS",
    "PAIR8K_RMS",
    "PAIR8K_U16",
    "Pair8kRateSpec",
    "build_canonical_pair8k_table",
    "compute_pair8k_byte_ledger",
    "decode_tile_words_ref_np",
    "encode_bvt33_pair8k_matrix",
    "get_pair8k_lut_f32",
    "pack_pair8k_sb_bytes",
    "pack_v_steps_to_tile_words_np",
    "pair8k_sb_bytes",
    "prepare_pair8k_hpack_chol",
    "quant_blk32_pair8k_wava",
    "solve_pair8k_rate_allocation",
    "unpack_pair8k_sb_to_k32_np",
]
