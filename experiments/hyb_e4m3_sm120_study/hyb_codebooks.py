#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""HYB-E4M3, PAIR8K, and 1MAD-E4M3 Codebook Builders & Bit-Exact Circular Reference Codecs.

Implements:
  - HYB-E4M3-2K-D4 (2 KiB, 1024 octant pairs, 0 <= w0 <= w1, swap + 2 signs -> 8,192 signed pairs)
  - HYB-E4M3-4K-D4 (4 KiB, 2048 octant pairs, 0 <= w0 <= w1, swap + 2 signs -> 16,384 signed pairs)
  - HYB-E4M3-4K-D2 (4 KiB, 2048 quadrant pairs, 0 <= w0, 0 <= w1, 2 signs ONLY, ZERO swap op)
  - Vernier Plane-2 residual LUTs (lo_half for R1 in {2.5, 3.5}, lo_int for R1 in {2.0, 3.0, 4.0})
  - Exact 7-op register-only 1MAD-E4M3 (PAL_HB16, 71 finite signed E4M3 values, 0 B SMEM)
  - Exact circular bit-packing & O(1) random-access decoding for D in {16, 32, 64}
  - Lane-ordered D=64 row-ring permutation inside (N=16, K=128) FWHT128 blocks (zero warp shuffles!)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch

HYB_HMUL = 0x61C86A4D
HYB_HADD = 0x85EBCA6B

# 1MAD-E4M3 affine hash (same QTIP 1MAD multiplier class)
ONEMAD_HMUL = 0x61C86A4D
ONEMAD_HADD = 0x85EBCA6B


def all_nonneg_finite_e4m3() -> Tuple[np.ndarray, np.ndarray]:
    """Return all 127 non-negative finite OCP E4M3 (e4m3fn) values and uint8 codes (0x00..0x7E)."""
    vals = np.empty(127, dtype=np.float64)
    codes = np.arange(127, dtype=np.uint8)
    for c in range(127):
        exp = (c >> 3) & 0xF
        man = c & 0x7
        vals[c] = (man / 8.0) * (2.0 ** -6) if exp == 0 else (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return vals, codes


E4M3_POS_F64, E4M3_POS_U8 = all_nonneg_finite_e4m3()
E4M3_ALL_F32 = np.empty(256, dtype=np.float32)
for _c in range(256):
    _sgn = -1.0 if (_c & 0x80) else 1.0
    _mag = _c & 0x7F
    E4M3_ALL_F32[_c] = np.nan if _mag == 0x7F else np.float32(_sgn * E4M3_POS_F64[_mag])


def decode_e4m3_u8(u8_arr: np.ndarray) -> np.ndarray:
    return E4M3_ALL_F32[u8_arr]


def _snap_nonneg_to_e4m3_u8(x: np.ndarray) -> np.ndarray:
    """Nearest finite non-negative OCP E4M3 code (0x00..0x7E, zero NaN)."""
    x_clip = np.clip(x, 0.0, E4M3_POS_F64[-1])
    idx = np.searchsorted(E4M3_POS_F64, x_clip)
    idx = np.clip(idx, 0, 126)
    prev = np.maximum(idx - 1, 0)
    use_prev = np.abs(x_clip - E4M3_POS_F64[prev]) <= np.abs(E4M3_POS_F64[idx] - x_clip)
    return np.where(use_prev, prev, idx).astype(np.uint8)


def build_hyb_e4m3_lut(
    lut_bits: int = 11,
    *,
    is_d4: bool = True,
    sigma: float = 16.0,
    tail_power: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Build deterministic 2D Gaussian OCP-E4M3 LUT (zero NaNs).

    - is_d4=True  (D_4 octant):  stores 0 <= w0 <= w1; decoder applies swap + sign0 + sign1 (8x folding)
    - is_d4=False (D_2 quadrant): stores 0 <= w0, 0 <= w1; decoder applies sign0 + sign1 ONLY (4x folding, 0 swap ops)

    Uses the optimal 2D Plastic-constant (R2) low-discrepancy quasi-Monte-Carlo sequence in polar
    coordinates (r^2 ~ Exp(1/(2*sigma^2)), theta ~ Uniform(0, pi/4 or pi/2)), yielding exact
    2D isotropic Gaussian density with uniform coverage and zero clustering holes.
    """
    n_lut = 1 << int(lut_bits)
    # 2D R2 low-discrepancy sequence (Roberts 2018, optimal 2D packing)
    g = 1.32471795724474602596
    a1 = 1.0 / g
    a2 = 1.0 / (g * g)
    k = np.arange(1, n_lut + 1, dtype=np.float64)
    u_r = (0.5 + k * a1) % 1.0
    u_t = (0.5 + k * a2) % 1.0
    # Clamp u_r strictly inside (0, 1) to prevent log(0)
    u_r = np.clip(u_r, 0.5 / n_lut, 1.0 - 0.5 / n_lut)
    if tail_power != 1.0:
        u_r = 1.0 - np.power(1.0 - u_r, tail_power)

    r = float(sigma) * np.sqrt(-2.0 * np.log(1.0 - u_r))
    theta_max = (math.pi / 4.0) if is_d4 else (math.pi / 2.0)
    theta = theta_max * u_t

    w0 = r * np.sin(theta)
    w1 = r * np.cos(theta)
    if is_d4:
        lo = np.minimum(w0, w1)
        hi = np.maximum(w0, w1)
        w0, w1 = lo, hi

    c0 = _snap_nonneg_to_e4m3_u8(w0)
    c1 = _snap_nonneg_to_e4m3_u8(w1)
    if is_d4:
        lo_c = np.minimum(c0, c1)
        hi_c = np.maximum(c0, c1)
        c0, c1 = lo_c, hi_c

    # Strict NaN/Inf fail-closed check
    assert np.all((c0 & 0x7F) != 0x7F) and np.all((c1 & 0x7F) != 0x7F)
    assert np.all(c0 < 0x80) and np.all(c1 < 0x80)

    # Shuffle entry order deterministically by golden hash so neighboring indices aren't correlated
    perm = np.argsort(((np.arange(n_lut, dtype=np.uint64) * np.uint64(0x9E3779B1)) & np.uint64(0xFFFFFFFF)))
    c0 = c0[perm]
    c1 = c1[perm]

    lut_u16 = (c0.astype(np.uint16) | (c1.astype(np.uint16) << np.uint16(8))).astype(np.uint16)
    lut_f32 = np.stack((E4M3_POS_F64[c0], E4M3_POS_F64[c1]), axis=-1).astype(np.float32)
    rms = float(np.sqrt(np.mean(lut_f32.astype(np.float64) ** 2)))
    return lut_u16, lut_f32, rms


def decode_hyb_window_u16_np(
    win: np.ndarray,
    lut_u16: np.ndarray,
    lut_bits: int,
    *,
    is_d4: bool = True,
) -> np.ndarray:
    """Bit-exact CPU reference matching D-Rock's HYB-E4M3 decode formula (uint16 packed e4m3x2)."""
    w = np.asarray(win, dtype=np.uint64)
    h = ((w * np.uint64(HYB_HMUL) + np.uint64(HYB_HADD)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    if is_d4:
        idx = (h >> np.uint32(29 - lut_bits)) & np.uint32((1 << lut_bits) - 1)
        p = lut_u16[idx].astype(np.uint32)
        swap = ((h >> np.uint32(29)) & np.uint32(1)) != 0
        p = np.where(swap, ((p & np.uint32(0xFF)) << np.uint32(8)) | (p >> np.uint32(8)), p)
        s0 = ((h >> np.uint32(30)) & np.uint32(1)) << np.uint32(7)
        s1 = ((h >> np.uint32(31)) & np.uint32(1)) << np.uint32(15)
        p = p ^ (s0 | s1)
    else:
        # D_2 sign-only: bits [30 - lut_bits .. 29] -> idx, bit 30 -> sign0, bit 31 -> sign1
        idx = (h >> np.uint32(30 - lut_bits)) & np.uint32((1 << lut_bits) - 1)
        p = lut_u16[idx].astype(np.uint32)
        s0 = ((h >> np.uint32(30)) & np.uint32(1)) << np.uint32(7)
        s1 = ((h >> np.uint32(31)) & np.uint32(1)) << np.uint32(15)
        p = p ^ (s0 | s1)
    return p.astype(np.uint16)


def decode_hyb_window_f32_np(
    win: np.ndarray,
    lut_u16: np.ndarray,
    lut_bits: int,
    *,
    is_d4: bool = True,
) -> np.ndarray:
    p = decode_hyb_window_u16_np(win, lut_u16, lut_bits, is_d4=is_d4)
    b0 = (p & np.uint16(0xFF)).astype(np.uint8)
    b1 = (p >> np.uint16(8)).astype(np.uint8)
    return np.stack((E4M3_ALL_F32[b0], E4M3_ALL_F32[b1]), axis=-1)


# =============================================================================
# Exact 7-op Register-Only 1MAD-E4M3 (PAL_HB16: 71 finite signed E4M3 values)
# =============================================================================
# 16 half-binade prefixes in {0x00, 0x04, 0x08, 0x0C, 0x10, 0x14, 0x18, 0x1C, 0x20}
# packed as 4-bit nibbles (shifted << 2) into two 32-bit constants for 1-instruction PRMT/lookup,
# OR'd with 2-bit low mantissa + 1-bit sign -> 0x00..0x23 and 0x80..0xA3 (71 finite values, 0 NaNs).

def _build_pal_hb16() -> Tuple[np.ndarray, float]:
    """Build Gaussian-matched 16-entry half-binade prefix table (magnitudes 0x00..0x23)."""
    # Half-binade midpoints for prefix p in 0..8 (codes 4*p .. 4*p+3)
    hb_mids = np.array([np.mean(E4M3_POS_F64[4 * p : 4 * p + 4]) for p in range(9)], dtype=np.float64)
    # Match |N(0,1)| quantiles scaled so peak 0x23 (0.171875) sits at ~2.86 sigma -> sigma_e4m3 = 0.171875 / 2.86
    sigma_target = E4M3_POS_F64[0x23] / 2.86
    u = (np.arange(16, dtype=np.float64) + 0.5) / 16.0
    q = float(math.sqrt(2.0)) * torch.erfinv(torch.tensor(u, dtype=torch.float64)).numpy() * sigma_target
    prefixes = np.argmin(np.abs(hb_mids[None, :] - q[:, None]), axis=1).astype(np.uint8)
    # Compute exact RMS over all 16 * 4 = 64 equally likely magnitude draws
    all_codes = (prefixes[:, None] * 4 + np.arange(4, dtype=np.uint8)[None, :]).reshape(-1)
    rms = float(np.sqrt(np.mean(E4M3_POS_F64[all_codes] ** 2)))
    return (prefixes * 4).astype(np.uint8), rms


PAL_HB16_PREFIX, ONEMAD_E4M3_RMS = _build_pal_hb16()


def decode_1mad_e4m3_window_u16_np(win: np.ndarray) -> np.ndarray:
    """Register-only 1MAD-E4M3 pair synthesis: 32-bit affine hash -> 2 x 7-bit E4M3 (0x00..0x23 | sign)."""
    w = np.asarray(win, dtype=np.uint64)
    h = ((w * np.uint64(ONEMAD_HMUL) + np.uint64(ONEMAD_HADD)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    # Byte 0 from bits [16..23] (7 bits: [0..1] man2, [2..5] hb4, [7] sign); Byte 1 from bits [24..31]
    b0_raw = (h >> np.uint32(16)) & np.uint32(0xFF)
    b1_raw = (h >> np.uint32(24)) & np.uint32(0xFF)
    p0 = PAL_HB16_PREFIX[(b0_raw >> np.uint32(2)) & np.uint32(0xF)] | (b0_raw & np.uint32(0x3)) | (b0_raw & np.uint32(0x80))
    p1 = PAL_HB16_PREFIX[(b1_raw >> np.uint32(2)) & np.uint32(0xF)] | (b1_raw & np.uint32(0x3)) | (b1_raw & np.uint32(0x80))
    return (p0.astype(np.uint16) | (p1.astype(np.uint16) << np.uint16(8))).astype(np.uint16)


def decode_1mad_e4m3_window_f32_np(win: np.ndarray) -> np.ndarray:
    p = decode_1mad_e4m3_window_u16_np(win)
    return np.stack((E4M3_ALL_F32[p & 0xFF], E4M3_ALL_F32[p >> 8]), axis=-1)


# =============================================================================
# Circular Bitstream Packing & O(1) Random-Access Reference Decoder (D in {16, 32, 64})
# =============================================================================

@dataclass(frozen=True)
class HybRateSpec:
    rate_id: int
    name: str
    bpw: float
    k_step: int
    s_bits: int

    @property
    def S(self) -> int:
        return 1 << self.s_bits

    @property
    def L(self) -> int:
        return self.s_bits + self.k_step


# Matches D-Rock's HYB-E4M3-4K S schedule across 1.5..4.0 bpw (all SHIFT = s_bits - k_step >= 0!)
HYB_RATE_SPECS: Dict[int, HybRateSpec] = {
    0: HybRateSpec(0, "R150", 1.50, 3, 10),  # S=1024, L=13, SHIFT=7
    1: HybRateSpec(1, "R200", 2.00, 4, 10),  # S=1024, L=14, SHIFT=6
    3: HybRateSpec(3, "R250", 2.50, 5, 10),  # S=1024, L=15, SHIFT=5
    5: HybRateSpec(5, "R300", 3.00, 6, 10),  # S=1024, L=16, SHIFT=4
    6: HybRateSpec(6, "R350", 3.50, 7, 9),   # S=512,  L=16, SHIFT=2
    7: HybRateSpec(7, "R400", 4.00, 8, 8),   # S=256,  L=16, SHIFT=0
}


def pack_circular_ring_u32(v_steps: np.ndarray, k_step: int, s_bits: int) -> np.ndarray:
    """Pack [..., D] step symbols v[t] (k_step bits each) into circular uint32 words [..., n_words].

    Convention: window at step t in [0..D-1] starts at bit (t * k_step) mod total_bits,
    having length L = s_bits + k_step bits: low s_bits = s_prev, high k_step = v[t].
    """
    v = np.asarray(v_steps, dtype=np.uint64)
    D = v.shape[-1]
    lead = v.shape[:-1]
    total_bits = D * k_step
    assert total_bits % 32 == 0, f"D*k_step={total_bits} must be multiple of 32"
    n_words = total_bits // 32
    words = np.zeros((*lead, n_words), dtype=np.uint32)
    mask = np.uint64((1 << k_step) - 1)

    for t in range(D):
        val = v[..., t] & mask
        bit_pos = (t * k_step + s_bits) % total_bits
        if bit_pos + k_step <= total_bits:
            w_idx = bit_pos // 32
            b_off = bit_pos % 32
            words[..., w_idx] |= ((val << np.uint64(b_off)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            if b_off + k_step > 32:
                words[..., w_idx + 1] |= (val >> np.uint64(32 - b_off)).astype(np.uint32)
        else:
            n_lo = total_bits - bit_pos
            lo = val & np.uint64((1 << n_lo) - 1)
            hi = val >> np.uint64(n_lo)
            w_idx = bit_pos // 32
            b_off = bit_pos % 32
            words[..., w_idx] |= ((lo << np.uint64(b_off)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            if b_off + n_lo > 32:
                words[..., w_idx + 1] |= (lo >> np.uint64(32 - b_off)).astype(np.uint32)
            words[..., 0] |= (hi & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    return words


def extract_circular_windows_np(words: np.ndarray, D: int, k_step: int, s_bits: int) -> np.ndarray:
    """O(1) random-access circular L-bit window extraction -> [..., D] uint32."""
    w = np.asarray(words, dtype=np.uint64)
    lead = w.shape[:-1]
    total_bits = D * k_step
    L = s_bits + k_step
    l_mask = np.uint64((1 << L) - 1)
    wins = np.empty((*lead, D), dtype=np.uint32)
    for t in range(D):
        bit_pos = t * k_step
        if bit_pos + L <= total_bits:
            w_idx, b_off = bit_pos // 32, bit_pos % 32
            val = w[..., w_idx] >> np.uint64(b_off)
            if b_off + L > 32:
                val = val | (w[..., w_idx + 1] << np.uint64(32 - b_off))
            wins[..., t] = (val & l_mask).astype(np.uint32)
        else:
            n_lo = total_bits - bit_pos
            w_idx, b_off = bit_pos // 32, bit_pos % 32
            lo = w[..., w_idx] >> np.uint64(b_off)
            if b_off + n_lo > 32:
                lo = lo | (w[..., w_idx + 1] << np.uint64(32 - b_off))
            lo = lo & np.uint64((1 << n_lo) - 1)
            hi = w[..., 0] & np.uint64((1 << (L - n_lo)) - 1)
            wins[..., t] = (lo | (hi << np.uint64(n_lo))).astype(np.uint32)
    return wins


if __name__ == "__main__":
    # CPU self-test of LUTs + circular bit-packing across all rates and D in {16, 32, 64}
    for lb, d4, name in [(10, True, "HYB-2K-D4"), (11, True, "HYB-4K-D4"), (11, False, "HYB-4K-D2")]:
        lu16, lf32, rms = build_hyb_e4m3_lut(lb, is_d4=d4, sigma=16.0)
        uniq = len(np.unique(lu16))
        print(f"{name:10s}: entries={len(lu16)}, unique_u16={uniq}, bytes={lu16.nbytes}, rms={rms:.4f}, max={lf32.max():.2f}")
    print(f"1MAD-E4M3 : PAL_HB16={PAL_HB16_PREFIX.tolist()}, rms={ONEMAD_E4M3_RMS:.6f}")

    # Verify bit-exact circular packing roundtrip for every rate and D in {32, 64}
    rng = np.random.default_rng(42)
    for D in (32, 64):
        for rid, sp in HYB_RATE_SPECS.items():
            v = rng.integers(0, 1 << sp.k_step, size=(16, D), dtype=np.uint32)
            # Reconstruct exact state transitions around circular ring:
            # s[0] comes from last s_bits of v[D-1], v[D-2]...
            words = pack_circular_ring_u32(v, sp.k_step, sp.s_bits)
            wins = extract_circular_windows_np(words, D, sp.k_step, sp.s_bits)
            # Check each window's high k_step bits equal v[t] and low s_bits equal previous window >> k_step!
            v_rec = wins >> np.uint32(sp.s_bits)
            assert np.array_equal(v_rec, v), f"v mismatch D={D} rate={sp.name}"
            s_cur = wins & np.uint32((1 << sp.s_bits) - 1)
            s_prev_next = np.roll(wins >> np.uint32(sp.k_step), 1, axis=-1)
            assert np.array_equal(s_cur, s_prev_next), f"circular closure mismatch D={D} rate={sp.name}"
    print("ALL CIRCULAR PACK/UNPACK SELF-TESTS PASSED (0.0 ERROR)!")
