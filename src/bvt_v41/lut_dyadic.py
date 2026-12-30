# SPDX-License-Identifier: Apache-2.0
"""BVT v4.1 dyadic INT8-aligned canonical E4M3 LUTs and cross-block stride permutation.

Implements two high-value cross-platform improvements from community silicon analysis (Nero):
  1. Exact dyadic INT8 codebook alignment (`sigma = 16.0`, `max(|LUT|) <= 63.5`), eliminating
     the single clipped `64.0` codepoint so every entry in `[4.0, 60.0]` maps losslessly onto
     multiples of `0.5` for INT8 tensor cores (Apple10 NAX, Hopper/Blackwell INT8, NPUs)
     at `0.000 dB` cost on Blackwell `mxf8f6f4` E4M3.
  2. Support for compact `P1_4K_D4` (2,048 pairs, 4 KiB) and `P1_2K_D4` (1,024 pairs, 2 KiB)
     profiles alongside Blackwell's default `P1_8K_D2` (4,096 pairs, 8 KiB).
  3. Zero-bitrate inter-block stride permutation (`stride_perm_before_h128`) equalizing
     per-block RMS energy across all `K / 128` blocks before `FWHT128`.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

CANONICAL_HASH_MUL = 0xCB622CEC
DYADIC_SIGMA = 16.0
DYADIC_MAX_MAG = 63.5  # Caps E4M3 magnitude below 64.0 -> exact 0.5-dyadic INT8 [-127, +127]
FROZEN_V4_P1_8K_D2_SHA256 = "40a28527112bfcc1f47de4eb9739c25ec26e531dd87b7bf6f52c77d0b81031e5"

PROFILE_NUM_ENTRIES: Dict[str, int] = {
    "P1_8K_D2": 4096,
    "P1_4K_D4": 2048,
    "P1_2K_D4": 1024,
}


def decode_e4m3fn_unsigned(code: int) -> float:
    """Decode an unsigned 7-bit OCP E4M3FN byte (`0 <= code <= 126`, excluding NaN `127`)."""
    if not (0 <= code <= 126):
        raise ValueError(f"Unsigned E4M3FN code out of valid non-NaN range [0, 126]: {code}")
    exp = (code >> 3) & 0xF
    mant = code & 0x7
    if exp == 0:
        return math.ldexp(mant / 8.0, -6)
    return math.ldexp(1.0 + mant / 8.0, exp - 7)


def encode_e4m3fn_unsigned(val: float, *, max_mag: float = DYADIC_MAX_MAG) -> int:
    """Quantize a non-negative float to the nearest unsigned OCP E4M3FN code <= `max_mag`."""
    if val < 0.0:
        raise ValueError(f"Expected non-negative magnitude, got {val}")
    capped = min(float(val), float(max_mag))
    best_code = 0
    best_err = float("inf")
    for c in range(127):
        v = decode_e4m3fn_unsigned(c)
        if v > max_mag + 1e-12:
            continue
        err = abs(v - capped)
        if err < best_err:
            best_err = err
            best_code = c
    return best_code


def _inv_norm_cdf(p: float) -> float:
    """Rational Acklam approximation to standard normal inverse CDF `Phi^{-1}(p)`."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability must lie in (0, 1), got {p}")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1.0
    )


def _hash_u32(x: int, mul: int = CANONICAL_HASH_MUL) -> int:
    h = ((x & 0xFFFFFFFF) * (mul & 0xFFFFFFFF)) & 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x7FEB352D) & 0xFFFFFFFF
    h ^= h >> 15
    return h


@dataclass(frozen=True)
class DyadicAlignmentReport:
    profile: str
    num_entries: int
    max_magnitude: float
    clipped_ge_64: int
    rms_e4m3: float
    int8_sqnr_db: float
    exact_half_grid_power_frac: float
    sha256: str


def build_dyadic_lut_u16(
    profile: str = "P1_4K_D4",
    *,
    sigma: float = DYADIC_SIGMA,
    max_mag: float = DYADIC_MAX_MAG,
    hash_mul: int = CANONICAL_HASH_MUL,
    allow_non_v4_abi: bool = False,
) -> List[int]:
    """Generate an experimental dyadic INT8-aligned unsigned E4M3 pair LUT (`uint16` packed).

    IMPORTANT ABI SAFEGUARD (pre-flight audit catch by Martin Vit):
    Frozen BVT v4 / v4.1 `HYB-E4M3` uses the canonical R2-polar `P1_8K_D2` LUT (SHA-256
    `40a28527...`). Regenerating `P1_8K_D2` via Acklam inverse-normal CDF produces a distinct
    table that would break frozen wire ABI SHA-256 for `0.000 dB` gain on Blackwell E4M3.
    Therefore `profile="P1_8K_D2"` is refused unless `allow_non_v4_abi=True` is passed
    explicitly for non-v4 / v5 experimental research. To clamp an existing frozen LUT to
    `<= 63.5` for experimental INT8/Apple10 testing without regenerating entries, use
    `clamp_frozen_lut_dyadic_int8()`.
    """
    if profile not in PROFILE_NUM_ENTRIES:
        raise ValueError(f"Unsupported profile {profile!r}; expected one of {sorted(PROFILE_NUM_ENTRIES)}")
    if profile == "P1_8K_D2" and not allow_non_v4_abi:
        raise ValueError(
            "Refusing to regenerate frozen BVT v4/v4.1 P1_8K_D2 via Acklam CDF (would break "
            "frozen R2-polar ABI SHA 40a28527...). Keep the canonical frozen P1_8K_D2 LUT for "
            "v4/v4.1, or pass allow_non_v4_abi=True explicitly for experimental v5 studies."
        )
    n = PROFILE_NUM_ENTRIES[profile]
    is_d4 = profile.endswith("_D4")
    lut: List[int] = []
    for idx in range(n):
        h0 = _hash_u32(idx * 2 + 1, hash_mul)
        h1 = _hash_u32(idx * 2 + 2, hash_mul)
        # Map uniform uint32 to half-normal |N(0, 1)| quantiles via (0.5, 1.0)
        u0 = 0.5 + ((h0 + 0.5) / 4294967296.0) * 0.5
        u1 = 0.5 + ((h1 + 0.5) / 4294967296.0) * 0.5
        v0 = sigma * _inv_norm_cdf(min(u0, 1.0 - 1e-12))
        v1 = sigma * _inv_norm_cdf(min(u1, 1.0 - 1e-12))
        c0 = encode_e4m3fn_unsigned(v0, max_mag=max_mag)
        c1 = encode_e4m3fn_unsigned(v1, max_mag=max_mag)
        if is_d4 and c0 > c1:
            c0, c1 = c1, c0
        lut.append((c0 & 0x7F) | ((c1 & 0x7F) << 8))
    return lut


def clamp_frozen_lut_dyadic_int8(
    frozen_lut_u16: Sequence[int],
    *,
    max_mag: float = DYADIC_MAX_MAG,
) -> Tuple[List[int], int]:
    """Clamp ONLY entries exceeding `max_mag` (e.g., 64.0 -> 60.0) in a frozen E4M3 LUT.

    Preserves 100% of entries already <= `max_mag` verbatim (zero Acklam regeneration drift).
    Returns `(clamped_lut_u16, num_clamped_scalars)`.
    """
    max_code = encode_e4m3fn_unsigned(max_mag, max_mag=max_mag)
    out: List[int] = []
    clamped = 0
    for entry in frozen_lut_u16:
        if entry & 0x8080:
            raise ValueError(f"Non-zero sign bit in unsigned LUT entry: 0x{entry:04x}")
        c0 = entry & 0x7F
        c1 = (entry >> 8) & 0x7F
        if decode_e4m3fn_unsigned(c0) > max_mag + 1e-12:
            c0 = max_code
            clamped += 1
        if decode_e4m3fn_unsigned(c1) > max_mag + 1e-12:
            c1 = max_code
            clamped += 1
        out.append((c0 & 0x7F) | ((c1 & 0x7F) << 8))
    return out, clamped


def verify_dyadic_int8_alignment(lut_u16: Sequence[int], profile: str = "P1_8K_D2") -> DyadicAlignmentReport:
    """Audit E4M3 LUT magnitudes, zero sign/NaN bits, INT8 SQNR (scale=0.5), and SHA-256."""
    max_mag = 0.0
    clipped_ge_64 = 0
    sig_pow = 0.0
    err_pow = 0.0
    exact_pow = 0.0
    raw_bytes = bytearray()

    for entry in lut_u16:
        if entry & 0x8080:
            raise ValueError(f"Non-zero sign bit detected in unsigned LUT entry: 0x{entry:04x}")
        raw_bytes.extend(int(entry).to_bytes(2, "little"))
        for c in (entry & 0x7F, (entry >> 8) & 0x7F):
            v = decode_e4m3fn_unsigned(c)
            if v > max_mag:
                max_mag = v
            if v >= 64.0:
                clipped_ge_64 += 1
            sig_pow += v * v
            # INT8 quantization with step = 0.5 (range [0, 63.5] <-> int8 [0, 127])
            q_int = min(127, int(round(v * 2.0)))
            v_q = q_int * 0.5
            diff = v - v_q
            err_pow += diff * diff
            if abs(diff) <= 1e-12:
                exact_pow += v * v

    rms = math.sqrt(sig_pow / max(2 * len(lut_u16), 1))
    sqnr_db = 10.0 * math.log10(sig_pow / max(err_pow, 1e-30))
    return DyadicAlignmentReport(
        profile=profile,
        num_entries=len(lut_u16),
        max_magnitude=max_mag,
        clipped_ge_64=clipped_ge_64,
        rms_e4m3=rms,
        int8_sqnr_db=sqnr_db,
        exact_half_grid_power_frac=exact_pow / max(sig_pow, 1e-30),
        sha256=hashlib.sha256(bytes(raw_bytes)).hexdigest(),
    )


def stride_perm_before_h128(row: Sequence[float], block_size: int = 128) -> List[float]:
    """Zero-bitrate inter-block stride permutation equalizing block RMS across `K / block_size` blocks.

    Maps element `(b, j)` (block `b`, offset `j`) to output block `(b + j) % B` at offset `j`.
    Because every output block draws evenly from all `B = K // block_size` input blocks (cycling
    across `j = 0..block_size-1`), localized high-RMS outlier blocks are spread uniformly across
    the entire row before `FWHT128` at `0.000` extra bpw.
    """
    k = len(row)
    if k == 0 or k % block_size != 0:
        raise ValueError(f"Row length {k} must be a positive multiple of block_size={block_size}")
    n_blocks = k // block_size
    out = [0.0] * k
    for b in range(n_blocks):
        base_in = b * block_size
        for j in range(block_size):
            b_out = (b + j) % n_blocks
            out[b_out * block_size + j] = float(row[base_in + j])
    return out


def inverse_stride_perm_blocks(row_perm: Sequence[float], block_size: int = 128) -> List[float]:
    """Exact inverse of `stride_perm_before_h128`."""
    k = len(row_perm)
    if k == 0 or k % block_size != 0:
        raise ValueError(f"Row length {k} must be a positive multiple of block_size={block_size}")
    n_blocks = k // block_size
    out = [0.0] * k
    for b in range(n_blocks):
        base_out = b * block_size
        for j in range(block_size):
            b_in = (b + j) % n_blocks
            out[base_out + j] = float(row_perm[b_in * block_size + j])
    return out
