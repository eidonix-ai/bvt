# SPDX-License-Identifier: Apache-2.0
"""BVT v4.1 post-freeze feature package.

Keeps frozen v4 ABI (`dev/v4`) untouched for Paper 1 while developing:
  1. Dyadic INT8-aligned canonical E4M3 LUTs (`max(LUT) <= 63.5`, `sigma = 16.0`)
     supporting `P1_8K_D2`, `P1_4K_D4`, and compact `P1_2K_D4`.
  2. Zero-bitrate cross-block stride permutation (`stride_perm_before_h128`)
     for single-row-scale outlier equalization.
  3. Signal-processing Jackson SNR-normalized full-L + dB-Wiener depth
     transfer gain estimation and zero-floor KKT reverse water-filling.
"""
from .lut_dyadic import (
    CANONICAL_HASH_MUL,
    DYADIC_MAX_MAG,
    DYADIC_SIGMA,
    build_dyadic_lut_u16,
    decode_e4m3fn_unsigned,
    encode_e4m3fn_unsigned,
    inverse_stride_perm_blocks,
    stride_perm_before_h128,
    verify_dyadic_int8_alignment,
)
from .jackson_allocator import (
    JacksonAllocationResult,
    WienerGainResult,
    compute_wiener_transfer_gain,
    hann_smooth_log,
    solve_jackson_kkt_waterfill,
)

__all__ = [
    "CANONICAL_HASH_MUL",
    "DYADIC_MAX_MAG",
    "DYADIC_SIGMA",
    "JacksonAllocationResult",
    "WienerGainResult",
    "build_dyadic_lut_u16",
    "compute_wiener_transfer_gain",
    "decode_e4m3fn_unsigned",
    "encode_e4m3fn_unsigned",
    "hann_smooth_log",
    "inverse_stride_perm_blocks",
    "solve_jackson_kkt_waterfill",
    "stride_perm_before_h128",
    "verify_dyadic_int8_alignment",
]
