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
    FROZEN_V4_P1_8K_D2_SHA256,
    build_dyadic_lut_u16,
    clamp_frozen_lut_dyadic_int8,
    decode_e4m3fn_unsigned,
    encode_e4m3fn_unsigned,
    inverse_stride_perm_blocks,
    stride_perm_before_h128,
    verify_dyadic_int8_alignment,
)
from .jackson_allocator import (
    DirectRDAllocationResult,
    JacksonAllocationResult,
    WienerGainResult,
    compute_early_cascade_weights,
    compute_wiener_transfer_gain,
    hann_smooth_log,
    solve_direct_rd_v41_allocation,
    solve_jackson_kkt_waterfill,
)
from .eb_moe_gauge import (
    EBMoEPriorConfig,
    FLARE_RS_MIN,
    RECOMMENDED_LW_ETA_W2,
    RelativeCholeskyResult,
    TailGuardVerdict,
    apply_swiglu_bilinear_gauge,
    compute_swiglu_bilinear_scales,
    eb_moe_shrink_hessian,
    eb_moe_shrink_w2_hessian,
    monotone_tail_guard,
    prepare_cholesky_fp64_rel,
)
from .swiglu_perm_fisher import (
    SwiGLUFisherResult,
    apply_within_tp_swiglu_perm,
    build_within_tp_free_swiglu_perm,
    compute_swiglu_output_fisher,
    normalize_fisher_row_weights,
)
from .turbo_codec import (
    BvtV4EncoderContext,
    DEFAULT_TURBO_CU_PATH,
    compile_l16_turbo_so,
    default_luts_dir,
    encode_batch_matrices_n32k64,
    encode_coupled_vernier_n32k64,
    load_bvt_v4_luts,
    load_p2_4k_d4_lut,
    pack_vsteps_to_n32k64_u8,
    pack_vsteps_to_n32k64_u8_gpu,
    unpack_n32k64_to_w_hat,
)

__all__ = [
    "BvtV4EncoderContext",
    "CANONICAL_HASH_MUL",
    "DEFAULT_TURBO_CU_PATH",
    "DYADIC_MAX_MAG",
    "DYADIC_SIGMA",
    "DirectRDAllocationResult",
    "EBMoEPriorConfig",
    "FLARE_RS_MIN",
    "FROZEN_V4_P1_8K_D2_SHA256",
    "JacksonAllocationResult",
    "RECOMMENDED_LW_ETA_W2",
    "RelativeCholeskyResult",
    "SwiGLUFisherResult",
    "TailGuardVerdict",
    "WienerGainResult",
    "apply_swiglu_bilinear_gauge",
    "apply_within_tp_swiglu_perm",
    "build_dyadic_lut_u16",
    "build_within_tp_free_swiglu_perm",
    "clamp_frozen_lut_dyadic_int8",
    "compile_l16_turbo_so",
    "compute_early_cascade_weights",
    "compute_swiglu_bilinear_scales",
    "compute_swiglu_output_fisher",
    "compute_wiener_transfer_gain",
    "decode_e4m3fn_unsigned",
    "default_luts_dir",
    "eb_moe_shrink_hessian",
    "eb_moe_shrink_w2_hessian",
    "encode_batch_matrices_n32k64",
    "encode_coupled_vernier_n32k64",
    "encode_e4m3fn_unsigned",
    "hann_smooth_log",
    "inverse_stride_perm_blocks",
    "load_bvt_v4_luts",
    "load_p2_4k_d4_lut",
    "monotone_tail_guard",
    "normalize_fisher_row_weights",
    "pack_vsteps_to_n32k64_u8",
    "pack_vsteps_to_n32k64_u8_gpu",
    "prepare_cholesky_fp64_rel",
    "solve_direct_rd_v41_allocation",
    "solve_jackson_kkt_waterfill",
    "stride_perm_before_h128",
    "unpack_n32k64_to_w_hat",
    "verify_dyadic_int8_alignment",
]
