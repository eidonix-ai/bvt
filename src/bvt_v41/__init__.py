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
from __future__ import annotations

import importlib as _importlib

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
from .swiglu_perm_fisher import (
    SwiGLUFisherResult,
    apply_within_tp_swiglu_perm,
    build_within_tp_free_swiglu_perm,
    compute_swiglu_output_fisher,
    normalize_fisher_row_weights,
)
from .turbo_codec import (
    ALL_RATE_CODE_BPW,
    ALL_RATE_IDS,
    ALL_RATE_SB_BYTES,
    BvtV4EncoderContext,
    DEFAULT_TURBO_CU_PATH,
    RATE_N01_MSE,
    VERNIER_RATE_IDS,
    VERNIER_RATE_SPECS,
    VernierRateSpec,
    compile_l16_turbo_so,
    default_luts_dir,
    encode_batch_matrices_n32k64,
    encode_coupled_vernier_n32k64,
    load_bvt_v4_luts,
    load_p2_4k_d4_lut,
    pack_coupled_vernier_n32k64,
    pack_coupled_vernier_n32k64_gpu,
    pack_vsteps_to_n32k64_u8,
    pack_vsteps_to_n32k64_u8_gpu,
    unpack_n32k64_to_w_hat,
)

_BVT_CAUSAL_MOD = (
    "src.bvt.causal_sensitivity"
    if (__package__ and __package__.startswith("src."))
    else "bvt.causal_sensitivity"
)
_CAUSAL_EXPORTS = (
    "BackwardFisherHookManager",
    "BackwardFisherLayerMeasurement",
    "BackwardFisherResult",
    "BlockCausalKLMeasurement",
    "BlockCausalKLResult",
    "DEFAULT_R300_CODE_MSE",
    "DEFAULT_R300_NOISE_REL",
    "StageSensitivitySummary",
    "accumulate_linear_weight_fisher",
    "accumulate_output_delta_fisher",
    "add_calibrated_relative_noise",
    "compute_backward_fisher_sensitivity",
    "compute_block_causal_kl_sensitivity",
    "compute_ldlq_coding_gain",
    "compute_logit_kl",
    "fisher_pseudo_loss",
    "interpolate_block_to_layer_sensitivity",
    "partition_layer_blocks",
    "sample_rademacher_fisher_grad",
    "summarize_stage_sensitivity",
)

_CAUSAL_EXPORT_SET = frozenset(_CAUSAL_EXPORTS)


def __getattr__(name: str):
    if name in _CAUSAL_EXPORT_SET:
        mod = _importlib.import_module(_BVT_CAUSAL_MOD)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))

__all__ = [
    "ALL_RATE_CODE_BPW",
    "ALL_RATE_IDS",
    "ALL_RATE_SB_BYTES",
    "BackwardFisherHookManager",
    "BackwardFisherLayerMeasurement",
    "BackwardFisherResult",
    "BlockCausalKLMeasurement",
    "BlockCausalKLResult",
    "BvtV4EncoderContext",
    "CANONICAL_HASH_MUL",
    "DEFAULT_R300_CODE_MSE",
    "DEFAULT_R300_NOISE_REL",
    "DEFAULT_TURBO_CU_PATH",
    "DYADIC_MAX_MAG",
    "DYADIC_SIGMA",
    "DirectRDAllocationResult",
    "EBMoEPriorConfig",
    "FLARE_RS_MIN",
    "FROZEN_V4_P1_8K_D2_SHA256",
    "JacksonAllocationResult",
    "RATE_N01_MSE",
    "RECOMMENDED_LW_ETA_W2",
    "RelativeCholeskyResult",
    "StageSensitivitySummary",
    "SwiGLUFisherResult",
    "TailGuardVerdict",
    "VERNIER_RATE_IDS",
    "VERNIER_RATE_SPECS",
    "VernierRateSpec",
    "WienerGainResult",
    "accumulate_linear_weight_fisher",
    "accumulate_output_delta_fisher",
    "add_calibrated_relative_noise",
    "apply_swiglu_bilinear_gauge",
    "apply_within_tp_swiglu_perm",
    "build_dyadic_lut_u16",
    "build_within_tp_free_swiglu_perm",
    "clamp_frozen_lut_dyadic_int8",
    "compile_l16_turbo_so",
    "compute_backward_fisher_sensitivity",
    "compute_block_causal_kl_sensitivity",
    "compute_early_cascade_weights",
    "compute_ldlq_coding_gain",
    "compute_logit_kl",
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
    "fisher_pseudo_loss",
    "hann_smooth_log",
    "interpolate_block_to_layer_sensitivity",
    "inverse_stride_perm_blocks",
    "load_bvt_v4_luts",
    "load_p2_4k_d4_lut",
    "monotone_tail_guard",
    "normalize_fisher_row_weights",
    "pack_coupled_vernier_n32k64",
    "pack_coupled_vernier_n32k64_gpu",
    "pack_vsteps_to_n32k64_u8",
    "pack_vsteps_to_n32k64_u8_gpu",
    "partition_layer_blocks",
    "prepare_cholesky_fp64_rel",
    "sample_rademacher_fisher_grad",
    "solve_direct_rd_v41_allocation",
    "solve_jackson_kkt_waterfill",
    "stride_perm_before_h128",
    "summarize_stage_sensitivity",
    "unpack_n32k64_to_w_hat",
    "verify_dyadic_int8_alignment",
]
