# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stock-Flare-compatible Zero-SMEM BVT v3.2 MoE component
(2-bit per-32 delta-UE8M0 sfb + Hybrid R400_DUAL2, 0 .bss, 0 spills).

Drops cleanly into ``hyperflare_recipes/components/bvt_v32_moe/`` with:
  - ``BVTv32MoEWeights``: coalesced 2-bit per-32 ``sfb_delta`` (+0.0625 bpw, 0 B SMEM,
    0 base_ue8m0 array), 64 B-aligned super-blocks across all 9 rates ``{1.75..4.00_DUAL2}``,
    pre-fused ``W2_rot = H512 @ W2`` option for DS41-BVT-V3-MEGA (ZERO ``h512_inplace``!),
    and exact ``clamped_relu2`` for Flash-422B.
  - ``PreparedBVTv32MoE``: shared ``ScratchArena``, uniform ``(1,)`` Inductor views,
    CUPTI-capturable ``flare::bvt_v32_moe_forward`` custom op, and native Stage-2 plug-in
    for ``PreparedDS41CustomMoELayerMegakernel``!
"""

from __future__ import annotations

from ._ext import (
    CUSTOM_OP_MUTATES_ARGS,
    CUSTOM_OP_NAME,
    cuda_compile_flags,
    prepare,
    resolve_kernels_cu_path,
    run_bvt_v32_moe_forward,
)
from ._prepared import (
    BVTv32ScratchBudget,
    PreparedBVTv32MoE,
    bvt_v32_required_scratch_bytes,
)
from ._weights import (
    BVT32_RATE_B,
    BVT32_RATE_BPW,
    BVT32_RATE_CODE_BPW,
    BVT32_RATE_NAMES,
    BVT_V32_PERSISTENT_TENSOR_FIELDS,
    BVTv32MoEWeights,
    detect_bvt_v32_shard_dir,
    expert_code_bytes_v32,
    expert_sfb_delta_bytes_v32,
    load_bvt_v32_layer_from_dir,
    make_bvt_v32_moe_weights,
    record_bvt_v32_expert_tensors,
    save_bvt_v32_layer_dir,
)

__all__ = [
    "BVT32_RATE_B",
    "BVT32_RATE_BPW",
    "BVT32_RATE_CODE_BPW",
    "BVT32_RATE_NAMES",
    "BVT_V32_PERSISTENT_TENSOR_FIELDS",
    "BVTv32MoEWeights",
    "BVTv32ScratchBudget",
    "CUSTOM_OP_MUTATES_ARGS",
    "CUSTOM_OP_NAME",
    "PreparedBVTv32MoE",
    "bvt_v32_required_scratch_bytes",
    "cuda_compile_flags",
    "detect_bvt_v32_shard_dir",
    "expert_code_bytes_v32",
    "expert_sfb_delta_bytes_v32",
    "load_bvt_v32_layer_from_dir",
    "make_bvt_v32_moe_weights",
    "prepare",
    "record_bvt_v32_expert_tensors",
    "resolve_kernels_cu_path",
    "run_bvt_v32_moe_forward",
    "save_bvt_v32_layer_dir",
]
