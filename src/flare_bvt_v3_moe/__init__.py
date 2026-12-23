# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stock-Flare-compatible Zero-SMEM BVT v3.1 MoE component (`100% 1x e2m1`, `0` `.bss`, `0` spills).

Drops cleanly into ``hyperflare_recipes/components/bvt_v3_moe/`` with:
  - ``BVTv3MoEWeights``: exact ``s0`` (``sfb=127``, ``0 B`` ``q256`` / ``log_g`` / ``pad``),
    64 B-aligned super-blocks across all 8 fractional rates ``{1.75..4.00 bpw}``,
    pre-fused ``W2_rot = H512 @ W2`` option for DS41 native FP16 Stage-2 (ZERO ``h512_inplace``!),
    and exact ``clamped_relu2`` (``relu(16*tanh(x/16))^2``) for Flash-422B.
  - ``PreparedBVTv3MoE``: shared ``ScratchArena``, uniform ``(1,)`` Inductor views,
    CUPTI-capturable ``flare::bvt_v3_moe_forward`` custom op, and native ``fp16_route_output=True``
    Stage-2 plug-in for ``PreparedDS41CustomMoELayerMegakernel``!
"""

from __future__ import annotations

from ._ext import (
    CUSTOM_OP_MUTATES_ARGS,
    CUSTOM_OP_NAME,
    cuda_compile_flags,
    prepare,
    resolve_kernels_cu_path,
    run_bvt_v3_moe_forward,
)
from ._prepared import (
    BVTv3ScratchBudget,
    PreparedBVTv3MoE,
    bvt_v3_required_scratch_bytes,
)
from ._weights import (
    BVT3_RATE_B,
    BVT3_RATE_BPW,
    BVT3_RATE_NAMES,
    BVT_V3_PERSISTENT_TENSOR_FIELDS,
    BVTv3MoEWeights,
    detect_bvt_v3_shard_dir,
    load_bvt_v3_layer_from_dir,
    make_bvt_v3_moe_weights,
    record_bvt_v3_expert_tensors,
    save_bvt_v3_layer_dir,
)

__all__ = [
    "BVT3_RATE_B",
    "BVT3_RATE_BPW",
    "BVT3_RATE_NAMES",
    "BVT_V3_PERSISTENT_TENSOR_FIELDS",
    "BVTv3MoEWeights",
    "BVTv3ScratchBudget",
    "CUSTOM_OP_MUTATES_ARGS",
    "CUSTOM_OP_NAME",
    "PreparedBVTv3MoE",
    "bvt_v3_required_scratch_bytes",
    "cuda_compile_flags",
    "detect_bvt_v3_shard_dir",
    "load_bvt_v3_layer_from_dir",
    "make_bvt_v3_moe_weights",
    "prepare",
    "record_bvt_v3_expert_tensors",
    "resolve_kernels_cu_path",
    "run_bvt_v3_moe_forward",
    "save_bvt_v3_layer_dir",
]
