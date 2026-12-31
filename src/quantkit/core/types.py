# SPDX-License-Identifier: Apache-2.0
"""Protocol-agnostic core data types for QuantKit (blocks, rate menus, specs, plans)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import torch

LinearRole = Literal["gate", "up", "gate_up", "down", "q", "k", "v", "o", "generic"]
BlockKind = Literal["swiglu_moe", "dense_mlp", "attention"]


class CaptureStrategy(str, Enum):
    ROLLING_WAVE = "rolling_wave"
    TP_SHARDED_HOOKS = "tp_sharded_hooks"
    ONLINE_HESSIAN = "online_hessian"


@dataclass
class LinearSpec:
    """One named linear weight tensor belonging to a `QuantBlock`."""

    name: str
    weight: torch.Tensor  # [E, N, K] for MoE or [N, K] for dense
    role: LinearRole
    tp_split_axis: Optional[int] = None  # None=replicated, 0=row/output parallel, 1=col/input parallel
    hf_source_keys: Tuple[str, ...] = ()

    @property
    def is_moe(self) -> bool:
        return self.weight.ndim == 3

    @property
    def matrix_shape(self) -> Tuple[int, int]:
        return int(self.weight.shape[-2]), int(self.weight.shape[-1])


@dataclass
class QuantBlock:
    """Generalized layer payload decoupling ModelAdapters from protocol-specific layouts."""

    layer_idx: int
    linears: Dict[str, LinearSpec] = field(default_factory=dict)
    kind: BlockKind = "swiglu_moe"
    num_experts: int = 1
    activation: str = "silu"  # normalized: "silu" | "gelu" | "relu" | "situ" | "none"
    swiglu_limit: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SwiGLUMoEBlock(QuantBlock):
    """MoE gated-MLP block (`gate`/`up` or `gate_up` + `down`) supporting any protocol."""

    kind: BlockKind = "swiglu_moe"


@dataclass
class DenseMLPBlock(QuantBlock):
    """Dense MLP block (gated or standard 2-linear)."""

    kind: BlockKind = "dense_mlp"
    num_experts: int = 1


@dataclass
class AttentionBlock(QuantBlock):
    """Dense attention projection block (`q`, `k`, `v`, `o`)."""

    kind: BlockKind = "attention"
    num_experts: int = 1
    activation: str = "none"


@dataclass(frozen=True)
class RatePoint:
    """One discrete bitrate option in a protocol's rate-distortion menu."""

    rate_id: int
    label: str
    code_bpw: float
    n01_mse: float
    group: str = "primary"  # "primary" | "vernier" | custom tier
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TransformConstraints:
    """Protocol-declared geometric & algebraic requirements read by HessianAndTransformEngine."""

    n_multiple: int = 1
    k_multiple: int = 1
    allowed_free_perm_block_sizes: Tuple[int, ...] = ()
    supports_hessian_ldlq: bool = False
    supports_row_fisher_weights: bool = False
    supports_scalar_beta_fold: bool = False
    requires_tp_sharding: bool = False
    scale_group_size: Optional[int] = None
    allows_bilinear_gauge: bool = False
    requires_activation_transform: Optional[str] = None
    native_serving_act_dtype: str = "bf16"  # "mxfp8_bs32" | "fp8" | "nvfp4" | "bf16"


@dataclass(frozen=True)
class RuntimeCompatibility:
    engines: Tuple[str, ...]
    min_compute_capability: Tuple[int, int]
    hf_quant_method: str


@dataclass
class LayerContext:
    """Protocol-owned per-layer encoding context returned by `protocol.prepare_layer()`."""

    layer_idx: int
    protocol_name: str
    state: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LayerPlan:
    """Per-layer bitrate assignment across named linear roles (e.g. 'w13', 'w2')."""

    layer_idx: int
    role_rates: Dict[str, List[int]]
    pass_reld_weights: Optional[Tuple[float, ...]] = None


@dataclass(frozen=True)
class AllocationPlan:
    """Global allocation output from `RateAllocator`."""

    layers: Dict[int, LayerPlan]
    target_bpw: float
    realized_eff_bpw: float
    summary: Dict[str, Any] = field(default_factory=dict)

    def layer_plan(self, layer_idx: int) -> LayerPlan:
        return self.layers[layer_idx]


@dataclass
class EncodedMatrix:
    """Protocol-opaque quantized payload + reconstructed float32 matrices for Pass-2 & Gate-0."""

    rate_id: int
    shape: Tuple[int, int]  # (N, K)
    tensors: Dict[str, torch.Tensor]
    w_hat: torch.Tensor  # [N, K] float32 model space
    w_hat_transform: torch.Tensor  # [N, K] float32 pre-inverse-transform space (Gate-0 0.0e+00)
    metadata: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, float] = field(default_factory=dict)


@dataclass
class QuantizedLayerArtifact:
    layer_idx: int
    tp_size: int
    shard_paths: List[Path]
    meta_paths: List[Path]
    metrics: Dict[str, float]
    encode_hash: str
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelSpec:
    """Auto-extracted from `config.json`, tokenizer, and safetensors index."""

    model_id: str
    model_type: str
    architectures: Tuple[str, ...]
    num_layers: int
    quant_layers: Tuple[int, ...]
    loop_layers: Tuple[int, ...] = ()
    mtp_layers: Tuple[int, ...] = ()
    h_dim: int = 0
    i_full: int = 0
    tp_size: int = 1
    i_local: int = 0
    num_experts: int = 0
    top_k: int = 0
    hidden_act: str = "silu"
    swiglu_limit: Optional[float] = None
    base_weight_format: str = "bf16"
    bos_token_id: Optional[int] = None
    eos_token_ids: Tuple[int, ...] = ()
    pad_token_id: Optional[int] = None
    has_chat_template: bool = False
    chat_family: str = "generic"
    routed_expert_regex: str = r"(?:^|\.)experts\.\d+\."
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class LayerBank:
    """Pad-free activation bank for one layer."""

    layer_idx: int
    x_cpu: torch.Tensor  # [N_active, H_dim] BF16/FP32
    route_ids: Optional[torch.Tensor] = None  # [N_active, top_k]
    route_weights: Optional[torch.Tensor] = None
    pass_token_splits: Optional[Tuple[int, ...]] = None
    disk_paths: Tuple[Path, ...] = ()


@dataclass(frozen=True)
class BatchParityReport:
    tested_batch_seqs: int
    effective_batch_seqs: int
    max_rel_l2: float
    min_routing_exact_match: float
    variable_len_pad_probe_passed: bool
    fell_back_to_b1: bool
    per_layer_rel_l2: Dict[int, float] = field(default_factory=dict)
    per_layer_routing_match: Dict[int, float] = field(default_factory=dict)
