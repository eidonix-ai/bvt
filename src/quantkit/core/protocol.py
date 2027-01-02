# SPDX-License-Identifier: Apache-2.0
"""QuantProtocol ABC and simple Phase-1 protocol registry (zero codec leakage into core)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Type

import torch

from .types import (
    EncodedMatrix,
    LayerContext,
    LayerPlan,
    ModelSpec,
    QuantBlock,
    QuantizedLayerArtifact,
    RatePoint,
    RuntimeCompatibility,
    TransformConstraints,
)


class QuantProtocol(ABC):
    """Universal codec plugin contract implemented by BVT, MXFP4, NVFP4, FP8, GPTQ, etc."""

    name: str
    abi_version: str

    @abstractmethod
    def parse_options(self, raw_opts: Mapping[str, Any]) -> Dict[str, Any]:
        """Validate & normalize protocol-specific options (rejecting unknown keys fail-closed)."""

    @abstractmethod
    def abi_fingerprint(self, options: Mapping[str, Any]) -> str:
        """Deterministic ABI hash covering wire format, state schedule, and metadata schema."""

    @abstractmethod
    def rate_menu(self, options: Mapping[str, Any]) -> Sequence[RatePoint]:
        """Discrete rate-distortion menu (1 point for fixed-rate protocols like FP8/MXFP4)."""

    @abstractmethod
    def overhead_bpw(self, rate_id: int, rows: int, cols: int, options: Mapping[str, Any]) -> float:
        """Exact metadata/scale bpw overhead for a serialized matrix of actual stored shape `(rows, cols)`."""

    @abstractmethod
    def transform_constraints(self, options: Mapping[str, Any]) -> TransformConstraints:
        """Geometric and algebraic requirements read by `HessianAndTransformEngine`."""

    @abstractmethod
    def runtime_compatibility(self, options: Mapping[str, Any]) -> RuntimeCompatibility:
        """Target inference engines, compute capability floor, and HF `quant_method`."""

    def lut_digests(self, options: Mapping[str, Any]) -> Dict[str, str]:
        """SHA-256 digests of any static lookup tables/codebooks hashed into `RunFingerprint`."""
        return {}

    def kernel_source_sha(self, options: Mapping[str, Any]) -> str:
        """SHA-256 digest of any JIT CUDA/C++ kernel sources hashed into `RunFingerprint`."""
        return "pure_torch"

    @abstractmethod
    def create_context(self, device: torch.device, cache_dir: Path, options: Mapping[str, Any]) -> Any:
        """Allocate per-device encoder context (compiled kernels, LUTs, scratch buffers)."""

    def prepare_layer(
        self,
        layer_idx: int,
        layer_plan: LayerPlan,
        options: Mapping[str, Any],
    ) -> LayerContext:
        """Protocol-owned per-layer setup (e.g. resolving single-plane vs dual-plane mode)."""
        return LayerContext(layer_idx=layer_idx, protocol_name=self.name)

    def prepare_hessian_batch(self, ctx: Any, h_list: Sequence[torch.Tensor]) -> List[Any]:
        """Optional batched Hessian preprocessing (e.g. LDLQ Cholesky). No-op when unsupported."""
        return [None for _ in h_list]

    @abstractmethod
    def encode_matrix_batch(
        self,
        ctx: Any,
        w_list: Sequence[torch.Tensor],
        rate_id: int,
        prepped_hessians: Optional[Sequence[Any]],
        row_weights: Optional[Sequence[torch.Tensor]] = None,
        *,
        role: Optional[str] = None,
        layer_ctx: Optional[LayerContext] = None,
        options: Mapping[str, Any],
    ) -> List[EncodedMatrix]:
        """Quantize a same-shape, same-rate batch of matrices `[N, K]` on `ctx.device`."""

    @abstractmethod
    def unpack_matrix_oracle(
        self,
        ctx: Any,
        encoded: EncodedMatrix,
        *,
        layer_ctx: Optional[LayerContext] = None,
        options: Mapping[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """MANDATORY Gate-0 oracle decoding strictly from serialized `encoded.tensors`.

        Returns `(w_hat_transform, w_hat_model)` where `w_hat_transform` must match
        `encoded.w_hat_transform` to `0.0e+00` (bit-exact) and `w_hat_model` within `< 1e-6`.
        """

    def apply_scalar_beta_fold(
        self,
        encoded: EncodedMatrix,
        beta: float,
        *,
        options: Mapping[str, Any],
    ) -> EncodedMatrix:
        """Fold serving-exact scalar gain `beta` into quantized scales and refresh `w_hat*`."""
        return encoded

    def simulate_serving_linear(
        self,
        ctx: Any,
        x: torch.Tensor,
        encoded: EncodedMatrix,
        *,
        act_dtype: str,
        options: Mapping[str, Any],
    ) -> torch.Tensor:
        """Serving-exact linear forward `X @ W_hat^T` used during `beta_fold`."""
        from .transforms import fake_quantize_activations

        xq = fake_quantize_activations(x, act_dtype)
        return xq @ encoded.w_hat.to(device=xq.device, dtype=torch.float32).t()

    def validate_layer_diagnostics(
        self,
        metrics: Mapping[str, float],
        *,
        layer_ctx: Optional[LayerContext] = None,
        options: Mapping[str, Any],
    ) -> None:
        """Optional protocol-specific Gate-2 telemetry checks."""
        return None

    @abstractmethod
    def export_layer(
        self,
        layer_idx: int,
        block: QuantBlock,
        encoded_by_linear: Mapping[str, Sequence[EncodedMatrix]],
        tp_size: int,
        out_dir: Path,
        *,
        layer_ctx: LayerContext,
        model_spec: ModelSpec,
        encode_hash: str,
        options: Mapping[str, Any],
    ) -> QuantizedLayerArtifact:
        """Persist quantized layer shards atomically with `encode_hash` embedded in metadata."""

    @abstractmethod
    def validate_shard_abi(self, shard_path: Path, meta_path: Path, options: Mapping[str, Any]) -> None:
        """Fail-closed Gate-3 ABI check on a persisted layer shard + metadata JSON."""

    @abstractmethod
    def quantization_config_dict(
        self,
        layer_artifacts: Sequence[QuantizedLayerArtifact],
        alloc_summary: Mapping[str, Any],
        model_spec: ModelSpec,
        options: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Build `config.json["quantization_config"]` payload for HF checkpoint export."""


_PROTOCOL_REGISTRY: Dict[str, Type[QuantProtocol]] = {}
_PROTOCOL_ALIASES: Dict[str, str] = {}


def register_protocol(
    cls: Type[QuantProtocol],
    *,
    aliases: Sequence[str] = (),
) -> Type[QuantProtocol]:
    name = str(cls.name).strip().lower()
    if not name:
        raise ValueError(f"Protocol {cls.__name__} must declare a non-empty `name`")
    _PROTOCOL_REGISTRY[name] = cls
    for al in aliases:
        _PROTOCOL_ALIASES[str(al).strip().lower()] = name
    return cls


def get_protocol(name: str) -> QuantProtocol:
    _ensure_builtin_protocols_loaded()
    key = name.strip().lower()
    canonical = _PROTOCOL_ALIASES.get(key, key)
    if canonical not in _PROTOCOL_REGISTRY:
        avail = ", ".join(sorted(_PROTOCOL_REGISTRY.keys()))
        raise KeyError(f"Unknown protocol {name!r}. Registered protocols: {avail}")
    return _PROTOCOL_REGISTRY[canonical]()


def list_protocols() -> List[QuantProtocol]:
    _ensure_builtin_protocols_loaded()
    return [_PROTOCOL_REGISTRY[k]() for k in sorted(_PROTOCOL_REGISTRY.keys())]


_BUILTINS_LOADED = False


def _ensure_builtin_protocols_loaded() -> None:
    global _BUILTINS_LOADED
    if not _BUILTINS_LOADED:
        _BUILTINS_LOADED = True
        from quantkit.protocols import bvt as _bvt  # noqa: F401
