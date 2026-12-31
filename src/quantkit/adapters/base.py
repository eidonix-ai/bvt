# SPDX-License-Identifier: Apache-2.0
"""ModelAdapter ABC, Per-Layer Incremental `B>1 vs B=1` Parity Helper, and Phase-1 Adapter Registry."""
from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Type

import torch

from quantkit.core.types import (
    BatchParityReport,
    CaptureStrategy,
    LayerBank,
    ModelSpec,
    QuantBlock,
)

log = logging.getLogger("quantkit.adapters")


@torch.no_grad()
def run_incremental_batch_parity(
    *,
    layer_indices: Sequence[int],
    run_layer_fn: Callable[[int, torch.Tensor, torch.Tensor, int], Tuple[torch.Tensor, Optional[torch.Tensor]]],
    init_hidden_b1: torch.Tensor,  # [N_probe, T, H]
    real_lens: torch.Tensor,  # [N_probe] (variable-length padded!)
    batch_seqs: int,
    rel_l2_tol: float = 5e-3,
    routing_match_tol: float = 0.99,
    strict: bool = False,
) -> BatchParityReport:
    """Mandatory per-layer incremental `B>1 vs B=1` causal & pad-masking parity check.

    Feeds identical `B=1` inputs into each probed layer under `batch_seqs` vs `B=1` so BF16
    rounding does not compound artificially across depth, while immediately catching any
    causal-mask broadcast, pad-token KV bleed, RoPE offset, or loop-state batching bug.
    """
    n_probe, seq_len = int(init_hidden_b1.shape[0]), int(init_hidden_b1.shape[1])
    if batch_seqs <= 1 or n_probe < 2:
        return BatchParityReport(
            tested_batch_seqs=1,
            effective_batch_seqs=1,
            max_rel_l2=0.0,
            min_routing_exact_match=1.0,
            variable_len_pad_probe_passed=True,
            fell_back_to_b1=False,
        )

    valid_mask = torch.arange(seq_len, device=real_lens.device).unsqueeze(0) < real_lens.unsqueeze(1)
    h_cur = init_hidden_b1
    per_layer_rel: Dict[int, float] = {}
    per_layer_route: Dict[int, float] = {}

    for lay in layer_indices:
        y_b1, r_b1 = run_layer_fn(int(lay), h_cur, real_lens, 1)
        y_bn, r_bn = run_layer_fn(int(lay), h_cur, real_lens, int(batch_seqs))

        m_exp = valid_mask.to(y_b1.device).unsqueeze(-1)
        diff = (y_bn.float() - y_b1.float()) * m_exp
        ref = y_b1.float() * m_exp
        rel_l2 = float((diff.pow(2).sum().sqrt() / ref.pow(2).sum().sqrt().clamp_min(1e-12)).item())
        per_layer_rel[int(lay)] = rel_l2

        if r_b1 is not None and r_bn is not None:
            m_r = valid_mask.to(r_b1.device).unsqueeze(-1)
            # Compare exact top-k sets/indices on valid (non-pad) tokens
            eq = (r_b1 == r_bn).all(dim=-1)
            vm = m_r.squeeze(-1)
            match_frac = float((eq & vm).sum().item()) / float(max(int(vm.sum().item()), 1))
            per_layer_route[int(lay)] = match_frac
        else:
            per_layer_route[int(lay)] = 1.0

        # Advance cleanly using exact B=1 output so errors stay per-layer incremental!
        h_cur = y_b1

    max_rel = max(per_layer_rel.values(), default=0.0)
    min_route = min(per_layer_route.values(), default=1.0)
    passed = (max_rel <= float(rel_l2_tol)) and (min_route >= float(routing_match_tol))

    if not passed:
        msg = (
            f"Startup B={batch_seqs} vs B=1 parity gate MISMATCH: "
            f"max_rel_l2={max_rel:.6f} (tol={rel_l2_tol}), "
            f"min_routing_match={min_route:.4f} (tol={routing_match_tol}), "
            f"per_layer_rel={per_layer_rel}"
        )
        if strict:
            raise RuntimeError(f"[BATCH PARITY FAILED --strict-batch-parity] {msg}")
        log.warning("%s -> Automatically falling back to exact B=1!", msg)
        return BatchParityReport(
            tested_batch_seqs=int(batch_seqs),
            effective_batch_seqs=1,
            max_rel_l2=max_rel,
            min_routing_exact_match=min_route,
            variable_len_pad_probe_passed=False,
            fell_back_to_b1=True,
            per_layer_rel_l2=per_layer_rel,
            per_layer_routing_match=per_layer_route,
        )

    return BatchParityReport(
        tested_batch_seqs=int(batch_seqs),
        effective_batch_seqs=int(batch_seqs),
        max_rel_l2=max_rel,
        min_routing_exact_match=min_route,
        variable_len_pad_probe_passed=True,
        fell_back_to_b1=False,
        per_layer_rel_l2=per_layer_rel,
        per_layer_routing_match=per_layer_route,
    )


class ModelAdapter(ABC):
    name: str
    version: str = "1.0"

    @classmethod
    @abstractmethod
    def matches(cls, config_dict: Mapping[str, Any], weight_keys: Sequence[str] = ()) -> bool:
        """Return True if this adapter handles the given `config.json` / weight map."""

    @abstractmethod
    def inspect_model(
        self,
        model_dir: Path,
        tp_size: int,
        *,
        trust_remote_code: bool = False,
    ) -> ModelSpec:
        """Extract `ModelSpec` cleanly from `config.json`, tokenizer, and safetensors index."""

    @abstractmethod
    def select_capture_strategy(
        self,
        spec: ModelSpec,
        gpus: Sequence[int],
        avail_nvme_gb: float,
        avail_ram_gb: float,
    ) -> CaptureStrategy:
        """Select optimal bounded-memory capture strategy."""

    @abstractmethod
    def verify_batch_parity(
        self,
        model_dir: Path,
        spec: ModelSpec,
        sample_input_ids: torch.Tensor,
        sample_real_lens: torch.Tensor,
        batch_seqs: int,
        gpus: Sequence[int],
        *,
        rel_l2_tol: float = 5e-3,
        routing_match_tol: float = 0.99,
        strict: bool = False,
    ) -> BatchParityReport:
        """Run mandatory per-layer incremental `B>1 vs B=1` parity gate."""

    @abstractmethod
    def capture_route_counts(
        self,
        model_dir: Path,
        spec: ModelSpec,
        input_ids: torch.Tensor,
        real_lens: torch.Tensor,
        effective_batch_seqs: int,
        gpus: Sequence[int],
    ) -> Dict[int, List[int]]:
        """Lightweight routing-count capture (0 GB bank disk)."""

    @abstractmethod
    def stream_layer_banks(
        self,
        model_dir: Path,
        spec: ModelSpec,
        input_ids: torch.Tensor,
        real_lens: torch.Tensor,
        effective_batch_seqs: int,
        layers_needed: set[int],
        tmp_banks_dir: Path,
        gpus: Sequence[int],
    ) -> Iterator[LayerBank]:
        """Yield pad-free `LayerBank`s with bounded NVMe footprint."""

    @abstractmethod
    def load_layer_block(
        self,
        model_dir: Path,
        spec: ModelSpec,
        layer_idx: int,
        device: torch.device,
    ) -> QuantBlock:
        """Load one layer's weights as a protocol-agnostic `QuantBlock`."""

    @abstractmethod
    def is_replaced_weight_key(self, key: str, encoded_layers: set[int], spec: ModelSpec) -> bool:
        """Exact predicate matching replaced weights AND their base scales (e.g. `weight_scale_inv`)."""


_ADAPTER_REGISTRY: Dict[str, Type[ModelAdapter]] = {}
_ADAPTER_PRIORITY: List[str] = []


def register_adapter(cls: Type[ModelAdapter], *, priority: Optional[int] = None) -> Type[ModelAdapter]:
    name = str(cls.name).strip().lower()
    _ADAPTER_REGISTRY[name] = cls
    if name in _ADAPTER_PRIORITY:
        _ADAPTER_PRIORITY.remove(name)
    eff_prio = int(priority) if priority is not None else int(getattr(cls, "_priority", 50))
    cls._priority = eff_prio  # type: ignore[attr-defined]
    # Higher priority checked first (specialized adapters before generic hf_moe)
    _ADAPTER_PRIORITY.append(name)
    _ADAPTER_PRIORITY.sort(key=lambda n: getattr(_ADAPTER_REGISTRY[n], "_priority", 50), reverse=True)
    return cls


_BUILTINS_LOADED = False


def _ensure_builtin_adapters_loaded() -> None:
    global _BUILTINS_LOADED
    if not _BUILTINS_LOADED:
        _BUILTINS_LOADED = True
        from quantkit.adapters import glm_loop as _glm  # noqa: F401
        from quantkit.adapters import hf_moe as _hf  # noqa: F401


def list_adapters() -> List[ModelAdapter]:
    _ensure_builtin_adapters_loaded()
    return [_ADAPTER_REGISTRY[k]() for k in _ADAPTER_PRIORITY]


def get_adapter(name: str = "auto", *, model_dir: Optional[Path] = None) -> ModelAdapter:
    _ensure_builtin_adapters_loaded()
    key = (name or "auto").strip().lower()
    if key != "auto":
        if key not in _ADAPTER_REGISTRY:
            raise KeyError(f"Unknown adapter {name!r}. Registered: {sorted(_ADAPTER_REGISTRY)}")
        return _ADAPTER_REGISTRY[key]()

    if model_dir is None:
        return _ADAPTER_REGISTRY["hf_moe"]()
    cfg_p = Path(model_dir) / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
    wkeys: List[str] = []
    idx_p = Path(model_dir) / "model.safetensors.index.json"
    if idx_p.is_file():
        wkeys = list((json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map") or {}).keys())
    for aname in _ADAPTER_PRIORITY:
        cls = _ADAPTER_REGISTRY[aname]
        if cls.matches(cfg, wkeys):
            return cls()
    return _ADAPTER_REGISTRY["hf_moe"]()
